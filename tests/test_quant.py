"""Tests for amberlib.quant (W4A16, W8A16, QuantizedLinear, disk cache, and pure-Python GGUF reader).

Runs cleanly under BOTH `pytest` (with PyTorch) and zero-dependency `python3 -m unittest`
(without PyTorch, skipping torch-specific tests while always running the pure-Python GGUF & import tests).
"""

from __future__ import annotations

import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from amberlib.quant import (  # noqa: E402
    GGML_TYPE_NAMES,
    QuantizedLinear,
    load_or_pack_cache,
    pack_w4a16,
    pack_w8a16,
    quantize_module_linears,
    read_gguf_info,
    unpack_w4a16,
    unpack_w8a16,
    w4a16_linear,
    w8a16_linear,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None


# ---------------------------------------------------------------------------
# Pure-Python synthetic GGUF writer helper for testing
# ---------------------------------------------------------------------------


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, val_type: int, payload: bytes) -> bytes:
    return _pack_gguf_str(key) + struct.pack("<I", val_type) + payload


def _write_synthetic_gguf(
    path: Path,
    *,
    version: int = 3,
    kvs: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, list[int], int, int]],
) -> None:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", version)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(kvs))
    for key, val_type, payload in kvs:
        buf += _pack_gguf_kv(key, val_type, payload)
    for name, dims, ggml_type, offset in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", ggml_type)
        buf += struct.pack("<Q", offset)
    path.write_bytes(bytes(buf))


class TestLazyImport(unittest.TestCase):
    def test_import_has_zero_torch_or_triton_dependency(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, amberlib.quant; assert 'torch' not in sys.modules; assert 'triton' not in sys.modules",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr: {proc.stderr}")


class TestGGUFReader(unittest.TestCase):
    def test_read_synthetic_gguf_v3(self) -> None:
        vocab_tokens = [f"tok_{i}" for i in range(200)]
        vocab_payload = struct.pack("<IQ", 8, len(vocab_tokens)) + b"".join(_pack_gguf_str(t) for t in vocab_tokens)
        scores_payload = struct.pack("<IQ", 6, 150) + struct.pack("<150f", *[float(i) * 0.25 for i in range(150)])
        small_ints_payload = struct.pack("<IQ", 4, 3) + struct.pack("<3I", 10, 20, 30)

        kvs = [
            ("general.architecture", 8, _pack_gguf_str("test_arch")),
            ("general.alignment", 4, struct.pack("<I", 64)),
            ("model.block_count", 4, struct.pack("<I", 12)),
            ("model.signed_delta", 5, struct.pack("<i", -42)),
            ("model.rms_eps", 6, struct.pack("<f", 1e-5)),
            ("model.rope_base", 12, struct.pack("<d", 10000.0)),
            ("model.tie_embeddings", 7, struct.pack("<B", 1)),
            ("model.small_u8", 0, struct.pack("<B", 250)),
            ("model.small_i8", 1, struct.pack("<b", -7)),
            ("model.small_u16", 2, struct.pack("<H", 1024)),
            ("model.small_i16", 3, struct.pack("<h", -512)),
            ("model.big_u64", 10, struct.pack("<Q", 1 << 40)),
            ("model.big_i64", 11, struct.pack("<q", -(1 << 39))),
            ("model.layer_widths", 9, small_ints_payload),
            ("tokenizer.ggml.tokens", 9, vocab_payload),
            ("tokenizer.ggml.scores", 9, scores_payload),
        ]
        tensors = [
            ("blk.0.attn_q.weight", [512, 512], 12, 0),  # Q4_K
            ("blk.0.ffn_gate.weight", [1024, 512], 8, 16384),  # Q8_0
            ("output_norm.weight", [512], 0, 65536),  # F32
        ]

        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "synthetic.gguf"
            _write_synthetic_gguf(gguf_path, version=3, kvs=kvs, tensors=tensors)

            info = read_gguf_info(gguf_path, max_array_items=16)

        self.assertEqual(info["version"], 3)
        self.assertEqual(info["tensor_count"], 3)
        self.assertEqual(info["metadata_kv_count"], len(kvs))
        self.assertEqual(info["alignment"], 64)
        self.assertEqual(info["tensor_data_offset"] % 64, 0)

        meta = info["metadata"]
        self.assertEqual(meta["general.architecture"], "test_arch")
        self.assertEqual(meta["model.block_count"], 12)
        self.assertEqual(meta["model.signed_delta"], -42)
        self.assertAlmostEqual(meta["model.rms_eps"], 1e-5, places=7)
        self.assertAlmostEqual(meta["model.rope_base"], 10000.0, places=7)
        self.assertIs(meta["model.tie_embeddings"], True)
        self.assertEqual(meta["model.small_u8"], 250)
        self.assertEqual(meta["model.small_i8"], -7)
        self.assertEqual(meta["model.small_u16"], 1024)
        self.assertEqual(meta["model.small_i16"], -512)
        self.assertEqual(meta["model.big_u64"], 1 << 40)
        self.assertEqual(meta["model.big_i64"], -(1 << 39))
        self.assertEqual(meta["model.layer_widths"], [10, 20, 30])

        # Huge arrays are capped cleanly with sample + length summary
        tokens_meta = meta["tokenizer.ggml.tokens"]
        self.assertTrue(tokens_meta["truncated"])
        self.assertEqual(tokens_meta["type"], "string")
        self.assertEqual(tokens_meta["length"], 200)
        self.assertEqual(len(tokens_meta["sample"]), 16)
        self.assertEqual(tokens_meta["sample"][0], "tok_0")
        self.assertEqual(tokens_meta["sample"][15], "tok_15")

        scores_meta = meta["tokenizer.ggml.scores"]
        self.assertTrue(scores_meta["truncated"])
        self.assertEqual(scores_meta["type"], "float32")
        self.assertEqual(scores_meta["length"], 150)
        self.assertEqual(len(scores_meta["sample"]), 16)
        self.assertAlmostEqual(scores_meta["sample"][4], 1.0, places=6)

        # Tensor directory
        self.assertEqual(len(info["tensors"]), 3)
        self.assertEqual(
            info["tensors"][0],
            {
                "name": "blk.0.attn_q.weight",
                "dims": [512, 512],
                "ggml_type": 12,
                "ggml_type_name": GGML_TYPE_NAMES[12],
                "offset": 0,
            },
        )
        self.assertEqual(info["tensors"][1]["ggml_type_name"], "Q8_0")
        self.assertEqual(info["tensors"][1]["offset"], 16384)
        self.assertEqual(info["tensors"][2]["dims"], [512])
        self.assertEqual(info["tensors"][2]["ggml_type_name"], "F32")

    def test_read_synthetic_gguf_v2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "v2.gguf"
            _write_synthetic_gguf(
                gguf_path,
                version=2,
                kvs=[("general.name", 8, _pack_gguf_str("tiny-v2"))],
                tensors=[("w", [64, 64], 30, 0)],
            )
            info = read_gguf_info(gguf_path)

        self.assertEqual(info["version"], 2)
        self.assertEqual(info["metadata"]["general.name"], "tiny-v2")
        self.assertEqual(info["tensors"][0]["ggml_type_name"], "BF16")

    def test_rejects_invalid_magic_version_and_truncated_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_magic = Path(tmp) / "bad_magic.gguf"
            bad_magic.write_bytes(b"NOPE" + struct.pack("<IQQ", 3, 0, 0))
            with self.assertRaisesRegex(ValueError, "magic"):
                read_gguf_info(bad_magic)

            bad_ver = Path(tmp) / "bad_ver.gguf"
            bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 99, 0, 0))
            with self.assertRaisesRegex(ValueError, "version"):
                read_gguf_info(bad_ver)

            truncated = Path(tmp) / "truncated.gguf"
            truncated.write_bytes(b"GGUF" + struct.pack("<I", 3))
            with self.assertRaisesRegex(ValueError, "EOF"):
                read_gguf_info(truncated)

            bad_type = Path(tmp) / "bad_type.gguf"
            bad_type.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _pack_gguf_str("k") + struct.pack("<I", 999))
            with self.assertRaisesRegex(ValueError, "value type"):
                read_gguf_info(bad_type)


@unittest.skipUnless(_HAS_TORCH, "PyTorch is required for tensor quantization tests")
class TestW4A16(unittest.TestCase):
    def test_2d_pack_unpack_roundtrip_and_nibble_layout(self) -> None:
        import torch

        torch.manual_seed(0)
        w = torch.randn(32, 256, dtype=torch.float32)
        qweight, scales = pack_w4a16(w, group_size=128)

        self.assertEqual(qweight.dtype, torch.uint8)
        self.assertEqual(scales.dtype, torch.bfloat16)
        self.assertEqual(tuple(qweight.shape), (32, 128))
        self.assertEqual(tuple(scales.shape), (32, 2))

        w_rec = unpack_w4a16(qweight, scales, group_size=128, dtype=torch.float32)
        self.assertEqual(tuple(w_rec.shape), (32, 256))

        # Per-group max error is bounded by ~0.5 * scale (+ tiny bf16 scale rounding)
        err = (w - w_rec).abs().reshape(32, 2, 128).amax(dim=-1)
        bound = scales.float() * 0.55 + 1e-4
        self.assertTrue(bool((err <= bound).all()), msg=f"max excess: {(err - bound).max().item()}")

        cos = torch.nn.functional.cosine_similarity(w.flatten(), w_rec.flatten(), dim=0).item()
        self.assertGreater(cos, 0.99)

        # Verify exact nibble packing convention (low nibble = even k, high nibble = odd k)
        exact_q = torch.tensor([[-8, 7, -1, 0, 3, -4, 7, -8]], dtype=torch.int8)
        exact_s = torch.tensor([[0.25]], dtype=torch.bfloat16)
        raw_w = exact_q.float() * exact_s.float()
        packed, packed_s = pack_w4a16(raw_w, group_size=8)
        # Re-unpacking synthetic exact packed nibbles must be bit-exact
        u8_even = (exact_q[:, 0::2].to(torch.int16) + 8).to(torch.uint8)
        u8_odd = (exact_q[:, 1::2].to(torch.int16) + 8).to(torch.uint8)
        manual_packed = u8_even | (u8_odd << 4)
        self.assertTrue(torch.equal(unpack_w4a16(manual_packed, exact_s, group_size=8, dtype=torch.float32), raw_w))
        self.assertEqual(packed.shape, (1, 4))
        self.assertEqual(packed_s.shape, (1, 1))

    def test_fp16_scales_and_zero_group(self) -> None:
        import torch

        w = torch.randn(8, 128, dtype=torch.float16)
        w[0, :] = 0.0
        qweight, scales = pack_w4a16(w, group_size=64)
        self.assertEqual(scales.dtype, torch.float16)
        w_rec = unpack_w4a16(qweight, scales, group_size=64)
        self.assertEqual(w_rec.dtype, torch.float16)
        self.assertTrue(bool(torch.isfinite(w_rec).all()))
        self.assertEqual(float(w_rec[0].abs().max()), 0.0)

    def test_3d_moe_pack_unpack(self) -> None:
        import torch

        torch.manual_seed(1)
        w = torch.randn(4, 16, 256, dtype=torch.bfloat16)
        qweight, scales = pack_w4a16(w, group_size=128)
        self.assertEqual(tuple(qweight.shape), (4, 16, 128))
        self.assertEqual(tuple(scales.shape), (4, 16, 2))
        self.assertEqual(scales.dtype, torch.bfloat16)

        w_rec = unpack_w4a16(qweight, scales, group_size=128)
        self.assertEqual(tuple(w_rec.shape), (4, 16, 256))
        self.assertEqual(w_rec.dtype, torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(w.float().flatten(), w_rec.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.99)

    def test_w4a16_linear_matches_f_linear(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(2)
        w = torch.randn(48, 256, dtype=torch.float32) * 0.1
        bias = torch.randn(48, dtype=torch.float32) * 0.05
        qweight, scales = pack_w4a16(w, group_size=128)

        for shape in [(256,), (3, 256), (2, 5, 256)]:
            x = torch.randn(*shape, dtype=torch.float32)
            ref = F.linear(x, w, bias)
            out = w4a16_linear(x, qweight, scales, bias=bias, group_size=128)
            self.assertEqual(tuple(out.shape), (*shape[:-1], 48))
            cos = F.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
            self.assertGreater(cos, 0.99)
            rel_err = (ref - out).norm().item() / max(ref.norm().item(), 1e-8)
            self.assertLess(rel_err, 0.15)

        # Also check exact parity with F.linear(x, unpack_w4a16(...), bias)
        x_bf16 = torch.randn(2, 4, 256, dtype=torch.bfloat16)
        out_bf16 = w4a16_linear(x_bf16, qweight, scales, bias=bias.bfloat16(), group_size=128)
        ref_deq = F.linear(x_bf16, unpack_w4a16(qweight, scales, group_size=128, dtype=torch.bfloat16), bias.bfloat16())
        self.assertTrue(torch.equal(out_bf16, ref_deq))

    def test_validation_errors(self) -> None:
        import torch

        with self.assertRaises(ValueError):
            pack_w4a16(torch.randn(128))
        with self.assertRaises(ValueError):
            pack_w4a16(torch.randn(8, 100), group_size=128)
        with self.assertRaises(ValueError):
            pack_w4a16(torch.randn(8, 128), group_size=63)


@unittest.skipUnless(_HAS_TORCH, "PyTorch is required for tensor quantization tests")
class TestW8A16(unittest.TestCase):
    def test_pack_unpack_and_linear(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(3)
        w = torch.randn(64, 192, dtype=torch.float32) * 0.2
        w[0, :] = 0.0
        bias = torch.randn(64, dtype=torch.float32) * 0.05

        qweight, scales = pack_w8a16(w)
        self.assertEqual(qweight.dtype, torch.int8)
        self.assertEqual(tuple(qweight.shape), (64, 192))
        self.assertEqual(tuple(scales.shape), (64,))

        w_rec = unpack_w8a16(qweight, scales)
        self.assertEqual(tuple(w_rec.shape), (64, 192))
        self.assertEqual(float(w_rec[0].abs().max()), 0.0)
        max_err = (w - w_rec).abs().max().item()
        max_bound = (scales.abs().max().item() * 0.501) + 1e-6
        self.assertLessEqual(max_err, max_bound)

        x = torch.randn(2, 6, 192, dtype=torch.float32)
        ref = F.linear(x, w, bias)
        out = w8a16_linear(x, qweight, scales, bias=bias)
        self.assertEqual(tuple(out.shape), (2, 6, 64))
        rel_err = (ref - out).norm().item() / max(ref.norm().item(), 1e-8)
        self.assertLess(rel_err, 0.01)

    def test_3d_pack_unpack(self) -> None:
        import torch

        torch.manual_seed(4)
        w = torch.randn(3, 16, 96, dtype=torch.float16)
        qweight, scales = pack_w8a16(w)
        self.assertEqual(tuple(qweight.shape), (3, 16, 96))
        self.assertEqual(tuple(scales.shape), (3, 16))
        self.assertEqual(scales.dtype, torch.float16)
        w_rec = unpack_w8a16(qweight, scales)
        self.assertEqual(w_rec.dtype, torch.float16)
        cos = torch.nn.functional.cosine_similarity(w.float().flatten(), w_rec.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.9995)


@unittest.skipUnless(_HAS_TORCH, "PyTorch is required for module quantization tests")
class TestQuantizeModuleLinears(unittest.TestCase):
    def _build_tiny_model(self) -> Any:
        import torch.nn as nn

        class _Block(nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.fc1 = nn.Linear(dim, dim * 2)
                self.act = nn.SiLU()
                self.fc2 = nn.Linear(dim * 2, dim)

            def forward(self, x: Any) -> Any:
                return x + self.fc2(self.act(self.fc1(x)))

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_proj = nn.Linear(128, 128)
                self.blocks = nn.ModuleList([_Block(128), _Block(128)])
                self.odd_proj = nn.Linear(40, 128)  # in_features=40 not divisible by 64
                self.lm_head = nn.Linear(128, 64, bias=False)

            def forward(self, x: Any, side: Any) -> Any:
                h = self.embed_proj(x) + self.odd_proj(side)
                for blk in self.blocks:
                    h = blk(h)
                return self.lm_head(h)

        return _TinyModel()

    @staticmethod
    def _module_tensor_bytes(module: Any) -> int:
        total = 0
        for p in module.parameters():
            total += p.numel() * p.element_size()
        for b in module.buffers():
            total += b.numel() * b.element_size()
        return total

    def test_quantize_w4a16_skips_and_shrinks_memory(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(10)
        model = self._build_tiny_model()
        x = torch.randn(2, 4, 128)
        side = torch.randn(2, 4, 40)

        with torch.no_grad():
            ref_out = model(x, side)
        bytes_before = self._module_tensor_bytes(model)

        summary = quantize_module_linears(model, scheme="w4a16", group_size=64)

        self.assertEqual(summary["scheme"], "w4a16")
        self.assertEqual(summary["quantized_layers"], 4)  # 2 blocks * (fc1 + fc2)
        self.assertEqual(summary["skipped_layers"], 3)  # embed_proj, odd_proj, lm_head
        self.assertGreater(summary["estimated_bytes_saved"], 0)

        self.assertIsInstance(model.embed_proj, nn.Linear)
        self.assertIsInstance(model.odd_proj, nn.Linear)
        self.assertIsInstance(model.lm_head, nn.Linear)
        for blk in model.blocks:
            self.assertIsInstance(blk.fc1, QuantizedLinear)
            self.assertIsInstance(blk.fc1, nn.Module)
            self.assertIsInstance(blk.fc2, QuantizedLinear)
            self.assertIsInstance(blk.fc2, nn.Module)

        bytes_after = self._module_tensor_bytes(model)
        self.assertLess(bytes_after, bytes_before)
        self.assertEqual(bytes_before - bytes_after, summary["estimated_bytes_saved"])

        # state_dict and .to() work seamlessly on QuantizedLinear
        sd = model.state_dict()
        self.assertIn("blocks.0.fc1.qweight", sd)
        self.assertIn("blocks.0.fc1.scales", sd)
        model.to("cpu")

        with torch.no_grad():
            q_out = model(x, side)
        self.assertEqual(tuple(q_out.shape), tuple(ref_out.shape))
        cos = F.cosine_similarity(ref_out.flatten(), q_out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.98)

    def test_quantize_w8a16_quantizes_non_group_divisible_linear(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(11)
        model = self._build_tiny_model()
        x = torch.randn(2, 4, 128)
        side = torch.randn(2, 4, 40)

        with torch.no_grad():
            ref_out = model(x, side)

        summary = quantize_module_linears(model, scheme="w8a16")
        self.assertEqual(summary["scheme"], "w8a16")
        self.assertEqual(summary["quantized_layers"], 5)  # 4 block linears + odd_proj
        self.assertEqual(summary["skipped_layers"], 2)  # embed_proj, lm_head
        self.assertIsInstance(model.odd_proj, QuantizedLinear)
        self.assertIsInstance(model.lm_head, nn.Linear)

        with torch.no_grad():
            q_out = model(x, side)
        cos = F.cosine_similarity(ref_out.flatten(), q_out.flatten(), dim=0).item()
        self.assertGreater(cos, 0.999)


@unittest.skipUnless(_HAS_TORCH, "PyTorch is required for disk cache tests")
class TestLoadOrPackCache(unittest.TestCase):
    def test_cache_miss_then_hit_calls_build_once(self) -> None:
        import torch

        torch.manual_seed(20)
        calls = 0

        def build() -> dict[str, Any]:
            nonlocal calls
            calls += 1
            qw, sc = pack_w4a16(torch.randn(16, 128), group_size=64)
            return {"layer0.qweight": qw, "layer0.scales": sc}

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "repack_cache"
            first = load_or_pack_cache(cache_dir, "demo_w4a16", build, device="cpu")
            self.assertEqual(calls, 1)
            self.assertTrue((cache_dir / "demo_w4a16.pt").is_file())
            self.assertEqual(list(cache_dir.glob("*.tmp")), [])

            second = load_or_pack_cache(cache_dir, "demo_w4a16", build, device="cpu")
            self.assertEqual(calls, 1)
            self.assertTrue(torch.equal(first["layer0.qweight"], second["layer0.qweight"]))
            self.assertTrue(torch.equal(first["layer0.scales"], second["layer0.scales"]))

            with self.assertRaises(ValueError):
                load_or_pack_cache(cache_dir, "../escape", build)


if __name__ == "__main__":
    unittest.main()
