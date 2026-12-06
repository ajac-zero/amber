"""Model-agnostic consumer-GPU quantization, weight caching, and GGUF metadata utilities.

Zero required dependencies at import time: `torch` and `triton` are imported lazily inside functions
so pure-Python callers (e.g., CLI inspection and GGUF header parsing) work without PyTorch installed.
"""

from __future__ import annotations

import importlib
import io
import os
import struct
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

    class _ModuleBase(nn.Module):
        pass
else:

    class _ModuleBase:
        pass


__all__ = [
    "GGML_TYPE_NAMES",
    "QuantizedLinear",
    "load_or_pack_cache",
    "pack_w4a16",
    "pack_w8a16",
    "quantize_module_linears",
    "read_gguf_info",
    "unpack_w4a16",
    "unpack_w8a16",
    "w4a16_linear",
    "w8a16_linear",
]

# ---------------------------------------------------------------------------
# W4A16 (symmetric group-wise INT4, nibbles packed into uint8)
# ---------------------------------------------------------------------------

_TRITON_W4A16_KERNEL: Any = False  # False = uninitialized, None = unavailable, else kernel


def _get_triton_w4a16_kernel() -> Any:
    """Lazily compile/cache the optional Triton W4A16 fused dequant+GEMV kernel."""
    global _TRITON_W4A16_KERNEL
    if _TRITON_W4A16_KERNEL is not False:
        return _TRITON_W4A16_KERNEL
    try:
        triton = importlib.import_module("triton")
        tl = importlib.import_module("triton.language")
    except Exception:
        _TRITON_W4A16_KERNEL = None
        return None

    @triton.jit
    def _w4a16_gemv_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        bias_ptr,
        out_ptr,
        N,
        K_HALF,
        stride_xm,
        stride_xk,
        stride_qn,
        stride_qk,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        HALF_GROUP: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K_HALF: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        x_row_ptr = x_ptr + pid_m * stride_xm
        for kb in range(0, K_HALF, BLOCK_K_HALF):
            offs_kb = kb + tl.arange(0, BLOCK_K_HALF)
            mask_kb = offs_kb < K_HALF
            mask_2d = mask_n[:, None] & mask_kb[None, :]

            qw = tl.load(
                qw_ptr + offs_n[:, None] * stride_qn + offs_kb[None, :] * stride_qk,
                mask=mask_2d,
                other=0,
            ).to(tl.int32)
            w_lo = ((qw & 15) - 8).to(tl.float32)
            w_hi = (((qw >> 4) & 15) - 8).to(tl.float32)

            offs_g = offs_kb // HALF_GROUP
            sc = tl.load(
                sc_ptr + offs_n[:, None] * stride_sn + offs_g[None, :] * stride_sg,
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)

            x_lo = tl.load(x_row_ptr + (2 * offs_kb) * stride_xk, mask=mask_kb, other=0.0).to(tl.float32)
            x_hi = tl.load(x_row_ptr + (2 * offs_kb + 1) * stride_xk, mask=mask_kb, other=0.0).to(tl.float32)

            acc += tl.sum(sc * (w_lo * x_lo[None, :] + w_hi * x_hi[None, :]), axis=1)

        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        tl.store(
            out_ptr + pid_m * stride_om + offs_n * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_n,
        )

    _TRITON_W4A16_KERNEL = _w4a16_gemv_kernel
    return _TRITON_W4A16_KERNEL


def pack_w4a16(weight: torch.Tensor, *, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D ``[N, K]`` or 3D ``[E, N, K]`` floating weight into symmetric group-wise INT4.

    Each group of ``group_size`` elements along ``K`` is symmetrically quantized into ``[-8, 7]``,
    shifted by ``+8`` into ``[0, 15]``, and packed two nibbles per ``uint8`` byte (low nibble = even
    ``k``, high nibble = odd ``k``). Scales are returned in ``float16`` if ``weight.dtype`` is
    ``float16`` and ``bfloat16`` otherwise, with shape ``[..., N, K // group_size]``.
    """
    import torch

    if weight.ndim not in (2, 3):
        raise ValueError(f"pack_w4a16 expects a 2D [N, K] or 3D [E, N, K] tensor, got shape {tuple(weight.shape)}")
    if not weight.is_floating_point():
        raise ValueError(f"pack_w4a16 expects a floating-point tensor, got dtype {weight.dtype}")
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")

    k_dim = weight.shape[-1]
    if k_dim % group_size != 0:
        raise ValueError(f"Last dimension K={k_dim} must be divisible by group_size={group_size}")

    leading = weight.shape[:-1]
    n_groups = k_dim // group_size
    scale_dtype = torch.float16 if weight.dtype == torch.float16 else torch.bfloat16

    w_f32 = weight.detach().to(torch.float32).reshape(*leading, n_groups, group_size)
    amax = w_f32.abs().amax(dim=-1)
    scales = (amax / 7.0).to(scale_dtype).contiguous()
    scales_f32 = scales.to(torch.float32)
    inv_scales = torch.where(scales_f32 > 0, 1.0 / scales_f32, torch.zeros_like(scales_f32))

    q_int = torch.round(w_f32 * inv_scales.unsqueeze(-1)).clamp(-8, 7).to(torch.int16)
    q_u8 = (q_int + 8).to(torch.uint8).reshape(*leading, k_dim)

    packed = (q_u8[..., 0::2] | (q_u8[..., 1::2] << 4)).contiguous()
    return packed, scales


def unpack_w4a16(
    qweight_u8: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dequantize packed W4A16 ``(qweight_u8, scales)`` back into a ``[..., N, K]`` floating tensor."""
    import torch

    if qweight_u8.ndim not in (2, 3):
        raise ValueError(
            f"unpack_w4a16 expects a 2D [N, K//2] or 3D [E, N, K//2] tensor, got shape {tuple(qweight_u8.shape)}"
        )
    if qweight_u8.dtype != torch.uint8:
        raise ValueError(f"unpack_w4a16 expects uint8 qweight_u8, got dtype {qweight_u8.dtype}")
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")

    leading = qweight_u8.shape[:-1]
    k_dim = qweight_u8.shape[-1] * 2
    if k_dim % group_size != 0:
        raise ValueError(f"Unpacked K={k_dim} must be divisible by group_size={group_size}")

    expected_scales = (*leading, k_dim // group_size)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(f"scales shape {tuple(scales.shape)} does not match expected {expected_scales}")

    out_dtype = scales.dtype if dtype is None else dtype
    even = (qweight_u8 & 0x0F).to(torch.int8) - 8
    odd = ((qweight_u8 >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack((even, odd), dim=-1).reshape(*leading, k_dim // group_size, group_size)
    return (q.to(out_dtype) * scales.to(out_dtype).unsqueeze(-1)).reshape(*leading, k_dim)


def w4a16_linear(
    x: torch.Tensor,
    qweight_u8: torch.Tensor,
    scales: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Apply a W4A16 quantized linear projection ``x @ W^T + bias`` for any ``x`` shape ``[..., K]``."""
    import torch
    import torch.nn.functional as F

    if qweight_u8.ndim != 2:
        raise ValueError(f"w4a16_linear expects 2D qweight_u8 [N, K//2], got shape {tuple(qweight_u8.shape)}")
    n_out, k_half = qweight_u8.shape
    k_dim = k_half * 2
    if x.ndim < 1 or x.shape[-1] != k_dim:
        raise ValueError(f"Input shape {tuple(x.shape)} incompatible with weight K={k_dim}")

    rows = x.numel() // k_dim if k_dim > 0 else 0
    if x.is_cuda and qweight_u8.is_cuda and scales.is_cuda and (bias is None or bias.is_cuda) and 1 <= rows <= 8:
        kernel = _get_triton_w4a16_kernel()
        if kernel is not None:
            triton = importlib.import_module("triton")
            x_2d = x.reshape(rows, k_dim).contiguous()
            qw = qweight_u8.contiguous()
            sc = scales.contiguous()
            out = torch.empty((rows, n_out), device=x.device, dtype=x.dtype)
            has_bias = bias is not None
            b_arg = bias.contiguous() if bias is not None else out
            block_n = 32
            block_k_half = min(64, max(16, 1 << (k_half.bit_length() - 1)))
            grid = (triton.cdiv(n_out, block_n), rows)
            kernel[grid](
                x_2d,
                qw,
                sc,
                b_arg,
                out,
                n_out,
                k_half,
                x_2d.stride(0),
                x_2d.stride(1),
                qw.stride(0),
                qw.stride(1),
                sc.stride(0),
                sc.stride(1),
                out.stride(0),
                out.stride(1),
                HALF_GROUP=group_size // 2,
                HAS_BIAS=has_bias,
                BLOCK_N=block_n,
                BLOCK_K_HALF=block_k_half,
            )
            return out.reshape(*x.shape[:-1], n_out)

    weight = unpack_w4a16(qweight_u8, scales, group_size=group_size, dtype=x.dtype)
    b = bias.to(dtype=x.dtype) if bias is not None and bias.dtype != x.dtype else bias
    return F.linear(x, weight, b)


# ---------------------------------------------------------------------------
# W8A16 (per-channel symmetric INT8)
# ---------------------------------------------------------------------------


def pack_w8a16(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a floating ``[..., N, K]`` weight into per-channel symmetric INT8 ``(qweight_int8, scales)``."""
    import torch

    if weight.ndim < 2:
        raise ValueError(f"pack_w8a16 expects a >=2D [..., N, K] tensor, got shape {tuple(weight.shape)}")
    if not weight.is_floating_point():
        raise ValueError(f"pack_w8a16 expects a floating-point tensor, got dtype {weight.dtype}")

    scale_dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
    w_f32 = weight.detach().to(torch.float32)
    amax = w_f32.abs().amax(dim=-1)
    scales = (amax / 127.0).to(scale_dtype).contiguous()
    scales_f32 = scales.to(torch.float32)
    inv_scales = torch.where(scales_f32 > 0, 1.0 / scales_f32, torch.zeros_like(scales_f32))

    qweight = torch.round(w_f32 * inv_scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return qweight, scales


def unpack_w8a16(
    qweight_int8: torch.Tensor,
    scales: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dequantize per-channel symmetric INT8 ``(qweight_int8, scales)`` back to a floating tensor."""
    import torch

    if qweight_int8.ndim < 2:
        raise ValueError(f"unpack_w8a16 expects a >=2D [..., N, K] tensor, got shape {tuple(qweight_int8.shape)}")
    if qweight_int8.dtype != torch.int8:
        raise ValueError(f"unpack_w8a16 expects int8 qweight_int8, got dtype {qweight_int8.dtype}")
    if tuple(scales.shape) != tuple(qweight_int8.shape[:-1]):
        raise ValueError(f"scales shape {tuple(scales.shape)} does not match expected {tuple(qweight_int8.shape[:-1])}")

    out_dtype = scales.dtype if dtype is None else dtype
    return qweight_int8.to(out_dtype) * scales.to(out_dtype).unsqueeze(-1)


def w8a16_linear(
    x: torch.Tensor,
    qweight_int8: torch.Tensor,
    scales: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a W8A16 quantized linear projection ``x @ W^T + bias`` for any ``x`` shape ``[..., K]``."""
    import torch.nn.functional as F

    if qweight_int8.ndim != 2:
        raise ValueError(f"w8a16_linear expects 2D qweight_int8 [N, K], got shape {tuple(qweight_int8.shape)}")
    if x.ndim < 1 or x.shape[-1] != qweight_int8.shape[1]:
        raise ValueError(f"Input shape {tuple(x.shape)} incompatible with weight K={qweight_int8.shape[1]}")

    weight = unpack_w8a16(qweight_int8, scales, dtype=x.dtype)
    b = bias.to(dtype=x.dtype) if bias is not None and bias.dtype != x.dtype else bias
    return F.linear(x, weight, b)


# ---------------------------------------------------------------------------
# Lightweight nn.Module wrapper & in-place model quantizer
# ---------------------------------------------------------------------------

_NN_MODULE_SUBCLASSES: dict[type, type] = {}
_T = TypeVar("_T")


def _as_nn_module_subclass(cls: type[_T]) -> type[_T]:
    import torch.nn as nn

    if issubclass(cls, nn.Module):
        return cls
    sub = _NN_MODULE_SUBCLASSES.get(cls)
    if sub is None:
        sub = type(
            cls.__name__,
            (cls, nn.Module),
            {"__module__": cls.__module__, "__qualname__": cls.__qualname__},
        )
        _NN_MODULE_SUBCLASSES[cls] = sub
    return cast(type[_T], sub)


class QuantizedLinear(_ModuleBase):
    """Lightweight ``nn.Module``-compatible drop-in replacement for ``nn.Linear``.

    Lazily binds ``torch.nn.Module`` at instantiation time so importing ``amberlib.quant`` requires
    no PyTorch installation, while instantiated layers are true ``nn.Module`` objects supporting
    ``.to()``, ``.state_dict()``, hooks, and standard PyTorch module hierarchies.
    """

    in_features: int
    out_features: int
    scheme: str
    group_size: int
    qweight: torch.Tensor
    scales: torch.Tensor
    bias: torch.Tensor | None

    def __new__(cls, *args: Any, **kwargs: Any) -> QuantizedLinear:
        sub = _as_nn_module_subclass(cls)
        return object.__new__(sub)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        scheme: str = "w4a16",
        group_size: int = 128,
    ) -> None:
        import torch.nn as nn

        if scheme not in ("w4a16", "w8a16"):
            raise ValueError(f"Unsupported quantization scheme {scheme!r}; expected 'w4a16' or 'w8a16'")

        nn.Module.__init__(self)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.scheme = scheme
        self.group_size = int(group_size)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        scheme: str = "w4a16",
        group_size: int = 128,
    ) -> QuantizedLinear:
        """Quantize an existing ``nn.Linear`` layer into a ``QuantizedLinear``."""
        weight = linear.weight.detach()
        if scheme == "w4a16":
            qweight, scales = pack_w4a16(weight, group_size=group_size)
        elif scheme == "w8a16":
            qweight, scales = pack_w8a16(weight)
        else:
            raise ValueError(f"Unsupported quantization scheme {scheme!r}; expected 'w4a16' or 'w8a16'")
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        return cls(
            linear.in_features,
            linear.out_features,
            qweight,
            scales,
            bias=bias,
            scheme=scheme,
            group_size=group_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scheme == "w4a16":
            return w4a16_linear(x, self.qweight, self.scales, bias=self.bias, group_size=self.group_size)
        return w8a16_linear(x, self.qweight, self.scales, bias=self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"scheme={self.scheme!r}, group_size={self.group_size}, bias={self.bias is not None}"
        )


def quantize_module_linears(
    module: nn.Module,
    *,
    scheme: str = "w4a16",
    group_size: int = 128,
    skip_names: Sequence[str] = ("lm_head", "embed"),
) -> dict[str, Any]:
    """Quantize eligible ``nn.Linear`` submodules of ``module`` in-place.

    Skips layers whose dotted path matches any entry in ``skip_names``, or (for ``w4a16``) whose
    ``in_features`` is not divisible by ``group_size``.
    """
    import torch.nn as nn

    if scheme not in ("w4a16", "w8a16"):
        raise ValueError(f"Unsupported quantization scheme {scheme!r}; expected 'w4a16' or 'w8a16'")
    if scheme == "w4a16" and (group_size <= 0 or group_size % 2 != 0):
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")

    active_skips = tuple(s for s in skip_names if s)
    quantized_layers = 0
    skipped_layers = 0
    estimated_bytes_saved = 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal quantized_layers, skipped_layers, estimated_bytes_saved
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear):
                should_skip = any(skip in full_name for skip in active_skips)
                if not should_skip and scheme == "w4a16" and child.in_features % group_size != 0:
                    should_skip = True
                if should_skip:
                    skipped_layers += 1
                    continue

                orig_bytes = child.weight.numel() * child.weight.element_size()
                q_layer = QuantizedLinear.from_linear(child, scheme=scheme, group_size=group_size)
                new_bytes = (
                    q_layer.qweight.numel() * q_layer.qweight.element_size()
                    + q_layer.scales.numel() * q_layer.scales.element_size()
                )
                setattr(parent, child_name, q_layer)
                quantized_layers += 1
                estimated_bytes_saved += orig_bytes - new_bytes
            else:
                _walk(child, full_name)

    _walk(module, "")
    return {
        "scheme": scheme,
        "quantized_layers": quantized_layers,
        "skipped_layers": skipped_layers,
        "estimated_bytes_saved": estimated_bytes_saved,
    }


# ---------------------------------------------------------------------------
# Atomic disk repack cache
# ---------------------------------------------------------------------------


def _move_tensors(obj: Any, device: str) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_tensors(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors(v, device) for v in obj)
    return obj


def load_or_pack_cache(
    cache_dir: str | Path,
    key: str,
    build_fn: Callable[[], Any],
    *,
    device: str = "cpu",
) -> Any:
    """Load packed weights from ``<cache_dir>/<key>.pt`` or build and atomically persist them."""
    import torch

    if not key or "/" in key or "\\" in key or key in (".", ".."):
        raise ValueError(f"Invalid cache key {key!r}")

    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{key}.pt"

    if target.is_file():
        return torch.load(target, map_location=device, weights_only=True)

    payload = build_fn()
    tmp_path = root / f".{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.pt.tmp"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return _move_tensors(payload, device)


# ---------------------------------------------------------------------------
# Pure-Python zero-dependency GGUF v2/v3 header & tensor-index reader
# ---------------------------------------------------------------------------

_GGUF_MAGIC = b"GGUF"
_GGUF_SUPPORTED_VERSIONS = (2, 3)

_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<B", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}

_GGUF_VALUE_TYPE_NAMES: dict[int, str] = {
    _GGUF_TYPE_UINT8: "uint8",
    _GGUF_TYPE_INT8: "int8",
    _GGUF_TYPE_UINT16: "uint16",
    _GGUF_TYPE_INT16: "int16",
    _GGUF_TYPE_UINT32: "uint32",
    _GGUF_TYPE_INT32: "int32",
    _GGUF_TYPE_FLOAT32: "float32",
    _GGUF_TYPE_BOOL: "bool",
    _GGUF_TYPE_STRING: "string",
    _GGUF_TYPE_ARRAY: "array",
    _GGUF_TYPE_UINT64: "uint64",
    _GGUF_TYPE_INT64: "int64",
    _GGUF_TYPE_FLOAT64: "float64",
}

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
}


class _GGUFReader:
    """Bounds-checked binary reader for GGUF v2/v3 headers and metadata."""

    def __init__(self, stream: io.BufferedReader, file_size: int, max_array_items: int) -> None:
        self._stream = stream
        self._file_size = file_size
        self._max_array_items = max_array_items

    def _remaining(self) -> int:
        return self._file_size - self._stream.tell()

    def read_exact(self, n: int) -> bytes:
        if n < 0 or n > self._remaining():
            raise ValueError(f"Unexpected EOF in GGUF stream (needed {n} bytes, {self._remaining()} remaining)")
        data = self._stream.read(n)
        if len(data) != n:
            raise ValueError(f"Unexpected EOF in GGUF stream (expected {n} bytes, got {len(data)})")
        return data

    def skip_exact(self, n: int) -> None:
        if n < 0 or n > self._remaining():
            raise ValueError(f"Unexpected EOF skipping {n} bytes in GGUF stream ({self._remaining()} remaining)")
        self._stream.seek(n, io.SEEK_CUR)

    def read_u32(self) -> int:
        return int(struct.unpack("<I", self.read_exact(4))[0])

    def read_u64(self) -> int:
        return int(struct.unpack("<Q", self.read_exact(8))[0])

    def read_string(self) -> str:
        length = self.read_u64()
        raw = self.read_exact(length)
        return raw.decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        length = self.read_u64()
        self.skip_exact(length)

    def read_value(self, value_type: int) -> Any:
        if value_type == _GGUF_TYPE_STRING:
            return self.read_string()
        if value_type == _GGUF_TYPE_ARRAY:
            return self.read_array()
        scalar = _GGUF_SCALAR_STRUCTS.get(value_type)
        if scalar is None:
            raise ValueError(f"Unknown GGUF metadata value type: {value_type}")
        fmt, size = scalar
        val = struct.unpack(fmt, self.read_exact(size))[0]
        if value_type == _GGUF_TYPE_BOOL:
            return bool(val)
        return val

    def skip_value(self, value_type: int) -> None:
        if value_type == _GGUF_TYPE_STRING:
            self.skip_string()
            return
        if value_type == _GGUF_TYPE_ARRAY:
            elem_type = self.read_u32()
            count = self.read_u64()
            self._skip_array_elements(elem_type, count)
            return
        scalar = _GGUF_SCALAR_STRUCTS.get(value_type)
        if scalar is None:
            raise ValueError(f"Unknown GGUF metadata value type: {value_type}")
        self.skip_exact(scalar[1])

    def _skip_array_elements(self, elem_type: int, count: int) -> None:
        scalar = _GGUF_SCALAR_STRUCTS.get(elem_type)
        if scalar is not None:
            self.skip_exact(count * scalar[1])
            return
        if elem_type not in (_GGUF_TYPE_STRING, _GGUF_TYPE_ARRAY):
            raise ValueError(f"Unknown GGUF array element type: {elem_type}")
        for _ in range(count):
            self.skip_value(elem_type)

    def read_array(self) -> Any:
        elem_type = self.read_u32()
        count = self.read_u64()
        if elem_type not in _GGUF_VALUE_TYPE_NAMES:
            raise ValueError(f"Unknown GGUF array element type: {elem_type}")

        if count <= self._max_array_items:
            return [self.read_value(elem_type) for _ in range(count)]

        sample = [self.read_value(elem_type) for _ in range(self._max_array_items)]
        self._skip_array_elements(elem_type, count - self._max_array_items)
        return {
            "type": _GGUF_VALUE_TYPE_NAMES[elem_type],
            "length": count,
            "truncated": True,
            "sample": sample,
        }


def read_gguf_info(path: str | Path, *, max_array_items: int = 64) -> dict[str, Any]:
    """Read header, metadata key-values, and tensor index from a GGUF v2/v3 file.

    Arrays longer than ``max_array_items`` (such as tokenizer vocabularies) are cleanly capped and
    summarized as ``{"type": ..., "length": ..., "truncated": True, "sample": [...]}``.
    Raises ``ValueError`` on non-GGUF, unsupported-version, or truncated/corrupt files.
    """
    if max_array_items < 0:
        raise ValueError(f"max_array_items must be >= 0, got {max_array_items}")

    file_path = Path(path)
    with file_path.open("rb") as f:
        f.seek(0, io.SEEK_END)
        file_size = f.tell()
        f.seek(0, io.SEEK_SET)

        reader = _GGUFReader(f, file_size, max_array_items)
        magic = reader.read_exact(4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}; expected {_GGUF_MAGIC!r}")

        version = reader.read_u32()
        if version not in _GGUF_SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version {version}; supported versions are {_GGUF_SUPPORTED_VERSIONS}")

        tensor_count = reader.read_u64()
        metadata_kv_count = reader.read_u64()

        metadata: dict[str, Any] = {}
        for _ in range(metadata_kv_count):
            key = reader.read_string()
            val_type = reader.read_u32()
            metadata[key] = reader.read_value(val_type)

        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = reader.read_string()
            n_dims = reader.read_u32()
            if n_dims > 16:
                raise ValueError(f"Corrupt GGUF tensor {name!r} has excessive n_dims={n_dims}")
            dims = [reader.read_u64() for _ in range(n_dims)]
            ggml_type = reader.read_u32()
            offset = reader.read_u64()
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "ggml_type": ggml_type,
                    "ggml_type_name": GGML_TYPE_NAMES.get(ggml_type, f"UNKNOWN_{ggml_type}"),
                    "offset": offset,
                }
            )

        raw_align = metadata.get("general.alignment", 32)
        alignment = int(raw_align) if isinstance(raw_align, int) and raw_align > 0 else 32
        pos = f.tell()
        tensor_data_offset = ((pos + alignment - 1) // alignment) * alignment

    return {
        "path": str(file_path),
        "version": version,
        "tensor_count": tensor_count,
        "metadata_kv_count": metadata_kv_count,
        "alignment": alignment,
        "tensor_data_offset": tensor_data_offset,
        "metadata": metadata,
        "tensors": tensors,
    }
