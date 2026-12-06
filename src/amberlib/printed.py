"""Model-agnostic Printed LLM Engine loader and workload for Amber (Resin-backed).

A printed LLM engine is a flat, self-contained directory created by a user or coding agent:
    <package_dir>/
        manifest.json   # name, checkpoint, keys, regimes, verifier config, optional prompts/reference paths
        loader.py       # load_weights(checkpoint, cache_dir, device, manifest) -> Weights
        model.py        # build_runner(weights, kernels, manifest) -> Runner (+ optional rebind_runner)
        kernels.py      # model-specific Triton / CUDA / PTX / vendor kernels

Amber knows nothing about any model architecture. It interacts with the runner through either:
  (A) Resin Core (`resin.Engine` + CUDA-graph runner exposing `_run_cuda_graph`), or
  (B) A direct `PrintedRunner` exposing `teacher_forced(prompts, steps, ref)` and `make_timed(prompts, decode_steps)`
      (plus optional `generate(prompt_ids, max_tokens, temperature)` or `forward(ids, states)` for live serving).

Two-Tier Reload:
  - Tier A ("fast"):       kernels.py / model.py changed -> reload modules, keep VRAM weights, recapture graphs
  - Tier B ("structural"): loader.py changed -> rerun load_weights() with content-addressed repack cache
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from .corpus_nll import CorpusSplit, load_corpus_split, score_runner_on_split
from .verifiers import CorpusNLLVerifier, DistributionVerifier, LogitRegretVerifier

EDITABLE_FILES = ("loader.py", "model.py", "kernels.py")
REQUIRED_FILES = ("manifest.json", *EDITABLE_FILES)
BUNDLE_MARKER = "__amber_bundle__"
VERIFY_STEPS = 12
TIMED_TOKENS = 128

EMITTED_RUN_PY = '''"""Standalone entrypoint emitted by Amber (zero amberlib dependency).

Run directly on any machine with the model's runtime dependencies (e.g. PyTorch/Triton):
    python run.py --prompt "Hello world" --max-tokens 64
    python run.py --prompt-ids 5,7,9,11 --max-tokens 16
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def _load_local_module(name: str, filename: str):
    """Load an emitted module by file path without adding ROOT to sys.path (avoids shadowing PyPI packages like `kernels`)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {filename} from {ROOT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


kernels = _load_local_module("_amber_emitted_kernels", "kernels.py")
loader = _load_local_module("_amber_emitted_loader", "loader.py")
model = _load_local_module("_amber_emitted_model", "model.py")


def _default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_runner(*, checkpoint: str | None = None, device: str | None = None, cache_dir: Path | None = None):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    ckpt = checkpoint or manifest.get("checkpoint", "")
    dev = device or _default_device()
    cdir = Path(cache_dir) if cache_dir is not None else (ROOT / ".cache")
    cdir.mkdir(parents=True, exist_ok=True)
    weights = loader.load_weights(checkpoint=ckpt, cache_dir=cdir, device=dev, manifest=manifest)
    runner = model.build_runner(weights=weights, kernels=kernels, manifest=manifest)
    return runner, manifest


def _encode(text: str, manifest: dict[str, Any]) -> tuple[list[int], Any]:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(manifest.get("checkpoint", ""), trust_remote_code=True)
        return [int(x) for x in tok.encode(text)], tok
    except Exception:
        vocab = int((manifest.get("architecture") or {}).get("vocab_size", 256))
        return [b % vocab for b in text.encode("utf-8")] or [1], None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run emitted standalone model package")
    p.add_argument("--prompt", default=None, help="text prompt to tokenize and generate from")
    p.add_argument("--prompt-ids", default=None, help="comma-separated integer token IDs (skips tokenizer)")
    p.add_argument("--checkpoint", default=None, help="override checkpoint path from manifest.json")
    p.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    a = p.parse_args(argv)

    runner, manifest = load_runner(checkpoint=a.checkpoint, device=a.device)
    tok = None
    if a.prompt_ids:
        prompt_ids = [int(x.strip()) for x in a.prompt_ids.split(",") if x.strip()]
    else:
        prompt_ids, tok = _encode(a.prompt or "Hello", manifest)

    gen_fn = getattr(runner, "generate", None)
    if callable(gen_fn):
        raw = gen_fn(prompt_ids, max_tokens=a.max_tokens, temperature=a.temperature)
        out_ids = [int(x) for x in (raw.get("token_ids", []) if isinstance(raw, dict) else raw)]
    else:
        import torch

        dev = getattr(runner, "device", "cpu")
        eos = (manifest.get("architecture") or {}).get("eos_token_id")
        eos_set = {int(x) for x in eos} if isinstance(eos, list) else ({int(eos)} if eos is not None else set())
        st = [runner.new_state()]
        logits = runner.forward(torch.tensor([prompt_ids], dtype=torch.long, device=dev), st)
        out_ids = []
        for step_i in range(a.max_tokens):
            if a.temperature > 0.0:
                probs = torch.softmax(logits.float() / a.temperature, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            else:
                nxt = int(logits.argmax(dim=-1).item())
            out_ids.append(nxt)
            if nxt in eos_set:
                break
            if step_i + 1 < a.max_tokens:
                logits = runner.forward(torch.tensor([[nxt]], dtype=torch.long, device=dev), st)
    text = tok.decode(out_ids, skip_special_tokens=True) if tok is not None else None
    print(json.dumps({"prompt_tokens": len(prompt_ids), "output_ids": out_ids, "text": text}, indent=2))


if __name__ == "__main__":
    main()
'''


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode_bundle_patch(files: dict[str, str]) -> str:
    """Serialize a multi-file printed-engine edit into Amber's string `source` transport."""
    bad = sorted(set(files) - set(EDITABLE_FILES))
    if bad:
        raise ValueError(f"bundle patch may only edit {EDITABLE_FILES}; got invalid files: {bad}")
    if not files:
        raise ValueError("bundle patch must modify at least one file")
    return json.dumps({BUNDLE_MARKER: True, "files": dict(files)}, sort_keys=True)


def decode_bundle_patch(source: str | None) -> dict[str, str] | None:
    """Return {filename: source_text} if `source` is an encoded bundle patch, else None."""
    if not source or not source.lstrip().startswith("{"):
        return None
    try:
        obj = json.loads(source)
    except Exception:
        return None
    if isinstance(obj, dict) and obj.get(BUNDLE_MARKER) is True and isinstance(obj.get("files"), dict):
        files = obj["files"]
        bad = sorted(set(files) - set(EDITABLE_FILES))
        if bad:
            raise ValueError(f"bundle patch may only edit {EDITABLE_FILES}; got invalid files: {bad}")
        return {str(k): str(v) for k, v in files.items()}
    return None


@dataclass
class LoadedModules:
    generation: int
    loader: ModuleType
    kernels: ModuleType
    model: ModuleType
    hashes: dict[str, str] = field(default_factory=dict)


class PrintedPackage:
    """Loads, versions, hot-reloads, rolls back, and emits a printed LLM engine package."""

    def __init__(self, root: str | Path, *, scratch: str | Path | None = None):
        self.root = Path(root).expanduser().resolve()
        missing = [f for f in REQUIRED_FILES if not (self.root / f).is_file()]
        if missing:
            raise FileNotFoundError(f"printed package at {self.root} is missing required files: {missing}")
        self.manifest: dict[str, Any] = json.loads((self.root / "manifest.json").read_text())
        self.name: str = str(self.manifest.get("name") or self.root.name)
        self.scratch = Path(scratch) if scratch else Path(tempfile.gettempdir()) / "amber_printed" / self.name
        self.scratch.mkdir(parents=True, exist_ok=True)
        self._sources: dict[str, str] = {f: (self.root / f).read_text() for f in EDITABLE_FILES}
        self._gen = 0
        self.modules: LoadedModules = self._load_sources(self._sources)

    @property
    def sources(self) -> dict[str, str]:
        return dict(self._sources)

    def file_hashes(self) -> dict[str, str]:
        return {f: sha256_text(self._sources[f]) for f in EDITABLE_FILES}

    def loader_cache_key(self) -> str:
        ckpt = str(self.manifest.get("checkpoint", "unknown"))
        gpu = str(self.manifest.get("target_gpu", "unknown"))
        h = hashlib.sha256(f"{ckpt}|{gpu}|{sha256_text(self._sources['loader.py'])}".encode()).hexdigest()
        return h[:16]

    def _exec_module(
        self, gen_dir: Path, stem: str, gen: int, extra_globals: dict[str, Any] | None = None
    ) -> ModuleType:
        path = gen_dir / f"{stem}.py"
        mod_name = f"amber_printed_{self.name.replace('-', '_')}_g{gen}_{stem}"
        spec = importlib.util.spec_from_file_location(mod_name, str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to create module spec for {path}")
        mod = importlib.util.module_from_spec(spec)
        if extra_globals:
            for k, v in extra_globals.items():
                setattr(mod, k, v)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    def _load_sources(self, sources: dict[str, str]) -> LoadedModules:
        """Materialize sources as real .py files (so @triton.jit inspect.getsource works) and import cleanly."""
        self._gen += 1
        gen = self._gen
        gen_dir = self.scratch / f"gen_{gen:05d}_{int(time.time() * 1000)}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        for fname in EDITABLE_FILES:
            (gen_dir / fname).write_text(sources[fname])
        loader_mod = self._exec_module(gen_dir, "loader", gen)
        kernels_mod = self._exec_module(gen_dir, "kernels", gen)
        model_mod = self._exec_module(
            gen_dir, "model", gen, extra_globals={"kernels": kernels_mod, "loader": loader_mod}
        )
        return LoadedModules(
            generation=gen,
            loader=loader_mod,
            kernels=kernels_mod,
            model=model_mod,
            hashes={f: sha256_text(sources[f]) for f in EDITABLE_FILES},
        )

    def stage_bundle(self, files: dict[str, str]) -> tuple[str, LoadedModules, dict[str, str]]:
        """Compile a candidate file bundle without committing it. Returns (reload_tier, new_modules, prev_sources)."""
        bad = sorted(set(files) - set(EDITABLE_FILES))
        if bad:
            raise ValueError(f"bundle may only edit {EDITABLE_FILES}; got {bad}")
        prev_sources = dict(self._sources)
        new_sources = dict(self._sources)
        new_sources.update(files)
        loader_changed = sha256_text(new_sources["loader.py"]) != sha256_text(prev_sources["loader.py"])
        tier = "structural" if loader_changed else "fast"
        new_mods = self._load_sources(new_sources)
        self._sources = new_sources
        self.modules = new_mods
        return tier, new_mods, prev_sources

    def restore_sources(self, prev_sources: dict[str, str], prev_modules: LoadedModules) -> None:
        discarded = self.modules
        self._sources = dict(prev_sources)
        self.modules = prev_modules
        if discarded is not None and discarded is not prev_modules:
            for mod in (discarded.loader, discarded.kernels, discarded.model):
                name = getattr(mod, "__name__", None)
                if isinstance(name, str) and name.startswith("amber_printed_"):
                    sys.modules.pop(name, None)

    def emit(self, out_dir: str | Path, committed_stack: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Freeze the current package sources + manifest into a standalone directory with zero Amber dependency."""
        dst = Path(out_dir).expanduser().resolve()
        dst.mkdir(parents=True, exist_ok=True)
        for fname in EDITABLE_FILES:
            (dst / fname).write_text(self._sources[fname])
        manifest = dict(self.manifest)
        manifest["emitted_at_ts"] = int(time.time())
        manifest["file_hashes"] = self.file_hashes()
        manifest["loader_cache_key"] = self.loader_cache_key()
        if committed_stack is not None:
            manifest["committed_patches"] = [
                {"name": e.get("name"), "mode": e.get("mode"), "reload_tier": e.get("reload_tier", "fast")}
                for e in committed_stack
            ]
        (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (dst / "run.py").write_text(EMITTED_RUN_PY)
        return {
            "emitted_dir": str(dst),
            "files": [*REQUIRED_FILES, "run.py"],
            "file_hashes": manifest["file_hashes"],
            "loader_cache_key": manifest["loader_cache_key"],
            "committed_patches": manifest.get("committed_patches", []),
        }


def _build_verifier(manifest: dict[str, Any]):
    kind = str(manifest.get("verifier", "distribution")).lower()
    if kind == "corpus_nll":
        return CorpusNLLVerifier(
            max_delta_nll_aggregate=float(manifest.get("max_delta_nll_aggregate", 0.02)),
            max_delta_nll_per_domain=float(manifest.get("max_delta_nll_per_domain", 0.02)),
            max_delta_nll_per_doc=float(manifest.get("max_delta_nll_per_doc", 0.05)),
            max_prefill_decode_parity_agg=float(manifest.get("max_prefill_decode_parity_agg", 0.01)),
            max_prefill_decode_parity_doc=float(manifest.get("max_prefill_decode_parity_doc", 0.03)),
            min_wrong_prefix_nll_increase=float(manifest.get("min_wrong_prefix_nll_increase", 0.50)),
            min_zero_state_nll_shift=float(manifest.get("min_zero_state_nll_shift", 0.10)),
            require_state_sensitivity=bool(manifest.get("require_state_sensitivity", True)),
        )
    if kind == "logit_regret":
        return LogitRegretVerifier(
            max_regret=float(manifest.get("max_regret", 0.25)),
            max_top5_logit_diff=float(manifest.get("max_top5_logit_diff", 1.0)),
        )
    return DistributionVerifier(
        max_kl_nats=float(manifest.get("max_kl_nats", 0.05)),
        max_delta_nll=float(manifest.get("max_delta_nll", 0.05)),
        max_mean_regret=float(manifest.get("max_mean_regret", 0.05)),
    )


class PrintedEngineWorkload:
    """Model-agnostic Amber Workload wrapping any PrintedPackage (Resin Engine or direct PrintedRunner)."""

    timing_repeats = 5
    min_gain_pct = 0.5

    def __init__(self, package_dir: str | Path | None = None, *, repack_cache_dir: str | Path | None = None):
        pkg_path = package_dir or os.environ.get("AMBER_PACKAGE")
        if not pkg_path:
            raise ValueError("PrintedEngineWorkload requires package_dir or AMBER_PACKAGE env var")
        self.package = PrintedPackage(pkg_path)
        self.name = self.package.name
        self.manifest = self.package.manifest
        self.repack_cache_dir = Path(
            repack_cache_dir
            or os.environ.get("AMBER_REPACK_CACHE")
            or (Path.home() / ".amber" / "repack_cache" / self.name)
        ).expanduser()
        self.repack_cache_dir.mkdir(parents=True, exist_ok=True)
        self.tolerant_verifier = _build_verifier(self.manifest)
        self.guard_splits: tuple[str, ...] = tuple(self.manifest.get("guard_splits", ()))
        if self.manifest.get("drift_limit_pct") is not None:
            self.drift_limit_pct = float(self.manifest["drift_limit_pct"])
        self.weights: Any = None
        self.runner: Any = None
        self.model: Any = None
        self.engine: Any = None
        self._weights_cache: dict[str, Any] = {}
        self._prompts: dict[tuple, list] = {}
        self._ref: dict[tuple, list] = {}
        self._external_ref: dict[tuple, list] = {}
        self._external_ref_space: str = "log_softmax"
        self._vstate: dict[str, Any] = {"active": False}
        self._handles: list[Any] = []
        self._verify_steps: int = int(self.manifest.get("verify_steps", VERIFY_STEPS))
        self._timed_tokens: int = int(self.manifest.get("timed_tokens", TIMED_TOKENS))
        self._tokenizer: Any = None
        self._corpus_splits: dict[str, CorpusSplit] = {}
        self.uses_corpus_nll: bool = isinstance(self.tolerant_verifier, CorpusNLLVerifier)

    # ------------------------------------------------------------------ keys & regimes
    def keys(self) -> list[tuple]:
        raw = self.manifest.get("keys") or [[256, 1], [1024, 1], [256, 4], [1024, 4]]
        return [tuple(int(x) for x in k) for k in raw]

    def regimes(self) -> dict[str, dict]:
        raw = self.manifest.get("regimes")
        if raw:
            return {
                rname: {tuple(int(x) for x in k.split("x")): float(w) for k, w in weights.items()}
                for rname, weights in raw.items()
            }
        ks = self.keys()
        u = 1.0 / len(ks)
        return {"uniform": {k: u for k in ks}}

    # ------------------------------------------------------------------ setup & runner binding
    def _synthetic_prompts(self) -> None:
        """Deterministic fallback token prompts when a newly printed package supplies no prompts_path."""
        vocab = int((self.manifest.get("architecture") or {}).get("vocab_size", 32000))
        hi = max(100, min(vocab - 1, 50000))
        all_splits = ("search", "heldout", *self.guard_splits)
        for s_idx, split in enumerate(all_splits):
            rng = random.Random(42 + s_idx * 997)
            for ctx, batch in self.keys():
                if split == "skewed_routing":
                    base = [rng.randint(10, min(200, hi)) for _ in range(16)]
                    self._prompts[((ctx, batch), split)] = [
                        (base * ((ctx // len(base)) + 1))[:ctx] for _ in range(batch)
                    ]
                else:
                    self._prompts[((ctx, batch), split)] = [
                        [rng.randint(10, hi) for _ in range(ctx)] for _ in range(batch)
                    ]

    def _load_prompts(self) -> None:
        prompts_path = os.environ.get("AMBER_PROMPTS") or self.manifest.get("prompts_path")
        if not prompts_path or not Path(prompts_path).expanduser().is_file():
            self._synthetic_prompts()
            return
        data = json.loads(Path(prompts_path).expanduser().read_text())
        if "splits" in data:
            for split, by_key in data["splits"].items():
                for kstr, plist in by_key.items():
                    key = tuple(int(x) for x in kstr.split("x"))
                    self._prompts[(key, split)] = plist
            return
        cohorts = data["cohorts"]
        for ctx, batch in self.keys():
            c = cohorts[str(ctx)]
            self._prompts[((ctx, batch), "search")] = [c[i % 5] for i in range(batch)]
            self._prompts[((ctx, batch), "heldout")] = [c[5 + (i % max(1, len(c) - 5))] for i in range(batch)]

    def _load_external_reference(self) -> None:
        ref_path = os.environ.get("AMBER_REFERENCE_LOGITS") or self.manifest.get("reference_logits_path")
        if not ref_path:
            return
        p = Path(ref_path).expanduser()
        if not p.is_file():
            return
        import torch

        blob = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(blob, dict) and "refs" in blob:
            self._external_ref_space = str(blob.get("space", "log_softmax"))
            items = blob["refs"].items()
        else:
            self._external_ref_space = "logits"
            items = blob.items()
        for (kstr, split), tensors in items:
            key = tuple(int(x) for x in kstr.split("x")) if isinstance(kstr, str) else tuple(kstr)
            self._external_ref[(key, split)] = list(tensors)

    def external_reference(self, key: tuple, split: str) -> list | None:
        return self._external_ref.get((key, split))

    def _load_weights_cached(self) -> Any:
        cache_key = self.package.loader_cache_key()
        if cache_key in self._weights_cache:
            return self._weights_cache[cache_key]
        # Keep only one active weight set resident in VRAM to prevent OOM on large-model Tier-B reloads.
        # Disk-level repacks remain cached under `repack_cache_dir / cache_key`.
        if self._weights_cache:
            self._weights_cache.clear()
            self.weights = None
            import gc

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        slot_dir = self.repack_cache_dir / cache_key
        slot_dir.mkdir(parents=True, exist_ok=True)
        ckpt = os.environ.get("AMBER_CHECKPOINT") or self.manifest.get("checkpoint", "")
        device = os.environ.get("AMBER_DEVICE")
        if not device:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        weights = self.package.modules.loader.load_weights(
            checkpoint=ckpt,
            cache_dir=slot_dir,
            device=device,
            manifest=self.manifest,
        )
        self._weights_cache[cache_key] = weights
        return weights

    def _uses_resin_engine(self) -> bool:
        return (
            self.runner is not None
            and hasattr(self.runner, "_run_cuda_graph")
            and not hasattr(self.runner, "teacher_forced")
        )

    def _mount_runner(self) -> None:
        if self.engine is not None:
            self._drain()
            self.engine.close()
            self.engine = None
        self.runner = self.package.modules.model.build_runner(
            weights=self.weights,
            kernels=self.package.modules.kernels,
            manifest=self.manifest,
        )
        self.model = getattr(self.runner, "_model", self.runner)
        if self._uses_resin_engine():
            import torch

            ResinEngine = importlib.import_module("resin").Engine

            orig = self.runner._run_cuda_graph
            vs = self

            def hooked(phase, shape, inputs):
                out = orig(phase, shape, inputs)
                st = vs._vstate
                if st["active"] and phase == "decode":
                    torch.cuda.synchronize(vs.runner.device)
                    logits = vs.runner._graph_logits[shape].float()
                    if vs._external_ref_space == "log_softmax":
                        logits = torch.log_softmax(logits, dim=-1)
                    i = st["step"]
                    st["step"] = i + 1
                    ref = st["ref"]
                    if ref is None:
                        vals, ids = logits.topk(5, dim=-1)
                        st["argmax"].append(logits.argmax(dim=-1))
                        st["vals"].append(vals)
                        st["ids"].append(ids)
                    elif i < ref[0].shape[0]:
                        ref_ids = ref[2][i].to(logits.device)
                        st["argmax"].append(logits.argmax(dim=-1))
                        st["vals"].append(logits.gather(1, ref_ids))
                        st["ids"].append(ref_ids)
                        out.copy_(ref[0][i].to(out.device, dtype=out.dtype))
                return out

            self.runner._run_cuda_graph = hooked
            ctx_len = int(self.manifest.get("context_length", 2048))
            prefix_cache = bool(self.manifest.get("prefix_cache", False))
            self.engine = ResinEngine(self.runner, context_length=ctx_len, prefix_cache=prefix_cache)
            if hasattr(self.runner, "capture_cuda_graphs"):
                self.runner.capture_cuda_graphs()

    def _load_corpus_splits(self) -> None:
        """Load pinned corpus splits for CorpusNLLVerifier (fail-closed if missing or SHA-256 mismatch)."""
        if not self.uses_corpus_nll:
            return
        spec = self.manifest.get("corpus_splits")
        if not isinstance(spec, dict) or "search" not in spec or "heldout" not in spec:
            raise ValueError(
                "verifier='corpus_nll' requires manifest['corpus_splits'] with 'search' and 'heldout' paths"
            )
        shas = self.manifest.get("corpus_sha256") or {}
        expected_v = (self.manifest.get("architecture") or {}).get("vocab_size")
        self._corpus_splits = {}
        for sp_name, sp_path in spec.items():
            resolved = Path(sp_path).expanduser()
            if not resolved.is_absolute() and (self.package.root / resolved).is_file():
                resolved = (self.package.root / resolved).resolve()
            self._corpus_splits[sp_name] = load_corpus_split(
                resolved,
                expected_sha256=shas.get(sp_name),
                expected_vocab_size=expected_v,
            )

    def corpus_score(self, split: str) -> dict[str, Any]:
        """Run Amber's trusted full-vocab NLL scorer on `split` (never delegated to model.py)."""
        if split not in self._corpus_splits:
            raise KeyError(f"corpus split {split!r} not configured; available: {sorted(self._corpus_splits)}")
        return score_runner_on_split(
            self.runner,
            self._corpus_splits[split],
            device=getattr(self.runner, "device", None),
            prefill_chunk_size=int(self.manifest.get("corpus_prefill_chunk_size", 128)),
            vocab_chunk_size=int(self.manifest.get("corpus_vocab_chunk_size", 32768)),
            check_state_sensitivity=bool(self.manifest.get("require_state_sensitivity", True)),
        )

    def setup_serving(self) -> None:
        """Fast serve-first initialization: load weights and mount runner without running benchmark/corpus prep."""
        if self.weights is None:
            self.weights = self._load_weights_cached()
        if self.runner is None and self.engine is None:
            self._mount_runner()

    def setup(self) -> None:
        self._load_prompts()
        self._load_external_reference()
        self._load_corpus_splits()
        if self.weights is None:
            self.weights = self._load_weights_cached()
        if self.runner is None and self.engine is None:
            self._mount_runner()

    def supports_streaming_scheduler(self) -> bool:
        """True when the mounted runner exposes new_state() + forward() for continuous batching & streaming."""
        return (
            self.runner is not None
            and self.engine is None
            and callable(getattr(self.runner, "new_state", None))
            and callable(getattr(self.runner, "forward", None))
        )

    def _release_active_weights(self) -> None:
        """Drop runner, engine, and cached VRAM weight references before a Tier-B reload or recovery."""
        if self.engine is not None:
            try:
                self._drain()
                self.engine.close()
            except Exception:
                pass
            self.engine = None
        if self.runner is not None:
            close_fn = getattr(self.runner, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        self.runner = None
        self.model = None
        self.weights = None
        self._weights_cache.clear()
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def close(self) -> None:
        self._release_active_weights()

    # ------------------------------------------------------------------ Two-tier bundle reload
    def apply_bundle(self, files: dict[str, str]) -> tuple[Callable[[], None], str]:
        """Apply edited loader.py / model.py / kernels.py with Tier-A fast or Tier-B structural reload."""
        prev_mods = self.package.modules
        prev_weights = self.weights
        prev_model_hash = prev_mods.hashes.get("model.py")
        tier, new_mods, prev_sources = self.package.stage_bundle(files)
        model_changed = new_mods.hashes.get("model.py") != prev_model_hash
        try:
            if tier == "structural":
                # Release all old runner/weight VRAM references BEFORE loading new weights to avoid 2x VRAM OOM.
                prev_weights = None
                self._release_active_weights()
                self.weights = self._load_weights_cached()
                self._mount_runner()
            elif not model_changed:
                rebind = getattr(self.package.modules.model, "rebind_runner", None)
                if callable(rebind) and self.runner is not None:
                    rebind(
                        self.runner, weights=self.weights, kernels=self.package.modules.kernels, manifest=self.manifest
                    )
                    self.model = getattr(self.runner, "_model", self.runner)
                else:
                    self._mount_runner()
            else:
                # model.py changed: rebuild runner cleanly against already-loaded VRAM weights (no class-swap bugs!)
                self._mount_runner()
        except Exception as exc:
            import traceback

            # Free any partial tensors still referenced by exception stack frames before restoring incumbent.
            if exc.__traceback__ is not None:
                traceback.clear_frames(exc.__traceback__)
            self.package.restore_sources(prev_sources, prev_mods)
            if tier == "structural":
                self._release_active_weights()
                try:
                    self.weights = self._load_weights_cached()
                    self._mount_runner()
                except Exception:
                    self._release_active_weights()
                    raise exc from None
            else:
                self.weights = prev_weights
                self._mount_runner()
            raise

        def restore() -> None:
            self.package.restore_sources(prev_sources, prev_mods)
            if tier == "structural":
                self._release_active_weights()
                self.weights = self._load_weights_cached()
                self._mount_runner()
            elif not model_changed:
                self.weights = prev_weights
                rebind = getattr(prev_mods.model, "rebind_runner", None)
                if callable(rebind) and self.runner is not None:
                    rebind(self.runner, weights=self.weights, kernels=prev_mods.kernels, manifest=self.manifest)
                    self.model = getattr(self.runner, "_model", self.runner)
                else:
                    self._mount_runner()
            else:
                self.weights = prev_weights
                self._mount_runner()

        return restore, tier

    def emit(self, out_dir: str | Path, committed_stack: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return self.package.emit(out_dir, committed_stack=committed_stack)

    # ------------------------------------------------------------------ Live Serving Plane helper
    def _discover_chat_template(self) -> str | None:
        """Discover a Jinja chat template from manifest or checkpoint directory (including nested compat dirs)."""
        manifest_tmpl = self.manifest.get("chat_template")
        if isinstance(manifest_tmpl, str) and manifest_tmpl.strip():
            raw = manifest_tmpl.strip()
            for base in (self.package.root, Path(self.manifest.get("checkpoint", "")).expanduser()):
                cand = (base / raw) if not Path(raw).is_absolute() else Path(raw)
                if cand.is_file():
                    try:
                        return cand.read_text(encoding="utf-8")
                    except Exception:
                        pass
            if "{{" in raw or "{%" in raw:
                return raw

        ckpt = self.manifest.get("checkpoint", "")
        if not ckpt:
            return None
        ckpt_dir = Path(ckpt).expanduser()
        if not ckpt_dir.is_dir():
            return None

        jinja_candidates: list[Path] = [
            ckpt_dir / "chat_template.jinja",
            ckpt_dir / "tokenizer-compat" / "chat_template.jinja",
        ]
        try:
            for sub in sorted(ckpt_dir.glob("*/chat_template.jinja")):
                if sub not in jinja_candidates:
                    jinja_candidates.append(sub)
        except Exception:
            pass
        for path in jinja_candidates:
            if path.is_file():
                try:
                    text = path.read_text(encoding="utf-8")
                    if text.strip():
                        return text
                except Exception:
                    pass

        for cfg_path in (
            ckpt_dir / "tokenizer_config.json",
            ckpt_dir / "tokenizer-compat" / "tokenizer_config.json",
        ):
            if cfg_path.is_file():
                try:
                    tmpl = json.loads(cfg_path.read_text(encoding="utf-8")).get("chat_template")
                    if isinstance(tmpl, str) and tmpl.strip():
                        return tmpl
                except Exception:
                    pass
        return None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer
        ckpt = self.manifest.get("checkpoint", "")
        if ckpt and Path(ckpt).expanduser().is_dir():
            try:
                AutoTokenizer = importlib.import_module("transformers").AutoTokenizer
                tok: Any = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
                if not getattr(tok, "chat_template", None):
                    discovered = self._discover_chat_template()
                    if discovered:
                        tok.chat_template = discovered
                self._tokenizer = tok
                return self._tokenizer
            except Exception:
                return None
        return None

    def tokenize(self, prompt: str | list[int]) -> list[int]:
        if isinstance(prompt, list):
            return [int(x) for x in prompt]
        tok = self._get_tokenizer()
        if tok is not None:
            return [int(x) for x in tok.encode(prompt)]
        # Lightweight deterministic fallback tokenizer for toy/test models without HF tokenizer
        return [max(1, (ord(ch) % 250) + 1) for ch in prompt] or [1]

    def decode(self, token_ids: list[int]) -> str:
        tok = self._get_tokenizer()
        if tok is not None:
            return str(tok.decode(token_ids, skip_special_tokens=True))
        return " ".join(f"t{i}" for i in token_ids)

    def _eos_token_ids(self) -> set[int]:
        eos_ids: set[int] = set()
        arch_eos = (self.manifest.get("architecture") or {}).get("eos_token_id")
        if isinstance(arch_eos, list):
            eos_ids.update(int(x) for x in arch_eos)
        elif arch_eos is not None:
            eos_ids.add(int(arch_eos))
        tok = self._get_tokenizer()
        tok_eos = getattr(tok, "eos_token_id", None) if tok is not None else None
        if isinstance(tok_eos, list):
            eos_ids.update(int(x) for x in tok_eos)
        elif tok_eos is not None:
            eos_ids.add(int(tok_eos))
        ckpt = self.manifest.get("checkpoint", "")
        if ckpt:
            gc_path = Path(ckpt).expanduser() / "generation_config.json"
            if gc_path.is_file():
                try:
                    gc_eos = json.loads(gc_path.read_text()).get("eos_token_id")
                    if isinstance(gc_eos, list):
                        eos_ids.update(int(x) for x in gc_eos)
                    elif gc_eos is not None:
                        eos_ids.add(int(gc_eos))
                except Exception:
                    pass
        return eos_ids

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> str | list[int]:
        """Format OpenAI-style chat messages (and optional tools) using the model's tokenizer chat template."""
        tok = self._get_tokenizer()
        if tok is not None and hasattr(tok, "apply_chat_template"):
            if not getattr(tok, "chat_template", None):
                discovered = self._discover_chat_template()
                if discovered:
                    tok.chat_template = discovered
            if getattr(tok, "chat_template", None):
                kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
                if tools:
                    try:
                        rendered = tok.apply_chat_template(messages, tools=tools, **kwargs)
                        if isinstance(rendered, str):
                            return rendered
                        if isinstance(rendered, list):
                            return [int(x) for x in rendered]
                    except Exception:
                        pass
                try:
                    rendered = tok.apply_chat_template(messages, **kwargs)
                    if isinstance(rendered, str):
                        return rendered
                    if isinstance(rendered, list):
                        return [int(x) for x in rendered]
                except Exception:
                    pass
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        if tools:
            parts.insert(0, f"tools: {json.dumps(tools)}")
        return "\n".join(parts) + "\nassistant:"

    def serve_generate(
        self,
        prompt: str | list[int],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Run one live serving request and return tokens, text, finish_reason, usage, ttft_ms, tpot_ms."""
        if self.runner is None and self.engine is None:
            raise RuntimeError(
                "Model runner is not mounted (a previous reload failed); call `amber restart` to recover."
            )
        prompt_ids = self.tokenize(prompt)
        eos_ids = self._eos_token_ids()
        t0 = time.perf_counter()

        # Path 1: runner exposes an optimized generate() directly
        gen_fn = getattr(self.runner, "generate", None)
        if callable(gen_fn):
            out = gen_fn(prompt_ids, max_tokens=max_tokens, temperature=temperature)
            t1 = time.perf_counter()
            total_ms = (t1 - t0) * 1000.0
            if isinstance(out, dict):
                out.setdefault("prompt_tokens", len(prompt_ids))
                tok_ids = [int(x) for x in out.get("token_ids", [])]
                out.setdefault("output_tokens", len(tok_ids))
                out.setdefault("text", self.decode(tok_ids))
                n_out = max(1, len(tok_ids))
                out.setdefault("ttft_ms", round(total_ms / n_out, 3))
                out.setdefault("tpot_ms", round(total_ms / n_out, 3))
                if "finish_reason" not in out:
                    stopped = bool(
                        (tok_ids and tok_ids[-1] in eos_ids) or (max_tokens > 0 and len(tok_ids) < max_tokens)
                    )
                    out["finish_reason"] = "stop" if stopped else "length"
                return out
            tok_ids = [int(x) for x in out]
            n_out = max(1, len(tok_ids))
            stopped = bool((tok_ids and tok_ids[-1] in eos_ids) or (max_tokens > 0 and len(tok_ids) < max_tokens))
            return {
                "token_ids": tok_ids,
                "text": self.decode(tok_ids),
                "finish_reason": "stop" if stopped else "length",
                "prompt_tokens": len(prompt_ids),
                "output_tokens": len(tok_ids),
                "ttft_ms": round(total_ms / n_out, 3),
                "tpot_ms": round(total_ms / n_out, 3),
            }

        # Path 2: Resin Engine serving
        if self.engine is not None:
            SamplingParams = importlib.import_module("resin").SamplingParams

            self._drain()
            params = SamplingParams(max_output_tokens=max_tokens, temperature=temperature, top_p=1.0)
            h = self.engine.submit(prompt_ids, sampling_params=params)
            first_t = None
            out_ids: list[int] = []
            while self.engine.has_work():
                for ev in self.engine.step():
                    if ev.request_id == h.id and getattr(ev, "token_id", None) is not None:
                        if first_t is None:
                            first_t = time.perf_counter()
                        out_ids.append(int(ev.token_id))
            res = h.take_result()
            if not out_ids and hasattr(res, "token_ids"):
                out_ids = [int(x) for x in res.token_ids]
            t_end = time.perf_counter()
            ttft_ms = ((first_t or t_end) - t0) * 1000.0
            dec_ms = max(0.0, (t_end - (first_t or t0)) * 1000.0)
            tpot_ms = dec_ms / max(1, len(out_ids) - 1) if len(out_ids) > 1 else ttft_ms
            stopped = bool((out_ids and out_ids[-1] in eos_ids) or (max_tokens > 0 and len(out_ids) < max_tokens))
            return {
                "token_ids": out_ids,
                "text": self.decode(out_ids),
                "finish_reason": "stop" if stopped else "length",
                "prompt_tokens": len(prompt_ids),
                "output_tokens": len(out_ids),
                "ttft_ms": round(ttft_ms, 3),
                "tpot_ms": round(tpot_ms, 3),
            }

        # Path 3: Direct PrintedRunner autoregressive fallback over new_state() + forward()
        import torch

        dev = getattr(self.runner, "device", "cpu")
        st = [self.runner.new_state()]
        logits = self.runner.forward(torch.tensor([prompt_ids], dtype=torch.long, device=dev), st)
        if torch.cuda.is_available() and str(dev).startswith("cuda"):
            torch.cuda.synchronize()
        first_t = time.perf_counter()
        out_ids = []
        stopped = False
        for step_i in range(max_tokens):
            if temperature > 0.0:
                probs = torch.softmax(logits.float() / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            else:
                nxt = int(logits.argmax(dim=-1).item())
            out_ids.append(nxt)
            if nxt in eos_ids:
                stopped = True
                break
            if step_i + 1 < max_tokens:
                logits = self.runner.forward(torch.tensor([[nxt]], dtype=torch.long, device=dev), st)
        if torch.cuda.is_available() and str(dev).startswith("cuda"):
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        ttft_ms = (first_t - t0) * 1000.0
        dec_ms = max(0.0, (t_end - first_t) * 1000.0)
        tpot_ms = dec_ms / max(1, len(out_ids) - 1) if len(out_ids) > 1 else ttft_ms
        return {
            "token_ids": out_ids,
            "text": self.decode(out_ids),
            "finish_reason": "stop" if stopped else "length",
            "prompt_tokens": len(prompt_ids),
            "output_tokens": len(out_ids),
            "ttft_ms": round(ttft_ms, 3),
            "tpot_ms": round(tpot_ms, 3),
        }

    # ------------------------------------------------------------------ Resin Engine helpers
    def _params(self, n_tokens: int):
        SamplingParams = importlib.import_module("resin").SamplingParams

        return SamplingParams(max_output_tokens=n_tokens, stop_token_ids=[], temperature=0.0, top_p=1.0)

    def _drain(self) -> None:
        if self.engine is None:
            return
        while self.engine.has_work():
            self.engine.step()
        for h in self._handles:
            h.take_result()
        self._handles = []

    def _start_batch(self, prompts, n_tokens: int) -> None:
        params = self._params(n_tokens)
        self._handles = [self.engine.submit(p, sampling_params=params) for p in prompts]
        emitted = {h.id: 0 for h in self._handles}
        while self.engine.has_work():
            for ev in self.engine.step():
                if ev.request_id in emitted:
                    emitted[ev.request_id] += 1
            if all(c >= 1 for c in emitted.values()):
                break

    # ------------------------------------------------------------------ Workload interface
    def forward(self, key: tuple, split: str) -> list:
        if self.runner is None and self.engine is None:
            raise RuntimeError(
                "Model runner is not mounted (a previous reload failed); call `amber restart` to recover."
            )
        ref = self._external_ref.get((key, split)) or self._ref.get((key, split))
        prompts = self._prompts[(key, split)]

        if hasattr(self.runner, "teacher_forced"):
            outs = self.runner.teacher_forced(prompts, self._verify_steps, ref)
            if ref is None:
                self._ref[(key, split)] = outs
                return [o.clone() for o in outs]
            return outs

        if self.engine is None:
            raise RuntimeError("Model runner has neither teacher_forced() nor a mounted Resin engine.")

        import torch

        self._drain()
        st = {"active": True, "step": 0, "ref": ref, "argmax": [], "vals": [], "ids": []}
        self._vstate = st
        try:
            handles = [self.engine.submit(p, sampling_params=self._params(self._verify_steps + 1)) for p in prompts]
            while self.engine.has_work():
                self.engine.step()
            for h in handles:
                h.take_result()
        finally:
            st["active"] = False
        outs = [torch.stack(st["argmax"]), torch.stack(st["vals"]), torch.stack(st["ids"])]
        if ref is None:
            self._ref[(key, split)] = outs
            return [o.clone() for o in outs]
        return outs

    def timed(self, key: tuple):
        if self.runner is None and self.engine is None:
            raise RuntimeError(
                "Model runner is not mounted (a previous reload failed); call `amber restart` to recover."
            )
        prompts = self._prompts[(key, "search")]
        if hasattr(self.runner, "make_timed"):
            return self.runner.make_timed(prompts, self._timed_tokens)
        if self.engine is None:
            raise RuntimeError("Model runner has neither make_timed() nor a mounted Resin engine.")

        self._drain()
        self._start_batch(prompts, self._timed_tokens)

        def fn():
            if not self.engine.has_work():
                self._drain()
                self._start_batch(prompts, self._timed_tokens)
            self.engine.step()

        def reset(steps: int):
            self._drain()
            self._start_batch(prompts, steps + 3)

        fn_obj: Any = fn
        fn_obj.reset = reset
        return fn_obj

    def recapture(self) -> None:
        if hasattr(self.runner, "recapture"):
            self.runner.recapture()
            return
        if not self._uses_resin_engine():
            return
        import torch

        CudaGraphExecutor = importlib.import_module("resin.backend.cuda.graphs").CudaGraphExecutor

        self._drain()
        torch.cuda.synchronize(self.runner.device)
        executor = self.runner._cuda_graph_executor
        modes = dict(executor._modes)
        executor.close()
        self.runner._cuda_graph_executor = CudaGraphExecutor(
            self.runner.device, modes, synchronize_failure=self.runner._cuda_failure
        )
        self.runner.capture_cuda_graphs()
        torch.cuda.synchronize(self.runner.device)

    def quality(self, key, split, outputs):
        return None

    def error_scale(self, key, split):
        return None
