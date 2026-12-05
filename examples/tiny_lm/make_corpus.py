"""Generate deterministic pinned corpus splits and update examples/tiny_lm/manifest.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _build_split(split: str, seed_offset: int, vocab_size: int = 256) -> dict:
    docs = []
    domains = ("code", "prose", "math")
    for idx in range(6):
        dom = domains[idx % len(domains)]
        # Build a repeating 14-token motif so the 2-layer induction head uses cached KV state naturally
        base = ((idx + 1 + seed_offset) * 19) % (vocab_size - 40) + 2
        stride = (idx % 5) + 2
        motif = [((base + k * stride) % (vocab_size - 4)) + 1 for k in range(14)]
        toks = (motif * 4)[:48]
        docs.append(
            {
                "doc_id": f"{split}_{dom}_{idx}",
                "domain": dom,
                "split": split,
                "token_ids": toks,
                "num_tokens": len(toks),
                "prefix_len": 28,
                "decode_len": 16,
                "source_url": "synthetic://amber-tiny-lm-example",
                "license": "MIT",
                "revision_sha": "example-v1",
                "text_sha256": hashlib.sha256(bytes(toks)).hexdigest(),
            }
        )
    return {
        "schema_version": 1,
        "split": split,
        "tokenizer": {
            "model_id": "amber/tiny-lm-example",
            "revision_sha": "example-v1",
            "vocab_size": vocab_size,
            "eos_token_id": 0,
            "pad_token_id": 0,
            "allow_byte_fallback": False,
            "files_sha256": {},
        },
        "documents": docs,
    }


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    shas = {}
    for split, offset in (("search", 0), ("heldout", 37)):
        path = CORPUS_DIR / f"{split}.json"
        path.write_text(json.dumps(_build_split(split, offset), indent=2) + "\n")
        shas[split] = _sha256(path)

    manifest = {
        "name": "tiny_lm_example",
        "checkpoint": "amber/tiny-lm-example",
        "target_gpu": "CPU-or-CUDA",
        "keys": [[32, 1], [64, 4]],
        "regimes": {
            "uniform": {"32x1": 0.5, "64x4": 0.5},
            "interactive_b1": {"32x1": 0.9, "64x4": 0.1},
            "batch_b4": {"32x1": 0.1, "64x4": 0.9},
        },
        "guard_splits": [],
        "verifier": "corpus_nll",
        "corpus_splits": {
            "search": "corpus/search.json",
            "heldout": "corpus/heldout.json",
        },
        "corpus_sha256": shas,
        "max_delta_nll_aggregate": 0.02,
        "max_delta_nll_per_domain": 0.02,
        "max_delta_nll_per_doc": 0.05,
        "max_prefill_decode_parity_agg": 0.01,
        "max_prefill_decode_parity_doc": 0.03,
        "min_wrong_prefix_nll_increase": 0.50,
        "min_zero_state_nll_shift": 0.10,
        "require_state_sensitivity": True,
        "architecture": {
            "vocab_size": 256,
            "hidden_size": 128,
            "num_heads": 4,
            "max_seq_len": 512,
        },
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote corpus splits and manifest.json:", shas)


if __name__ == "__main__":
    main()
