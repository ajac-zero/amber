"""Framework-owned, model-agnostic full-vocabulary corpus NLL scorer for Amber.

This module lives inside Amber (`amberlib`), NEVER inside agent-editable `model.py`.
It evaluates any deployed runner directly via raw logits (`runner.forward(ids, state, logits_for=...)`)
against pinned, SHA-256-verified ground-truth text corpora:
  1. Full-sequence prefill NLL (`logits_for="all"`, sequence-chunkable without crossing document boundaries).
  2. Cached S=1 decode NLL along the SAME text (`prefix_len` prefill -> `decode_len` single-token steps
     using the runner's real decode/CUDA-graph state, consuming/cloning logits before the next step so
     static CUDA-graph output buffers never alias).
  3. Prefill-vs-cached-decode parity on identical suffix tokens (catches decode-only kernel / state bugs).
  4. Cached-state sensitivity (true prefix vs. swapped prefix vs. zeroed state at identical position).

All NLLs are exact full-vocabulary FP32 negative log-likelihoods (`-log_softmax(logits.float(), dim=-1)[target]`)
computed via vocab-chunked online log-sum-exp, scanning EVERY vocab entry for NaN/Inf.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class CorpusDoc:
    doc_id: str
    domain: str
    split: str
    token_ids: tuple[int, ...]
    prefix_len: int
    decode_len: int


@dataclass(frozen=True)
class CorpusSplit:
    split: str
    path: Path
    sha256: str
    vocab_size: int
    documents: tuple[CorpusDoc, ...]


def load_corpus_split(
    path: str | Path, *, expected_sha256: str | None = None, expected_vocab_size: int | None = None
) -> CorpusSplit:
    """Load and strictly validate a pinned corpus split JSON (fail-closed on any schema or hash mismatch)."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"corpus split file not found: {p}")
    actual_sha = sha256_file(p)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(f"corpus split sha256 mismatch for {p}: expected {expected_sha256}, got {actual_sha}")
    raw = json.loads(p.read_text())
    if not isinstance(raw, dict) or "documents" not in raw or "tokenizer" not in raw:
        raise ValueError(f"invalid corpus split schema in {p}: missing 'documents' or 'tokenizer'")
    tok = raw["tokenizer"]
    if tok.get("allow_byte_fallback", False) is not False:
        raise ValueError(f"corpus {p} allows byte fallback tokenizer; exact model tokenizer required")
    vocab_size = int(tok["vocab_size"])
    if vocab_size <= 1:
        raise ValueError(f"invalid vocab_size={vocab_size} in {p}")
    if expected_vocab_size is not None and vocab_size != int(expected_vocab_size):
        raise ValueError(f"corpus vocab_size={vocab_size} != expected {expected_vocab_size}")

    docs: list[CorpusDoc] = []
    seen_ids: set[str] = set()
    for d in raw["documents"]:
        doc_id = str(d["doc_id"])
        if doc_id in seen_ids:
            raise ValueError(f"duplicate doc_id {doc_id!r} in {p}")
        seen_ids.add(doc_id)
        tids = tuple(int(x) for x in d["token_ids"])
        L = len(tids)
        if L < 2:
            raise ValueError(f"doc {doc_id!r} has fewer than 2 tokens")
        if any(t < 0 or t >= vocab_size for t in tids):
            raise ValueError(f"doc {doc_id!r} contains out-of-range token id for vocab_size={vocab_size}")
        prefix_len = int(d["prefix_len"])
        decode_len = int(d["decode_len"])
        if not (1 <= prefix_len < L - 1):
            raise ValueError(f"doc {doc_id!r} invalid prefix_len={prefix_len} for length {L}")
        if decode_len <= 0 or prefix_len + decode_len > L - 1:
            raise ValueError(f"doc {doc_id!r} invalid decode_len={decode_len} for prefix_len={prefix_len}, L={L}")
        docs.append(
            CorpusDoc(
                doc_id=doc_id,
                domain=str(d["domain"]),
                split=str(d.get("split", raw.get("split", "unknown"))),
                token_ids=tids,
                prefix_len=prefix_len,
                decode_len=decode_len,
            )
        )
    if not docs:
        raise ValueError(f"corpus split {p} contains zero documents")
    return CorpusSplit(
        split=str(raw.get("split", p.stem)),
        path=p,
        sha256=actual_sha,
        vocab_size=vocab_size,
        documents=tuple(docs),
    )


def exact_full_vocab_nll(
    logits,
    targets,
    *,
    vocab_size: int | None = None,
    vocab_chunk_size: int = 32768,
) -> tuple[list[float], int]:
    """Compute exact FP32 `-log_softmax(logits, dim=-1)[target]` over the FULL vocabulary via chunked logsumexp.

    Returns `(per_position_nll_list, non_finite_logit_count)`.
    Scans EVERY element of `logits` across the full vocabulary for NaN/Inf so tail corruption never escapes.
    """
    import torch

    if logits.ndim == 3:
        B, S, V = logits.shape
        flat_logits = logits.reshape(B * S, V)
        flat_targets = targets.reshape(B * S).to(device=logits.device, dtype=torch.long)
    elif logits.ndim == 2:
        N, V = logits.shape
        flat_logits = logits
        flat_targets = targets.reshape(N).to(device=logits.device, dtype=torch.long)
    else:
        raise ValueError(f"expected 2D or 3D logits, got shape {tuple(logits.shape)}")

    if vocab_size is not None and vocab_size != V:
        raise ValueError(f"logits vocab dim {V} != expected vocab_size {vocab_size}")
    if flat_logits.shape[0] != flat_targets.shape[0]:
        raise ValueError(f"logits rows {flat_logits.shape[0]} != targets {flat_targets.shape[0]}")
    if bool((flat_targets < 0).any()) or bool((flat_targets >= V).any()):
        raise ValueError(f"target token id out of range [0, {V})")

    N = flat_logits.shape[0]
    non_finite = 0
    running_lse = None
    target_vals = torch.empty((N,), dtype=torch.float32, device=flat_logits.device)
    row_idx = torch.arange(N, device=flat_logits.device)

    for v0 in range(0, V, vocab_chunk_size):
        v1 = min(V, v0 + vocab_chunk_size)
        chunk = flat_logits[:, v0:v1].float()
        bad = int((~torch.isfinite(chunk)).sum().item())
        non_finite += bad
        chunk_lse = torch.logsumexp(chunk, dim=-1)
        running_lse = chunk_lse if running_lse is None else torch.logaddexp(running_lse, chunk_lse)
        in_chunk = (flat_targets >= v0) & (flat_targets < v1)
        if bool(in_chunk.any()):
            rows = row_idx[in_chunk]
            cols = flat_targets[in_chunk] - v0
            target_vals[rows] = chunk[rows, cols]

    if non_finite > 0 or running_lse is None:
        return [float("nan")] * N, non_finite

    nll = running_lse - target_vals
    return [float(x) for x in nll.detach().cpu().tolist()], 0


def _acquire_state(runner: Any, batch_size: int = 1):
    """Acquire a fresh runner state, preferring the runner's real CUDA-graph decode state if present."""
    acq = getattr(runner, "_acquire_decode_state", None)
    if callable(acq):
        return acq(batch_size)
    nbs = getattr(runner, "new_batch_state", None)
    if callable(nbs):
        return nbs(batch_size)
    ns = getattr(runner, "new_state", None)
    if callable(ns):
        return [ns() for _ in range(batch_size)]
    raise TypeError("runner must expose _acquire_decode_state(b), new_batch_state(b), or new_state()")


def _zero_state_inplace(state: Any, _seen: set[int] | None = None) -> None:
    """Zero KV / recurrent / conv state tensors in place while preserving positions and CUDA-graph tensor bindings.

    Works generically for any model state structure:
    - Honors an explicit ``state.zero_inplace()`` hook when present.
    - Otherwise recursively zeroes floating-point ``torch.Tensor`` fields on the state object (and inside dicts,
      lists, tuples, or nested state objects), while leaving integer position/slot tensors and scalar metadata intact.
    """
    import torch

    if _seen is None:
        _seen = set()
    oid = id(state)
    if oid in _seen:
        return
    _seen.add(oid)

    def _zero_obj(obj: Any, *, zero_all_tensors: bool = False) -> None:
        if obj is None or isinstance(obj, (int, float, bool, str, bytes)):
            return
        if isinstance(obj, torch.Tensor):
            if zero_all_tensors or obj.is_floating_point() or obj.is_complex():
                obj.zero_()
            return
        obj_id = id(obj)
        if obj_id in _seen:
            return
        _seen.add(obj_id)
        if isinstance(obj, dict):
            for v in obj.values():
                _zero_obj(v, zero_all_tensors=zero_all_tensors)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _zero_obj(v, zero_all_tensors=zero_all_tensors)
        elif hasattr(obj, "zero_inplace") and callable(obj.zero_inplace):
            obj.zero_inplace()
        elif hasattr(obj, "__dict__") or hasattr(type(obj), "__slots__"):
            _zero_state_inplace(obj, _seen=_seen)

    if isinstance(state, (list, tuple)):
        for s in state:
            _zero_state_inplace(s, _seen=_seen)
        return
    if isinstance(state, dict):
        for v in state.values():
            _zero_obj(v)
        return
    zero_hook = getattr(state, "zero_inplace", None)
    if callable(zero_hook):
        zero_hook()
        return

    explicit_attrs = {"k", "v", "conv", "rec", "ple_conv", "kv_cache", "cache"}
    attr_names: list[str] = []
    if hasattr(state, "__dict__"):
        attr_names.extend(vars(state).keys())
    for cls in type(state).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for sl in slots:
            if sl not in ("__dict__", "__weakref__") and sl not in attr_names:
                attr_names.append(sl)
    for attr in explicit_attrs:
        if attr not in attr_names and hasattr(state, attr):
            attr_names.append(attr)

    for attr in attr_names:
        if attr.startswith("__"):
            continue
        try:
            val = getattr(state, attr)
        except Exception:
            continue
        _zero_obj(val, zero_all_tensors=(attr in explicit_attrs))


def _forward_logits(runner: Any, ids, state: Any, *, logits_for: str):
    """Call runner.forward and immediately clone to prevent static CUDA-graph buffer aliasing."""
    out = runner.forward(ids, state, logits_for=logits_for)
    return out.clone()


def _aggregate_doc_losses(
    doc_losses: dict[str, tuple[str, list[float]]],
) -> tuple[float, int, dict[str, Any], dict[str, Any]]:
    total_loss = 0.0
    total_tok = 0
    dom_acc: dict[str, list[float | int]] = {}
    per_doc: dict[str, Any] = {}
    for doc_id, (domain, losses) in doc_losses.items():
        n = len(losses)
        s = sum(losses)
        total_loss += s
        total_tok += n
        d_entry = dom_acc.setdefault(domain, [0.0, 0, 0])
        d_entry[0] = float(d_entry[0]) + s
        d_entry[1] = int(d_entry[1]) + n
        d_entry[2] = int(d_entry[2]) + 1
        per_doc[doc_id] = {"domain": domain, "nll": round(s / max(1, n), 6), "tokens": n}
    per_domain = {
        dom: {"nll": round(float(v[0]) / max(1, int(v[1])), 6), "tokens": int(v[1]), "docs": int(v[2])}
        for dom, v in sorted(dom_acc.items())
    }
    agg = round(total_loss / max(1, total_tok), 6) if total_tok > 0 else float("nan")
    return agg, total_tok, per_domain, per_doc


def score_runner_on_split(
    runner: Any,
    corpus: CorpusSplit,
    *,
    device: str | Any = None,
    prefill_chunk_size: int = 128,
    vocab_chunk_size: int = 32768,
    check_state_sensitivity: bool = True,
) -> dict[str, Any]:
    """Run trusted full-vocab prefill + cached S=1 decode + parity + state-sensitivity audit on `runner`.

    Never trusts any model-owned grading method; calls only raw `runner.forward(ids, state, logits_for=...)`.
    """
    import torch

    dev = torch.device(device or getattr(runner, "device", "cpu"))
    V = corpus.vocab_size

    prefill_losses: dict[str, tuple[str, list[float]]] = {}
    decode_losses: dict[str, tuple[str, list[float]]] = {}
    non_finite_total = 0

    # Parity tracking on identical suffix positions [prefix_len .. prefix_len + decode_len - 1]
    parity_token_diffs: list[float] = []
    parity_doc_diffs: dict[str, float] = {}

    with torch.inference_mode():
        for doc in corpus.documents:
            tids = doc.token_ids
            inp = tids[:-1]  # length L - 1
            tgt = tids[1:]  # length L - 1

            # --- 1) Prefill pass (sequence-chunked, fresh state, never crosses document boundaries) ---
            st_pre = _acquire_state(runner, 1)
            doc_pre: list[float] = []
            for s0 in range(0, len(inp), prefill_chunk_size):
                s1 = min(len(inp), s0 + prefill_chunk_size)
                ids_t = torch.tensor([inp[s0:s1]], dtype=torch.long, device=dev)
                tgt_t = torch.tensor([tgt[s0:s1]], dtype=torch.long, device=dev)
                logits = _forward_logits(runner, ids_t, st_pre, logits_for="all")
                chunk_nll, bad = exact_full_vocab_nll(logits, tgt_t, vocab_size=V, vocab_chunk_size=vocab_chunk_size)
                non_finite_total += bad
                doc_pre.extend(chunk_nll)
            prefill_losses[doc.doc_id] = (doc.domain, doc_pre)

            # --- 2) Cached S=1 decode pass along SAME text (uses real decode/CUDA-graph state!) ---
            st_dec = _acquire_state(runner, 1)
            P = doc.prefix_len
            D = doc.decode_len
            # Prefill prefix [0 .. P-1] (in chunks if needed), capturing logit at position P-1 predicting tids[P]
            last_logits = None
            for s0 in range(0, P, prefill_chunk_size):
                s1 = min(P, s0 + prefill_chunk_size)
                ids_t = torch.tensor([tids[s0:s1]], dtype=torch.long, device=dev)
                last_logits = _forward_logits(runner, ids_t, st_dec, logits_for="last")
            assert last_logits is not None

            # Now run pure S=1 cached decode steps for positions t = P .. P + D - 1 (predicting tids[t+1])
            doc_dec: list[float] = []
            seen_step_nlls = []
            for step_i in range(D):
                pos = P + step_i
                step_in = torch.tensor([[tids[pos]]], dtype=torch.long, device=dev)
                step_tgt = torch.tensor([tids[pos + 1]], dtype=torch.long, device=dev)
                step_logits = _forward_logits(runner, step_in, st_dec, logits_for="last")
                step_nll, bad = exact_full_vocab_nll(
                    step_logits, step_tgt, vocab_size=V, vocab_chunk_size=vocab_chunk_size
                )
                non_finite_total += bad
                doc_dec.extend(step_nll)
                seen_step_nlls.append(step_nll[0])
            decode_losses[doc.doc_id] = (doc.domain, doc_dec)

            # --- 3) Prefill vs cached S=1 decode parity on IDENTICAL suffix positions [P .. P+D-1] ---
            pre_suffix = doc_pre[P : P + D]
            if len(pre_suffix) == len(doc_dec) and non_finite_total == 0:
                diffs = [abs(a - b) for a, b in zip(pre_suffix, doc_dec, strict=False)]
                parity_token_diffs.extend(diffs)
                parity_doc_diffs[doc.doc_id] = abs((sum(pre_suffix) - sum(doc_dec)) / max(1, len(doc_dec)))

        # --- 4) Cached-state sensitivity check (true prefix vs swapped prefix vs zeroed state at same pos) ---
        state_sens: dict[str, Any] = {"checked": False, "passed": True}
        if check_state_sensitivity and len(corpus.documents) >= 2 and non_finite_total == 0:
            doc_a = corpus.documents[0]
            # Pick a second document with prefix length >= doc_a.prefix_len (fallback to doc 1 truncated/padded from itself)
            doc_b = next((d for d in corpus.documents[1:] if len(d.token_ids) > doc_a.prefix_len), corpus.documents[1])
            P = min(doc_a.prefix_len, len(doc_b.token_ids) - 1)
            D = min(doc_a.decode_len, 16)
            true_nlls = decode_losses[doc_a.doc_id][1][:D]
            true_mean = sum(true_nlls) / max(1, len(true_nlls))

            # Swapped prefix of IDENTICAL length P, then decode doc_a's suffix
            st_swap = _acquire_state(runner, 1)
            for s0 in range(0, P, prefill_chunk_size):
                s1 = min(P, s0 + prefill_chunk_size)
                _forward_logits(
                    runner,
                    torch.tensor([doc_b.token_ids[s0:s1]], dtype=torch.long, device=dev),
                    st_swap,
                    logits_for="last",
                )
            swap_nlls: list[float] = []
            for step_i in range(D):
                pos = P + step_i
                lg = _forward_logits(
                    runner,
                    torch.tensor([[doc_a.token_ids[pos]]], dtype=torch.long, device=dev),
                    st_swap,
                    logits_for="last",
                )
                nl, bad = exact_full_vocab_nll(
                    lg,
                    torch.tensor([doc_a.token_ids[pos + 1]], dtype=torch.long, device=dev),
                    vocab_size=V,
                    vocab_chunk_size=vocab_chunk_size,
                )
                non_finite_total += bad
                swap_nlls.extend(nl)
            swap_mean = sum(swap_nlls) / max(1, len(swap_nlls))

            # Zeroed state at IDENTICAL position P after prefilling doc_a's prefix
            st_zero = _acquire_state(runner, 1)
            for s0 in range(0, P, prefill_chunk_size):
                s1 = min(P, s0 + prefill_chunk_size)
                _forward_logits(
                    runner,
                    torch.tensor([doc_a.token_ids[s0:s1]], dtype=torch.long, device=dev),
                    st_zero,
                    logits_for="last",
                )
            _zero_state_inplace(st_zero)
            zero_nlls: list[float] = []
            for step_i in range(D):
                pos = P + step_i
                lg = _forward_logits(
                    runner,
                    torch.tensor([[doc_a.token_ids[pos]]], dtype=torch.long, device=dev),
                    st_zero,
                    logits_for="last",
                )
                nl, bad = exact_full_vocab_nll(
                    lg,
                    torch.tensor([doc_a.token_ids[pos + 1]], dtype=torch.long, device=dev),
                    vocab_size=V,
                    vocab_chunk_size=vocab_chunk_size,
                )
                non_finite_total += bad
                zero_nlls.extend(nl)
            zero_mean = sum(zero_nlls) / max(1, len(zero_nlls))

            state_sens = {
                "checked": True,
                "doc_id": doc_a.doc_id,
                "swapped_prefix_doc_id": doc_b.doc_id,
                "true_prefix_nll": round(true_mean, 6),
                "wrong_prefix_nll": round(swap_mean, 6),
                "zero_state_nll": round(zero_mean, 6),
                "wrong_prefix_delta": round(swap_mean - true_mean, 6),
                "zero_state_delta": round(abs(zero_mean - true_mean), 6),
            }

    pre_agg, pre_tok, pre_dom, pre_doc = _aggregate_doc_losses(prefill_losses)
    dec_agg, dec_tok, dec_dom, dec_doc = _aggregate_doc_losses(decode_losses)

    parity = {
        "aggregate_abs_diff": round(
            abs(pre_agg - dec_agg) if not parity_doc_diffs else sum(parity_doc_diffs.values()) / len(parity_doc_diffs),
            6,
        ),
        "max_per_doc_abs_diff": round(max(parity_doc_diffs.values(), default=0.0), 6),
        "mean_per_token_abs_diff": round(sum(parity_token_diffs) / max(1, len(parity_token_diffs)), 6),
        "max_per_token_abs_diff": round(max(parity_token_diffs, default=0.0), 6),
        "tokens_compared": len(parity_token_diffs),
    }

    return {
        "schema_version": 1,
        "split": corpus.split,
        "corpus_sha256": corpus.sha256,
        "vocab_size": V,
        "full_vocab_exact": True,
        "non_finite_logit_count": non_finite_total,
        "prefill": {
            "total_scored_tokens": pre_tok,
            "aggregate_nll": pre_agg,
            "per_domain_nll": pre_dom,
            "per_doc_nll": pre_doc,
        },
        "cached_decode": {
            "total_scored_tokens": dec_tok,
            "aggregate_nll": dec_agg,
            "per_domain_nll": dec_dom,
            "per_doc_nll": dec_doc,
        },
        "prefill_decode_parity": parity,
        "state_sensitivity": state_sens,
    }


def paired_bootstrap_ci(
    deltas_and_weights: list[tuple[float, int]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float] | None:
    """Cluster-resampled (by document) 95% bootstrap CI for token-weighted mean delta-NLL."""
    n = len(deltas_and_weights)
    if n < 4:
        return None
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        num = 0.0
        den = 0
        for _ in range(n):
            d, w = deltas_and_weights[rng.randrange(n)]
            num += d * w
            den += w
        means.append(num / max(1, den))
    means.sort()
    lo = means[int(0.025 * (n_resamples - 1))]
    hi = means[int(0.975 * (n_resamples - 1))]
    return {"ci_95_low": round(lo, 6), "ci_95_high": round(hi, 6), "n_docs": n}
