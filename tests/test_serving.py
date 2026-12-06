"""Tests for `amberlib.serving` (both zero-dep unittest-safe and PyTorch tests).

Runs with zero dependencies via:
    PYTHONPATH=src python3 -m unittest tests/test_serving.py
And with PyTorch via:
    PYTHONPATH=src pytest tests/test_serving.py
"""

from __future__ import annotations

import concurrent.futures
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from amberlib.serving import (  # noqa: E402
    ContinuousBatchScheduler,
    PrefixCache,
    SamplingParams,
    StopMatcher,
    TokenDelta,
    sample_next_token,
)


class _ToyState:
    """Non-cloneable per-request state (must be popped for exclusive ownership in PrefixCache)."""

    def __init__(self) -> None:
        self.tokens: list[int] = []


class _CloneableState:
    """Cloneable per-request state (kept cached on hit in PrefixCache)."""

    def __init__(self, tokens: list[int] | None = None) -> None:
        self.tokens: list[int] = list(tokens or [])

    def clone(self) -> _CloneableState:
        return _CloneableState(self.tokens)


class _CopyableState:
    """Copyable per-request state supporting `.copy()`."""

    def __init__(self, value: int) -> None:
        self.value = value

    def copy(self) -> _CopyableState:
        return _CopyableState(self.value)


def _ids_to_rows(ids: Any) -> list[list[int]]:
    if hasattr(ids, "tolist"):
        return [[int(x) for x in row] for row in ids.tolist()]
    return [[int(x) for x in row] for row in ids]


class _ZeroDepMockRunner:
    """Pure-Python deterministic stateful runner compatible with both list and torch.Tensor inputs."""

    def __init__(
        self,
        vocab_size: int = 32,
        *,
        scripted_outputs: dict[int, list[int]] | None = None,
        step_delay_s: float = 0.0,
        cloneable_state: bool = False,
    ) -> None:
        self.vocab_size = vocab_size
        self.scripted_outputs = scripted_outputs or {}
        self.step_delay_s = step_delay_s
        self.cloneable_state = cloneable_state
        self.forward_calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def new_state(self) -> Any:
        return _CloneableState() if self.cloneable_state else _ToyState()

    def forward(self, ids: Any, states: list[Any], logits_for: str = "last") -> list[list[float]]:
        rows = _ids_to_rows(ids)
        assert len(rows) == len(states), f"batch mismatch: {len(rows)} vs {len(states)}"
        if self.step_delay_s > 0.0:
            time.sleep(self.step_delay_s)

        batch_logits: list[list[float]] = []
        for row, st in zip(rows, states, strict=True):
            st.tokens.extend(row)
            key = st.tokens[0]
            if key in self.scripted_outputs:
                seq = self.scripted_outputs[key]
                # Scripted token index is number of tokens processed beyond initial prompt token
                out_idx = min(len(st.tokens) - 1, len(seq) - 1)
                next_tok = seq[out_idx]
            else:
                next_tok = (st.tokens[-1] + 1) % self.vocab_size
            logits = [-5.0] * self.vocab_size
            logits[next_tok] = 10.0
            batch_logits.append(logits)

        with self._lock:
            self.forward_calls.append(
                {
                    "batch_size": len(rows),
                    "seq_len": len(rows[0]) if rows else 0,
                    "rows": rows,
                    "logits_for": logits_for,
                }
            )
        return batch_logits


class _NoLogitsFor3DRunner:
    """Runner whose `forward(ids, states)` does NOT accept `logits_for` and returns 3D `[B, S, V]` logits."""

    def __init__(self, vocab_size: int = 16) -> None:
        self.vocab_size = vocab_size
        self.calls = 0

    def new_state(self) -> _ToyState:
        return _ToyState()

    def forward(self, ids: Any, states: list[_ToyState]) -> list[list[list[float]]]:
        rows = _ids_to_rows(ids)
        self.calls += 1
        out_3d: list[list[list[float]]] = []
        for row, st in zip(rows, states, strict=True):
            seq_logits: list[list[float]] = []
            for tok in row:
                st.tokens.append(tok)
                nxt = (tok + 1) % self.vocab_size
                vec = [-5.0] * self.vocab_size
                vec[nxt] = 8.0
                seq_logits.append(vec)
            out_3d.append(seq_logits)
        return out_3d


class TestZeroDepImport(unittest.TestCase):
    def test_import_serving_without_torch(self) -> None:
        code = (
            "import sys; sys.modules['torch'] = None; "
            f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
            "import amberlib.serving as s; "
            "p = s.SamplingParams.from_dict({'max_tokens': 5, 'stop': 'END'}); "
            "assert p.max_tokens == 5 and p.stop == ('END',)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"zero-dep import failed: {proc.stderr}")


class TestSamplingParams(unittest.TestCase):
    def test_defaults(self) -> None:
        p = SamplingParams()
        self.assertEqual(p.max_tokens, 64)
        self.assertEqual(p.temperature, 0.0)
        self.assertEqual(p.top_p, 1.0)
        self.assertEqual(p.top_k, 0)
        self.assertEqual(p.min_p, 0.0)
        self.assertEqual(p.repetition_penalty, 1.0)
        self.assertEqual(p.stop, ())
        self.assertIsNone(p.seed)
        self.assertEqual(p.eos_ids, frozenset())

    def test_from_dict_openai_fields(self) -> None:
        p = SamplingParams.from_dict(
            {
                "max_tokens": 32,
                "max_completion_tokens": 128,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "repetition_penalty": 1.15,
                "stop": ["\n\n", "<|end|>", ""],
                "seed": 42,
            },
            eos_ids={1, 2},
        )
        self.assertEqual(p.max_tokens, 128)
        self.assertAlmostEqual(p.temperature, 0.7)
        self.assertAlmostEqual(p.top_p, 0.9)
        self.assertEqual(p.top_k, 40)
        self.assertAlmostEqual(p.min_p, 0.05)
        self.assertAlmostEqual(p.repetition_penalty, 1.15)
        self.assertEqual(p.stop, ("\n\n", "<|end|>"))
        self.assertEqual(p.seed, 42)
        self.assertEqual(p.eos_ids, frozenset({1, 2}))

    def test_from_dict_single_stop_and_none(self) -> None:
        p1 = SamplingParams.from_dict({"max_tokens": 16, "stop": "STOP"})
        self.assertEqual(p1.max_tokens, 16)
        self.assertEqual(p1.stop, ("STOP",))

        p2 = SamplingParams.from_dict({"stop": None})
        self.assertEqual(p2.max_tokens, 64)
        self.assertEqual(p2.stop, ())


class TestSampleNextTokenZeroDep(unittest.TestCase):
    def test_greedy_1d_and_2d(self) -> None:
        logits_1d = [0.1, 2.5, -1.0, 2.4]
        logits_2d = [[0.1, 2.5, -1.0, 2.4]]
        self.assertEqual(sample_next_token(logits_1d, SamplingParams(temperature=0.0)), 1)
        self.assertEqual(sample_next_token(logits_2d, SamplingParams(temperature=0.0)), 1)

    def test_repetition_penalty_positive_and_negative(self) -> None:
        # Positive logit 4.0 / 2.0 = 2.0 < 3.0 -> flips argmax from token 0 to token 1
        logits_pos = [4.0, 3.0, -2.0]
        orig = list(logits_pos)
        tok = sample_next_token(
            logits_pos,
            SamplingParams(temperature=0.0, repetition_penalty=2.0),
            seen_tokens=[0],
        )
        self.assertEqual(tok, 1)
        self.assertEqual(logits_pos, orig)

        # Negative logit -1.0 * 3.0 = -3.0 < -2.0 -> flips argmax from token 0 to token 1
        logits_neg = [-1.0, -2.0, -5.0]
        tok_neg = sample_next_token(
            logits_neg,
            SamplingParams(temperature=0.0, repetition_penalty=3.0),
            seen_tokens=[0],
        )
        self.assertEqual(tok_neg, 1)

    def test_top_k_top_p_min_p_and_seed(self) -> None:
        logits = [5.0, 4.9, 1.0, -2.0, -5.0]
        # top_k=2 must only ever emit {0, 1}
        seen_topk = {sample_next_token(logits, SamplingParams(temperature=1.0, top_k=2, seed=i)) for i in range(40)}
        self.assertTrue(seen_topk.issubset({0, 1}))
        self.assertEqual(len(seen_topk), 2)

        # min_p=0.5 keeps tokens with prob >= 0.5 * max_prob -> only {0, 1}
        seen_minp = {sample_next_token(logits, SamplingParams(temperature=1.0, min_p=0.5, seed=i)) for i in range(40)}
        self.assertTrue(seen_minp.issubset({0, 1}))

        # top_p=0.1 forces top-1 only
        for i in range(20):
            self.assertEqual(
                sample_next_token(logits, SamplingParams(temperature=1.0, top_p=0.1, seed=i)),
                0,
            )

        # Deterministic seed reproduces identical draws
        logits_uniform = [0.0] * 10
        a = [sample_next_token(logits_uniform, SamplingParams(temperature=1.0, seed=123 + i)) for i in range(10)]
        b = [sample_next_token(logits_uniform, SamplingParams(temperature=1.0, seed=123 + i)) for i in range(10)]
        self.assertEqual(a, b)


class TestStopMatcher(unittest.TestCase):
    def test_exact_stop_in_single_piece(self) -> None:
        m = StopMatcher(("STOP",))
        emitted, matched = m.feed("hello worldSTOPtrailing")
        self.assertTrue(matched)
        self.assertEqual(emitted, "hello world")
        self.assertEqual(m.flush(), "")

    def test_stop_split_across_three_tiny_tokens_no_leak(self) -> None:
        m = StopMatcher(("<|eot|>",))
        out: list[str] = []

        emitted, matched = m.feed("Answer: 42")
        self.assertFalse(matched)
        out.append(emitted)

        emitted, matched = m.feed("<|")
        self.assertFalse(matched)
        self.assertEqual(emitted, "")
        out.append(emitted)

        emitted, matched = m.feed("eo")
        self.assertFalse(matched)
        self.assertEqual(emitted, "")
        out.append(emitted)

        emitted, matched = m.feed("t|>ignored")
        self.assertTrue(matched)
        self.assertEqual(emitted, "")
        out.append(emitted)

        self.assertEqual("".join(out), "Answer: 42")
        self.assertNotIn("<|", "".join(out))
        self.assertEqual(m.flush(), "")

    def test_multiple_stop_strings_earliest_wins(self) -> None:
        m = StopMatcher(("END", "STOP", "\nUser:"))
        emitted, matched = m.feed("hi\nUser: next END STOP")
        self.assertTrue(matched)
        self.assertEqual(emitted, "hi")

    def test_overlapping_prefix_false_alarm_and_flush(self) -> None:
        m = StopMatcher(("aaab",))
        e1, hit1 = m.feed("xaaa")
        self.assertFalse(hit1)
        self.assertEqual(e1, "x")  # holds back "aaa"

        # False alarm: next piece is "c", not "b"
        e2, hit2 = m.feed("c")
        self.assertFalse(hit2)
        self.assertEqual(e2, "aaac")

        # Partial prefix left at EOF must be returned by flush()
        e3, hit3 = m.feed("yaa")
        self.assertFalse(hit3)
        self.assertEqual(e3, "y")
        self.assertEqual(m.flush(), "aa")
        self.assertEqual(m.flush(), "")


class TestPrefixCache(unittest.TestCase):
    def test_miss_and_strict_prefix_hit(self) -> None:
        cache = PrefixCache(max_entries=4)
        st, n = cache.acquire([1, 2, 3])
        self.assertIsNone(st)
        self.assertEqual(n, 0)

        s1 = _ToyState()
        cache.store([1, 2, 3], s1)

        # Exact same length is NOT a hit (must leave >=1 suffix token for forward())
        st_eq, n_eq = cache.acquire([1, 2, 3])
        self.assertIsNone(st_eq)
        self.assertEqual(n_eq, 0)

        # Strict prefix IS a hit and pops non-cloneable state for exclusive ownership
        st_hit, n_hit = cache.acquire([1, 2, 3, 4, 5])
        self.assertIs(st_hit, s1)
        self.assertEqual(n_hit, 3)

        # Second acquire misses because exclusive non-cloneable state was popped
        st_again, n_again = cache.acquire([1, 2, 3, 4, 5])
        self.assertIsNone(st_again)
        self.assertEqual(n_again, 0)

        stats = cache.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 3)
        self.assertEqual(stats["entries"], 0)
        self.assertEqual(stats["saved_prompt_tokens"], 3)

    def test_cloneable_and_copyable_state_stays_cached(self) -> None:
        cache = PrefixCache(max_entries=4)
        orig = _CloneableState([10, 20])
        cache.store([10, 20], orig)

        hit1, n1 = cache.acquire([10, 20, 30])
        self.assertEqual(n1, 2)
        self.assertIsNot(hit1, orig)
        assert hit1 is not None
        self.assertEqual(hit1.tokens, [10, 20])
        hit1.tokens.append(999)  # mutating clone must not corrupt cached entry

        hit2, n2 = cache.acquire([10, 20, 40])
        self.assertEqual(n2, 2)
        assert hit2 is not None
        self.assertEqual(hit2.tokens, [10, 20])
        self.assertEqual(cache.stats()["entries"], 1)
        self.assertEqual(cache.stats()["hits"], 2)
        self.assertEqual(cache.stats()["saved_prompt_tokens"], 4)

        # `.copy()` is also supported
        c_orig = _CopyableState(7)
        cache.store([1, 2], c_orig)
        c_hit, c_n = cache.acquire([1, 2, 3])
        self.assertEqual(c_n, 2)
        self.assertIsNot(c_hit, c_orig)
        assert c_hit is not None
        self.assertEqual(c_hit.value, 7)

    def test_longest_prefix_and_lru_eviction(self) -> None:
        cache = PrefixCache(max_entries=2)
        cache.store([1, 2], _CloneableState([1, 2]))
        cache.store([1, 2, 3, 4], _CloneableState([1, 2, 3, 4]))

        # Picks longest matching prefix (length 4, not 2)
        st, n = cache.acquire([1, 2, 3, 4, 5])
        self.assertEqual(n, 4)
        assert st is not None
        self.assertEqual(st.tokens, [1, 2, 3, 4])

        # Storing a 3rd entry evicts the least-recently-used entry ([1, 2])
        cache.store([9, 9], _CloneableState([9, 9]))
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertEqual(cache.acquire([1, 2, 99]), (None, 0))
        _, n_kept = cache.acquire([1, 2, 3, 4, 99])
        self.assertEqual(n_kept, 4)

        cache.clear()
        self.assertEqual(cache.stats()["entries"], 0)


class TestContinuousBatchSchedulerZeroDep(unittest.TestCase):
    def _make_vocab_decoder(self, vocab: dict[int, str]):
        return lambda ids: "".join(vocab.get(t, f"<{t}>") for t in ids)

    def test_single_streaming_request_and_timing(self) -> None:
        vocab = {i: chr(ord("a") + (i % 26)) for i in range(32)}
        runner = _ZeroDepMockRunner(vocab_size=32, step_delay_s=0.002)
        with ContinuousBatchScheduler(lambda: runner, self._make_vocab_decoder(vocab), max_batch_size=4) as sched:
            deltas = list(sched.submit([0, 1, 2], SamplingParams(max_tokens=5, temperature=0.0)))

        token_deltas = [d for d in deltas if d.token_id is not None]
        final = deltas[-1]
        self.assertEqual([d.token_id for d in token_deltas], [3, 4, 5, 6, 7])
        self.assertEqual("".join(d.text for d in deltas), "defgh")
        self.assertIsNone(final.token_id)
        self.assertEqual(final.finish_reason, "length")
        self.assertEqual(final.prompt_tokens, 3)
        self.assertEqual(final.cached_tokens, 0)
        self.assertEqual(final.output_tokens, 5)
        self.assertIsNotNone(final.ttft_ms)
        self.assertIsNotNone(final.tpot_ms)
        assert final.ttft_ms is not None and final.tpot_ms is not None
        self.assertGreater(final.ttft_ms, 0.0)
        self.assertGreater(final.tpot_ms, 0.0)

    def test_four_concurrent_requests_batched_decode(self) -> None:
        vocab = {i: str(i) + " " for i in range(32)}
        runner = _ZeroDepMockRunner(vocab_size=32, step_delay_s=0.005)
        with ContinuousBatchScheduler(lambda: runner, self._make_vocab_decoder(vocab), max_batch_size=4) as sched:
            barrier = threading.Barrier(4)

            def _run(start_tok: int) -> list[TokenDelta]:
                barrier.wait()
                return list(sched.submit([start_tok], SamplingParams(max_tokens=6, temperature=0.0)))

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_run, s) for s in (1, 5, 10, 15)]
                results = [f.result(timeout=10.0) for f in futs]

        for start_tok, deltas in zip((1, 5, 10, 15), results, strict=True):
            toks = [d.token_id for d in deltas if d.token_id is not None]
            self.assertEqual(toks, [start_tok + k for k in range(1, 7)])
            self.assertEqual(deltas[-1].finish_reason, "length")

        max_bs = max(c["batch_size"] for c in runner.forward_calls)
        self.assertGreater(max_bs, 1, f"expected batched decode with batch_size > 1, got {runner.forward_calls}")

    def test_multi_turn_prefix_cache_delta_prefill(self) -> None:
        # Turn 1: prompt [1, 2, 3], generates [4, 5], then EOS (31) -> state holds [1, 2, 3, 4, 5]
        # Turn 2: prompt [1, 2, 3, 4, 5, 6, 7] -> hits prefix len 5, prefills ONLY [6, 7] (2 tokens!)
        scripted = {1: [1, 2, 4, 5, 31, 8, 9, 31]}
        runner = _ZeroDepMockRunner(vocab_size=32, scripted_outputs=scripted)
        cache = PrefixCache(max_entries=4)

        def decode_fn(ids: list[int]) -> str:
            return ",".join(str(t) for t in ids)

        with ContinuousBatchScheduler(lambda: runner, decode_fn, prefix_cache=cache) as sched:
            t1_deltas = list(
                sched.submit([1, 2, 3], SamplingParams(max_tokens=10, temperature=0.0, eos_ids=frozenset({31})))
            )
            t1_toks = [d.token_id for d in t1_deltas if d.token_id is not None]
            self.assertEqual(t1_toks, [4, 5])
            self.assertEqual(t1_deltas[-1].finish_reason, "stop")
            self.assertEqual(t1_deltas[-1].cached_tokens, 0)

            calls_before_t2 = len(runner.forward_calls)
            t2_prompt = [1, 2, 3, 4, 5, 6, 7]
            t2_deltas = list(
                sched.submit(t2_prompt, SamplingParams(max_tokens=10, temperature=0.0, eos_ids=frozenset({31})))
            )

        t2_prefill_call = runner.forward_calls[calls_before_t2]
        self.assertEqual(t2_prefill_call["rows"], [[6, 7]])
        self.assertEqual(t2_prefill_call["seq_len"], 2)
        self.assertEqual(t2_deltas[-1].prompt_tokens, 7)
        self.assertEqual(t2_deltas[-1].cached_tokens, 5)
        self.assertEqual(t2_deltas[-1].finish_reason, "stop")
        self.assertEqual(cache.stats()["hits"], 1)
        self.assertEqual(cache.stats()["saved_prompt_tokens"], 5)

    def test_stop_sequence_split_across_tokens(self) -> None:
        # Tokens 1..6 decode to: "Hi", "!", "<|", "ST", "OP", "|>", "NOPE"
        vocab = {1: "Hi", 2: "!", 3: "<|", 4: "ST", 5: "OP", 6: "|>", 7: "NOPE"}
        runner = _ZeroDepMockRunner(vocab_size=16)

        with ContinuousBatchScheduler(lambda: runner, self._make_vocab_decoder(vocab)) as sched:
            deltas = list(sched.submit([0], SamplingParams(max_tokens=10, temperature=0.0, stop=("<|STOP|>",))))

        full_text = "".join(d.text for d in deltas)
        self.assertEqual(full_text, "Hi!")
        self.assertEqual(deltas[-1].finish_reason, "stop")
        self.assertNotIn("<|", full_text)

    def test_early_client_cancellation_frees_slot(self) -> None:
        runner = _ZeroDepMockRunner(vocab_size=32, step_delay_s=0.004)
        cache = PrefixCache(max_entries=4)

        def decode_fn(ids: list[int]) -> str:
            return "x" * len(ids)

        with ContinuousBatchScheduler(lambda: runner, decode_fn, max_batch_size=1, prefix_cache=cache) as sched:
            gen = sched.submit([0], SamplingParams(max_tokens=200, temperature=0.0))
            first = next(gen)
            second = next(gen)
            self.assertEqual(first.token_id, 1)
            self.assertEqual(second.token_id, 2)
            gen.close()

            # Submit a follow-up request on the single slot (max_batch_size=1):
            # it would stall for ~0.8s if cancellation didn't immediately free the slot!
            followup = list(sched.submit([10], SamplingParams(max_tokens=3, temperature=0.0)))

        self.assertEqual([d.token_id for d in followup if d.token_id is not None], [11, 12, 13])
        self.assertLess(len(runner.forward_calls), 30)
        # Cancelled request must NOT pollute prefix cache (only followup is cached)
        self.assertEqual(cache.stats()["entries"], 1)

    def test_fallback_without_logits_for_3d_output_and_utf8_incremental(self) -> None:
        # Tokens 1, 2 represent a 4-byte UTF-8 rocket emoji split into 2+2 bytes
        raw_bytes = {1: b"\xf0\x9f", 2: b"\x9a\x80", 3: b"!", 4: b"?"}

        def decode_utf8(ids: list[int]) -> str:
            return b"".join(raw_bytes.get(t, b"") for t in ids).decode("utf-8", errors="replace")

        runner = _NoLogitsFor3DRunner(vocab_size=16)
        with ContinuousBatchScheduler(lambda: runner, decode_utf8) as sched:
            deltas = list(sched.submit([0], SamplingParams(max_tokens=3, temperature=0.0)))

        # No intermediate chunk should ever leak replacement char '\ufffd'
        for d in deltas:
            self.assertNotIn("\ufffd", d.text)
        self.assertEqual("".join(d.text for d in deltas), "🚀!")
        self.assertGreaterEqual(runner.calls, 3)

    def test_pause_resume_clear_cache_and_external_lock(self) -> None:
        runner = _ZeroDepMockRunner(vocab_size=32, step_delay_s=0.005)
        cache = PrefixCache(max_entries=4)
        ext_lock = threading.RLock()

        def decode_fn(ids: list[int]) -> str:
            return "a" * len(ids)

        with ContinuousBatchScheduler(lambda: runner, decode_fn, prefix_cache=cache, lock=ext_lock) as sched:
            # Calling pause() while already holding ext_lock must NOT deadlock
            with ext_lock:
                sched.pause()
            self.assertEqual(cache.stats()["entries"], 0)
            sched.resume()

            _ = list(sched.submit([1, 2], SamplingParams(max_tokens=2, temperature=0.0)))
            self.assertEqual(cache.stats()["entries"], 1)

            sched.pause()
            sched.clear_cache()
            self.assertEqual(cache.stats()["entries"], 0)
            sched.resume()

            res = list(sched.submit([1, 2, 3], SamplingParams(max_tokens=2, temperature=0.0)))
            self.assertEqual(res[-1].cached_tokens, 0)
            self.assertEqual(res[-1].finish_reason, "length")


if HAS_TORCH:

    class _TorchKVState:
        """Real torch-tensor stateful KV mock verifying exact token history & position alignment."""

        def __init__(self, max_seq: int = 64) -> None:
            self.pos = 0
            self.history = torch.full((max_seq,), -1, dtype=torch.long)

        def clone(self) -> _TorchKVState:
            c = _TorchKVState(int(self.history.shape[0]))
            c.pos = self.pos
            c.history.copy_(self.history)
            return c

    class _TorchBatchedRunner:
        """Real PyTorch runner supporting batched forward(ids, states, logits_for='last')."""

        def __init__(self, vocab_size: int = 32, *, step_delay_s: float = 0.0, cloneable: bool = False) -> None:
            self.vocab_size = vocab_size
            self.device = torch.device("cpu")
            self.step_delay_s = step_delay_s
            self.cloneable = cloneable
            self.forward_calls: list[dict[str, Any]] = []
            self._lock = threading.Lock()

        def new_state(self) -> Any:
            if self.cloneable:
                return _TorchKVState()

            # Non-cloneable wrapper holding real tensor state
            class _ExclusiveTorchState:
                def __init__(self) -> None:
                    self.pos = 0
                    self.history = torch.full((64,), -1, dtype=torch.long)

            return _ExclusiveTorchState()

        @torch.inference_mode()
        def forward(self, ids: torch.Tensor, states: list[Any], logits_for: str = "last") -> torch.Tensor:
            if self.step_delay_s > 0.0:
                time.sleep(self.step_delay_s)
            b, s = ids.shape
            assert b == len(states)
            logits = torch.full((b, self.vocab_size), -5.0, dtype=torch.float32, device=self.device)
            for i, st in enumerate(states):
                st.history[st.pos : st.pos + s] = ids[i]
                st.pos += s
                # Next token depends on BOTH last token and accumulated state position (catches KV drift!)
                last_tok = int(st.history[st.pos - 1].item())
                nxt = (last_tok + 1) % self.vocab_size
                logits[i, nxt] = 10.0

            with self._lock:
                self.forward_calls.append(
                    {
                        "batch_size": b,
                        "seq_len": s,
                        "ids": ids.detach().cpu().tolist(),
                        "logits_for": logits_for,
                    }
                )
            return logits


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestSampleNextTokenTorch(unittest.TestCase):
    def test_greedy_1d_and_2d_no_mutation_fp16(self) -> None:
        logits_1d = torch.tensor([0.5, 3.0, 1.0, -2.0], dtype=torch.float16)
        snap = logits_1d.clone()
        self.assertEqual(sample_next_token(logits_1d, SamplingParams(temperature=0.0)), 1)
        self.assertTrue(torch.equal(logits_1d, snap))

        logits_2d = logits_1d.unsqueeze(0)
        self.assertEqual(sample_next_token(logits_2d, SamplingParams(temperature=0.0)), 1)
        self.assertTrue(torch.equal(logits_2d, snap.unsqueeze(0)))

    def test_repetition_penalty_torch(self) -> None:
        # Positive logit penalized by division; caller tensor untouched
        logits = torch.tensor([4.0, 3.0, -1.0], dtype=torch.float32)
        orig = logits.clone()
        tok = sample_next_token(
            logits,
            SamplingParams(temperature=0.0, repetition_penalty=2.0),
            seen_tokens=[0, 0],  # duplicates only penalized once
        )
        self.assertEqual(tok, 1)
        self.assertTrue(torch.equal(logits, orig))

        # Negative logit penalized by multiplication
        logits_neg = torch.tensor([-1.0, -2.0, -5.0], dtype=torch.float32)
        tok_neg = sample_next_token(
            logits_neg,
            SamplingParams(temperature=0.0, repetition_penalty=2.5),
            seen_tokens=[0],
        )
        self.assertEqual(tok_neg, 1)

    def test_temperature_top_k_min_p_top_p_and_deterministic_seed(self) -> None:
        logits = torch.tensor([6.0, 5.9, 1.5, -1.0, -4.0, -6.0], dtype=torch.float32)

        # top_k=2 strictly restricts samples to {0, 1}
        draws_k = {sample_next_token(logits, SamplingParams(temperature=1.0, top_k=2, seed=100 + i)) for i in range(40)}
        self.assertTrue(draws_k.issubset({0, 1}))
        self.assertEqual(len(draws_k), 2)

        # min_p=0.4 keeps only tokens with prob >= 0.4 * max_prob -> {0, 1}
        draws_minp = {
            sample_next_token(logits, SamplingParams(temperature=1.0, min_p=0.4, seed=200 + i)) for i in range(40)
        }
        self.assertTrue(draws_minp.issubset({0, 1}))

        # min_p=1.0 still keeps top-1
        for i in range(15):
            self.assertEqual(
                sample_next_token(logits, SamplingParams(temperature=1.0, min_p=1.0, seed=i)),
                0,
            )

        # top_p=0.55 on probs ~ [0.52, 0.47, ...] keeps {0, 1}; top_p=0.1 keeps only {0}
        draws_topp_small = {
            sample_next_token(logits, SamplingParams(temperature=1.0, top_p=0.1, seed=i)) for i in range(20)
        }
        self.assertEqual(draws_topp_small, {0})

        # Deterministic seed with explicit torch.Generator
        flat = torch.zeros((1, 16), dtype=torch.float32)
        g1 = torch.Generator(device="cpu").manual_seed(999)
        g2 = torch.Generator(device="cpu").manual_seed(999)
        seq1 = [sample_next_token(flat, SamplingParams(temperature=1.0), generator=g1) for _ in range(12)]
        seq2 = [sample_next_token(flat, SamplingParams(temperature=1.0), generator=g2) for _ in range(12)]
        self.assertEqual(seq1, seq2)
        self.assertGreater(len(set(seq1)), 1)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestContinuousBatchSchedulerTorch(unittest.TestCase):
    def test_concurrent_batched_decode_and_prefix_cache_torch(self) -> None:
        runner = _TorchBatchedRunner(vocab_size=32, step_delay_s=0.005, cloneable=False)
        cache = PrefixCache(max_entries=4)

        def decode_fn(ids: list[int]) -> str:
            return " ".join(str(t) for t in ids)

        with ContinuousBatchScheduler(lambda: runner, decode_fn, max_batch_size=4, prefix_cache=cache) as sched:
            barrier = threading.Barrier(4)

            def _worker(seed_tok: int) -> list[TokenDelta]:
                barrier.wait()
                return list(sched.submit([seed_tok, seed_tok + 1], SamplingParams(max_tokens=6, temperature=0.0)))

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_worker, s) for s in (0, 8, 16, 24)]
                outs = [f.result(timeout=10.0) for f in futs]

            for seed_tok, deltas in zip((0, 8, 16, 24), outs, strict=True):
                toks = [d.token_id for d in deltas if d.token_id is not None]
                self.assertEqual(toks, [(seed_tok + 1 + k) % 32 for k in range(1, 7)])
                self.assertIsNotNone(deltas[-1].ttft_ms)
                self.assertIsNotNone(deltas[-1].tpot_ms)

            max_bs = max(c["batch_size"] for c in runner.forward_calls)
            self.assertGreater(max_bs, 1)

            # Turn 2 extends request 0's conversation: prompt [0, 1] + generated [2, 3, 4, 5, 6] + user [7, 8]
            # State stored after max_tokens=6 has exact fed tokens [0, 1, 2, 3, 4, 5, 6] (len 7).
            calls_before = len(runner.forward_calls)
            turn2_prompt = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            t2_deltas = list(sched.submit(turn2_prompt, SamplingParams(max_tokens=3, temperature=0.0)))

        t2_prefill = runner.forward_calls[calls_before]
        self.assertEqual(t2_prefill["batch_size"], 1)
        self.assertEqual(t2_prefill["seq_len"], 3)  # only delta [7, 8, 9]!
        self.assertEqual(t2_prefill["ids"], [[7, 8, 9]])
        self.assertEqual(t2_deltas[-1].cached_tokens, 7)
        self.assertEqual([d.token_id for d in t2_deltas if d.token_id is not None], [10, 11, 12])


if __name__ == "__main__":
    unittest.main()
