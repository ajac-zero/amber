"""Model-agnostic serving primitives for Amber.

Provides sampling (`SamplingParams`, `sample_next_token`), incremental streaming
stop-sequence filtering (`StopMatcher`), multi-turn KV/state reuse (`PrefixCache`),
and a thread-safe continuous-batching scheduler (`ContinuousBatchScheduler`).

All `torch` imports are strictly lazy so `amberlib.serving` remains zero-dependency
at import time.
"""

from __future__ import annotations

import inspect
import math
import queue
import random
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SamplingParams:
    """Sampling and stopping configuration for text generation."""

    max_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    stop: tuple[str, ...] = ()
    seed: int | None = None
    eos_ids: frozenset[int] = frozenset()

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        *,
        eos_ids: set[int] | frozenset[int] | None = None,
    ) -> SamplingParams:
        """Build `SamplingParams` from an OpenAI-style request dictionary."""
        raw_max = d.get("max_completion_tokens")
        if raw_max is None:
            raw_max = d.get("max_tokens")
        max_tokens = 64 if raw_max is None else max(0, int(raw_max))

        temperature = 0.0 if d.get("temperature") is None else float(d["temperature"])
        top_p = 1.0 if d.get("top_p") is None else float(d["top_p"])
        top_k = 0 if d.get("top_k") is None else int(d["top_k"])
        min_p = 0.0 if d.get("min_p") is None else float(d["min_p"])
        repetition_penalty = 1.0 if d.get("repetition_penalty") is None else float(d["repetition_penalty"])

        raw_stop = d.get("stop")
        if raw_stop is None:
            stop: tuple[str, ...] = ()
        elif isinstance(raw_stop, str):
            stop = (raw_stop,) if raw_stop else ()
        else:
            stop = tuple(str(s) for s in raw_stop if s)

        raw_seed = d.get("seed")
        seed = None if raw_seed is None else int(raw_seed)

        if eos_ids is not None:
            resolved_eos = frozenset(int(x) for x in eos_ids)
        elif d.get("eos_ids") is not None:
            resolved_eos = frozenset(int(x) for x in d["eos_ids"])
        else:
            resolved_eos = frozenset()

        return cls(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            stop=stop,
            seed=seed,
            eos_ids=resolved_eos,
        )


def _is_torch_tensor(x: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    tensor_cls = getattr(torch_mod, "Tensor", None) if torch_mod is not None else None
    return isinstance(tensor_cls, type) and isinstance(x, tensor_cls)


def _sample_next_token_torch(
    logits: Any,
    params: SamplingParams,
    *,
    seen_tokens: list[int] | None,
    generator: Any,
) -> int:
    import torch

    if logits.ndim == 2:
        if logits.shape[0] != 1:
            raise ValueError(f"expected 1D [V] or 2D [1, V] logits, got shape {tuple(logits.shape)}")
        vec = logits[0].detach().float().clone()
    elif logits.ndim == 1:
        vec = logits.detach().float().clone()
    else:
        raise ValueError(f"expected 1D [V] or 2D [1, V] logits, got shape {tuple(logits.shape)}")

    vocab_size = int(vec.shape[0])
    if vocab_size == 0:
        raise ValueError("logits must be non-empty")

    if params.repetition_penalty > 1.0 and seen_tokens:
        unique_seen = sorted({int(t) for t in seen_tokens if 0 <= int(t) < vocab_size})
        if unique_seen:
            idx = torch.tensor(unique_seen, dtype=torch.long, device=vec.device)
            scores = vec.index_select(0, idx)
            penalized = torch.where(
                scores > 0,
                scores / float(params.repetition_penalty),
                scores * float(params.repetition_penalty),
            )
            vec.index_copy_(0, idx, penalized)

    if params.temperature <= 0.0:
        return int(torch.argmax(vec).item())

    vec = vec / float(params.temperature)

    if params.top_k > 0 and params.top_k < vocab_size:
        k = int(params.top_k)
        top_vals, top_idx = torch.topk(vec, k)
        filtered = torch.full_like(vec, float("-inf"))
        filtered.scatter_(0, top_idx, top_vals)
        vec = filtered

    probs = torch.softmax(vec, dim=-1)

    if params.min_p > 0.0:
        max_prob = probs.max()
        top1_idx = torch.argmax(probs)
        keep = probs >= (float(params.min_p) * max_prob)
        keep[top1_idx] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        s = probs.sum()
        if bool(torch.isfinite(s)) and float(s.item()) > 0.0:
            probs = probs / s

    if params.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_keep = (cum_probs - sorted_probs) < float(params.top_p)
        sorted_keep[0] = True
        filtered_sorted = torch.where(sorted_keep, sorted_probs, torch.zeros_like(sorted_probs))
        probs = torch.zeros_like(probs)
        probs.scatter_(0, sorted_idx, filtered_sorted)

    total = probs.sum()
    if not bool(torch.isfinite(total)) or float(total.item()) <= 0.0:
        return int(torch.argmax(vec).item())
    probs = probs / total

    gen = generator
    if gen is None and params.seed is not None:
        gen = torch.Generator(device=probs.device)
        gen.manual_seed(int(params.seed))

    sample_probs = probs
    if gen is not None and hasattr(gen, "device") and gen.device != probs.device:
        sample_probs = probs.to(gen.device)

    return int(torch.multinomial(sample_probs, num_samples=1, generator=gen).item())


def _sample_next_token_python(
    logits: Any,
    params: SamplingParams,
    *,
    seen_tokens: list[int] | None,
    generator: Any,
) -> int:
    data = logits.tolist() if hasattr(logits, "tolist") else list(logits)
    if not data:
        raise ValueError("logits must be non-empty")
    if isinstance(data[0], (list, tuple)):
        if len(data) != 1:
            raise ValueError(f"expected 1D [V] or 2D [1, V] logits, got batch size {len(data)}")
        vec = [float(x) for x in data[0]]
    else:
        vec = [float(x) for x in data]

    vocab_size = len(vec)
    if vocab_size == 0:
        raise ValueError("logits must be non-empty")

    if params.repetition_penalty > 1.0 and seen_tokens:
        pen = float(params.repetition_penalty)
        for t in {int(x) for x in seen_tokens if 0 <= int(x) < vocab_size}:
            vec[t] = vec[t] / pen if vec[t] > 0.0 else vec[t] * pen

    if params.temperature <= 0.0:
        return max(range(vocab_size), key=vec.__getitem__)

    inv_t = 1.0 / float(params.temperature)
    vec = [v * inv_t for v in vec]

    if params.top_k > 0 and params.top_k < vocab_size:
        top_indices = sorted(range(vocab_size), key=vec.__getitem__, reverse=True)[: int(params.top_k)]
        keep_set = set(top_indices)
        vec = [v if i in keep_set else float("-inf") for i, v in enumerate(vec)]

    max_v = max(vec)
    exps = [0.0 if (math.isinf(v) and v < 0.0) else math.exp(v - max_v) for v in vec]
    sum_e = sum(exps)
    if sum_e <= 0.0 or not math.isfinite(sum_e):
        return max(range(vocab_size), key=vec.__getitem__)
    probs = [e / sum_e for e in exps]

    if params.min_p > 0.0:
        top1 = max(range(vocab_size), key=probs.__getitem__)
        thresh = float(params.min_p) * probs[top1]
        probs = [p if (i == top1 or p >= thresh) else 0.0 for i, p in enumerate(probs)]
        s = sum(probs)
        if s > 0.0 and math.isfinite(s):
            probs = [p / s for p in probs]

    if params.top_p < 1.0:
        order = sorted(range(vocab_size), key=probs.__getitem__, reverse=True)
        cum = 0.0
        kept = [0.0] * vocab_size
        for rank, idx in enumerate(order):
            if rank == 0 or cum < float(params.top_p):
                kept[idx] = probs[idx]
                cum += probs[idx]
            else:
                break
        probs = kept

    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        return max(range(vocab_size), key=vec.__getitem__)

    if isinstance(generator, random.Random):
        rng: Any = generator
    elif params.seed is not None:
        rng = random.Random(int(params.seed))
    else:
        rng = random

    r = rng.random() * total
    acc = 0.0
    last_nonzero = 0
    for i, p in enumerate(probs):
        if p > 0.0:
            last_nonzero = i
            acc += p
            if acc >= r:
                return i
    return last_nonzero


def sample_next_token(
    logits: Any,
    params: SamplingParams,
    *,
    seen_tokens: list[int] | None = None,
    generator: Any = None,
) -> int:
    """Sample a single next token ID from 1D `[V]` or 2D `[1, V]` logits without mutating caller input."""
    if _is_torch_tensor(logits):
        return _sample_next_token_torch(logits, params, seen_tokens=seen_tokens, generator=generator)
    return _sample_next_token_python(logits, params, seen_tokens=seen_tokens, generator=generator)


class StopMatcher:
    """Incremental streaming stop-sequence filter.

    Holds back only the minimal suffix of buffered text that could still complete
    a configured stop sequence, preventing split-token stop leaks.
    """

    def __init__(self, stop_sequences: Iterable[str] = ()) -> None:
        seen: list[str] = []
        for s in stop_sequences:
            if s and s not in seen:
                seen.append(s)
        self._stops: tuple[str, ...] = tuple(seen)
        self._buffer: str = ""
        self._matched: bool = False

    def feed(self, piece: str) -> tuple[str, bool]:
        """Accept newly decoded text and return `(safe_to_emit_text, matched_stop)`."""
        if self._matched:
            return "", True
        if not self._stops:
            return piece, False
        if not piece:
            return "", False

        buf = self._buffer + piece
        earliest_idx: int | None = None
        for stop in self._stops:
            idx = buf.find(stop)
            if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                earliest_idx = idx

        if earliest_idx is not None:
            emit = buf[:earliest_idx]
            self._buffer = ""
            self._matched = True
            return emit, True

        hold = 0
        buf_len = len(buf)
        for stop in self._stops:
            max_k = min(buf_len, len(stop) - 1)
            for k in range(max_k, hold, -1):
                if buf.endswith(stop[:k]):
                    hold = k
                    break

        split = buf_len - hold
        self._buffer = buf[split:]
        return buf[:split], False

    def flush(self) -> str:
        """Return and clear any remaining buffered text when generation ends without a stop match."""
        if self._matched:
            self._buffer = ""
            return ""
        rem = self._buffer
        self._buffer = ""
        return rem


class PrefixCache:
    """LRU prefix cache for multi-turn KV/recurrent state reuse."""

    def __init__(self, max_entries: int = 4) -> None:
        self._max_entries = max(0, int(max_entries))
        self._entries: OrderedDict[tuple[int, ...], Any] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._saved_prompt_tokens = 0

    def acquire(self, prompt_ids: list[int]) -> tuple[Any | None, int]:
        """Return `(state, prefix_len)` for the longest strict cached prefix of `prompt_ids`, or `(None, 0)`."""
        prompt_tuple = tuple(int(t) for t in prompt_ids)
        prompt_len = len(prompt_tuple)
        with self._lock:
            best_key: tuple[int, ...] | None = None
            best_len = 0
            for key in self._entries:
                key_len = len(key)
                if best_len < key_len < prompt_len and prompt_tuple[:key_len] == key:
                    best_key = key
                    best_len = key_len

            if best_key is None:
                self._misses += 1
                return None, 0

            state = self._entries[best_key]
            clone_fn = getattr(state, "clone", None)
            copy_fn = getattr(state, "copy", None)
            if callable(clone_fn):
                out_state = clone_fn()
                self._entries.move_to_end(best_key)
            elif callable(copy_fn):
                out_state = copy_fn()
                self._entries.move_to_end(best_key)
            else:
                out_state = self._entries.pop(best_key)

            self._hits += 1
            self._saved_prompt_tokens += best_len
            return out_state, best_len

    def store(self, token_ids: list[int], state: Any) -> None:
        """Insert or refresh an LRU cache entry, evicting the oldest entry when over capacity."""
        if self._max_entries <= 0 or not token_ids:
            return
        key = tuple(int(t) for t in token_ids)
        with self._lock:
            if key in self._entries:
                self._entries[key] = state
                self._entries.move_to_end(key)
            else:
                self._entries[key] = state
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove all cached state entries."""
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, Any]:
        """Return cache hit/miss and entry statistics."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._entries),
                "saved_prompt_tokens": self._saved_prompt_tokens,
            }


@dataclass
class TokenDelta:
    """Single streaming generation event emitted by `ContinuousBatchScheduler`."""

    token_id: int | None
    text: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    ttft_ms: float | None = None
    tpot_ms: float | None = None


@dataclass
class _StreamError:
    exc: BaseException


@dataclass
class _Request:
    prompt_ids: list[int]
    params: SamplingParams
    stop_matcher: StopMatcher
    submit_time: float
    out: queue.Queue[TokenDelta | _StreamError | None] = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    state: Any = None
    cached_tokens: int = 0
    fed_tokens: list[int] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)
    prev_decoded: str = ""
    last_token: int | None = None
    generator: Any = None
    first_token_time: float | None = None
    ttft_ms: float | None = None
    decode_steps: int = 0
    finished: bool = False


def _new_single_state(runner: Any) -> Any:
    new_state = getattr(runner, "new_state", None)
    if callable(new_state):
        return new_state()
    acq = getattr(runner, "_acquire_decode_state", None)
    if callable(acq):
        return acq(1)
    nbs = getattr(runner, "new_batch_state", None)
    if callable(nbs):
        return nbs(1)
    raise TypeError("runner must expose new_state(), _acquire_decode_state(1), or new_batch_state(1)")


def _forward_supports_logits_for(forward_fn: Any) -> bool:
    try:
        sig = inspect.signature(forward_fn)
    except (TypeError, ValueError):
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "logits_for" for p in sig.parameters.values())


def _call_runner_forward(runner: Any, token_rows: list[list[int]], states: list[Any]) -> Any:
    """Invoke `runner.forward` with lazy torch tensor conversion and `logits_for='last'` fallback."""
    forward_fn = runner.forward
    use_logits_for = _forward_supports_logits_for(forward_fn)

    try:
        import torch
    except ImportError:
        torch = None

    if torch is None or not (hasattr(torch, "tensor") and hasattr(torch, "long")):
        ids_arg: Any = token_rows
        out = forward_fn(ids_arg, states, logits_for="last") if use_logits_for else forward_fn(ids_arg, states)
        return _normalize_python_logits(out)

    dev = getattr(runner, "device", "cpu")
    ids_tensor = torch.tensor(token_rows, dtype=torch.long, device=dev)
    with torch.inference_mode():
        out = forward_fn(ids_tensor, states, logits_for="last") if use_logits_for else forward_fn(ids_tensor, states)
    if isinstance(out, torch.Tensor):
        if out.ndim == 3:
            out = out[:, -1, :]
        elif out.ndim == 1:
            out = out.unsqueeze(0)
        return out
    return _normalize_python_logits(out)


def _normalize_python_logits(out: Any) -> list[Any]:
    if not out:
        return []
    first = out[0]
    if isinstance(first, (list, tuple)):
        if first and isinstance(first[0], (list, tuple)):
            return [row[-1] for row in out]
        return list(out)
    return [out]


def _make_request_generator(logits_row: Any, seed: int) -> Any:
    if _is_torch_tensor(logits_row):
        import torch

        gen = torch.Generator(device=logits_row.device)
        gen.manual_seed(int(seed))
        return gen
    return random.Random(int(seed))


class ContinuousBatchScheduler:
    """Thread-safe continuous-batching scheduler with prefix caching and GPU lock coordination."""

    def __init__(
        self,
        runner_provider: Callable[[], Any],
        decode_fn: Callable[[list[int]], str],
        *,
        max_batch_size: int = 4,
        prefix_cache: PrefixCache | None = None,
        lock: threading.RLock | None = None,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        self._runner_provider = runner_provider
        self._decode_fn = decode_fn
        self._max_batch_size = int(max_batch_size)
        self.prefix_cache = prefix_cache
        self._lock = lock if lock is not None else threading.RLock()

        # Lock hierarchy: self._lock -> self._cond (never acquire self._lock while holding self._cond).
        self._cond = threading.Condition()
        self._pending: deque[_Request] = deque()
        self._active: list[_Request] = []
        self._paused = False
        self._closed = False
        self._in_step = False
        self._worker: threading.Thread | None = None

    def __enter__(self) -> ContinuousBatchScheduler:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="amber-continuous-batch-scheduler",
                daemon=True,
            )
            self._worker.start()

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> Generator[TokenDelta, None, None]:
        """Enqueue a generation request and return an iterator yielding `TokenDelta`s in real time."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")

        req = _Request(
            prompt_ids=[int(t) for t in prompt_ids],
            params=params,
            stop_matcher=StopMatcher(params.stop),
            submit_time=time.perf_counter(),
        )
        with self._cond:
            if self._closed:
                raise RuntimeError("ContinuousBatchScheduler is closed")
            self._ensure_worker_locked()
            self._pending.append(req)
            self._cond.notify_all()
        return self._stream_request(req)

    def _stream_request(self, req: _Request) -> Generator[TokenDelta, None, None]:
        try:
            while True:
                item = req.out.get()
                if item is None:
                    return
                if isinstance(item, _StreamError):
                    raise item.exc
                yield item
        finally:
            if not req.finished:
                req.cancelled.set()
                with self._cond:
                    self._cond.notify_all()

    def pause(self) -> None:
        """Pause scheduling between GPU steps and wait for any in-flight GPU step to finish."""
        with self._cond:
            self._paused = True
            self._cond.notify_all()
            while self._in_step:
                self._cond.wait()

    def resume(self) -> None:
        """Resume scheduling after a `pause()`."""
        with self._cond:
            self._paused = False
            self._cond.notify_all()

    def clear_cache(self) -> None:
        """Clear the attached `PrefixCache`, if any."""
        if self.prefix_cache is not None:
            self.prefix_cache.clear()

    def close(self) -> None:
        """Stop the background worker cleanly and unblock any waiting consumers."""
        with self._cond:
            self._closed = True
            self._paused = False
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=10.0)

    def _worker_loop(self) -> None:
        while True:
            prefill_req: _Request | None = None
            decode_batch: list[_Request] = []

            with self._cond:
                self._prune_cancelled_locked()
                while not self._closed and (self._paused or (not self._pending and not self._active)):
                    self._cond.wait()
                    self._prune_cancelled_locked()

                if self._closed:
                    self._drain_on_close_locked()
                    return

                if self._pending and len(self._active) < self._max_batch_size:
                    prefill_req = self._pending.popleft()
                elif self._active:
                    decode_batch = list(self._active[: self._max_batch_size])

            if prefill_req is not None:
                self._run_prefill_step(prefill_req)
            elif decode_batch:
                self._run_decode_step(decode_batch)

    def _prune_cancelled_locked(self) -> None:
        if self._pending:
            kept_pending: deque[_Request] = deque()
            for req in self._pending:
                if req.cancelled.is_set():
                    self._mark_cancelled(req)
                else:
                    kept_pending.append(req)
            self._pending = kept_pending

        if self._active:
            kept_active: list[_Request] = []
            for req in self._active:
                if req.cancelled.is_set():
                    self._mark_cancelled(req)
                else:
                    kept_active.append(req)
            self._active = kept_active

    def _drain_on_close_locked(self) -> None:
        err = _StreamError(RuntimeError("ContinuousBatchScheduler closed"))
        while self._pending:
            req = self._pending.popleft()
            self._abort_request(req, err)
        for req in self._active:
            self._abort_request(req, err)
        self._active.clear()

    def _mark_cancelled(self, req: _Request) -> None:
        req.finished = True
        req.state = None
        req.out.put(None)

    def _abort_request(self, req: _Request, err: _StreamError) -> None:
        if req.finished:
            return
        req.finished = True
        req.state = None
        if req.cancelled.is_set():
            req.out.put(None)
        else:
            req.out.put(err)
            req.out.put(None)

    def _run_prefill_step(self, req: _Request) -> None:
        if req.cancelled.is_set():
            self._mark_cancelled(req)
            return

        if req.params.max_tokens <= 0:
            self._finish_request(req, finish_reason="length", final_text="", store_cache=False)
            return

        with self._lock:
            with self._cond:
                if self._closed:
                    self._abort_request(req, _StreamError(RuntimeError("ContinuousBatchScheduler closed")))
                    return
                if self._paused:
                    self._pending.appendleft(req)
                    return
                self._in_step = True

            keep_active = False
            try:
                if req.cancelled.is_set():
                    self._mark_cancelled(req)
                    return

                runner = self._runner_provider()
                cached_state: Any = None
                cached_len = 0
                if self.prefix_cache is not None:
                    cached_state, cached_len = self.prefix_cache.acquire(req.prompt_ids)

                if cached_state is not None and cached_len > 0:
                    req.state = cached_state
                    req.cached_tokens = cached_len
                    prefill_ids = req.prompt_ids[cached_len:]
                else:
                    req.state = _new_single_state(runner)
                    req.cached_tokens = 0
                    prefill_ids = req.prompt_ids

                logits = _call_runner_forward(runner, [prefill_ids], [req.state])
                req.fed_tokens = list(req.prompt_ids)
                row_logits = logits[0]

                if req.params.seed is not None:
                    req.generator = _make_request_generator(row_logits, req.params.seed)

                seen = req.prompt_ids if req.params.repetition_penalty > 1.0 else None
                tok = sample_next_token(row_logits, req.params, seen_tokens=seen, generator=req.generator)
                now = time.perf_counter()
                req.first_token_time = now
                req.ttft_ms = max(0.0, (now - req.submit_time) * 1000.0)
                keep_active = self._handle_sampled_token(req, tok, now)
            except BaseException as exc:
                self._abort_request(req, _StreamError(exc))
                keep_active = False
            finally:
                with self._cond:
                    if keep_active and not req.cancelled.is_set() and not req.finished:
                        self._active.append(req)
                    elif keep_active and req.cancelled.is_set():
                        self._mark_cancelled(req)
                    self._in_step = False
                    self._cond.notify_all()

    def _run_decode_step(self, batch: list[_Request]) -> None:
        with self._lock:
            with self._cond:
                if self._closed or self._paused:
                    return
                live_batch = [r for r in batch if not r.cancelled.is_set() and not r.finished]
                if not live_batch:
                    self._prune_cancelled_locked()
                    return
                self._in_step = True

            completed: set[int] = set()
            try:
                runner = self._runner_provider()
                tok_rows: list[list[int]] = []
                for r in live_batch:
                    if r.last_token is None:
                        raise RuntimeError("active decode request missing last_token")
                    tok_rows.append([int(r.last_token)])
                states = [r.state for r in live_batch]
                logits = _call_runner_forward(runner, tok_rows, states)

                for i, req in enumerate(live_batch):
                    if req.last_token is not None:
                        req.fed_tokens.append(req.last_token)
                    if req.cancelled.is_set():
                        self._mark_cancelled(req)
                        completed.add(id(req))
                        continue

                    row_logits = logits[i]
                    seen = req.prompt_ids + req.generated_ids if req.params.repetition_penalty > 1.0 else None
                    tok = sample_next_token(row_logits, req.params, seen_tokens=seen, generator=req.generator)
                    now = time.perf_counter()
                    req.decode_steps += 1
                    keep_active = self._handle_sampled_token(req, tok, now)
                    if not keep_active:
                        completed.add(id(req))
            except BaseException as exc:
                err = _StreamError(exc)
                for req in live_batch:
                    self._abort_request(req, err)
                    completed.add(id(req))
            finally:
                with self._cond:
                    if completed:
                        self._active = [r for r in self._active if id(r) not in completed]
                    self._prune_cancelled_locked()
                    self._in_step = False
                    self._cond.notify_all()

    def _compute_tpot_ms(self, req: _Request, now: float) -> float | None:
        if req.decode_steps <= 0 or req.first_token_time is None:
            return None
        return max(0.0, (now - req.first_token_time) * 1000.0) / req.decode_steps

    def _decode_incremental(self, req: _Request, *, final: bool = False) -> str:
        curr = self._decode_fn(req.generated_ids)
        if not final and curr.endswith("\ufffd"):
            return ""
        if curr.startswith(req.prev_decoded):
            piece = curr[len(req.prev_decoded) :]
        else:
            common = 0
            limit = min(len(req.prev_decoded), len(curr))
            while common < limit and req.prev_decoded[common] == curr[common]:
                common += 1
            piece = curr[common:]
        req.prev_decoded = curr
        return piece

    def _handle_sampled_token(self, req: _Request, tok: int, now: float) -> bool:
        """Process a newly sampled token; return True if request should stay active for another decode step."""
        tpot_ms = self._compute_tpot_ms(req, now)

        if tok in req.params.eos_ids:
            tail = self._decode_incremental(req, final=True)
            emitted_tail, matched = req.stop_matcher.feed(tail) if tail else ("", False)
            flushed = emitted_tail + ("" if matched else req.stop_matcher.flush())
            self._finish_request(
                req,
                finish_reason="stop",
                final_text=flushed,
                tpot_ms=tpot_ms,
                store_cache=True,
            )
            return False

        req.generated_ids.append(tok)
        req.last_token = tok

        piece = self._decode_incremental(req, final=False)
        emitted, matched = req.stop_matcher.feed(piece)

        if matched:
            self._finish_request(
                req,
                finish_reason="stop",
                final_text=emitted,
                tpot_ms=tpot_ms,
                store_cache=True,
            )
            return False

        req.out.put(
            TokenDelta(
                token_id=tok,
                text=emitted,
                finish_reason=None,
                prompt_tokens=len(req.prompt_ids),
                cached_tokens=req.cached_tokens,
                output_tokens=len(req.generated_ids),
                ttft_ms=req.ttft_ms,
                tpot_ms=tpot_ms,
            )
        )

        if len(req.generated_ids) >= req.params.max_tokens:
            tail = self._decode_incremental(req, final=True)
            emitted_tail, tail_matched = req.stop_matcher.feed(tail) if tail else ("", False)
            flushed = emitted_tail + ("" if tail_matched else req.stop_matcher.flush())
            self._finish_request(
                req,
                finish_reason="stop" if tail_matched else "length",
                final_text=flushed,
                tpot_ms=tpot_ms,
                store_cache=True,
            )
            return False

        return True

    def _finish_request(
        self,
        req: _Request,
        *,
        finish_reason: str,
        final_text: str,
        tpot_ms: float | None = None,
        store_cache: bool = True,
    ) -> None:
        cacheable = store_cache and req.state is not None and bool(req.fed_tokens) and not req.cancelled.is_set()
        if cacheable and self.prefix_cache is not None:
            self.prefix_cache.store(req.fed_tokens, req.state)

        req.finished = True
        req.state = None
        req.out.put(
            TokenDelta(
                token_id=None,
                text=final_text,
                finish_reason=finish_reason,
                prompt_tokens=len(req.prompt_ids),
                cached_tokens=req.cached_tokens,
                output_tokens=len(req.generated_ids),
                ttft_ms=req.ttft_ms,
                tpot_ms=tpot_ms,
            )
        )
        req.out.put(None)
