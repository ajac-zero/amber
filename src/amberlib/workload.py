"""The Workload plugin interface.

A workload wraps ONE model's forward pass on fixed shape keys. Amber never imports a model library itself;
all model-specific code lives in a plugin. Methods (all required unless noted):

    name: str
    setup()                      load weights once, build inputs for each (key, split), capture graphs
    close()
    keys() -> list[tuple]        shape keys, e.g. (batch, context_length)
    regimes() -> dict[str, dict] named traffic mixes: {regime: {key: weight}}
    forward(key, split) -> list[Tensor]   run on that split's inputs ("search" | "heldout"), return cloned outputs
    timed(key) -> Callable       zero-arg callable that runs one forward on the search inputs (graph replay if captured);
                                 may expose .reset(steps) to start each timing window from identical state
    timing_repeats: int          (optional) number of timing windows, default 3
    assume: Assumptions          (optional) the assumption flags patches read through ctx.assume
    guard_splits: tuple[str]     (optional) extra splits whose inputs VIOLATE those assumptions (e.g. shared group ids,
                                 masked context). A candidate must stay exact on them, so unguarded shortcuts are
                                 rejected (status rejected_guard) and guarded ones keep their speedup on nominal inputs.
    recapture()                  rebuild CUDA graphs after a candidate patch is applied or rolled back
    quality(key, split, outputs) -> float | None     downstream metric, lower is better (optional)
    error_scale(key, split) -> Tensor | None         per-output scale used by the tolerant verifier (optional)

Candidates are Python files defining `apply(ctx) -> restore_fn`, where ctx.model is the plugin's model object
and ctx.workload is the workload itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol


class Assumptions:
    """Named input properties a patch may rely on, e.g. ctx.assume.distinct_groups.

    A workload sets them (host side) to what is true for the batch it is about to run; for CUDA-graph workloads it
    captures one graph per combination it actually sees. A patch that takes a shortcut valid only under an assumption
    must test `ctx.assume.<name>` while the model runs and otherwise call the original code. Unknown names read False
    (conservative: no shortcut).
    """

    _v: dict[str, bool]

    def __init__(self, **kw: bool) -> None:
        object.__setattr__(self, "_v", dict(kw))

    def __getattr__(self, name: str) -> bool:
        return self._v.get(name, False)

    def set(self, **kw: bool) -> None:
        self._v.update(kw)

    def as_dict(self) -> dict[str, bool]:
        return dict(self._v)


class Workload(Protocol):
    name: str
    model: Any

    def setup(self) -> None: ...
    def close(self) -> None: ...
    def keys(self) -> list[tuple]: ...
    def regimes(self) -> dict[str, dict]: ...
    def forward(self, key: tuple, split: str) -> list: ...
    def timed(self, key: tuple) -> Callable[[], Any]: ...
    def recapture(self) -> None: ...
    def quality(self, key: tuple, split: str, outputs: list) -> float | None: ...
    def error_scale(self, key: tuple, split: str) -> Any: ...
