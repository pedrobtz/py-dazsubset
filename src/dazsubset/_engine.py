"""The naive engine: the five steps put together, the size refusal and the rescoring (design §6).

`naive(...)` returns a `NaiveEngine`; calling it on `Moments` runs, for each size,
every batch through `enumerate`, `filter`, `fit`, `score` and `keep`, then rescores
what the keep step held in one routine (`rescore`) and lets the keep step pick the
shortlist. The rescoring is what makes the result independent of the engine, the
batch size and the order of the batches: the kept subsets are refitted and rescored
in lexicographic order of their indices, sorted by score, and scores within a
relative `TIE` of the best of their group are ordered by size and then
lexicographic index.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import numbers
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from dazsubset._fit import readonly
from dazsubset._moments import Moments
from dazsubset._steps import (
    BUILTIN,
    DEFAULTS,
    Batch,
    Context,
    Fitted,
    Keep,
    Step,
    context_arrays,
)

__all__ = ["LIMIT", "TIE", "NaiveEngine", "Ranking", "check_size", "naive", "resolve"]

LIMIT = 10**9
"""The naive engine refuses a search of more subsets than this without ``allow_large``
(design §6.4)."""

TIE = 1e-10
"""Two scores within this relative distance tie, and go by index (design §6)."""

BATCH = 500_000
"""The default number of subsets per batch (design §6.1: 10^5 to 10^6)."""

KINDS = ("enumerate", "filter", "fit", "score", "keep")


# --- the result ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Ranking:
    """The ranked subsets an engine returns (design §6): best first.

    Attributes
    ----------
    idx : tuple of tuple of int
        Each subset, as ascending positions in `Moments.terms`.
    terms : tuple of tuple of str
        Their terms' names.
    k : numpy.ndarray of int
        Each subset's size.
    score : numpy.ndarray
        Each subset's score from the rescoring; lower is better.
    rss : numpy.ndarray
        Each subset's RSS from the rescoring's fit, on the caller's scale.
    counts : Mapping of int to int or None
        For each size, the subsets the enumeration covers, counted before the
        search (design §6.4); None where the enumerate step cannot count.
    """

    idx: tuple[tuple[int, ...], ...]
    terms: tuple[tuple[str, ...], ...]
    k: np.ndarray
    score: np.ndarray
    rss: np.ndarray
    counts: Mapping[int, int | None]

    def __len__(self) -> int:
        return len(self.idx)

    def take(self, positions: Iterable[int]) -> Ranking:
        """The entries at these positions, in the order given."""
        pos = [int(i) for i in positions]
        return Ranking(
            idx=tuple(self.idx[i] for i in pos),
            terms=tuple(self.terms[i] for i in pos),
            k=readonly(self.k[pos].copy()),
            score=readonly(self.score[pos].copy()),
            rss=readonly(self.rss[pos].copy()),
            counts=self.counts,
        )

    def by_size(self, k: int) -> Ranking:
        """The list for one size, in rank order."""
        return self.take(np.flatnonzero(self.k == k))

    def __repr__(self) -> str:
        sizes = sorted(set(self.k.tolist()))
        return f"<Ranking of {len(self)} subsets, sizes {sizes}>"


# --- argument checks -----------------------------------------------------------------------


def _integer(value: Any, what: str, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{what} is an integer, at least {low}, not {value!r}")
    if value < low:
        raise ValueError(f"{what} is an integer, at least {low}, not {value!r}")
    return int(value)


def _sizes(k: Any) -> tuple[int, ...]:
    """The sizes of ``k``: one integer, or a pair (lo, hi) of them, both included."""
    if isinstance(k, tuple | list):
        if len(k) != 2:
            raise TypeError(f"k is a size or a pair (lo, hi) of sizes, not {k!r}")
        lo = _integer(k[0], "k is a size or a pair (lo, hi): lo", 1)
        hi = _integer(k[1], "k is a size or a pair (lo, hi): hi", 1)
        if hi < lo:
            raise ValueError(f"k is a pair (lo, hi) with lo <= hi, not {k!r}")
        return tuple(range(lo, hi + 1))
    return (_integer(k, "k is a size or a pair (lo, hi); a size", 1),)


def check_size(counts: Mapping[int, int | None], *, allow_large: bool) -> None:
    """Refuse a search above `LIMIT` subsets unless `allow_large` (design §6.4)."""
    known = [c for c in counts.values() if c is not None]
    total = sum(known)
    if total > LIMIT and not allow_large:
        raise ValueError(
            f"the search has {total:,} subsets, above the naive engine's limit of "
            f"{LIMIT:,} (design §6.4): declare fewer variants or a narrower lag window, "
            "or pass allow_large=True"
        )


# --- step records --------------------------------------------------------------------------


def _is_builtin(kind: str, step: Any) -> bool:
    return type(step) in BUILTIN[kind]


def _qualified(step: Any) -> tuple[str, Any]:
    """``module:qualname`` of a step, and the object whose source it is."""
    target = step if inspect.isroutine(step) else type(step)
    module = getattr(target, "__module__", None) or "?"
    qualname = getattr(target, "__qualname__", None) or getattr(target, "__name__", "?")
    return f"{module}:{qualname}", target


def _source_hash(target: Any) -> str | None:
    try:
        source = inspect.getsource(target)
    except (OSError, TypeError):
        return None
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def record(kind: str, step: Any) -> dict[str, Any]:
    """The record of one step for ``set.search.steps`` (design §6.3)."""
    if _is_builtin(kind, step):
        return {"step": kind, "name": type(step).__name__, "params": step.to_dict()}
    name, target = _qualified(step)
    out: dict[str, Any] = {"step": kind, "custom": name, "sha256": _source_hash(target)}
    to_dict = getattr(step, "to_dict", None)
    if callable(to_dict):
        out["params"] = to_dict()
    return out


def describe(step: Any) -> str:
    """A step's name for a message: its class for a built-in, ``module:qualname`` otherwise."""
    for kind in KINDS:
        if _is_builtin(kind, step):
            return f"{type(step).__name__}()"
    return _qualified(step)[0]


# --- the engine ----------------------------------------------------------------------------


def _a(kind: str) -> str:
    return f"an {kind}" if kind[0] in "aeiou" else f"a {kind}"


def _check_step(kind: str, step: Any) -> Any:
    if step is None:
        return DEFAULTS[kind]()
    if isinstance(step, Step) and step.kind and step.kind != kind:
        raise TypeError(f"{describe(step)} is {_a(step.kind)} step, not {_a(kind)} step")
    if kind == "keep":
        if not isinstance(step, Keep):
            raise TypeError(
                f"a keep step holds what it kept, so it is a subclass of ds.steps.Keep, "
                f"not {step!r}"
            )
    elif not callable(step):
        raise TypeError(f"the {kind} step is callable, not {step!r}")
    return step


def naive(
    *,
    enumerate: Any = None,
    filter: Any = None,
    fit: Any = None,
    score: Any = None,
    keep: Any = None,
    batch: int = BATCH,
) -> NaiveEngine:
    """The naive engine, from its five steps (design §6.1, §6.3).

    Parameters
    ----------
    enumerate, filter, fit, score, keep
        The steps; each one not given is its default (`ds.steps.Combinations`,
        `Rules`, `OLS`, `RSS`, `TopN`), so ``naive()`` is the reference engine. A
        step is a callable with its step's signature, or an instance of a subclass
        of its base class; a keep step is always a `ds.steps.Keep`.
    batch : int, default 500,000
        Subsets per batch. The result does not depend on it, and it is not recorded
        with the steps.

    Returns
    -------
    NaiveEngine
        Called as ``engine(moments, k, top=50, seed=0, allow_large=False)``.
    """
    steps = {
        "enumerate": _check_step("enumerate", enumerate),
        "filter": _check_step("filter", filter),
        "fit": _check_step("fit", fit),
        "score": _check_step("score", score),
        "keep": _check_step("keep", keep),
    }
    return NaiveEngine(steps, _integer(batch, "batch is the number of subsets per batch:", 1))


class NaiveEngine:
    """The naive engine: NumPy batches through five steps (design §6.1, §6.3)."""

    name = "naive"

    def __init__(self, steps: dict[str, Any], batch: int):
        self._steps = steps
        self._batch = batch

    @property
    def steps(self) -> Mapping[str, Any]:
        """The five steps, by kind."""
        return MappingProxyType(self._steps)

    @property
    def batch(self) -> int:
        """Subsets per batch."""
        return self._batch

    @property
    def custom(self) -> tuple[Any, ...]:
        """The steps that are not the package's own, in step order."""
        return tuple(s for kind, s in self._steps.items() if not _is_builtin(kind, s))

    @property
    def replayable(self) -> bool:
        """False when a step is custom: a rerun needs its code (design §6.3, §10.3)."""
        return not self.custom

    def to_dict(self) -> dict[str, Any]:
        """The steps as ``set.search`` records them, and whether the search replays."""
        return {
            "steps": [record(kind, step) for kind, step in self._steps.items()],
            "replayable": self.replayable,
        }

    def __repr__(self) -> str:
        steps = ", ".join(f"{kind}={describe(s)}" for kind, s in self._steps.items())
        return f"<NaiveEngine {steps}, batch={self._batch}>"

    def __call__(
        self,
        moments: Moments,
        k: Any,
        *,
        top: int = 50,
        seed: int = 0,
        allow_large: bool = False,
    ) -> Ranking:
        """Search the subsets of the sizes `k` of these moments.

        Parameters
        ----------
        moments : Moments
            The moments of the bound declaration (`ds.moments`).
        k : int or (int, int)
            The subset size, or the sizes lo to hi, both included; at least 1.
            Fixed terms are extra.
        top : int, default 50
            The subsets of each size `TopN` keeps (``ctx.top``).
        seed : int, default 0
            Seeds ``ctx.rng``.
        allow_large : bool, default False
            Search more than 1e9 subsets (design §6.4).

        Returns
        -------
        Ranking
            The shortlist, rescored and ranked.
        """
        if not isinstance(moments, Moments):
            raise TypeError(
                f"the engine searches ds.Moments (ds.moments(space, df)), not {moments!r}"
            )
        sizes = _sizes(k)
        top = _integer(top, "top is", 1)
        seed = _integer(seed, "seed is", 0)
        if not isinstance(allow_large, bool):
            raise TypeError(f"allow_large is True or False, not {allow_large!r}")

        steps = dict(self._steps)
        steps["keep"] = copy.deepcopy(steps["keep"])  # each search starts afresh
        base = Context(
            moments=moments,
            k=sizes[0],
            sizes=sizes,
            top=top,
            rng=np.random.default_rng(seed),
            batch=self._batch,
            **context_arrays(moments),
        )
        contexts = [replace(base, k=size) for size in sizes]

        counts: dict[int, int | None] = {}
        count = getattr(steps["enumerate"], "count", None)
        for ctx in contexts:
            counts[ctx.k] = count(ctx) if callable(count) else None
        check_size(counts, allow_large=allow_large)

        for ctx in contexts:
            for idx in _batches(steps["enumerate"], ctx):
                _search(steps, Batch(idx=idx, k=ctx.k), ctx)

        ranking = rescore(steps, contexts, MappingProxyType(counts))
        out = steps["keep"].shortlist(ranking, base)
        if not isinstance(out, Ranking):
            raise TypeError(
                f"the keep step {describe(steps['keep'])} gave a shortlist that is not a "
                f"Ranking: {out!r}"
            )
        return out


# --- one batch -----------------------------------------------------------------------------


def _batches(step: Any, ctx: Context) -> Iterator[np.ndarray]:
    """The enumerate step's index arrays, checked, each row ascending and read-only."""
    rows = step(ctx)
    if not isinstance(rows, Iterator):
        if isinstance(rows, Iterable) and not isinstance(rows, np.ndarray | str):
            rows = iter(rows)
        else:
            raise TypeError(
                f"the enumerate step {describe(step)} returns an iterator of index arrays, "
                f"not {rows!r}"
            )
    for idx in rows:
        yield _check_idx(step, idx, ctx)


def _check_idx(step: Any, idx: Any, ctx: Context) -> np.ndarray:
    arr = np.asarray(idx)
    name = describe(step)
    if arr.ndim != 2 or arr.shape[1] != ctx.k:
        raise ValueError(
            f"the enumerate step {name} gave an array of shape {arr.shape}, not (B, {ctx.k})"
        )
    if arr.size and (arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer)):
        raise TypeError(f"the enumerate step {name} gave {arr.dtype} values, not integer positions")
    arr = np.sort(arr.astype(np.intp, copy=False), axis=1)
    if arr.size:
        bad = arr[(arr[:, 0] < 0) | (arr[:, -1] >= ctx.p)]
        if bad.size:
            j = int(bad[0][0] if bad[0][0] < 0 else bad[0][-1])
            raise ValueError(
                f"the enumerate step {name} gave position {j}, not a candidate's, 0 to {ctx.p - 1}"
            )
        if ctx.k > 1:
            rows = np.flatnonzero((arr[:, 1:] == arr[:, :-1]).any(axis=1))
            if rows.size:
                raise ValueError(
                    f"the enumerate step {name} gave a subset holding a term twice: "
                    f"{arr[rows[0]].tolist()}"
                )
    return readonly(arr)


def _fitted(steps: dict[str, Any], batch: Batch, ctx: Context) -> Batch:
    """The batch after the fit and the score: refused rows dropped, fields filled."""
    step = steps["fit"]
    out = step(batch, ctx)
    name = describe(step)
    if not isinstance(out, Fitted):
        raise TypeError(f"the fit step {name} returns a ds.Fitted, not {type(out).__name__}")
    B, k = batch.idx.shape
    beta = np.asarray(out.beta, dtype=float)
    rss = np.asarray(out.rss, dtype=float)
    if beta.shape != (B, k):
        raise ValueError(f"the fit step {name} gave beta of shape {beta.shape}, not {(B, k)}")
    if rss.shape != (B,):
        raise ValueError(f"the fit step {name} gave rss of shape {rss.shape}, not {(B,)}")
    ginv = None
    if out.ginv is not None:
        ginv = np.asarray(out.ginv, dtype=float)
        if ginv.shape != (B, k, k):
            raise ValueError(
                f"the fit step {name} gave ginv of shape {ginv.shape}, not {(B, k, k)}"
            )
    ok = ~np.isnan(rss)  # NaN refuses the subset
    if not ok.all():
        beta, rss = beta[ok], rss[ok]
        ginv = None if ginv is None else ginv[ok]
    batch = replace(
        batch,
        idx=readonly(batch.idx[ok]) if not ok.all() else batch.idx,
        beta=readonly(beta.copy()),
        rss=readonly(rss.copy()),
        ginv=None if ginv is None else readonly(ginv.copy()),
    )
    step = steps["score"]
    score = np.asarray(step(batch, ctx), dtype=float)
    if score.shape != (len(batch.idx),):
        raise ValueError(
            f"the score step {describe(step)} gave a score of shape {score.shape}, "
            f"not {(len(batch.idx),)}"
        )
    if np.isnan(score).any():
        raise ValueError(f"the score step {describe(step)} gave NaN for a subset it was given")
    return replace(batch, score=readonly(score.copy()))


def _search(steps: dict[str, Any], batch: Batch, ctx: Context) -> None:
    """One batch through the filter, the fit, the score and the keep step."""
    if not len(batch.idx):
        return
    step = steps["filter"]
    mask = np.asarray(step(batch, ctx))
    if mask.shape != (len(batch.idx),):
        raise ValueError(
            f"the filter step {describe(step)} gave a mask of shape {mask.shape}, "
            f"not {(len(batch.idx),)}"
        )
    if mask.dtype != bool:
        raise TypeError(f"the filter step {describe(step)} gives a boolean mask, not {mask.dtype}")
    batch = replace(batch, idx=readonly(batch.idx[mask]), mask=readonly(mask.copy()))
    if not len(batch.idx):
        return
    batch = _fitted(steps, batch, ctx)
    if len(batch.idx):
        steps["keep"](batch, ctx)


# --- the rescoring -------------------------------------------------------------------------


def order(score: np.ndarray, k: Sequence[int], idx: Sequence[tuple[int, ...]]) -> list[int]:
    """Positions in rank order (design §6): by score, ties by size, then lexicographic index.

    The scores are sorted; a group starts at its best score a and holds every later
    score b within a relative `TIE` of it, ``b - a <= TIE * |a|``; inside a group the
    subsets go by size and then lexicographic index. Anchoring at the best score
    makes the groups a function of the scores alone, not of a chain of near ties.
    """
    first = sorted(range(len(score)), key=lambda i: (score[i], k[i], idx[i]))
    out: list[int] = []
    i = 0
    while i < len(first):
        a = float(score[first[i]])
        reach = TIE * abs(a)
        j = i + 1
        while j < len(first) and float(score[first[j]]) - a <= reach:
            j += 1
        out += sorted(first[i:j], key=lambda m: (k[m], idx[m]))
        i = j
    return out


def rescore(
    steps: dict[str, Any], contexts: Sequence[Context], counts: Mapping[int, int | None]
) -> Ranking:
    """Refit and rescore what the keep step held, and rank it (design §6).

    The one routine every engine's output goes through: the kept subsets of each
    size, distinct and in lexicographic order, are fitted and scored again by the
    engine's own fit and score steps, then ranked by `order`.
    """
    by_size: dict[int, list[np.ndarray]] = {}
    for idx in steps["keep"].kept():
        arr = np.asarray(idx)
        if arr.ndim != 2:
            raise ValueError(
                f"the keep step {describe(steps['keep'])} kept an array of shape {arr.shape}, "
                "not (m, k)"
            )
        if len(arr):
            by_size.setdefault(arr.shape[1], []).append(arr)
    idx_all: list[tuple[int, ...]] = []
    k_all: list[int] = []
    score_all: list[np.ndarray] = []
    rss_all: list[np.ndarray] = []
    for ctx in contexts:
        if ctx.k not in by_size:
            continue
        rows = _check_idx(steps["enumerate"], np.concatenate(by_size[ctx.k]), ctx)
        rows = readonly(np.unique(rows, axis=0))
        batch = _fitted(steps, Batch(idx=rows, k=ctx.k), ctx)
        idx_all += [tuple(int(j) for j in r) for r in batch.idx]
        k_all += [ctx.k] * len(batch.idx)
        score_all.append(batch.score)
        rss_all.append(batch.rss)
    score = np.concatenate(score_all) if score_all else np.empty(0)
    rss = np.concatenate(rss_all) if rss_all else np.empty(0)
    ranked = order(score, k_all, idx_all)
    names = contexts[0].names if contexts else ()
    scale = float(contexts[0].moments.scale[-1]) ** 2 if contexts else 1.0
    return Ranking(
        idx=tuple(idx_all[i] for i in ranked),
        terms=tuple(tuple(names[j] for j in idx_all[i]) for i in ranked),
        k=readonly(np.array([k_all[i] for i in ranked], dtype=np.intp)),
        score=readonly(score[ranked]),
        rss=readonly(rss[ranked] * scale),
        counts=counts,
    )


# --- choosing an engine --------------------------------------------------------------------


def resolve(engine: Any = "naive", *, custom: Sequence[Any] = ()) -> NaiveEngine:
    """The engine a search asks for: ``"naive"``, ``"compiled"`` or an engine (design §12).

    The compiled engine is 0.3's (design §6.2), so ``"compiled"`` is an error in 0.1,
    and with a custom step (a rule's ``ds.custom``, a custom engine step), the error
    names it: custom steps run in the naive engine only, never by a silent switch
    (design §6.3).
    """
    if isinstance(engine, NaiveEngine):
        return engine
    if not isinstance(engine, str):
        raise TypeError(f"engine is 'naive', 'compiled' or ds.engine.naive(...), not {engine!r}")
    if engine == "naive":
        return naive()
    if engine == "compiled":
        if custom:
            raise ValueError(
                f"the custom step {describe(custom[0])} runs in the naive engine only "
                "(design §6.3); use engine='naive'"
            )
        raise ValueError(
            "the compiled engine is planned for 0.3 (design §6.2) and is not in this "
            "version; use engine='naive'"
        )
    raise ValueError(f"engine is 'naive', 'compiled' or ds.engine.naive(...), not {engine!r}")
