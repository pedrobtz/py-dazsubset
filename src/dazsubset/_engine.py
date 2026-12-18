"""The NumPy engine: the five steps put together, the size refusal and the rescoring (design §6).

`numpy(...)` returns a `NumpyEngine`; calling it on `Moments` with rules (design
§7.2) runs, for each size, every batch through `enumerate`, the rules and `filter`,
`fit`, `score` and `keep`, counting what each rule rejects, then rescores
what the keep step held in one routine (`rescore`) and lets the keep step pick the
shortlist. The rescoring is what makes the result independent of the engine, the
batch size and the order of the batches: the kept subsets are refitted and rescored
in lexicographic order of their indices, sorted by score, and scores within a
relative `TIE` of the best of their group are ordered by size and then
lexicographic index.
"""

from __future__ import annotations

import copy
import numbers
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from dazsubset import _criteria, _rules
from dazsubset._criteria import Reference
from dazsubset._fit import readonly
from dazsubset._moments import Moments
from dazsubset._records import Unrepresentable, qualified, source_hash, state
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

if TYPE_CHECKING:
    from dazsubset._rules import Rule, RuleSet

__all__ = [
    "LIMIT",
    "TIE",
    "Attrition",
    "NumpyEngine",
    "Ranking",
    "Reference",
    "Run",
    "check_size",
    "check_sizes",
    "judge",
    "make_contexts",
    "numpy",
    "resolve",
]

LIMIT = 10**9
"""The NumPy engine refuses a search of more subsets than this without ``allow_large``
(design §6.4)."""

TIE = 1e-10
"""Two scores within this relative distance tie, and go by index (design §6)."""

BATCH = 500_000
"""The default number of subsets per batch (design §6.1: 10^5 to 10^6)."""

KINDS = ("enumerate", "filter", "fit", "score", "keep")


# --- the result ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Attrition:
    """What became of the subsets of one size (design §10.3): ``set.search.counts``.

    ``admitted == sum(rejected.values()) + collinear + scored``.

    Attributes
    ----------
    k : int
        The size: searched terms, the required ones not counted.
    admitted : int
        The subsets the structural rules admit (design §8.1), as enumerated.
    rejected : Mapping of str to int
        For each data rule, in the order they reject (``max_abs_corr``, each
        ``custom:<module>:<qualname>``, ``max_vif``, ``signs``), then ``filter`` for
        a custom filter step: the subsets it rejected first. Every rule in force has
        an entry, 0 included.
    collinear : int
        The subsets the pivot test refused (design §5.3), or a custom fit refused.
    scored : int
        The subsets fitted and scored.
    kept : int
        The subsets of this size in the shortlist.
    """

    k: int
    admitted: int
    rejected: Mapping[str, int]
    collinear: int
    scored: int
    kept: int

    def to_dict(self) -> dict[str, Any]:
        """The counts as JSON data."""
        return {
            "admitted": self.admitted,
            "rejected": dict(self.rejected),
            "collinear": self.collinear,
            "scored": self.scored,
            "kept": self.kept,
        }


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
    attrition : Mapping of int to Attrition
        For each size, what became of its subsets (design §10.3).
    aic, bic : numpy.ndarray
        Each subset's AIC and BIC from the rescoring's RSS, as statsmodels computes
        them (design §8.1), whatever the score step.
    family : numpy.ndarray of int or None
        Each subset's family, as the 1-based rank of the family's best member
        (`ds.steps.Families`, design §8.1); None from a keep step without families.
    n : int
        The rows of the sample the subsets were scored on.
    tau : Mapping of int to int
        For each size k, τ_k: the subsets of k searched terms the structural rules
        admit (design §8.1), EBIC's class size, recorded in the file with gamma and n.
    reference : tuple of Reference
        The reference rows (design §8.1), unranked: the constant and fixed terms,
        then, when the rules require terms, the fixed and required terms.
    """

    idx: tuple[tuple[int, ...], ...]
    terms: tuple[tuple[str, ...], ...]
    k: np.ndarray
    score: np.ndarray
    rss: np.ndarray
    counts: Mapping[int, int | None]
    attrition: Mapping[int, Attrition] = field(default_factory=lambda: MappingProxyType({}))
    aic: np.ndarray = field(default_factory=lambda: readonly(np.empty(0)))
    bic: np.ndarray = field(default_factory=lambda: readonly(np.empty(0)))
    family: np.ndarray | None = None
    n: int = 0
    tau: Mapping[int, int] = field(default_factory=lambda: MappingProxyType({}))
    reference: tuple[Reference, ...] = ()

    def __len__(self) -> int:
        return len(self.idx)

    def take(self, positions: Iterable[int]) -> Ranking:
        """The entries at these positions, in the order given.

        Parameters
        ----------
        positions : iterable of int
            0-based positions in this ranking.
        """
        pos = [int(i) for i in positions]
        return replace(
            self,
            idx=tuple(self.idx[i] for i in pos),
            terms=tuple(self.terms[i] for i in pos),
            k=readonly(self.k[pos].copy()),
            score=readonly(self.score[pos].copy()),
            rss=readonly(self.rss[pos].copy()),
            aic=readonly(self.aic[pos].copy()),
            bic=readonly(self.bic[pos].copy()),
            family=None if self.family is None else readonly(self.family[pos].copy()),
        )

    def by_size(self, k: int) -> Ranking:
        """The list for one size, in rank order.

        Parameters
        ----------
        k : int
            A size: searched terms, required ones not counted.
        """
        return self.take(np.flatnonzero(self.k == k))

    def leaders(self) -> Ranking:
        """The best member of each family, in rank order: the finalists (design §8.1).

        Raises
        ------
        ValueError
            A ranking without families: its keep step is not `ds.steps.Families`.
        """
        if self.family is None:
            raise ValueError("this ranking has no families: its keep step is not ds.steps.Families")
        _, first = np.unique(self.family, return_index=True)
        return self.take(np.sort(first))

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


def check_size(
    counts: Mapping[int, int | None], *, allow_large: bool, step: str = "the enumerate step"
) -> None:
    """Refuse a search above `LIMIT` subsets, or of a size not counted, unless `allow_large`.

    A count of None is a size the enumerate step cannot count (it has no
    ``count(ctx)``): its subsets could be any number, so it needs `allow_large` as a
    count above the limit does (design §6.4, D42).
    """
    unknown = [k for k, c in counts.items() if c is None]
    if unknown and not allow_large:
        raise ValueError(
            f"{step} cannot count the subsets of size {unknown[0]} (it has no count(ctx)), "
            f"so the NumPy engine's limit of {LIMIT:,} subsets cannot be checked (design "
            "§6.4): give the step a count(ctx), or pass allow_large=True"
        )
    known = [c for c in counts.values() if c is not None]
    total = sum(known)
    if total > LIMIT and not allow_large:
        raise ValueError(
            f"the search has {total:,} subsets, above the NumPy engine's limit of "
            f"{LIMIT:,} (design §6.4): declare fewer variants or a narrower lag window, "
            "or pass allow_large=True"
        )


# --- step records --------------------------------------------------------------------------


def _is_builtin(kind: str, step: Any) -> bool:
    return type(step) in BUILTIN[kind]


def record(kind: str, step: Any) -> dict[str, Any]:
    """The record of one step for ``set.search.steps`` (design §6.3)."""
    if _is_builtin(kind, step):
        return {"step": kind, "name": type(step).__name__, "params": step.to_dict()}
    name, target = qualified(step)
    out: dict[str, Any] = {"step": kind, "custom": name, "sha256": source_hash(target)}
    try:
        bound = state(step)
    except Unrepresentable as err:
        raise ValueError(f"the custom {kind} step's record is not JSON data: {err}") from None
    if bound is not None:
        out["state"] = bound
    to_dict = getattr(step, "to_dict", None)
    if callable(to_dict):
        out["params"] = to_dict()
    return out


def describe(step: Any) -> str:
    """A step's name for a message: its class for a built-in, ``module:qualname`` otherwise.

    A `ds.custom` rule is named by its function.
    """
    if isinstance(step, _rules.Custom):
        return step.name
    for kind in KINDS:
        if _is_builtin(kind, step):
            return f"{type(step).__name__}()"
    return qualified(step)[0]


# --- the engine ----------------------------------------------------------------------------


def check_sizes(mom: Moments, sizes: Sequence[int], ruleset: Any) -> None:
    """Refuse, before the first batch, the sizes no criterion can score, or no subset at all.

    A size whose models, required terms included, have as many coefficients as rows
    leaves no residual (`_criteria.parameters`), whatever the score, since its refit
    has none either; and sizes of which the structural rules admit no subset at all
    (a size above the terms left to choose from, say) leave nothing to search. Each
    is a `ValueError` before any size is enumerated (#52, D42). A range with some
    empty sizes runs: their attrition says ``admitted`` 0.
    """
    for k in sizes:
        _criteria.parameters(k + len(ruleset.required), mom)
    if not any(ruleset.count(k) for k in sizes):
        free = int(np.count_nonzero(ruleset.searchable))
        span = f"size {sizes[0]}" if len(sizes) == 1 else f"sizes {sizes[0]} to {sizes[-1]}"
        raise ValueError(
            f"the rules admit no subset of {span} (design §8.1), so there is nothing to "
            f"search: they leave {free} of the {mom.p} candidate terms to choose from"
        )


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


def numpy(
    *,
    enumerate_step: Callable[[Context], Iterable[np.ndarray]] | None = None,
    filter_step: Callable[[Batch, Context], np.ndarray] | None = None,
    fit_step: Callable[[Batch, Context], Fitted] | None = None,
    score_step: Callable[[Batch, Context], np.ndarray] | None = None,
    keep_step: Keep | None = None,
    batch: int = BATCH,
) -> NumpyEngine:
    """The NumPy engine, `ds.engine.numpy()`, from its five steps (design §6.1, §6.3).

    Parameters
    ----------
    enumerate_step, filter_step, fit_step, score_step, keep_step
        The steps, named by their kind (design §6.3, D41); each one not given is its default (`ds.steps.Combinations`,
        `Rules`, `OLS`, `EBIC`, `Families`), so ``numpy()`` is the reference engine. A
        step is a callable with its step's signature, or an instance of a subclass
        of its base class; a keep step is always a `ds.steps.Keep`.
    batch : int, default 500,000
        Subsets per batch. The result does not depend on it, and it is not recorded
        with the steps.

    Returns
    -------
    NumpyEngine
        Called as ``engine(mom, k, rules=None, top=50, variants=3, seed=0,
        allow_large=False)``.

    Raises
    ------
    TypeError
        A step that is not callable, a step of another kind (``score_step=ds.steps.OLS()``),
        a keep step that is not a `ds.steps.Keep`, or a batch that is not an integer.
    ValueError
        A batch below 1.
    """
    given = {
        "enumerate": enumerate_step,
        "filter": filter_step,
        "fit": fit_step,
        "score": score_step,
        "keep": keep_step,
    }
    steps = {kind: _check_step(kind, step) for kind, step in given.items()}
    return NumpyEngine(
        steps,
        _integer(batch, "batch is the number of subsets per batch:", 1),
        given=frozenset(kind for kind, step in given.items() if step is not None),
    )


@dataclass(frozen=True)
class Run:
    """What one search of the engine gives `ds.search` beyond the ranking (design §12).

    Attributes
    ----------
    ranking : Ranking
        The shortlist, rescored and ranked, as the engine's call returns it.
    complete : bool
        False when the search stopped early (Ctrl-C, design §12): the ranking holds
        what the batches searched before it kept.
    enumerated : int
        The subsets the enumerate step gave, over every size.
    total : int or None
        The subsets counted before the search, None where a size is not counted.
    rules : RuleSet
        The rules bound to the moments, as the steps read them.
    """

    ranking: Ranking
    complete: bool
    enumerated: int
    total: int | None
    rules: RuleSet


class NumpyEngine:
    """The NumPy engine: batches of subsets through five steps in NumPy (design §6.1, §6.3).

    Built by `numpy`, and called as ``engine(mom, k, *, rules=None, top=50,
    variants=3, seed=0, allow_large=False)`` to give a `Ranking`.

    Parameters
    ----------
    steps : dict
        The five steps by kind: ``enumerate``, ``filter``, ``fit``, ``score`` and
        ``keep``.
    batch : int
        Subsets per batch.
    given : frozenset of str
        The kinds of the steps given to `numpy`, rather than its defaults.
    """

    name = "numpy"

    def __init__(self, steps: dict[str, Any], batch: int, *, given: frozenset[str] = frozenset()):
        self._steps = steps
        self._batch = batch
        self._given = given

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
        steps = ", ".join(f"{kind}_step={describe(s)}" for kind, s in self._steps.items())
        return f"<NumpyEngine {steps}, batch={self._batch}>"

    def __call__(
        self,
        mom: Moments,
        k: int | tuple[int, int],
        *,
        rules: Sequence[Rule] | None = None,
        top: int = 50,
        variants: int = 3,
        seed: int = 0,
        allow_large: bool = False,
    ) -> Ranking:
        """Search the subsets of the sizes `k` of these moments under the rules.

        Parameters
        ----------
        mom : Moments
            The moments of the bound declaration (`ds.moments`).
        k : int or (int, int)
            The subset size, or the sizes lo to hi, both included; at least 1.
            Fixed terms and required terms are extra.
        rules : list of Rule, optional
            The rules of design §7.2 (`ds.require`, `ds.one_per_base`, ...). The
            declaration's signs hold whether or not rules are given.
        top : int, default 50
            ``ctx.top``: the families kept overall by `ds.steps.Families` (design
            §8.1), or the subsets of each size by `ds.steps.TopN`.
        variants : int, default 3
            ``ctx.variants``: the members `ds.steps.Families` keeps of each family.
        seed : int, default 0
            Seeds ``ctx.rng``.
        allow_large : bool, default False
            Search more than 1e9 subsets, or sizes the enumerate step cannot count
            (design §6.4, D42).

        Returns
        -------
        Ranking
            The shortlist, rescored and ranked, with the attrition counts.

        Raises
        ------
        RuleError
            Rules the candidates cannot hold (`ds.rules.ruleset`).
        ValueError
            Before the first batch (#52): without `allow_large`, more than 1e9
            subsets or a size the enumerate step cannot count; a size whose models,
            required terms included, have as many coefficients as rows; or sizes of
            which the structural rules admit no subset. During the search, a step
            that returns the wrong thing, named.
        TypeError
            `mom` that is not `ds.Moments`, a `k`, `top`, `variants`, `seed` or
            `allow_large` of the wrong type, or a step that returns the wrong type.
        """
        return self._run(
            mom,
            k,
            rules=rules,
            top=top,
            variants=variants,
            seed=seed,
            allow_large=allow_large,
        ).ranking

    def _run(
        self,
        mom: Moments,
        k: Any,
        *,
        rules: Any = None,
        top: int = 50,
        variants: int = 3,
        seed: int = 0,
        allow_large: bool = False,
        progress: Any = None,
        stop: Any = None,
    ) -> Run:
        """The search of `__call__`, with what `ds.search` adds (design §12).

        `progress`, when given, is called as ``progress(done, total)`` after each
        batch: the subsets enumerated so far over every size, and the count made
        before the search (None where a size is not counted). `stop`, when given, has
        ``requested`` and ``forced``: the search ends before the next batch once
        ``requested`` is true, and a `KeyboardInterrupt` raised by a batch ends it
        too, unless ``forced``; either way the ranking is what the batches searched
        before it kept, and ``complete`` is False. Without `stop`, a
        `KeyboardInterrupt` propagates.
        """
        if not isinstance(mom, Moments):
            raise TypeError(f"the engine searches ds.Moments (ds.moments(space, df)), not {mom!r}")
        sizes = _sizes(k)
        top = _integer(top, "top is", 1)
        variants = _integer(variants, "variants is", 1)
        seed = _integer(seed, "seed is", 0)
        if not isinstance(allow_large, bool):
            raise TypeError(f"allow_large is True or False, not {allow_large!r}")
        ruleset = _rules.ruleset(rules, mom, sizes)
        check_sizes(mom, sizes, ruleset)

        steps = dict(self._steps)
        steps["keep"] = copy.deepcopy(steps["keep"])  # each search starts afresh
        contexts = make_contexts(
            mom, sizes, ruleset, top=top, variants=variants, seed=seed, batch=self._batch
        )
        base = contexts[0]

        counts: dict[int, int | None] = {}
        count = getattr(steps["enumerate"], "count", None)
        for ctx in contexts:
            counts[ctx.k] = count(ctx) if callable(count) else None
        check_size(
            counts,
            allow_large=allow_large,
            step=f"the enumerate step {describe(steps['enumerate'])}",
        )
        known = list(counts.values())
        total = None if None in known else sum(c for c in known if c is not None)

        custom_filter = _custom_filter(steps)
        tallies = {ctx.k: _Tally(ruleset.labels, custom_filter=custom_filter) for ctx in contexts}
        done = 0
        complete = True
        try:
            for ctx in contexts:
                for idx in _batches(steps["enumerate"], ctx):
                    if stop is not None and stop.requested:
                        complete = False
                        break
                    # A batch is counted once it has been through every step, so an
                    # interrupted batch leaves the counts as they were.
                    tally = _Tally(ruleset.labels, custom_filter=custom_filter)
                    _search(steps, Batch(idx=idx, k=idx.shape[1]), ctx, tally)
                    tallies[ctx.k].merge(tally)
                    done += len(idx)
                    if progress is not None:
                        progress(done, total)
                if not complete:
                    break
        except KeyboardInterrupt:
            if stop is None or stop.forced:
                raise
            complete = False

        ranking = rescore(steps, contexts, MappingProxyType(counts))
        ranking = replace(
            ranking,
            n=mom.n,
            tau=MappingProxyType({ctx.k: ruleset.count(ctx.k) for ctx in contexts}),
            reference=_criteria.reference(mom, ruleset),
        )
        out = steps["keep"].shortlist(ranking, base)
        if not isinstance(out, Ranking):
            raise TypeError(
                f"the keep step {describe(steps['keep'])} gave a shortlist that is not a "
                f"Ranking: {out!r}"
            )
        kept = out.k.tolist()
        attrition = {k: t.result(k, kept.count(k)) for k, t in tallies.items()}
        return Run(
            ranking=replace(out, attrition=MappingProxyType(attrition)),
            complete=complete,
            enumerated=done,
            total=total,
            rules=ruleset,
        )

    def with_score(self, score: Callable[[Batch, Context], np.ndarray]) -> NumpyEngine:
        """The same engine with another score step (`ds.search`'s ``rank=``, design §12).

        Refused when the engine was given its own score step: the ranking is then
        given twice, and neither may silently replace the other.

        Parameters
        ----------
        score : Score or callable
            The score step, such as ``ds.ebic(gamma=0.5)`` or ``ds.bic()``.

        Raises
        ------
        ValueError
            An engine given its own score step: the ranking would be given twice.
        """
        if "score" in self._given:
            raise ValueError(
                f"the ranking is given twice: rank= and the engine's own score step "
                f"{describe(self._steps['score'])}; give one of them"
            )
        steps = {f"{kind}_step": s for kind, s in self._steps.items() if kind in self._given}
        return numpy(**steps, score_step=score, batch=self._batch)


def make_contexts(
    moments: Moments,
    sizes: Sequence[int],
    ruleset: Any,
    *,
    top: int,
    variants: int,
    seed: int,
    batch: int,
) -> list[Context]:
    """One `Context` per size, sharing one generator seeded with `seed` (design §6.3)."""
    base = Context(
        moments=moments,
        k=sizes[0],
        sizes=tuple(sizes),
        top=top,
        variants=variants,
        rng=np.random.default_rng(seed),
        batch=batch,
        rules=ruleset,
        sign=readonly(np.array(ruleset.sign, dtype=np.int8)),  # the signs in force (#46)
        **context_arrays(moments),
    )
    return [replace(base, k=size) for size in sizes]


def judge(steps: Mapping[str, Any], row: Sequence[int], ctx: Context) -> tuple[str | None, Batch]:
    """One subset through the rules, the filter, the fit and the score (`res.explain`).

    Returns the label of the first data rule, filter or fit that rejects it, in the
    order the attrition counts them (design §7.2), or None; and the batch of that one
    row as far as it went (scored when nothing rejects it). The structural rules are
    the caller's to check: the row must be admitted.
    """
    idx = readonly(np.array([list(row)], dtype=np.intp).reshape(1, len(row)))
    batch = Batch(idx=idx, k=len(row))
    code = int(ctx.rules.verdict(batch, ctx)[0])
    if code == _rules.COLLINEAR:
        return "collinear", batch
    if code > 0:
        return ctx.rules.labels[code - 1], batch
    if code != 0:
        raise ValueError("judge takes a subset the structural rules admit")
    step = steps["filter"]
    if not _is_builtin("filter", step) and not bool(_mask(step, batch, ctx)[0]):
        return "filter", batch
    out = _fitted(dict(steps), batch, ctx)
    if not len(out.idx):
        return "collinear", batch
    return None, out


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
    required = ctx.rules.required
    for idx in rows:
        arr = _check_idx("enumerate", step, idx, ctx, ctx.k)
        if required:
            # The required terms are in every model, and not in k (design §8.1).
            full = np.empty((len(arr), ctx.k + len(required)), dtype=np.intp)
            full[:, : ctx.k] = arr
            full[:, ctx.k :] = required
            arr = _check_idx("enumerate", step, full, ctx, ctx.k + len(required), required=True)
        yield arr


def _check_idx(
    kind: str, step: Any, idx: Any, ctx: Context, width: int, *, required: bool = False
) -> np.ndarray:
    """The rows a step gave, checked and sorted: `kind` names the step in the errors.

    Each row is `width` wide, required terms included, in range 0 to p - 1 and holds
    no term twice; the enumerate step's rows, and the keep step's kept ones (#51).
    """
    arr = np.asarray(idx)
    name = f"the {kind} step {describe(step)}"
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"{name} gave an array of shape {arr.shape}, not (B, {width})")
    if arr.size and (arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer)):
        raise TypeError(f"{name} gave {arr.dtype} values, not integer positions")
    arr = np.sort(arr.astype(np.intp, copy=False), axis=1)
    if arr.size:
        bad = arr[(arr[:, 0] < 0) | (arr[:, -1] >= ctx.p)]
        if bad.size:
            j = int(bad[0][0] if bad[0][0] < 0 else bad[0][-1])
            raise ValueError(f"{name} gave position {j}, not a candidate's, 0 to {ctx.p - 1}")
        if width > 1:  # the row's width, required terms included (#51)
            rows = np.flatnonzero((arr[:, 1:] == arr[:, :-1]).any(axis=1))
            if rows.size:
                also = " (with the required terms, which the engine adds)" if required else ""
                raise ValueError(
                    f"{name} gave a subset holding a term twice{also}: {arr[rows[0]].tolist()}"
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


def _custom_filter(steps: dict[str, Any]) -> bool:
    return not _is_builtin("filter", steps["filter"])


class _Tally:
    """The attrition counts of one size, added up batch by batch."""

    def __init__(self, labels: Sequence[str], *, custom_filter: bool):
        self.labels = tuple(labels)
        self.admitted = 0
        self.rejected = dict.fromkeys(self.labels, 0)
        if custom_filter:
            self.rejected["filter"] = 0
        self.collinear = 0
        self.scored = 0

    def merge(self, other: _Tally) -> None:
        """Add another tally's counts, of the same labels, to this one."""
        self.admitted += other.admitted
        for label, n in other.rejected.items():
            self.rejected[label] += n
        self.collinear += other.collinear
        self.scored += other.scored

    def add(self, codes: np.ndarray) -> None:
        self.admitted += int((codes != _rules.NOT_ADMITTED).sum())
        self.collinear += int((codes == _rules.COLLINEAR).sum())
        if self.labels:
            hits = np.bincount(codes[codes > 0], minlength=len(self.labels) + 1)
            for i, label in enumerate(self.labels):
                self.rejected[label] += int(hits[i + 1])

    def result(self, k: int, kept: int) -> Attrition:
        return Attrition(
            k=k,
            admitted=self.admitted,
            rejected=MappingProxyType(dict(self.rejected)),
            collinear=self.collinear,
            scored=self.scored,
            kept=kept,
        )


def _mask(step: Any, batch: Batch, ctx: Context) -> np.ndarray:
    mask = np.asarray(step(batch, ctx))
    if mask.shape != (len(batch.idx),):
        raise ValueError(
            f"the filter step {describe(step)} gave a mask of shape {mask.shape}, "
            f"not {(len(batch.idx),)}"
        )
    if mask.dtype != bool:
        raise TypeError(f"the filter step {describe(step)} gives a boolean mask, not {mask.dtype}")
    return mask


def _search(steps: dict[str, Any], batch: Batch, ctx: Context, tally: _Tally) -> None:
    """One batch through the rules, the filter, the fit, the score and the keep step."""
    if not len(batch.idx):
        return
    codes = ctx.rules.verdict(batch, ctx)
    tally.add(codes)
    mask = codes == 0
    step = steps["filter"]
    if not _is_builtin("filter", step) and mask.any():
        # A custom filter runs after the rules, on what they admit (design §6.3).
        where = np.flatnonzero(mask)
        inner = _mask(step, replace(batch, idx=readonly(batch.idx[where])), ctx)
        tally.rejected["filter"] += int((~inner).sum())
        mask[where[~inner]] = False
    batch = replace(batch, idx=readonly(batch.idx[mask]), mask=readonly(mask))
    if not len(batch.idx):
        return
    before = len(batch.idx)
    batch = _fitted(steps, batch, ctx)
    tally.collinear += before - len(batch.idx)
    tally.scored += len(batch.idx)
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
    engine's own fit and score steps, then ranked by `order`. A kept row holds the
    required terms; its size is the searched terms' (design §8.1). `contexts` holds
    one per size, so one at least.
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
        width = ctx.k + len(ctx.rules.required)
        if width not in by_size:
            continue
        rows = _check_idx("keep", steps["keep"], np.concatenate(by_size[width]), ctx, width)
        rows = readonly(np.unique(rows, axis=0))
        batch = _fitted(steps, Batch(idx=rows, k=width), ctx)
        idx_all += [tuple(int(j) for j in r) for r in batch.idx]
        k_all += [ctx.k] * len(batch.idx)
        score_all.append(batch.score)
        rss_all.append(batch.rss)
    score = np.concatenate(score_all) if score_all else np.empty(0)
    rss = np.concatenate(rss_all) if rss_all else np.empty(0)
    width = np.array([len(i) for i in idx_all], dtype=np.intp)
    ranked = order(score, k_all, idx_all)
    first = contexts[0]  # a search has one size at least (#58)
    names = first.names
    rss = rss[ranked] * float(first.moments.scale[-1]) ** 2
    K = width[ranked] + 1 + first.moments.f
    with np.errstate(divide="ignore", invalid="ignore"):
        aic, bic = _criteria.aic(rss, first.n, K), _criteria.bic(rss, first.n, K)
    return Ranking(
        idx=tuple(idx_all[i] for i in ranked),
        terms=tuple(tuple(names[j] for j in idx_all[i]) for i in ranked),
        k=readonly(np.array([k_all[i] for i in ranked], dtype=np.intp)),
        score=readonly(score[ranked]),
        rss=readonly(rss),
        counts=counts,
        aic=readonly(np.asarray(aic, dtype=float)),
        bic=readonly(np.asarray(bic, dtype=float)),
    )


# --- choosing an engine --------------------------------------------------------------------


def resolve(engine: Any = "numpy", *, custom: Sequence[Any] = ()) -> NumpyEngine:
    """The engine a search asks for: ``"numpy"``, ``"compiled"`` or an engine (design §12).

    The compiled engine is 0.3's (design §6.2), so ``"compiled"`` is a
    `NotImplementedError` in 0.1 (D44); with a custom step (a rule's ``ds.custom``, a
    custom engine step), it is a `ValueError` naming the step: custom steps run in the
    NumPy engine only, never by a silent switch (design §6.3).
    """
    if isinstance(engine, NumpyEngine):
        return engine
    if not isinstance(engine, str):
        raise TypeError(f"engine is 'numpy', 'compiled' or ds.engine.numpy(...), not {engine!r}")
    if engine == "numpy":
        return numpy()
    if engine == "compiled":
        if custom:
            raise ValueError(
                f"the custom step {describe(custom[0])} runs in the NumPy engine only "
                "(design §6.3); use engine='numpy'"
            )
        raise NotImplementedError(
            "the compiled engine is planned for 0.3 (design §6.2) and is not in this "
            "version; use engine='numpy'"
        )
    raise ValueError(f"engine is 'numpy', 'compiled' or ds.engine.numpy(...), not {engine!r}")
