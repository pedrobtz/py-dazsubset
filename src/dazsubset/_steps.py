"""The five replaceable steps of the naive engine, and what they pass each other (design §6.3).

Each batch of subsets goes through `enumerate`, `filter`, `fit`, `score` and `keep`.
A step is any callable with its step's signature; a plain function is the short form,
and subclassing the step's base class (`Enumerate`, `Filter`, `Fit`, `Score`, `Keep`)
adds parameters, a name and `to_dict()`. A keep step holds state, so it is always a
`Keep`: the engine reads back what it kept (`kept`) and lets it pick the shortlist
from the rescored list (`shortlist`).

The defaults put together are the reference engine of design §6.1:

- `Combinations`: every subset of size k the structural rules admit (design §6.4,
  §7.2), base first, indices built in NumPy.
- `Rules`: the rules of design §7.2 (``ctx.rules``) as a filter.
- `OLS`: the fit from the moments, through the batched Cholesky with the pivot test
  (design §5.3); a collinear subset is refused, its RSS NaN.
- `RSS`: the provisional score, comparable within one size only; Stage 5 brings the
  criteria (BIC, EBIC).
- `TopN`: the best `ctx.top` subsets of each size; Stage 5 brings families.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from dazsubset._fit import ols, readonly

if TYPE_CHECKING:
    from dazsubset._engine import Ranking
    from dazsubset._moments import Moments
    from dazsubset._rules import RuleSet
    from dazsubset._space import Term

__all__ = [
    "OLS",
    "RSS",
    "Batch",
    "Combinations",
    "Context",
    "Enumerate",
    "Filter",
    "Fit",
    "Fitted",
    "Keep",
    "Rules",
    "Score",
    "Step",
    "TopN",
    "count_subsets",
]


# --- what the steps see and return ---------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Context:
    """What every step of one search reads (design §6.3): read-only.

    Attributes
    ----------
    moments : Moments
        The moments the search runs on; `G`, `c`, `s`, `n`, `p`, `tol`, `blocks`,
        `terms` and `names` are read through to it.
    k : int
        The subset size of the batches in hand: the searched terms, not counting the
        required ones (design §8.1), which every row of a batch also holds.
    sizes : tuple of int
        Every size the search covers, in the order it covers them.
    top : int
        The number of subsets the search keeps of each size (`TopN`).
    rng : numpy.random.Generator
        Seeded from the search's seed; the only source of randomness a step may use,
        so a search reruns from its seed. One generator serves every size, in order.
    batch : int
        The number of subsets per batch `Combinations` yields.
    series : numpy.ndarray of str
        Shape (p,): the series of each candidate term.
    base : numpy.ndarray of int
        Shape (p,): the position of each term's series among the series, which are in
        name order.
    lag : numpy.ndarray of int
        Shape (p,): each term's lag.
    chain : numpy.ndarray of str
        Shape (p,): each term's chain in `dazmodel`'s text form (empty for none).
    sign : numpy.ndarray of int
        Shape (p,): the expected sign of each term's series, -1, 0 or 1.
    tags : Mapping of str to numpy.ndarray of bool
        For each tag, which terms carry it, shape (p,).
    rules : RuleSet
        The search's rules bound to its terms (design §7.2): the required and
        excluded terms, the terms the enumeration chooses from (`searchable`), the
        signs in force, `admits`, `count` and `verdict`.
    """

    moments: Moments
    k: int
    sizes: tuple[int, ...]
    top: int
    rng: np.random.Generator
    batch: int
    series: np.ndarray
    base: np.ndarray
    lag: np.ndarray
    chain: np.ndarray
    sign: np.ndarray
    tags: Mapping[str, np.ndarray]
    rules: RuleSet

    @property
    def G(self) -> np.ndarray:
        """The centred cross-products of the standardised candidates, fixed terms partialled out."""
        return self.moments.G

    @property
    def c(self) -> np.ndarray:
        """Their cross-products with the standardised target."""
        return self.moments.c

    @property
    def s(self) -> float:
        """The target's centred sum of squares, fixed terms partialled out."""
        return self.moments.s

    @property
    def n(self) -> int:
        """The rows of the sample."""
        return self.moments.n

    @property
    def p(self) -> int:
        """The number of candidate terms."""
        return self.moments.p

    @property
    def tol(self) -> float:
        """The pivot tolerance of the moments (design §5.3)."""
        return self.moments.tol

    @property
    def blocks(self) -> np.ndarray:
        """The blocks of the sample in use: its periods, by position (design §5.1)."""
        return self.moments.blocks

    @property
    def terms(self) -> tuple[Term, ...]:
        """The candidate terms, by position."""
        return self.moments.terms

    @property
    def names(self) -> tuple[str, ...]:
        """The candidate terms' names, by position."""
        return tuple(t.name for t in self.moments.terms)


@dataclass(frozen=True, eq=False)
class Batch:
    """A batch of subsets of one size, and what the steps so far made of it (design §6.3).

    The engine fills the fields in order: `mask` after the filter, `beta`, `rss` and
    `ginv` after the fit, `score` after the score. Later steps see only the rows the
    filter admitted and the fit did not refuse; a field not yet filled is None. Every
    array is read-only.

    Attributes
    ----------
    idx : numpy.ndarray of int
        Shape (B, k): one subset per row, positions in `ctx.terms`, ascending, the
        required terms included.
    k : int
        The number of terms in each row: ``ctx.k`` plus the required terms.
    mask : numpy.ndarray of bool or None
        The filter's verdict on the rows the enumeration gave, before they were
        narrowed to the rows it admitted.
    beta : numpy.ndarray or None
        Shape (B, k): the coefficients, on the standardised scale of the moments.
    rss : numpy.ndarray or None
        Shape (B,): the residual sums of squares, on the same scale.
    ginv : numpy.ndarray or None
        Shape (B, k, k): ``G_SS⁻¹`` where the fit gave it.
    score : numpy.ndarray or None
        Shape (B,): lower is better.
    """

    idx: np.ndarray
    k: int
    mask: np.ndarray | None = None
    beta: np.ndarray | None = None
    rss: np.ndarray | None = None
    ginv: np.ndarray | None = None
    score: np.ndarray | None = None

    def __len__(self) -> int:
        return self.idx.shape[0]


@dataclass(frozen=True, eq=False)
class Fitted:
    """What a fit step returns (design §6.3): one row per subset of its batch.

    Attributes
    ----------
    beta : numpy.ndarray
        Shape (B, k): the coefficients, on the standardised scale of the moments.
    rss : numpy.ndarray
        Shape (B,): the residual sums of squares, on the same scale. NaN refuses the
        subset (a collinear one, design §5.3): no later step sees it.
    ginv : numpy.ndarray, optional
        Shape (B, k, k): ``G_SS⁻¹``, for steps that read it.
    """

    beta: Any
    rss: Any
    ginv: Any = None


# --- base classes --------------------------------------------------------------------------


class Step:
    """The base of the five steps' base classes: a name and `to_dict()`."""

    kind: str = ""

    @property
    def name(self) -> str:
        """The step's name: its class name."""
        return type(self).__name__

    def to_dict(self) -> dict[str, Any]:
        """The step's parameters, as recorded in ``set.search.steps``: its public attributes."""
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.to_dict().items())
        return f"{self.name}({params})"


class Enumerate(Step):
    """The enumerate step: ``step(ctx)`` yields index arrays of shape (B, ctx.k)."""

    kind = "enumerate"

    def __call__(self, ctx: Context) -> Iterator[np.ndarray]:
        raise NotImplementedError

    def count(self, ctx: Context) -> int | None:
        """How many subsets of size ``ctx.k`` it yields, without yielding them; None if unknown."""
        return None


class Filter(Step):
    """The filter step: ``step(batch, ctx)`` returns a boolean mask of shape (B,)."""

    kind = "filter"

    def __call__(self, batch: Batch, ctx: Context) -> np.ndarray:
        raise NotImplementedError


class Fit(Step):
    """The fit step: ``step(batch, ctx)`` returns a `Fitted`."""

    kind = "fit"

    def __call__(self, batch: Batch, ctx: Context) -> Fitted:
        raise NotImplementedError


class Score(Step):
    """The score step: ``step(batch, ctx)`` returns scores of shape (B,); lower is better."""

    kind = "score"

    def __call__(self, batch: Batch, ctx: Context) -> np.ndarray:
        raise NotImplementedError


class Keep(Step):
    """The keep step: ``step(batch, ctx)`` accumulates and returns nothing.

    The engine works on a copy made at the start of each search, so a keep step's
    state never carries from one search to the next. At the end it reads `kept()`,
    rescores those subsets in one routine (design §6) and hands the ranked list to
    `shortlist`.
    """

    kind = "keep"

    def __call__(self, batch: Batch, ctx: Context) -> None:
        raise NotImplementedError

    def kept(self) -> Sequence[np.ndarray]:
        """The subsets kept: index arrays of shape (m, k), any sizes, in any order."""
        raise NotImplementedError

    def shortlist(self, ranking: Ranking, ctx: Context) -> Ranking:
        """The final list from the rescored, ranked one; by default all of it."""
        return ranking


# --- the defaults --------------------------------------------------------------------------


def count_subsets(sizes: Sequence[int], k: int, *, one_per_base: bool) -> int:
    """The number of k-subsets of the terms of series of these sizes (design §6.4).

    Without `one_per_base`, C(p, k); with it, the k-th elementary symmetric sum of the
    sizes. Exact integers, from the series' sizes alone.
    """
    if not one_per_base:
        return math.comb(sum(sizes), k)
    e = [1] + [0] * k
    for v in sizes:
        for j in range(k, 0, -1):
            e[j] += e[j - 1] * v
    return e[k]


def _compositions(k: int, r: int) -> Iterator[tuple[int, ...]]:
    """The ways to write k as an ordered sum of r positive parts, lexicographic."""
    for cuts in itertools.combinations(range(1, k), r - 1):
        bounds = (0, *cuts, k)
        yield tuple(b - a for a, b in itertools.pairwise(bounds))


def _combinations(m: int, r: int, chunk: int) -> Iterator[np.ndarray]:
    """The r-subsets of range(m), lexicographic, in arrays of about `chunk` rows.

    The last two positions are built in NumPy for each prefix of the others.
    """
    if r > m:
        return
    if r == 1:
        for a in range(0, m, chunk):
            yield np.arange(a, min(a + chunk, m)).reshape(-1, 1)
        return
    i, j = np.triu_indices(m, 1)
    pairs = np.column_stack([i, j])
    # pairs whose first element is at least a start here (lexicographic order):
    first = np.concatenate([[0], np.cumsum(np.arange(m - 1, 0, -1))])
    pieces: list[np.ndarray] = []
    size = 0
    for prefix in itertools.combinations(range(m), r - 2):
        start = prefix[-1] + 1 if prefix else 0
        if start >= m - 1:
            continue
        tail = pairs[first[start] :]
        block = np.empty((len(tail), r), dtype=np.intp)
        block[:, : r - 2] = prefix
        block[:, r - 2 :] = tail
        pieces.append(block)
        size += len(block)
        if size >= chunk:
            yield np.concatenate(pieces)
            pieces, size = [], 0
    if pieces:
        yield np.concatenate(pieces)


class Combinations(Enumerate):
    """Every subset of size ``ctx.k`` the structural rules admit, base first (design §6.4, D18).

    It chooses from ``ctx.rules.searchable`` (not excluded, not required, and under
    `one_per_base` not of a series with a required term) and yields only the
    families of series the quotas and required series admit, so its count is the
    class of subsets searched (design §8.1). Families of series come first, then the
    variants inside each: for each number of series r, each way of spreading the k
    terms over r series, and each set of r series in name order, the combinations of
    their terms. The indices are built in NumPy and yielded in batches of
    ``ctx.batch`` rows, the last one shorter. The engine adds the required terms to
    each row.
    """

    def count(self, ctx: Context) -> int:
        """The number of subsets of size ``ctx.k`` it yields, from the series' sizes."""
        return ctx.rules.count(ctx.k)

    def __call__(self, ctx: Context) -> Iterator[np.ndarray]:
        k, batch = ctx.k, ctx.batch
        out = np.empty((batch, k), dtype=np.intp)
        fill = 0
        for rows in self._rows(ctx, k, batch):
            at = 0
            while at < len(rows):
                take = min(batch - fill, len(rows) - at)
                out[fill : fill + take] = rows[at : at + take]
                fill += take
                at += take
                if fill == batch:
                    yield out
                    out = np.empty((batch, k), dtype=np.intp)
                    fill = 0
        if fill:
            yield out[:fill]

    def _rows(self, ctx: Context, k: int, chunk: int) -> Iterator[np.ndarray]:
        """The subsets, family by family, in arrays of at most about `chunk` rows."""
        rules = ctx.rules
        base, searchable = ctx.base, rules.searchable
        bases = np.unique(base[searchable]) if len(base) else np.zeros(0, dtype=np.intp)
        m = len(bases)
        positions = [np.flatnonzero((base == b) & searchable) for b in bases]
        if not m:
            return
        # For c terms of a series: every c-combination of its terms, in one flat table,
        # with each series' first row and number of rows in it.
        tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def table(c: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if c not in tables:
                rows = [
                    np.array(list(itertools.combinations(p, c)), dtype=np.intp).reshape(-1, c)
                    for p in positions
                ]
                counts = np.array([len(r) for r in rows], dtype=np.int64)
                starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
                tables[c] = (np.concatenate(rows), starts, counts)
            return tables[c]

        parts = range(k, k + 1) if rules.one_per_base else range(1, k + 1)
        for r in parts:
            for comp in _compositions(k, r):
                flat = [table(c) for c in comp]
                for families in _combinations(m, r, max(1, chunk // 8)):
                    radix = np.stack([flat[i][2][families[:, i]] for i in range(r)], axis=1)
                    per = np.prod(radix, axis=1)
                    live = (per > 0) & rules.families(bases, families, comp)
                    if not live.all():
                        families, radix, per = families[live], radix[live], per[live]
                    if not len(per):
                        continue
                    ends = np.cumsum(per)
                    total = int(ends[-1])
                    for a in range(0, total, chunk):
                        g = np.arange(a, min(a + chunk, total), dtype=np.int64)
                        fam = np.searchsorted(ends, g, side="right")
                        local = g - (ends[fam] - per[fam])
                        cols = [None] * r
                        for i in reversed(range(r)):
                            q = radix[fam, i]
                            digit = local % q
                            local //= q
                            rows, starts, _ = flat[i]
                            cols[i] = rows[starts[families[fam, i]] + digit]
                        yield np.concatenate(cols, axis=1)


class Rules(Filter):
    """The rules of design §7.2 (``ctx.rules``) as a filter: True for a subset they all pass.

    The engine always applies the rules, through ``ctx.rules.verdict``, which also
    says which rule rejects each subset (the attrition counts, design §10.3); a
    custom filter step runs after them, on the subsets they admit, so it narrows the
    search and never switches a rule off.
    """

    def __call__(self, batch: Batch, ctx: Context) -> np.ndarray:
        return ctx.rules.verdict(batch, ctx) == 0


class OLS(Fit):
    """OLS from the moments (design §5.1), refusing a subset with a pivot below ``ctx.tol``.

    The batched Cholesky of `dazsubset._fit` with the pivot test of design §5.3; no
    ``G_SS⁻¹`` (`ginv` is None), which the ranking does not need.
    """

    def __call__(self, batch: Batch, ctx: Context) -> Fitted:
        std = ols(ctx.G, ctx.c, ctx.s, ctx.n, batch.idx, ctx.tol, ginv=False)
        return Fitted(beta=std.beta, rss=std.rss)


class RSS(Score):
    """The provisional score of Stage 3: the RSS, comparable within one size only."""

    def __call__(self, batch: Batch, ctx: Context) -> np.ndarray:
        return batch.rss


def _best(idx: np.ndarray, score: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """The best `cap` distinct rows, by score, then lexicographic index: a total order."""
    while True:
        if len(score) > cap:
            sel = score <= np.partition(score, cap - 1)[cap - 1]
            cand_idx, cand_score = idx[sel], score[sel]
        else:
            sel = None
            cand_idx, cand_score = idx, score
        _, first = np.unique(cand_idx, axis=0, return_index=True)
        if len(first) == len(cand_idx):
            break
        # A subset given twice: drop the repeats from the whole, then choose again.
        repeat = np.ones(len(cand_idx), dtype=bool)
        repeat[first] = False
        where = np.flatnonzero(sel) if sel is not None else np.arange(len(score))
        drop = np.zeros(len(score), dtype=bool)
        drop[where[repeat]] = True
        idx, score = idx[~drop], score[~drop]
    order = np.lexsort((*(cand_idx[:, j] for j in reversed(range(cand_idx.shape[1]))), cand_score))
    order = order[:cap]
    return cand_idx[order], cand_score[order]


class TopN(Keep):
    """The best ``ctx.top`` subsets of each size (Stage 5 brings families).

    While the search runs it holds twice ``ctx.top`` of each size, the best by score
    and then by lexicographic index, so the result does not depend on how subsets are
    batched; the shortlist is the first ``ctx.top`` of each size in the rescored list.
    """

    def __init__(self):
        self._store: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, batch: Batch, ctx: Context) -> None:
        cap = 2 * ctx.top
        idx, score = batch.idx, np.asarray(batch.score, dtype=float)
        held = self._store.get(batch.k)
        if held is not None:
            if len(held[1]) >= cap:
                sel = score <= held[1][-1]
                if not sel.any():
                    return
                idx, score = idx[sel], score[sel]
            idx = np.concatenate([held[0], idx])
            score = np.concatenate([held[1], score])
        self._store[batch.k] = _best(idx, score, cap)

    def kept(self) -> list[np.ndarray]:
        return [held[0] for held in self._store.values()]

    def shortlist(self, ranking: Ranking, ctx: Context) -> Ranking:
        seen: dict[int, int] = {}
        keep = []
        for i, k in enumerate(ranking.k.tolist()):
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= ctx.top:
                keep.append(i)
        return ranking.take(keep)


BUILTIN: dict[str, tuple[type, ...]] = {
    "enumerate": (Combinations,),
    "filter": (Rules,),
    "fit": (OLS,),
    "score": (RSS,),
    "keep": (TopN,),
}
"""The package's own steps: recorded by name and parameters, replayable."""

DEFAULTS: dict[str, type] = {
    "enumerate": Combinations,
    "filter": Rules,
    "fit": OLS,
    "score": RSS,
    "keep": TopN,
}


def context_arrays(moments: Moments) -> dict[str, Any]:
    """The candidate metadata of `Context` as read-only arrays (design §6.3)."""
    terms = moments.terms
    series = [t.series for t in terms]
    names = sorted(set(series))
    base = np.array([names.index(s) for s in series], dtype=np.intp)
    tags: dict[str, np.ndarray] = {}
    for tag in sorted({tag for t in terms for tag in t.tags}):
        tags[tag] = readonly(np.array([tag in t.tags for t in terms], dtype=bool))
    return {
        "series": readonly(np.array(series, dtype=str).reshape(len(terms))),
        "base": readonly(base),
        "lag": readonly(np.array([t.lag for t in terms], dtype=np.intp)),
        "chain": readonly(np.array([str(t.chain) for t in terms], dtype=str).reshape(len(terms))),
        "sign": readonly(np.array([t.sign for t in terms], dtype=np.int8)),
        "tags": MappingProxyType(tags),
    }
