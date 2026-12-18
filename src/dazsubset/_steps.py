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
- `EBIC`: statsmodels' BIC plus ``2 gamma log τ_k`` (design §8.1, D24), gamma = 0.5; `BIC` is
  gamma = 0, and `RSS` a score comparable within one size only.
- `Families`: the best `variants` subsets of each of the best `top` families, a
  family being the set of series of a model's terms (design §8.1); `TopN` keeps the
  best `ctx.top` subsets of each size instead.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from dazsubset import _criteria
from dazsubset._fit import ols, readonly

if TYPE_CHECKING:
    from dazsubset._engine import Ranking
    from dazsubset._moments import Moments
    from dazsubset._rules import RuleSet
    from dazsubset._space import Term

__all__ = [
    "BIC",
    "EBIC",
    "OLS",
    "RSS",
    "Batch",
    "Combinations",
    "Context",
    "Enumerate",
    "Families",
    "Filter",
    "Fit",
    "Fitted",
    "Keep",
    "Rules",
    "Score",
    "Step",
    "TopN",
    "bic",
    "count_subsets",
    "ebic",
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
        The search's ``top``: the families it keeps overall (`Families`, design
        §8.1), or the subsets of each size (`TopN`).
    variants : int
        The search's ``variants``: the members `Families` keeps of each family.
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
        Shape (p,): the expected sign of each term in force, -1, 0 or 1: its
        series' declared sign, overridden by `ds.sign` rules, and 0 for an excluded
        term (``ctx.rules.sign``, #46).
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
    variants: int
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
        """How many subsets of size ``ctx.k`` it yields, without yielding them; None if unknown.

        The engine refuses a size it cannot count unless ``allow_large=True``, as it
        refuses one above its limit (design §6.4, D42).

        Parameters
        ----------
        ctx : Context
            The size's context: ``ctx.k`` and ``ctx.rules``.
        """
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
        """The final list from the rescored, ranked one; by default all of it.

        Parameters
        ----------
        ranking : ds.engine.Ranking
            The kept subsets of every size, rescored and ranked best first.
        ctx : Context
            The context of the search's first size; ``ctx.top``, ``ctx.variants``
            and ``ctx.sizes`` are the search's.
        """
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
        """The number of subsets of size ``ctx.k`` it yields, from the series' sizes.

        Parameters
        ----------
        ctx : Context
            The size's context: ``ctx.k`` and ``ctx.rules``.
        """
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
    """The RSS on the standardised scale: comparable within one size only."""

    def __call__(self, batch: Batch, ctx: Context) -> np.ndarray:
        return batch.rss


class BIC(Score):
    """statsmodels' BIC of each subset's OLS fit (design §8.1): EBIC with gamma = 0.

    ``-2 llf + K log n`` with statsmodels' Gaussian log-likelihood of the RSS on the
    caller's scale, K = the terms (the required ones included) + 1 + the fixed
    terms, so the score is the number the refit's ``summary()`` shows.

    Raises
    ------
    ValueError
        A size that leaves no residual: K of at least n.
    """

    def __call__(self, batch: Batch, ctx: Context) -> np.ndarray:
        K = _criteria.parameters(batch.k, ctx.moments)
        rss = np.asarray(batch.rss, dtype=float) * float(ctx.moments.scale[-1]) ** 2
        return _criteria.bic(rss, ctx.n, K)


class EBIC(Score):
    """The extended BIC (design §8.1, D24): statsmodels' BIC + ``2 gamma log τ_k``.

    τ_k is the number of subsets of ``ctx.k`` searched terms the structural rules
    admit (``ctx.rules.count``), the size of the class searched (Chen and Chen,
    2008); fixed and required terms are not chosen, so they are not in k. gamma changes
    only comparisons across sizes; gamma = 0 is `BIC`.

    Parameters
    ----------
    gamma : float, default 0.5
        A finite number of at least 0.
    """

    def __init__(self, gamma: float = 0.5):
        self.gamma = _criteria.gamma(gamma)

    def __call__(self, batch: Batch, ctx: Context) -> np.ndarray:
        tau = ctx.rules.count(ctx.k)
        return BIC()(batch, ctx) + 2.0 * self.gamma * math.log(tau)


def bic() -> BIC:
    """The BIC score step, as statsmodels computes it (design §8.1)."""
    return BIC()


def ebic(gamma: float = 0.5) -> EBIC:
    """The EBIC score step (design §8.1, D24): BIC + ``2 gamma log τ_k``; gamma = 0 is BIC.

    Parameters
    ----------
    gamma : float, default 0.5
        A finite number of at least 0: fixed and settable, not a plug-in from p and n.

    Raises
    ------
    TypeError
        A gamma that is not a real number.
    ValueError
        A gamma below 0, infinite or NaN.
    """
    return EBIC(gamma)


def _reach(score: Any) -> Any:
    """How far past a score a later one may still tie with it, and more (design §6).

    The tie rule groups scores within a relative ``TIE`` of their group's best, and
    within a group the order is by size and index, not by score; so a keep step that
    holds its best m by score also holds every score within twice that of the m-th,
    or a group wider than its margin could lose the subset the rule puts first.
    """
    from dazsubset._engine import TIE  # read at call time, as the rescoring does

    return score + 2.0 * TIE * np.abs(score)


def _best(idx: np.ndarray, score: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """The best `cap` distinct rows by score, then lexicographic index, and their ties.

    A total order, so what is held does not depend on the batching; every row within
    `_reach` of the cap-th score is held too.
    """
    while True:
        if len(score) > cap:
            sel = score <= _reach(np.partition(score, cap - 1)[cap - 1])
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
    if len(order) > cap:
        order = order[cand_score[order] <= _reach(cand_score[order[cap - 1]])]
    return cand_idx[order], cand_score[order]


class TopN(Keep):
    """The best ``ctx.top`` subsets of each size, families aside (the Stage 3 default).

    While the search runs it holds twice ``ctx.top`` of each size, the best by score
    and then by lexicographic index, and any that may tie with the last of them
    (`_reach`), so the result does not depend on how subsets are batched; the
    shortlist is the first ``ctx.top`` of each size in the rescored list.
    """

    def __init__(self):
        self._store: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, batch: Batch, ctx: Context) -> None:
        cap = 2 * ctx.top
        idx, score = batch.idx, np.asarray(batch.score, dtype=float)
        held = self._store.get(batch.k)
        if held is not None:
            if len(held[1]) >= cap:
                sel = score <= _reach(held[1][cap - 1])
                if not sel.any():
                    return
                idx, score = idx[sel], score[sel]
            idx = np.concatenate([held[0], idx])
            score = np.concatenate([held[1], score])
        self._store[batch.k] = _best(idx, score, cap)

    def kept(self) -> list[np.ndarray]:
        """The subsets held: the best ``2 * ctx.top`` of each size, and their ties."""
        return [held[0] for held in self._store.values()]

    def shortlist(self, ranking: Ranking, ctx: Context) -> Ranking:
        """The first ``ctx.top`` of each size, in rank order.

        Parameters
        ----------
        ranking : ds.engine.Ranking
            The kept subsets of every size, rescored and ranked best first.
        ctx : Context
            The context of the search's first size; ``ctx.top``, ``ctx.variants``
            and ``ctx.sizes`` are the search's.
        """
        seen: dict[int, int] = {}
        keep = []
        for i, k in enumerate(ranking.k.tolist()):
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= ctx.top:
                keep.append(i)
        return ranking.take(keep)


def _positive(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{what} is an integer, at least 1, not {value!r}")
    if value < 1:
        raise ValueError(f"{what} is an integer, at least 1, not {value!r}")
    return int(value)


def _family_keys(base: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Each row's family, the set of its terms' series, as bits in words of 64: (B, W)."""
    words = max(1, (int(base.max()) + 64) // 64) if len(base) else 1
    if words == 1:
        bits = np.left_shift(np.uint64(1), base[idx].astype(np.uint64))
        return np.bitwise_or.reduce(bits, axis=1, initial=np.uint64(0)).reshape(-1, 1)
    keys = np.zeros((len(idx), words), dtype=np.uint64)
    b = base[idx]  # no row: an empty (0, k), and the loop sets nothing (#58)
    rows = np.arange(len(idx))
    for j in range(idx.shape[1]):
        keys[rows, b[:, j] // 64] |= np.left_shift(np.uint64(1), (b[:, j] % 64).astype(np.uint64))
    return keys


class Families(Keep):
    """The best `variants` subsets of each of the best `top` families (design §8.1, D10).

    A model's family is its set of series: the series of all its terms, the required
    ones included, whatever its size. Families are ranked by their best member, and
    `top` counts families overall, across sizes, in the ranking criterion; so the
    shortlist holds alternatives, not one model in many lags.

    While the search runs it holds, for every family it has seen, its best
    ``2 * variants`` subsets by score, then size, then lexicographic index (a total
    order), and any that may tie with the last of them (design §6), so what it holds
    depends neither on the batch size nor on the order of the enumeration. It hands
    back for rescoring the members it holds of its best ``2 * top`` families (and of
    any whose best may tie with theirs), and the shortlist is, in rank order, the
    first `variants` members of each of the first `top` families of the rescored
    list. Its memory grows with the number of families seen, sets of series, not of
    subsets.

    Parameters
    ----------
    top : int, optional
        The families kept; by default the search's ``top`` (``ctx.top``).
    variants : int, optional
        The members kept of each family; by default the search's ``variants``
        (``ctx.variants``).
    """

    def __init__(self, top: int | None = None, variants: int | None = None):
        self.top = None if top is None else _positive(top, "top")
        self.variants = None if variants is None else _positive(variants, "variants")
        self._ids: dict[bytes, int] = {}
        self._limits: tuple[int, int] | None = None
        self._fam = np.zeros(0, dtype=np.intp)
        self._score = np.zeros(0)
        self._width = np.zeros(0, dtype=np.intp)
        self._idx = np.zeros((0, 0), dtype=np.intp)
        self._threshold = np.zeros(0)

    def limits(self, ctx: Context) -> tuple[int, int]:
        """The families and the members of each kept: the step's own, or the search's.

        Parameters
        ----------
        ctx : Context
            The size's context: ``ctx.top`` and ``ctx.variants``.
        """
        return (self.top or ctx.top, self.variants or ctx.variants)

    def _family_ids(self, base: np.ndarray, idx: np.ndarray) -> np.ndarray:
        keys = _family_keys(base, idx)
        if keys.shape[1] == 1:
            uniq, inv = np.unique(keys[:, 0], return_inverse=True)
        else:
            uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        ids = np.empty(len(uniq), dtype=np.intp)
        for i, key in enumerate(uniq):
            ids[i] = self._ids.setdefault(np.ascontiguousarray(key).tobytes(), len(self._ids))
        if len(self._ids) > len(self._threshold):
            more = np.full(len(self._ids) - len(self._threshold), np.inf)
            self._threshold = np.concatenate([self._threshold, more])
        return ids[np.asarray(inv).reshape(-1)]

    def __call__(self, batch: Batch, ctx: Context) -> None:
        self._limits = self.limits(ctx)
        cap = 2 * self._limits[1]
        width = max(ctx.sizes) + len(ctx.rules.required)
        if self._idx.shape[1] != width:
            self._idx = np.zeros((0, width), dtype=np.intp)
        idx, score = batch.idx, np.asarray(batch.score, dtype=float)
        fam = self._family_ids(ctx.base, idx)
        # A subset worse than the cap-th its family holds can never be kept.
        live = score <= self._threshold[fam]
        if not live.any():
            return
        fam, score, idx = fam[live], score[live], idx[live]
        # Within the batch, a subset worse than the cap-th of its family by score alone
        # can never be kept either; ties at the cap stay for the full order below.
        by = np.argsort(score)
        by = by[np.argsort(fam[by], kind="stable")]  # by family, then score
        f, sc = fam[by], score[by]
        start = np.concatenate([[True], f[1:] != f[:-1]])
        rank = np.arange(len(f)) - np.maximum.accumulate(np.where(start, np.arange(len(f)), 0))
        if (rank >= cap).any():
            bound = np.full(len(self._threshold), np.inf)
            at = rank == cap - 1
            bound[f[at]] = _reach(sc[at])
            live = score <= bound[fam]
            fam, score, idx = fam[live], score[live], idx[live]
        padded = np.full((len(idx), width), -1, dtype=np.intp)
        padded[:, : idx.shape[1]] = idx
        touched = np.isin(self._fam, np.unique(fam))
        F = np.concatenate([self._fam[touched], fam])
        S = np.concatenate([self._score[touched], score])
        W = np.concatenate([self._width[touched], np.full(len(fam), idx.shape[1])])
        P = np.concatenate([self._idx[touched], padded])
        order = np.lexsort((*(P[:, j] for j in reversed(range(width))), W, S, F))
        F, S, W, P = F[order], S[order], W[order], P[order]
        start = np.concatenate([[True], F[1:] != F[:-1]])
        rank = np.arange(len(F)) - np.maximum.accumulate(np.where(start, np.arange(len(F)), 0))
        full = rank == cap - 1
        bound = np.full(len(self._threshold), np.inf)
        bound[F[full]] = _reach(S[full])
        sel = (rank < cap) | (bound[F] >= S)  # and what may tie with the cap-th
        self._threshold[F[full]] = bound[F[full]]
        rest = ~touched
        self._fam = np.concatenate([self._fam[rest], F[sel]])
        self._score = np.concatenate([self._score[rest], S[sel]])
        self._width = np.concatenate([self._width[rest], W[sel]])
        self._idx = np.concatenate([self._idx[rest], P[sel]])

    def kept(self) -> list[np.ndarray]:
        """The members held: those of the best ``2 * top`` families, and their ties."""
        if not len(self._fam) or self._limits is None:
            return []
        top = self._limits[0]
        width = self._idx.shape[1]
        cols = [self._idx[:, j] for j in reversed(range(width))]
        order = np.lexsort((*cols, self._width, self._score, self._fam))
        fam = self._fam[order]
        first = order[np.concatenate([[True], fam[1:] != fam[:-1]])]
        cols = [self._idx[first, j] for j in reversed(range(width))]
        best = first[np.lexsort((*cols, self._width[first], self._score[first]))]
        if len(best) > 2 * top:  # the best 2 * top families, and any that may tie
            best = best[self._score[best] <= _reach(self._score[best[2 * top - 1]])]
        chosen = np.isin(self._fam, self._fam[best])
        return [
            self._idx[chosen & (self._width == w)][:, :w]
            for w in np.unique(self._width[chosen]).tolist()
        ]

    def shortlist(self, ranking: Ranking, ctx: Context) -> Ranking:
        """The first `variants` members of each of the first `top` families, in rank order.

        Parameters
        ----------
        ranking : ds.engine.Ranking
            The kept subsets of every size, rescored and ranked best first.
        ctx : Context
            The context of the search's first size; ``ctx.top``, ``ctx.variants``
            and ``ctx.sizes`` are the search's.
        """
        top, variants = self.limits(ctx)
        base = ctx.base
        labels: dict[frozenset[int], int] = {}
        members: dict[frozenset[int], int] = {}
        keep, family = [], []
        for i, row in enumerate(ranking.idx):
            key = frozenset(base[list(row)].tolist())
            label = labels.setdefault(key, len(labels) + 1)
            members[key] = members.get(key, 0) + 1
            if label <= top and members[key] <= variants:
                keep.append(i)
                family.append(label)
        out = ranking.take(keep)
        return replace(out, family=readonly(np.array(family, dtype=np.intp)))


BUILTIN: dict[str, tuple[type, ...]] = {
    "enumerate": (Combinations,),
    "filter": (Rules,),
    "fit": (OLS,),
    "score": (EBIC, BIC, RSS),
    "keep": (Families, TopN),
}
"""The package's own steps: recorded by name and parameters, replayable."""

DEFAULTS: dict[str, type] = {
    "enumerate": Combinations,
    "filter": Rules,
    "fit": OLS,
    "score": EBIC,
    "keep": Families,
}


def context_arrays(moments: Moments) -> dict[str, Any]:
    """The candidate metadata of `Context` as read-only arrays (design §6.3).

    ``sign`` is not here: it is the rules' (``RuleSet.sign``, #46).
    """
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
        "tags": MappingProxyType(tags),
    }
