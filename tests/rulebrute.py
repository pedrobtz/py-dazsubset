"""Brute-force oracles for the rules (design §7.2): plain Python over every subset.

The package scores subsets from moments and applies its rules as masks on batches;
these helpers decide each rule's verdict on one model at a time, from the model's
columns and its terms' metadata, without the package's rule code:

- `Space.of(mom)` reads what an oracle may know: the bound columns (`X`, `y`, `F`),
  each term's name, series, chain (text) and tags, the declaration's tags and
  signs. Rules are read as the JSON data their `to_dict()` gives.
- `admits(space, rules, model)` is the structural rules' predicate; `models(space,
  rules, k)` lists every model of k searched terms (the required terms added) that
  they admit, by brute force over `itertools.combinations`.
- `partial_corr(space)`: the candidates' correlations given the constant and the
  fixed terms, by residualising each column on ``[1, F]`` with `numpy.linalg.lstsq`
  and taking `numpy.corrcoef` of the residuals.
- `vifs(space, model)`: statsmodels' `variance_inflation_factor` of each term of
  the model in the design ``[1, F, X_model]``.
- `params(space, model)`: the model's coefficients from statsmodels OLS.
- `signs(space, rules)`: each term's expected sign, the declaration's with the
  ``sign`` rules over it, a chain's override winning over its series'.
- `pivots(space, model)` and `collinear(space, model)`: design §5.3's pivot test,
  ``1 - R²_j`` of each term on what is before it below 1e-8, by `numpy.linalg.lstsq`.
- `first_rejection(space, rules, model, ...)`: the first data rule the model fails,
  in the order design §10.3's counts use (``max_abs_corr``, the custom rules in
  the order given, collinear, ``max_vif``, ``signs``), or None.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property

import dazmodel as dm
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# statsmodels warns when the design it computes a VIF on is poorly conditioned; the
# generated spaces build such designs on purpose (correlated, persistent series).
POORLY_CONDITIONED = "The design matrix is poorly conditioned"


@dataclass
class Space:
    """What the oracles know about a bound space: columns and term metadata."""

    X: np.ndarray
    y: np.ndarray
    F: np.ndarray
    names: list[str]
    series: list[str]
    chain: list[str]
    tags: list[frozenset[str]]
    tag_series: dict[str, frozenset[str]]
    declared: list[int]

    @classmethod
    def of(cls, mom) -> Space:
        bound = mom.bound
        y = bound.y.to_numpy()
        return cls(
            X=bound.X.to_numpy(),
            y=y,
            F=bound.F.to_numpy().reshape(len(y), -1),
            names=[t.name for t in mom.terms],
            series=[t.series for t in mom.terms],
            chain=[str(t.chain) for t in mom.terms],
            tags=[frozenset(t.tags) for t in mom.terms],
            tag_series={k: frozenset(v) for k, v in bound.candidates.tags.items()},
            declared=[bound.candidates.signs.get(t.series, 0) for t in mom.terms],
        )

    @property
    def p(self) -> int:
        return len(self.names)

    @cached_property
    def corr(self) -> np.ndarray:
        return partial_corr(self)


# --- the structural rules ----------------------------------------------------------------


def _members(space: Space, rule: dict) -> set[int]:
    """The terms a quota counts."""
    group = space.tag_series[rule["tag"]] if "tag" in rule else set(rule["of"])
    return {j for j in range(space.p) if space.series[j] in group}


def _named(space: Space, name: str) -> set[int]:
    """The terms a require or exclude names: every term of a series, or the one term."""
    if name in space.series:
        return {j for j in range(space.p) if space.series[j] == name}
    return {space.names.index(name)}


def required(space: Space, rules: Sequence[dict]) -> tuple[int, ...]:
    """The required terms: the names of ``require`` rules that are terms, not series."""
    return tuple(
        sorted(
            space.names.index(r["name"])
            for r in rules
            if r["rule"] == "require" and r["name"] not in space.series
        )
    )


def admits(space: Space, rules: Sequence[dict], model: Sequence[int]) -> bool:
    """Whether the structural rules admit a model (its required terms in it)."""
    model = set(model)
    for r in rules:
        kind = r["rule"]
        if kind == "require" and not model & _named(space, r["name"]):
            return False
        if kind == "exclude" and model & _named(space, r["name"]):
            return False
        if kind == "one_per_base" and len({space.series[j] for j in model}) < len(model):
            return False
        if kind == "at_least" and len(model & _members(space, r)) < r["value"]:
            return False
        if kind == "at_most" and len(model & _members(space, r)) > r["value"]:
            return False
    return True


def models(space: Space, rules: Sequence[dict], k: int) -> list[tuple[int, ...]]:
    """Every model of k searched terms the structural rules admit, required terms added."""
    req = required(space, rules)
    return [
        m
        for m in itertools.combinations(range(space.p), k + len(req))
        if set(req) <= set(m) and admits(space, rules, m)
    ]


# --- the data rules ----------------------------------------------------------------------


def residuals(space: Space) -> np.ndarray:
    """Each candidate column less its least-squares fit on the constant and fixed terms."""
    n = len(space.y)
    Z = np.column_stack([np.ones(n), space.F])
    coef, *_ = np.linalg.lstsq(Z, space.X, rcond=None)
    return space.X - Z @ coef


def partial_corr(space: Space) -> np.ndarray:
    """|corr| of the candidates given the constant and the fixed terms, by residualising."""
    R = residuals(space)
    if R.shape[1] == 1:
        return np.zeros((1, 1))
    return np.abs(np.corrcoef(R, rowvar=False))


def worst_corr(space: Space, model: Sequence[int]) -> float:
    """The largest |partial correlation| between two terms of a model; 0 below two."""
    pairs = list(itertools.combinations(model, 2))
    return max((float(space.corr[a, b]) for a, b in pairs), default=0.0)


def vifs(space: Space, model: Sequence[int]) -> list[float]:
    """statsmodels' VIF of each term of the model, in the design ``[1, F, X_model]``."""
    n = len(space.y)
    exog = np.column_stack([np.ones(n), space.F, space.X[:, list(model)]])
    first = 1 + space.F.shape[1]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=POORLY_CONDITIONED)
        return [variance_inflation_factor(exog, first + i) for i in range(len(model))]


def params(space: Space, model: Sequence[int]) -> np.ndarray:
    """The model's coefficients on its terms, from statsmodels OLS."""
    n = len(space.y)
    exog = np.column_stack([np.ones(n), space.F, space.X[:, list(model)]])
    res = sm.OLS(space.y, exog).fit()
    return np.asarray(res.params)[1 + space.F.shape[1] :]


def signs(space: Space, rules: Sequence[dict]) -> list[int]:
    """Each term's expected sign: declared, then the series' ``sign`` rules, then a chain's."""
    out = list(space.declared)
    ordered = sorted(
        (r for r in rules if r["rule"] == "sign"), key=lambda r: r["chain"] is not None
    )
    for r in ordered:
        chain = None if r["chain"] is None else str(dm.Chain(r["chain"]))
        for j in range(space.p):
            if space.series[j] == r["series"] and (chain is None or space.chain[j] == chain):
                out[j] = r["sign"]
    for r in rules:
        if r["rule"] == "exclude":
            for j in _named(space, r["name"]):
                out[j] = 0
    return out


TOL = 1e-8
"""The pivot tolerance of design §5.3 (D4), written here rather than read from the package."""


def pivots(space: Space, model: Sequence[int]) -> np.ndarray:
    """``1 - R²_j`` of each term on the constant, the fixed terms and the terms before it.

    Each is the residual sum of squares of the term's column, by `numpy.linalg.lstsq`
    on ``[1, F, X_before]``, over its centred total sum of squares: design §5.3's
    pivots, in the model's order, without the package's Cholesky.
    """
    n = len(space.y)
    out = []
    for i, j in enumerate(model):
        Z = np.column_stack([np.ones(n), space.F, space.X[:, list(model[:i])]])
        x = space.X[:, j]
        coef, *_ = np.linalg.lstsq(Z, x, rcond=None)
        r = x - Z @ coef
        out.append(float(r @ r / ((x - x.mean()) @ (x - x.mean()))))
    return np.array(out)


def collinear(space: Space, model: Sequence[int]) -> bool:
    """Whether a pivot of the model, factored in its order, is below `TOL` (design §5.3).

    Not the design's rank: a pair with ``1 - r² = 8e-10`` has full rank and is
    refused (#71). The engine factors the searched terms, then the required ones; a
    model with required terms is factored here in the order given, which can differ
    only for a pivot within rounding of `TOL`.
    """
    return bool(np.any(pivots(space, model) < TOL))


def scale(space: Space, model: Sequence[int]) -> np.ndarray:
    """The effect of one standard deviation of each term on the target, per unit of beta."""
    return space.X[:, list(model)].std(axis=0) / space.y.std()


def first_rejection(
    space: Space,
    rules: Sequence[dict],
    model: Sequence[int],
    customs: Sequence[tuple[str, Callable[[Space, tuple[int, ...]], bool]]] = (),
) -> str | None:
    """The first data rule a model fails, in the order of design §10.3's counts.

    ``max_abs_corr``, then each custom rule (`customs`: its label and a plain
    predicate), then ``collinear``, then ``max_vif``, then ``signs``; None if it
    passes them all.
    """
    model = tuple(model)
    for r in rules:
        if r["rule"] == "max_abs_corr" and worst_corr(space, model) > r["value"]:
            return "max_abs_corr"
    for label, keep in customs:
        if not keep(space, model):
            return label
    if collinear(space, model):
        return "collinear"
    for r in rules:
        if r["rule"] == "max_vif" and max(vifs(space, model)) > r["value"]:
            return "max_vif"
    expected = signs(space, rules)
    if any(expected[j] for j in model):
        beta = params(space, model)
        if any(expected[j] * b <= 0 for j, b in zip(model, beta, strict=True) if expected[j]):
            return "signs"
    return None


def between(
    values: Iterator[float] | Sequence[float], at: float, gap: float = 1e-6
) -> float | None:
    """A threshold strictly between two neighbouring distinct values, at a relative position.

    `at` in [0, 1) picks the neighbours; they must differ by more than `gap`
    relative, so rounding cannot put a value on the other side. None if no pair
    does.
    """
    v = sorted(set(float(x) for x in values))
    pairs = [(a, b) for a, b in itertools.pairwise(v) if b - a > gap * max(abs(b), 1.0)]
    if not pairs:
        return None
    a, b = pairs[int(at * len(pairs))]
    return (a + b) / 2
