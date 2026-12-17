"""Brute-force oracles: every subset of a small space, fitted directly from its rows.

The search scores subsets from moments (design §5.1); these helpers fit each subset
from the raw design matrix instead, so later stages can compare the two. They are
slow on purpose and know nothing of the package.

- `subsets(p, sizes)` lists the subsets of `p` candidate columns, by size and then
  in lexicographic order of their column indices (design §6's tie order).
- `fit(X, y, subset, F=None, method=...)` fits y on a constant, the fixed terms
  `F` and the columns `subset` of `X`, by `numpy.linalg.lstsq` (`"lstsq"`) or by
  statsmodels OLS (`"statsmodels"`).
- `fit_all(X, y, sizes, F=None, method=...)` fits every subset of those sizes.
- `generate(seed, n, p, f=0, collinear=False)` makes a seeded space.

`tests/test_brute.py` checks both routes against statsmodels.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
import statsmodels.api as sm

Method = Literal["lstsq", "statsmodels"]

# The start of statsmodels' SingularMatrixWarning on a rank-deficient design (0.15).
RANK_DEFICIENT = "The design matrix is rank-deficient"


@dataclass(frozen=True)
class Fit:
    """One subset's OLS fit, on the caller's scale.

    `params` and `cov` are ordered as the design matrix: the constant, the `n_fixed`
    fixed terms, then the subset's columns in `subset` order. `cov` is the
    homoskedastic covariance `sigma2 (ZᵀZ)⁻¹`, all NaN when the design is rank
    deficient (`collinear`), whose `params` are then the minimum-norm solution and
    not identified. `rss` and `sigma2 = rss / (n - rank)` are identified either way.
    """

    subset: tuple[int, ...]
    n: int
    n_fixed: int
    rank: int
    params: np.ndarray
    rss: float
    sigma2: float
    cov: np.ndarray

    @property
    def k(self) -> int:
        """The number of candidate terms in the subset."""
        return len(self.subset)

    @property
    def collinear(self) -> bool:
        """True when the constant, fixed terms and subset are linearly dependent."""
        return self.rank < len(self.params)

    @property
    def alpha(self) -> float:
        """The intercept."""
        return float(self.params[0])

    @property
    def gamma(self) -> np.ndarray:
        """The fixed terms' coefficients."""
        return self.params[1 : 1 + self.n_fixed]

    @property
    def beta(self) -> np.ndarray:
        """The subset's coefficients, in `subset` order."""
        return self.params[1 + self.n_fixed :]

    @property
    def cov_beta(self) -> np.ndarray:
        """The subset's block of `cov`: `sigma2 G_SS⁻¹` after partialling out (design §5.1)."""
        return self.cov[1 + self.n_fixed :, 1 + self.n_fixed :]


def subsets(p: int, sizes: Iterable[int]) -> Iterator[tuple[int, ...]]:
    """Every subset of `range(p)` whose size is in `sizes`: by size, then lexicographic."""
    for k in sorted(set(sizes)):
        yield from itertools.combinations(range(p), k)


def design(X: np.ndarray, subset: tuple[int, ...], F: np.ndarray | None = None) -> np.ndarray:
    """The design matrix: a column of ones, the fixed terms, then `X[:, subset]`."""
    n = X.shape[0]
    fixed = np.empty((n, 0)) if F is None else np.asarray(F, dtype=float).reshape(n, -1)
    return np.column_stack([np.ones(n), fixed, X[:, list(subset)]])


def fit(
    X: np.ndarray,
    y: np.ndarray,
    subset: tuple[int, ...],
    F: np.ndarray | None = None,
    method: Method = "lstsq",
) -> Fit:
    """Fit one subset by `numpy.linalg.lstsq` or statsmodels OLS."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    Z = design(X, subset, F)
    n, m = Z.shape
    if method == "lstsq":
        params, _, rank, _ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ params
        rss = float(resid @ resid)
        sigma2 = rss / (n - rank)
        if rank < m:
            cov = np.full((m, m), np.nan)
        else:
            r_inv = np.linalg.inv(np.linalg.qr(Z, mode="r"))
            cov = sigma2 * (r_inv @ r_inv.T)
    elif method == "statsmodels":
        with warnings.catch_warnings():
            # statsmodels >= 0.15 warns on a rank-deficient design; `rank` reports it.
            warnings.filterwarnings("ignore", message=RANK_DEFICIENT)
            res = sm.OLS(y, Z).fit()
        params = np.asarray(res.params)
        rank = n - int(res.df_resid)
        rss = float(res.ssr)
        sigma2 = float(res.scale)
        cov = np.full((m, m), np.nan) if rank < m else np.asarray(res.cov_params())
    else:
        raise ValueError(f"method must be 'lstsq' or 'statsmodels', not {method!r}")
    return Fit(
        subset=tuple(subset),
        n=n,
        n_fixed=m - 1 - len(subset),
        rank=int(rank),
        params=params,
        rss=rss,
        sigma2=sigma2,
        cov=cov,
    )


def fit_all(
    X: np.ndarray,
    y: np.ndarray,
    sizes: Iterable[int],
    F: np.ndarray | None = None,
    method: Method = "lstsq",
) -> list[Fit]:
    """Fit every subset of the given sizes, in `subsets` order."""
    X = np.asarray(X, dtype=float)
    return [fit(X, y, s, F, method) for s in subsets(X.shape[1], sizes)]


def generate(
    seed: int, n: int, p: int, f: int = 0, collinear: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A seeded space: candidates `X` (n, p), target `y` (n,) and fixed terms `F` (n, f).

    The candidates are correlated, persistent series (AR(1) with coefficient 0.6,
    mixed by a random matrix), on unequal scales and means, so a fit is not trivially
    conditioned. `y` depends on the first `min(p, 3)` candidates and on `F`, plus
    noise. With `collinear=True` (p >= 3), columns 0, 1 and 2 are `x[t]`, `x[t-1]`
    and `x[t] - x[t-1]` of one series, design §5.3's exactly collinear triple.
    """
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n + 1, p))
    s = np.empty_like(e)
    s[0] = e[0]
    for t in range(1, n + 1):
        s[t] = 0.6 * s[t - 1] + e[t]
    mix = np.eye(p) + 0.4 * rng.standard_normal((p, p))
    s = s @ mix
    X = s[1:] * rng.uniform(0.5, 20.0, p) + rng.uniform(-50.0, 50.0, p)
    if collinear:
        if p < 3:
            raise ValueError("collinear=True needs p >= 3")
        X[:, 0] = s[1:, 0]
        X[:, 1] = s[:-1, 0]
        X[:, 2] = X[:, 0] - X[:, 1]
    F = rng.standard_normal((n, f))
    coef = rng.uniform(-2.0, 2.0, min(p, 3))
    y = 1.5 + X[:, : len(coef)] @ coef + F @ rng.uniform(-1.0, 1.0, f) + rng.standard_normal(n)
    return X, y, F
