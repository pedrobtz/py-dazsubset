"""Fits of subsets from moments: a batched Cholesky with the pivot test (design §5.1, §5.3).

Everything in this module but the result types works on the standardised scale of
`Moments`: `G`, `c` and `s` are centred cross-products of the standardised columns,
with the fixed terms partialled out, over `n` rows. A subset's matrix `G_SS` is
factored one term at a time. The pivot of the j-th term divided by n is
``1 - R²_j``, the share of its variance the constant, the fixed terms and the terms
before it leave unexplained (the columns have unit variance on the sample). A subset
with a pivot below `tol` is collinear: it is refused and nothing is solved for it.
The factor, the solves and ``G_SS⁻¹`` are triangular sweeps on the tested factor, so
no `numpy.linalg` routine ever sees a subset's matrix.

No `np.einsum` here or in `Moments` sums over an axis of length 0: NumPy 2.5's einsum
can read an element of an empty operand, whose buffer is uninitialised memory, so a
sum over no term is written as 0 (design D26).

`ols` is the standardised-scale fit the engines call (design §6.1); `Moments.fit_batch`
puts its result on the caller's scale.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

__all__ = ["TOL", "BatchFit", "SubsetFit", "check_tol", "cholesky", "ols"]

TOL = 1e-8
"""The default pivot tolerance (design §5.3, D4): a VIF of 1e8."""


def check_tol(tol: Any) -> float:
    """A pivot tolerance as a float: a finite number above 0."""
    if isinstance(tol, bool) or not isinstance(tol, numbers.Real):
        raise TypeError(f"tol is a number above 0, not {tol!r}")
    value = float(tol)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"tol is a finite number above 0, not {tol!r}")
    return value


def readonly(array: np.ndarray) -> np.ndarray:
    """The array, made read-only."""
    array.flags.writeable = False
    return array


def cholesky(A: np.ndarray, n: int, tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factor each matrix of a batch, one term at a time, with the pivot test.

    Parameters
    ----------
    A
        The batch, shape (B, k, k): symmetric, on the standardised scale. Only the
        lower triangle is read.
    n
        The number of rows the cross-products sum over, so ``pivot = d_j / n``.
    tol
        A matrix whose pivot is below `tol` is refused.

    Returns
    -------
    L : ndarray (B, k, k)
        The lower-triangular factors. In a refused matrix, the entries from the
        refused term on are placeholders, never read.
    pivot : ndarray (B, k)
        ``1 - R²_j`` of each term; NaN after the first below `tol`.
    ok : ndarray (B,) of bool
        True where every pivot is at least `tol`.
    """
    B, k = A.shape[0], A.shape[-1]
    L = np.zeros(A.shape, dtype=np.float64)
    pivot = np.full((B, k), np.nan)
    ok = np.ones(B, dtype=bool)
    for j in range(k):
        row = L[:, j, :j]
        d = A[:, j, j] - np.einsum("bi,bi->b", row, row) if j else A[:, j, j]
        pj = d / n
        pivot[:, j] = np.where(ok, pj, np.nan)
        ok &= pj >= tol  # False for NaN
        # A refused matrix is not solved: its root is a placeholder, so nothing below
        # divides by a pivot near zero or takes the root of a negative one.
        root = np.sqrt(np.where(ok, d, 1.0))
        L[:, j, j] = root
        if j + 1 < k:
            below = A[:, j + 1 :, j]
            if j:
                below = below - np.einsum("bmi,bi->bm", L[:, j + 1 :, :j], row)
            L[:, j + 1 :, j] = below / root[:, None]
    return L, pivot, ok


def forward(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve ``L x = b`` for each lower-triangular L of a batch; b is (B, k)."""
    x = np.empty_like(b)
    for i in range(L.shape[-1]):
        r = b[:, i] - np.einsum("bj,bj->b", L[:, i, :i], x[:, :i]) if i else b[:, i]
        x[:, i] = r / L[:, i, i]
    return x


def backward(L: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Solve ``Lᵀ x = z`` for each lower-triangular L of a batch; z is (B, k)."""
    x = np.empty_like(z)
    k = L.shape[-1]
    for i in reversed(range(k)):
        last = i == k - 1
        r = z[:, i] if last else z[:, i] - np.einsum("bj,bj->b", L[:, i + 1 :, i], x[:, i + 1 :])
        x[:, i] = r / L[:, i, i]
    return x


def inverse(L: np.ndarray) -> np.ndarray:
    """``L⁻¹`` for each lower-triangular L of a batch, by forward substitution."""
    B, k = L.shape[0], L.shape[-1]
    W = np.zeros((B, k, k))
    eye = np.eye(k)
    for i in range(k):
        r = eye[i] - np.einsum("bj,bjm->bm", L[:, i, :i], W[:, :i, :]) if i else eye[i]
        W[:, i, :] = r / L[:, i, i, None]
    return W


class Standardised(NamedTuple):
    """`ols` on the standardised scale; NaN where `ok` is False."""

    ok: np.ndarray
    pivot: np.ndarray
    beta: np.ndarray
    rss: np.ndarray
    ginv: np.ndarray | None


def ols(
    G: np.ndarray,
    c: np.ndarray,
    s: float,
    n: int,
    idx: np.ndarray,
    tol: float,
    *,
    ginv: bool = True,
) -> Standardised:
    """The OLS fit of each subset of a batch, on the standardised scale (design §5.1).

    Parameters
    ----------
    G, c, s, n
        The centred statistics, with the fixed terms partialled out, and their rows.
    idx
        The subsets, shape (B, k), each a row of distinct positions in `c`. Not
        checked here: the engines build them.
    tol
        The pivot tolerance.
    ginv
        Whether to form ``G_SS⁻¹``. The engine ranks without it, which halves the
        cost of a fit at k = 5 (design §6.1).

    Returns
    -------
    Standardised
        ``ok`` and ``pivot`` as `cholesky` gives them; for the rows that pass,
        ``beta = G_SS⁻¹ c_S`` (B, k), ``rss = s - c_Sᵀ beta`` (B,), at least 0, and
        ``ginv = G_SS⁻¹`` (B, k, k); NaN for the rows refused. ``ginv`` is None when
        not asked for.
    """
    B, k = idx.shape
    Gs = G[idx[:, :, None], idx[:, None, :]]
    cs = c[idx]
    L, pivot, ok = cholesky(Gs, n, tol)
    beta = np.full((B, k), np.nan)
    rss = np.full(B, np.nan)
    inv = np.full((B, k, k), np.nan) if ginv else None
    if k == 0:
        # The model of the constant and the fixed terms: nothing to solve.
        rss[:] = max(s, 0.0)
    elif ok.any():
        Lo = L[ok]
        z = forward(Lo, cs[ok])
        beta[ok] = backward(Lo, z)
        # An RSS cannot be negative; below zero is the rounding of an exact fit.
        rss[ok] = np.maximum(s - np.einsum("bk,bk->b", z, z), 0.0)
        if inv is not None:
            W = inverse(Lo)
            inv[ok] = np.einsum("bik,bil->bkl", W, W)
    return Standardised(ok, pivot, beta, rss, inv)


def _vif(pivot: np.ndarray) -> np.ndarray:
    """``1 / pivot``: infinite where the pivot is not above 0, NaN where it is NaN."""
    out = np.full(pivot.shape, np.inf)
    out[np.isnan(pivot)] = np.nan
    above = pivot > 0.0
    out[above] = 1.0 / pivot[above]
    return out


@dataclass(frozen=True, eq=False)
class SubsetFit:
    """One subset's OLS fit from the moments, on the caller's scale (design §5.1, §5.3).

    The model is the target on a constant, the fixed terms and the subset's terms,
    fitted on the rows of the `Moments` it came from.

    Attributes
    ----------
    subset : tuple of int
        The positions of its terms in `Moments.terms`, in the order they were
        factored.
    terms : tuple of str
        Their names.
    ok : bool
        False when a pivot is below `tol`: the subset is collinear, refused, and
        nothing was solved, so every estimate is NaN.
    pivot : numpy.ndarray
        Shape (k,): ``1 - R²_j`` of each term on the constant, the fixed terms and
        the terms before it (design §5.3); NaN after the first below `tol`.
    alpha : float
        The intercept.
    gamma : numpy.ndarray
        Shape (f,): the fixed terms' coefficients, in `Moments.fixed` order.
    beta : numpy.ndarray
        Shape (k,): the terms' coefficients, in `subset` order.
    rss : float
        The residual sum of squares.
    sigma2 : float
        ``rss / (n - k - 1 - f)``; NaN when that has no degree of freedom.
    cov : numpy.ndarray
        Shape (k, k): the homoskedastic covariance of `beta`, ``sigma2 G_SS⁻¹``
        on the caller's scale; NaN without a degree of freedom.
    n : int
        The rows fitted.
    f : int
        The number of fixed terms.
    """

    subset: tuple[int, ...]
    terms: tuple[str, ...]
    ok: bool
    pivot: np.ndarray
    alpha: float
    gamma: np.ndarray
    beta: np.ndarray
    rss: float
    sigma2: float
    cov: np.ndarray
    n: int
    f: int

    @property
    def k(self) -> int:
        """The number of terms in the subset."""
        return len(self.subset)

    @property
    def df_resid(self) -> int:
        """The residual degrees of freedom, ``n - k - 1 - f``."""
        return self.n - self.k - 1 - self.f

    @property
    def vif(self) -> np.ndarray:
        """The pivot VIF of each term, ``1 / pivot`` (design §5.3); infinite at a zero pivot."""
        return _vif(self.pivot)

    def __repr__(self) -> str:
        state = f"rss={self.rss:.6g}" if self.ok else "collinear"
        return f"<SubsetFit [{', '.join(self.terms)}]: {state}, n={self.n}>"


@dataclass(frozen=True, eq=False)
class BatchFit:
    """The OLS fits of a batch of subsets of one size, on the caller's scale.

    Each attribute is the matching one of `SubsetFit`, with a first axis of length
    B, one row per subset; ``fits[i]`` is the `SubsetFit` of row i.

    Attributes
    ----------
    idx : numpy.ndarray
        Shape (B, k): the subsets, as positions in `Moments.terms`.
    names : tuple of str
        The names of every candidate term, by position.
    ok : numpy.ndarray
        Shape (B,), bool: False where a subset is collinear and was refused.
    pivot : numpy.ndarray
        Shape (B, k).
    alpha : numpy.ndarray
        Shape (B,).
    gamma : numpy.ndarray
        Shape (B, f).
    beta : numpy.ndarray
        Shape (B, k).
    rss : numpy.ndarray
        Shape (B,).
    sigma2 : numpy.ndarray
        Shape (B,).
    cov : numpy.ndarray
        Shape (B, k, k).
    n : int
        The rows fitted.
    f : int
        The number of fixed terms.
    """

    idx: np.ndarray
    names: tuple[str, ...]
    ok: np.ndarray
    pivot: np.ndarray
    alpha: np.ndarray
    gamma: np.ndarray
    beta: np.ndarray
    rss: np.ndarray
    sigma2: np.ndarray
    cov: np.ndarray
    n: int
    f: int

    @property
    def k(self) -> int:
        """The number of terms in each subset."""
        return self.idx.shape[1]

    @property
    def df_resid(self) -> int:
        """The residual degrees of freedom, ``n - k - 1 - f``."""
        return self.n - self.k - 1 - self.f

    @property
    def vif(self) -> np.ndarray:
        """The pivot VIFs, ``1 / pivot``, shape (B, k)."""
        return _vif(self.pivot)

    def __len__(self) -> int:
        return self.idx.shape[0]

    def __getitem__(self, i: int) -> SubsetFit:
        if isinstance(i, bool) or not isinstance(i, numbers.Integral):
            raise TypeError(f"a batch is indexed by one row number, not {i!r}")
        subset = tuple(int(j) for j in self.idx[i])
        return SubsetFit(
            subset=subset,
            terms=tuple(self.names[j] for j in subset),
            ok=bool(self.ok[i]),
            pivot=readonly(self.pivot[i].copy()),
            alpha=float(self.alpha[i]),
            gamma=readonly(self.gamma[i].copy()),
            beta=readonly(self.beta[i].copy()),
            rss=float(self.rss[i]),
            sigma2=float(self.sigma2[i]),
            cov=readonly(self.cov[i].copy()),
            n=self.n,
            f=self.f,
        )

    def __repr__(self) -> str:
        return f"<BatchFit {len(self)} subsets of {self.k} terms: {int(self.ok.sum())} fitted, n={self.n}>"
