"""Spaces for the moment and collinearity tests: generated arrays bound as a declaration.

- `frame_of(X, y, F)` puts `brute.generate`'s arrays in a quarterly frame: the target
  `y`, fixed series `f0`, `f1`, ... and candidates `x0`, `x1`, ... (at most ten, so the
  binding's column order, by series name, is the arrays' order).
- `space_of(f)` declares every `x<j>` as it stands (no chain, lag 0) with `f0` to
  `f<f-1>` fixed, so the bound columns are the arrays themselves.
- `generated(seed, n, p, f)` is `ds.moments` of the two.
- `kappa(bound, rows=None)` is the condition number of the correlation matrix of the
  fixed and candidate terms, on the sample or on some of its rows: fits from moments
  are accurate to about κ ε (design §5.1, "Precision"), so 1e-10 comparisons draw
  spaces with `kappa <= KAPPA`.
"""

from __future__ import annotations

import brute
import numpy as np
import pandas as pd

import dazsubset as ds

KAPPA = 1e4


def frame_of(X: np.ndarray, y: np.ndarray, F: np.ndarray) -> pd.DataFrame:
    """A quarterly frame of the target `y`, fixed series `f<i>` and candidates `x<j>`."""
    if X.shape[1] > 10:
        raise ValueError("at most ten candidates, so that x<j> sort as their positions")
    index = pd.period_range("2000Q1", periods=len(y), freq="Q")
    data = {"y": y}
    data |= {f"f{i}": F[:, i] for i in range(F.shape[1])}
    data |= {f"x{j}": X[:, j] for j in range(X.shape[1])}
    return pd.DataFrame(data, index=index)


def space_of(f: int) -> ds.Candidates:
    """Every `x<j>` as it stands (no chain, lag 0), with `f0` to `f<f-1>` fixed."""
    return ds.Candidates(
        "y", chains={"*": [""]}, lags={"*": [0]}, fixed=[f"f{i}" for i in range(f)]
    )


def generated(seed: int, n: int, p: int, f: int) -> ds.Moments:
    """The moments of `brute.generate(seed, n, p, f)` bound by `space_of(f)`."""
    X, y, F = brute.generate(seed, n=n, p=p, f=f)
    return ds.moments(space_of(f), frame_of(X, y, F))


def kappa(bound: ds.BoundCandidates, rows=None) -> float:
    """The condition number of the correlation matrix of the fixed and candidate terms."""
    A = pd.concat([bound.F, bound.X], axis=1).to_numpy()
    if rows is not None:
        A = A[rows]
    if A.shape[1] == 0:
        return 1.0
    A = (A - A.mean(axis=0)) / A.std(axis=0)
    return float(np.linalg.cond(A.T @ A))
