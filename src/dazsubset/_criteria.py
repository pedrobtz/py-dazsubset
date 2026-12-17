"""The criteria of design §8.1, as statsmodels computes them, and the reference rows.

statsmodels' OLS log-likelihood is ``-n/2 (log 2π + log(RSS/n) + 1)``, its AIC
``-2 llf + 2K`` and its BIC ``-2 llf + K log n``, K the number of coefficients: the
searched terms, the required ones, the constant and the fixed terms (K = k + 1 + f,
the required terms in the model's k). EBIC adds ``2 gamma log τ_k``, τ_k the number of
subsets of k searched terms the structural rules admit (design §8.1, D24).

The RSS is on the caller's scale, so the numbers are the ones a reviewer sees in the
refit's ``summary()``; the ranking is unchanged by the constants they add.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from dazsubset._fit import ols

if TYPE_CHECKING:
    from dazsubset._moments import Moments
    from dazsubset._rules import RuleSet

__all__ = ["Reference", "aic", "bic", "gamma", "llf", "parameters", "reference"]

LOG_2PI = math.log(2.0 * math.pi)


def llf(rss: Any, n: int) -> Any:
    """statsmodels' Gaussian log-likelihood of an OLS fit with this RSS on n rows."""
    return -0.5 * n * (LOG_2PI + np.log(np.asarray(rss, dtype=float) / n) + 1.0)


def aic(rss: Any, n: int, K: int) -> Any:
    """statsmodels' AIC: ``-2 llf + 2K``."""
    return -2.0 * llf(rss, n) + 2.0 * K


def bic(rss: Any, n: int, K: int) -> Any:
    """statsmodels' BIC: ``-2 llf + K log n``."""
    return -2.0 * llf(rss, n) + K * math.log(n)


def parameters(width: int, moments: Moments) -> int:
    """K for a model of `width` terms (the required ones included): width + 1 + f."""
    K = width + 1 + moments.f
    if moments.n <= K:
        raise ValueError(
            f"a criterion needs more rows than coefficients: n = {moments.n} rows and "
            f"K = {K} coefficients ({width} terms, the constant and {moments.f} fixed "
            "terms) leave no residual (design §8.1); search smaller sizes"
        )
    return K


def gamma(value: Any) -> float:
    """EBIC's gamma, checked: a finite real number of at least 0 (design §8.1, D24)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"gamma is a finite number of at least 0, not {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0:
        raise ValueError(f"gamma is a finite number of at least 0, not {value!r}")
    return out


@dataclass(frozen=True)
class Reference:
    """A reference row (design §8.1): a benchmark model, reported unranked.

    Attributes
    ----------
    kind : str
        ``"fixed"``: the constant and the fixed terms only. ``"required"``: the
        constant, the fixed terms and the required terms only.
    terms : tuple of str
        The candidate terms in the model: none, or the required terms.
    n : int
        The rows of the sample.
    params : int
        K, the coefficients: the terms, the constant and the fixed terms.
    rss : float
        The residual sum of squares, on the caller's scale; NaN when the terms are
        collinear (design §5.3).
    llf, aic, bic : float
        As statsmodels computes them for the same fit.
    """

    kind: str
    terms: tuple[str, ...]
    n: int
    params: int
    rss: float
    llf: float
    aic: float
    bic: float

    def to_dict(self) -> dict[str, Any]:
        """The row as JSON data."""
        return {
            "kind": self.kind,
            "terms": list(self.terms),
            "n": self.n,
            "params": self.params,
            "rss": self.rss,
            "llf": self.llf,
            "aic": self.aic,
            "bic": self.bic,
        }


def _row(kind: str, positions: tuple[int, ...], moments: Moments, rss: float) -> Reference:
    n = moments.n
    K = len(positions) + 1 + moments.f
    return Reference(
        kind=kind,
        terms=tuple(moments.terms[j].name for j in positions),
        n=n,
        params=K,
        rss=rss,
        llf=float(llf(rss, n)),
        aic=float(aic(rss, n, K)),
        bic=float(bic(rss, n, K)),
    )


def reference(moments: Moments, rules: RuleSet) -> tuple[Reference, ...]:
    """The reference rows of a search: the constant and fixed terms, then the required.

    The second row is there only when the rules require terms; without them it would
    be the first again. Fitted from the moments, on the caller's scale.
    """
    scale = float(moments.scale[-1]) ** 2
    rows = [_row("fixed", (), moments, float(moments.s) * scale)]
    required = tuple(rules.required)
    if required:
        idx = np.array([required], dtype=np.intp)
        std = ols(moments.G, moments.c, moments.s, moments.n, idx, moments.tol, ginv=False)
        rss = float(std.rss[0]) * scale if bool(std.ok[0]) else math.nan
        rows.append(_row("required", required, moments, rss))
    return tuple(rows)
