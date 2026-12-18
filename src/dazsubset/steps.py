"""The five replaceable steps of the NumPy engine (design §6.3).

Base classes: `Enumerate`, `Filter`, `Fit`, `Score` and `Keep`. A step is any callable
with its step's signature, a plain function or an instance of a subclass; a keep step
holds state, so it is always a `Keep`.

Defaults: `Combinations` (base first, the subsets the structural rules admit),
`Rules` (the rules of design §7.2, ``ctx.rules``), `OLS` (from the moments, with the
pivot test), `EBIC` (statsmodels' BIC + 2 gamma log τ_k, gamma = 0.5, design §8.1) and
`Families` (the best `variants` members of each of the best `top` families).

Also the package's own: `BIC` (EBIC with gamma = 0), `RSS` (comparable within one size)
and `TopN` (the best `top` subsets of each size).

What they pass: `Context` (read-only, one per subset size), `Batch` (the subsets and
what the steps made of them) and `ds.Fitted` (what a fit step returns).
"""

from __future__ import annotations

from dazsubset._steps import (
    BIC,
    EBIC,
    OLS,
    RSS,
    Batch,
    Combinations,
    Context,
    Enumerate,
    Families,
    Filter,
    Fit,
    Keep,
    Rules,
    Score,
    TopN,
)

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
    "Keep",
    "Rules",
    "Score",
    "TopN",
]
