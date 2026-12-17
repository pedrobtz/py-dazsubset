"""The five replaceable steps of the naive engine (design §6.3).

Base classes: `Enumerate`, `Filter`, `Fit`, `Score` and `Keep`. A step is any callable
with its step's signature, a plain function or an instance of a subclass; a keep step
holds state, so it is always a `Keep`.

Defaults: `Combinations` (base first, the subsets the structural rules admit),
`Rules` (the rules of design §7.2, ``ctx.rules``), `OLS` (from the moments, with the
pivot test), `RSS` (the provisional score; Stage 5 brings the criteria) and `TopN`
(Stage 5 brings families).

What they pass: `Context` (read-only, one per subset size), `Batch` (the subsets and
what the steps made of them) and `ds.Fitted` (what a fit step returns).
"""

from dazsubset._steps import (
    OLS,
    RSS,
    Batch,
    Combinations,
    Context,
    Enumerate,
    Filter,
    Fit,
    Keep,
    Rules,
    Score,
    TopN,
)

__all__ = [
    "OLS",
    "RSS",
    "Batch",
    "Combinations",
    "Context",
    "Enumerate",
    "Filter",
    "Fit",
    "Keep",
    "Rules",
    "Score",
    "TopN",
]
