"""Search engines (design §6): ``ds.engine.naive(...)`` and the ranking an engine returns.

- `naive(enumerate_step=, filter_step=, fit_step=, score_step=, keep_step=, batch=)`
  puts the five steps of `dazsubset.steps` together, each defaulting to the package's
  own; called on `ds.Moments` with a size or sizes `k` and the rules (design §7.2), it
  returns a `Ranking`.
- `NaiveEngine` is what `naive` returns; `to_dict()` gives the step records of
  ``set.search.steps`` and whether the search replays (design §6.3).
- `Ranking` is the rescored, ranked shortlist, with its `Attrition` per size: the
  subsets the structural rules admitted, those each rule rejected, the collinear
  ones, those scored and those kept (design §10.3); each subset's AIC and BIC and
  family; n and τ_k (design §8.1); and the `Reference` rows, unranked.

The compiled engine is 0.3's (design §6.2).
"""

from __future__ import annotations

from dazsubset._engine import Attrition, NaiveEngine, Ranking, Reference, naive

__all__ = ["Attrition", "NaiveEngine", "Ranking", "Reference", "naive"]
