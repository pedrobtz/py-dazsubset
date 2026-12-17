"""Search engines (design §6): ``ds.engine.naive(...)`` and the ranking an engine returns.

- `naive(enumerate=, filter=, fit=, score=, keep=, batch=)` puts the five steps of
  `dazsubset.steps` together, each defaulting to the package's own; called on
  `ds.Moments` with a size or sizes `k`, it returns a `Ranking`.
- `NaiveEngine` is what `naive` returns; `to_dict()` gives the step records of
  ``set.search.steps`` and whether the search replays (design §6.3).
- `Ranking` is the rescored, ranked shortlist.

The compiled engine is 0.3's (design §6.2).
"""

from dazsubset._engine import NaiveEngine, Ranking, naive

__all__ = ["NaiveEngine", "Ranking", "naive"]
