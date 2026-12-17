# Changelog

## Unreleased

- `ds.engine.naive(enumerate=, filter=, fit=, score=, keep=, batch=)` puts
  the naive engine together from five replaceable steps (design §6.1,
  §6.3); `engine(mom, k, top=50, seed=0)` searches every subset of the
  sizes `k` and returns a `ds.engine.Ranking`, the same list brute force
  gives, whatever the batch size. The kept subsets are rescored in one
  routine; scores within a relative 1e-10 of the best of their group go
  by size, then lexicographic index. A step is a plain function or a
  subclass of `ds.steps.Enumerate`, `Filter`, `Fit`, `Score` or `Keep`
  (a keep step is always a subclass); steps read a frozen
  `ds.steps.Context` (the moments, the terms' metadata as arrays, a
  seeded `ctx.rng`) and a frozen `ds.steps.Batch`, and a fit returns
  `ds.Fitted`. The defaults: `Combinations` (base first, optionally one
  term per series), `Rules` (no rules yet), `OLS` (with the pivot test),
  `RSS` (a provisional score, by size) and `TopN`.
- The engine counts the subsets before it starts and refuses more than
  1e9 without `allow_large=True`, naming the count (design §6.4).
- `engine.to_dict()` records each step: the package's own by name and
  parameters, any other by `module:qualname`, the SHA-256 of its source
  and its `to_dict()`, marking the search `"replayable": false`.
- `ds.moments(space, df, tol=1e-8)` binds a declaration and gives
  `ds.Moments` (design §5.1): the standardised rows, one block per
  period, the moments of any block or union of blocks (`block`,
  `union`), and the centred `G`, `c` and `s` with the fixed terms
  partialled out. `restrict(blocks)` gives the moments of a fold's
  training rows, recentred on their own means (§5.4). Collinear fixed
  terms are refused with `ds.CandidatesError`, naming the term.
- `Moments.fit(subset)` and `Moments.fit_batch(idx)` fit subsets from the
  moments (`ds.SubsetFit`, `ds.BatchFit`): on the caller's scale, α, the
  fixed terms' coefficients, β, RSS, σ̂² and the homoskedastic covariance,
  through a batched Cholesky whose pivot test refuses a collinear subset
  (a pivot `1 − R²_j` below `tol`), and the pivot VIFs (§5.3). They agree
  with statsmodels to 1e-10 on spaces whose correlation matrix has a
  condition number up to 1e4, and to 10 κ ε beyond.
- `ds.Candidates`, the declaration of a search's candidates (design §7.1):
  target and target chain, chains and lags by series, tag or `"*"`, tags,
  expected signs, fixed terms (dummy series and `ds.trend(start=)`) and a
  holdout; frozen, with `to_dict()` and `from_dict()`. Chains are
  `dazmodel`'s text forms or `dm.Chain`s; a target chain without a
  `dazmodel` correction, or the target among the candidates, is refused.
- `Candidates.bind(df)` reads a frame indexed by period (M, Q or Y) and
  gives `ds.BoundCandidates`: the target, fixed and candidate terms
  (`ds.Term`), named in `dazmodel`'s equation form
  (`growth(hpi, lag=4)[t-2]`); their columns on one common sample
  (`ds.Sample`), holdout excluded; and `sample_cost()`, the periods each
  series costs the sample. A frame without a period index, a missing
  period, a gap in a series and a chain outside its domain are refused
  with `ds.CandidatesError`, naming the series and the period.
- Package identity: an installable, empty `dazsubset` (`__version__` from
  the installed metadata; NumPy, pandas, statsmodels and `dazmodel` as
  dependencies, `dazmodel` from a pinned `py-dazmodel` commit until it is
  on PyPI), MIT licence, and CI with a quick and a full profile.
