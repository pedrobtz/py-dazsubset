# Changelog

## Unreleased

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
