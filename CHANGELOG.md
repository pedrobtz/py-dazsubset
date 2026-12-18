# Changelog

## 0.1.1 (unreleased)

## 0.1.0 (2026-12-18)

The first release. `dazsubset` searches small linear regressions for
time series (two to five terms out of tens to a few hundred candidates)
under declared rules, scores every subset from moments on one common
sample, refits the finalists with statsmodels and writes them as one
`dazmodel` file. It needs Python 3.12 or later, NumPy, pandas,
statsmodels and `dazmodel` 0.1.0; pyarrow, if installed, makes the
sidecar Parquet.

- Release (roadmap Stage 11): `.github/workflows/release.yml` builds
  the sdist and wheel and checks them with `twine check --strict`,
  publishes to TestPyPI on a manual dispatch and runs the example search
  from the uploaded package, and publishes to PyPI on a `v*` tag, by
  trusted publishing. The wheel ships `py.typed`. `dazmodel` 0.1.0 comes
  from PyPI.
- Tests: the moments' statsmodels oracle fits standardised columns, so a
  column far from zero for its spread no longer fails a correct fit
  (#69); the rules' collinearity oracle is design §5.3's pivot test, not
  a rank test (#71); the rescaling test builds its shifted column
  exactly, so the input's rounding no longer fails a correct fit (#75).

- **The method and the engine are named apart** (#61, D46), with no
  deprecation since nothing is released:

  | Before | Now |
  | --- | --- |
  | `ds.engine.naive(...)` | `ds.engine.numpy(...)` |
  | `ds.engine.NaiveEngine` | `ds.engine.NumpyEngine` |
  | `ds.search(engine="naive")`, `set.run.engine: "naive"` | `ds.search(engine="numpy")`, `set.run.engine: "numpy"` |
  | (none) | `ds.search(method="exhaustive")` |

  `method=` says what is searched: `"exhaustive"`, every subset the rules
  admit, the only value in 0.1 (any other is a `ValueError`); `engine=`
  says how it is computed, the NumPy engine now and the compiled one in
  0.3. `set.search` records `"method": "exhaustive"`, and the search id
  hashes it in its `dazsubset.search/1` inputs, so every search id
  changes once, and with it each model's `provenance.search` and the set
  id.
- **Renamed parameters** (#61, D41), with no deprecation since nothing
  is released:

  | Before | Now |
  | --- | --- |
  | `ds.engine.naive(enumerate=, filter=, fit=, score=, keep=)` | `ds.engine.numpy(enumerate_step=, filter_step=, fit_step=, score_step=, keep_step=)` |
  | `ds.at_least(m)`, `ds.at_most(m)` | `ds.at_least(value)`, `ds.at_most(value)` |
  | `ds.max_abs_corr(r)`, `ds.max_vif(v)` | `ds.max_abs_corr(value)`, `ds.max_vif(value)` |
  | `ds.sign(series, sign)` | `ds.sign(series, value)` |
  | `engine(moments, k)`, `ds.finalists(moments, ...)`, `ds.rules.ruleset(rules, moments)` | `engine(mom, k)`, `ds.finalists(mom, ...)`, `ds.rules.ruleset(rules, mom)` |

  `NumpyEngine`'s repr names the steps the same way. The records in the
  file (`set.search.steps`, the rules' `to_dict()`) do not change, so no
  search id moves. `ds.search(engine=)` keeps its name.
- Suggestions and questions from the review of 7bcf7aa (#17):
  - The engine checks before the first batch, refusing with
    `ValueError`: a size its enumerate step cannot count (no
    `count(ctx)`) unless `allow_large=True`; a size whose models leave
    no residual (K of at least n), whatever the score; and a search of
    which the rules admit no subset at any size, such as `k` above the
    number of terms. A range with some empty sizes still runs (#52, D42).
  - `engine="compiled"` raises `NotImplementedError` (#63, D44).
  - The VIF of a model's only term, with no fixed terms, is exactly 1,
    so `max_vif(1)` admits every one-term model (#55, D43).
  - A custom enumerate step's rows are checked by their width with the
    required terms, so a required term given again is the step's error;
    the rescoring's errors about kept rows name the keep step (#51).
  - A search restores Python's default SIGINT handler when the previous
    one was not installed from Python, instead of raising `TypeError`
    (#53).
  - `Moments.bound` (a `BoundCandidates`) is read-only, and
    `Finalist.to_statsmodels()` returns a copy (#54, D45).
  - Two Ctrl-Cs within one batch count as one: documented in `search`
    and the guide (#56).
  - Docstrings: Raises and Returns sections completed and checked by the
    tests (#59); `rule_from_dict` points at the planned `ds.replay` (#60);
    public signatures typed as documented (#62).

- Fixes from the review of 7bcf7aa (#17):
  - `save` writes the sidecar as `<file name>.results.<format>`
    (`x.json.results.jsonl`), so `x.json` and `x.dazmodel` keep their
    own results (#40), and writes the file and the sidecar to temporary
    files, then moves both into place: a save that fails leaves the
    earlier pair as it was, and a directory is refused before anything
    is written (#39, D39). The example's sidecar is renamed accordingly.
  - A column constant up to rounding (a standard deviation of at most
    2^16 eps, about 1.5e-11, of its largest absolute value) is treated as
    constant: a candidate is refused in every subset, a fixed term is
    refused by name (#41, D37); a target constant on the sample is
    refused by `bind` with `CandidatesError` (#43).
  - A family leader whose raw-column refit fails no longer loses the
    search: `dm.from_statsmodels`' parity failure is a `RefitError`
    naming the terms, and `ds.search` returns the result with the
    failure in `res.refit_errors`, a `RuntimeWarning`, the row marked
    `"refit failed"` in `table`, `by_size` and `explain`, and
    `set.search.refit_failed` in the file (#42, D40).
  - Two terms of one name (a series literally named `diff(x, lag=1)`
    beside `x` through `diff(lag=1)`) are refused by `bind` (#44).
  - The fingerprint accepts an infinity the sample does not read,
    written as `"inf"` or `"-inf"`; finite frames keep their
    fingerprint (#45).
  - `Context.sign` is the signs in force, `ds.sign` overrides applied
    and excluded terms 0, as `ctx.rules.sign` (#46).
  - A custom step or rule bound to values (a `functools.partial`, a
    closure, defaults) records their SHA-256 as `state`, so different
    ones get different search ids; a bound value that is not JSON data
    is refused before the search (#47, D38).

- Documentation (roadmap Stage 8): a site at
  <https://pedrobtz.github.io/py-dazsubset/>, built with great-docs from
  the README, an executed Get started page and an API reference in which
  every public name of `dazsubset`, `dazsubset.engine`, `dazsubset.steps`
  and `dazsubset.rules` has a numpy docstring documenting each
  parameter. The page's output is pasted from a real run, and the tests
  run it again.
- Example data: `examples/macro.csv`, 124 quarters of synthetic series
  drawn by `tools/make_examples.py` from a documented, seeded model with
  persistent drivers, whose default-rate equation the search finds
  first; and `examples/default_rate_search.json`, the search the Get
  started page saves, with its JSON Lines sidecar. Rerunning the script
  writes them again.

- Fixed (#29): `ds.finalists`, and so `ds.search`, raised
  `dazmodel.ValidationError` for about one search in 300, when a
  finalist's coefficient was nearly collinear with another's: statsmodels'
  HAC covariance is symmetric only to rounding, which there exceeded
  `dazmodel`'s 1e-10 (dazmodel §5.3). The refit's covariance is now
  `(C + C')/2`, in the file and in `Finalist.to_statsmodels()`; the
  standard errors are unchanged and every other entry moves by at most
  `|Cij - Cji|/2` (design §10.1, D35). Model ids change by that rounding.

- The search (design §12, D32 to D34): `ds.search(space, df, k,
  rules=None, rank=None, top=50, variants=3, engine="numpy", seed=0,
  allow_large=False, maxlags=None, progress=None, method="exhaustive")` binds the declaration,
  runs the engine, refits the best member of each kept family and gives a
  `ds.SearchResult`, a read-only sequence of `ds.Finalist` in rank order.
  `rank` is `"ebic"`, `"bic"`, `ds.ebic(gamma=)` or `ds.bic()`, by
  default the engine's own score step; `exclude` does not shorten the
  sample (D32).
- The result's tables: `table()` (the finalists, the other members of
  their families, then the reference rows), `by_size(k)`, `attrition()`
  and `compare(*finalists)`; `explain(terms)` gives a `ds.Explanation`
  of why a model is a finalist, kept, not kept, rejected (by which rule,
  with the numbers) or not searched.
- The file: `save(path, n=5)` writes the first `n` finalists (at most
  1,000) as one `dazmodel` file with `set.kind: "search"`, the hashed
  `set.search` (the search id and the inputs it hashes, n, tau_k, the
  attrition counts and the sidecar's SHA-256) and the unhashed `set.run`
  (versions, engine, batch size, timing), and beside it the sidecar
  `<stem>.results.parquet` (with pyarrow) or `<stem>.results.jsonl`
  holding the full kept list. `to_modelset(n=5)` gives the same set.
  Every model carries `provenance.search` and `provenance.data`.
- The audit trail (design §10.3): the search id, `sha256:` and the hash
  of `dm.canonical` of the inputs, the same on every machine and for any
  batch size; the data fingerprint, `dazsubset.frame/1:` and the hash of
  the frame's periods and the columns the search reads.
- `progress=` reports after each batch (a callable, or `True` for a line
  on stderr); Ctrl-C stops the search at the next batch and leaves a
  result marked incomplete, which `save` and `to_modelset` refuse.

- The finalists' refit (design §10.1, D31): `ds.finalists(mom, df,
  ranking, rules=None, maxlags=None)` refits each entry of a ranking
  (`ranking.leaders()` for the finalists) by statsmodels OLS on the
  common sample, holdout excluded, with HAC errors and
  `maxlags = floor(4 (n/100)^(2/9))` or the caller's value, and gives
  `ds.Finalist`s ranked from 1. The refit's RSS must equal the OLS fit
  from the moments to a relative 1e-8, or to `1e-13 TSS (1 + |b|_1)^2`
  when that is larger (D36, #28), or `ds.RefitError` names both.
  `Finalist.to_statsmodels()` is the refit; `Finalist.to_dazmodel()` is
  its export through `dm.from_statsmodels`, named `<target>-<rank>`,
  with `inputs.<series>.expected_sign`, `fit.score` and
  `provenance.inference: "post_selection_naive"`. The target is handed
  to statsmodels as bound, not centred.

- The criteria of design §8.1 (D24, D30): `ds.bic()` and
  `ds.ebic(gamma=0.5)` give the score steps `ds.steps.BIC` and
  `ds.steps.EBIC`, statsmodels' BIC of the fit on the caller's scale
  (the constant, the fixed and the required terms counted in K), plus
  `2 gamma log tau_k` for EBIC, `tau_k` the subsets of k searched terms
  the structural rules admit. EBIC with gamma 0.5 is the default score;
  a size that leaves no residual (K of at least n) is refused.
- `ds.steps.Families(top=None, variants=None)`, the default keep step:
  the best `variants` models of each of the best `top` families, a
  family being the set of series of a model's terms, at any size; exact
  whatever the batch size or the order of the enumeration. The engine
  takes `variants=3` beside `top=50`; both reach steps as `ctx.top` and
  `ctx.variants`.
- `Ranking` gains `aic` and `bic` for every subset (statsmodels' values,
  whatever the score), `family` and `leaders()` (the best member of each
  family), `n`, `tau` (tau_k per size) and `reference`: the reference
  rows of design §8.1, `ds.engine.Reference`, for the constant and fixed
  terms and, with required terms, the fixed and required terms.
- Fixed: `TopN` could drop the subset the tie rule puts first when more
  subsets than its margin tied but for rounding (models that span the
  same columns); `TopN` and `Families` now hold every subset that may
  tie with the last of their margin.

- The rules of design §7.2, as data: `ds.require(series or term)`,
  `ds.exclude(series or term)`, `ds.one_per_base()`, `ds.at_least(m,
  tag= or of=)`, `ds.at_most(m, tag= or of=)`, `ds.max_abs_corr(r)` (the
  partial correlation given the constant and the fixed terms, D28),
  `ds.max_vif(v)`, `ds.sign(series, sign, chain=)` over the
  declaration's signs, and `ds.custom(fn)`. Each is a frozen object of
  `ds.rules` with `to_dict()`, read back by `ds.rule_from_dict` (a custom
  rule by importing it and checking its source's SHA-256). A rule the
  candidates cannot hold, and a sign on a series that may enter a model
  more than once, are refused with `ds.RuleError`, naming the series.
- `engine(mom, k, rules=[...])` searches under the rules: the default
  enumeration yields only the subsets the structural rules admit and
  counts them exactly for the size refusal; a required term is in every
  model and not counted in k; the declaration's signs always hold; a
  custom filter step runs after the rules. `Ranking.attrition` gives, per
  size, a `ds.engine.Attrition`: the subsets admitted, rejected by each
  rule in a fixed order, collinear, scored and kept.
- `ds.steps.Combinations` no longer takes `one_per_base`, which is now
  the rule `ds.one_per_base()`; steps read the rules as `ctx.rules`.
- `ds.engine.numpy(enumerate_step=, ..., keep_step=, batch=)` puts
  the NumPy engine together from five replaceable steps (design §6.1,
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

### Known issues

- `dazmodel` 0.1.0's export can refuse a correct finalist whose terms
  are much larger than its fitted values: series in levels around 10⁴
  with correlated regressors and offsetting coefficients (#37,
  pedrobtz/py-dazmodel#102). The search keeps its ranking and the other
  finalists; the refused one is listed in `res.refit_errors`, with a
  `RuntimeWarning` and "refit failed" in `res.table()`. The fix is
  `dazmodel`'s, so a `dazmodel` release with it applies without a new
  `dazsubset`.
