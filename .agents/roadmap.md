# dazsubset: roadmap

Status: draft 2026-12-17. Implements [design.md](design.md).
Target: v0.1.0, the first PyPI release.
Tracking: [v0.1.0 (#4)](https://github.com/pedrobtz/py-dazsubset/issues/4),
with one sub-issue per stage;
[PyPI-release (#18)](https://github.com/pedrobtz/py-dazsubset/issues/18).

Adapted from the `pkg-roadmap` skill for R packages, as `py-dazmodel`'s
and `py-dazflow`'s roadmaps are: GitHub Actions running pytest replace
r-actions, and a PyPI release replaces the CRAN submission. Python
packages have no card on the First releases board.

## Starting point

As of 2026-12-17 the repository has no commits. It holds
`.agents/design.md` (revised the same day after a critical review),
this roadmap, `CLAUDE.md` and an unexecuted
`docs/user_guide/get-started.qmd`. No `pyproject.toml`, source, tests or
CI. `dazmodel`, which 0.1 writes its files through, has no release yet.

## Scope of 0.1.0

The 0.1 column of design [§4.1](design.md#41-features-by-version):
candidates, one common sample, the NumPy engine from its steps, the
rules without the finalist-only ones, BIC and EBIC with families, the
finalists' refit and the `dazmodel` file, and the audit trail without
`replay`. Everything else is under [After 0.1.0](#after-010).

## CI policy

- **`quick`**, under five minutes: `ruff check`, `ruff format --check`,
  and pytest in random order (pytest-randomly, seed printed) with
  coverage, on Ubuntu, Python 3.13, latest dependencies, every oracle
  installed.
- **`full`**: pytest on Ubuntu and Windows × Python 3.12–3.14 and macOS ×
  3.12 and 3.14; a lowest-direct-dependencies job
  (`uv run --resolution lowest-direct`); build sdist and wheel,
  `twine check`, and, from Stage 8, the example search run from the
  installed wheel.

Pull requests run `quick`; pushes to `main` and pull requests labelled
`full-ci` run `full`. A pull request's superseded runs are cancelled; a
push to `main` never is. Documentation-only pull requests (Markdown,
`.agents/`) skip the tests. A stage earns `full` only when the full set
checks something the stage introduces and later stages build on.

## Stages

| Stage | Title | CI | Issue | Pull request | Done |
| --- | --- | --- | --- | --- | --- |
| 0 | [Package identity](#stage-0--package-identity) | quick | [#5](https://github.com/pedrobtz/py-dazsubset/issues/5) | [#19](https://github.com/pedrobtz/py-dazsubset/pull/19) | 2026-12-17 |
| 1 | [Candidates and the common sample](#stage-1--candidates-and-the-common-sample) | quick | [#6](https://github.com/pedrobtz/py-dazsubset/issues/6) | [#20](https://github.com/pedrobtz/py-dazsubset/pull/20) | 2026-12-17 |
| 2 | [Moments, fits and collinearity](#stage-2--moments-fits-and-collinearity) | full | [#7](https://github.com/pedrobtz/py-dazsubset/issues/7) | [#21](https://github.com/pedrobtz/py-dazsubset/pull/21) | 2026-12-17 |
| 3 | [Naive engine and custom steps](#stage-3--naive-engine-and-custom-steps) | quick | [#8](https://github.com/pedrobtz/py-dazsubset/issues/8) | [#22](https://github.com/pedrobtz/py-dazsubset/pull/22) | 2026-12-17 |
| 4 | [Rules and attrition](#stage-4--rules-and-attrition) | quick | [#9](https://github.com/pedrobtz/py-dazsubset/issues/9) | [#25](https://github.com/pedrobtz/py-dazsubset/pull/25) | 2026-12-17 |
| 5 | [Criteria and families](#stage-5--criteria-and-families) | quick | [#10](https://github.com/pedrobtz/py-dazsubset/issues/10) | [#26](https://github.com/pedrobtz/py-dazsubset/pull/26) | 2026-12-17 |
| 6 | [Finalists' refit](#stage-6--finalists-refit) | quick | [#11](https://github.com/pedrobtz/py-dazsubset/issues/11) | [#27](https://github.com/pedrobtz/py-dazsubset/pull/27) | 2026-12-17 |
| 7 | [Search, result and the file](#stage-7--search-result-and-the-file) | full | [#12](https://github.com/pedrobtz/py-dazsubset/issues/12) | [#30](https://github.com/pedrobtz/py-dazsubset/pull/30) | 2026-12-17 |
| 8 | [Examples and documentation site](#stage-8--examples-and-documentation-site) | quick | [#13](https://github.com/pedrobtz/py-dazsubset/issues/13) | [#33](https://github.com/pedrobtz/py-dazsubset/pull/33) | 2026-12-17 |
| 9 | [Assurance](#stage-9--assurance) | quick | [#14](https://github.com/pedrobtz/py-dazsubset/issues/14) | [#36](https://github.com/pedrobtz/py-dazsubset/pull/36) | 2026-12-17 |
| 10 | [Full CI](#stage-10--full-ci) | full | [#15](https://github.com/pedrobtz/py-dazsubset/issues/15) | [#38](https://github.com/pedrobtz/py-dazsubset/pull/38) | 2026-12-17 |
| 11 | [v0.1.0 readiness](#stage-11--v010-readiness) | full | [#16](https://github.com/pedrobtz/py-dazsubset/issues/16) | [#72](https://github.com/pedrobtz/py-dazsubset/pull/72) | |
| 12 | [Review](#stage-12--review) | full | [#17](https://github.com/pedrobtz/py-dazsubset/issues/17) | | |

The two `full` feature stages:

- **Stage 2:** every later stage compares stage-1 numbers with
  statsmodels to 1e-8 (design §10.1), so the fits from moments and the
  pivot test must agree on every OS, Python version and the lowest NumPy
  before anything is built on them.
- **Stage 7:** the search id must be the same on every machine (design
  §10.3), and the file the installed wheel writes must load in
  `dazmodel` everywhere, before the examples and documentation freeze
  them.

## Stage 0 — Package identity

**Issue.** [#5](https://github.com/pedrobtz/py-dazsubset/issues/5), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `quick`.

**Goal.** An installable, empty `dazsubset` on `main`, licensed, linted
and checked by CI on every pull request.

**Work.**

- `pyproject.toml` (hatchling, `requires-python = ">=3.12"`, MIT, project
  URLs, classifiers; dependencies `numpy`, `pandas`, `statsmodels` and
  `dazmodel`, the last from `[tool.uv.sources]` as a git dependency pinned
  to a `py-dazmodel` commit until it is on PyPI), a dev group with ruff,
  pytest, pytest-randomly, pytest-cov, pytest-xdist, hypothesis and
  jsonschema; `src/dazsubset/__init__.py` with `__version__` from
  package metadata; `uv.lock`. The build backend changes when the kernel
  arrives (0.3, Q2).
- `LICENSE` (MIT); `.agents/`, `docs/` and `CLAUDE.md` excluded from the
  sdist.
- `tests/conftest.py` with hypothesis profiles `quick` and `full` from
  `HYPOTHESIS_PROFILE`, and a `brute` helper module for the brute-force
  oracles of later stages (every subset of a small space fitted by
  `numpy.linalg.lstsq` and by statsmodels).
- `.github/workflows/ci.yml` with both profiles, the `full-ci` label
  switch, the documentation-only skip and a `concurrency` block; labels
  `full-ci`, `ci:docs`, `stage` and `gap` created.
- `CHANGELOG.md` with `## Unreleased`; the `CLAUDE.md` commands section
  filled; `.agents/assurance.md` from `templates/assurance.md` in
  `pedrobtz/packages`, adapted for Python as `py-dazmodel`'s is, declaring
  `emits` (the `dazmodel` file and its sidecar); `compiled` waits for the
  kernel.

**Tests.**

- The package imports and `dazsubset.__version__` equals the installed
  metadata version: `importlib.metadata`, in `tests/test_package.py`.
- The `brute` helper's fits equal statsmodels OLS on a generated space:
  statsmodels oracle, in `tests/test_brute.py`.

**Exit criteria.**

- The quick profile is green on the pull request in under five minutes.
- `uv build` produces an sdist without `.agents/`.
- Both tests exist and were seen to fail before what they check was
  wired.

**Design.** [§4](design.md#4-scope), [§15](design.md#15-decisions) (D23).

## Stage 1 — Candidates and the common sample

**Issue.** [#6](https://github.com/pedrobtz/py-dazsubset/issues/6), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `quick`.

**Goal.** A `Candidates` declaration bound to a frame gives the candidate
columns, the target, the fixed terms and one common sample, or an error
that names the series and the period.

**Work.**

- `ds.Candidates(target, target_chain, chains, lags, tags, signs, fixed,
  holdout)` as a frozen declaration with `to_dict()` and `from_dict()`;
  mappings by series, tag and `"*"`; chains through `dazmodel`'s text
  form and `dm.Chain`; `ds.trend`.
- Binding to a frame indexed by period (M, Q or Y): the transformed
  target, every candidate term (series, chain, lag) and every fixed term
  as columns; the common sample with the holdout removed;
  `space.sample`; `space.sample_cost()`.
- Term names in `dazmodel`'s equation form.
- Refusals: a frame without a period index, an interior gap, the target
  among the candidates, a chain outside its domain, a target chain
  without a `dazmodel` correction.

**Tests.**

- Candidate columns equal the same terms built by hand with pandas
  (`diff`, `shift`, `pct_change`, `log`, logit) for every chain of the
  test spaces: pandas oracle, in `tests/test_candidates.py`.
- The common sample equals `dropna` on the frame of every column the
  search reads, minus the holdout; each period `sample_cost()` reports
  for a series is gained by dropping that series: equivalent inputs, in
  `tests/test_sample.py`.
- A term's name equals its spelling in `Model.equation()` of a
  `dazmodel` model exported with that term: `dazmodel` oracle, in
  `tests/test_candidates.py`.
- Each refusal above raises with the series and period it names: in
  `tests/test_sample.py`.
- `from_dict(to_dict())` gives an equal declaration (hypothesis): round
  trip, in `tests/test_candidates.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The quick profile is green.

**Design.** [§5.2](design.md#52-the-sample),
[§7.1](design.md#71-candidates), [§4.2](design.md#42-non-goals).

## Stage 2 — Moments, fits and collinearity

**Issue.** [#7](https://github.com/pedrobtz/py-dazsubset/issues/7), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `full` — every later stage checks its numbers against
statsmodels to 1e-8, so the fits from moments must agree on every OS,
Python version and the lowest NumPy first.

**Goal.** Any subset's fit, with the intercept and the fixed terms, comes
from the moments and agrees with statsmodels; collinear subsets are
refused by the pivot test.

**Work.**

- `ds.moments(space, df)`: standardised rows, block moments and the
  moments of any union of blocks; the centred G, c and s; fixed terms
  partialled out by the Schur complement.
- The fit of one subset and of a batch: β on the caller's scale, α, RSS,
  σ̂² and the homoskedastic covariance, through a batched Cholesky with
  the pivot test (`tol`, default 1e-8) and the pivot VIF.
- Fold moments are formed here for later stages (CV is 0.2), and tested
  now, because the review's finding R1 is in exactly this algebra.

**Tests.**

- β, α, RSS and the covariance of every subset of a generated space, with
  and without fixed terms, equal statsmodels OLS on the same rows to
  1e-10 (hypothesis): statsmodels oracle, in `tests/test_moments.py`.
- The moments of a union of blocks equal those computed from its rows,
  and a fold's fit equals statsmodels on the training rows alone:
  statsmodels oracle, in `tests/test_moments.py`.
- The exactly collinear triple `x[t]`, `x[t-1]`, `diff(x, lag=1)[t]` is
  refused; pivots at `tol` × 0.5, `tol` and `tol` × 2 straddle the limit;
  pivot VIFs equal statsmodels' `variance_inflation_factor`: statsmodels
  oracle, in `tests/test_collinearity.py`.
- Rescaling or shifting a candidate column leaves β on the caller's
  scale unchanged: equivalent inputs, in `tests/test_moments.py`.

1e-10 is measured as design §5.1 ("Precision") and D25 state, settled
2026-12-17 in this stage: on spaces whose correlation matrix has κ ≤ 1e4,
values near zero on their natural scale, and 10 κ ε above κ = 1e4, since
the normal equations are accurate to κ ε by construction.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The pivot tolerance's row in `.agents/assurance.md` (Limits) names
  its straddling test.
- A full-profile run is green on the pull request.

**Design.** [§5.1](design.md#51-block-moments),
[§5.3](design.md#53-collinearity), [§5.4](design.md#54-cross-validation-02)
(fold moments only).

## Stage 3 — Naive engine and custom steps

**Issue.** [#8](https://github.com/pedrobtz/py-dazsubset/issues/8), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `quick`.

**Goal.** `ds.engine.numpy()` enumerates, fits, scores and keeps every
subset of a space through its five replaceable steps, and gives the same
ranked list as brute force.

**Work.**

- The step protocol and base classes (`ds.steps.Enumerate`, `Filter`,
  `Fit`, `Score`, `Keep`), `Batch`, `Context` and `ds.Fitted`; plain
  functions accepted.
- Defaults: base-first `Combinations` with index generation in NumPy,
  `OLS` from moments, a provisional RSS score per size (Stage 5 brings
  the criteria), a bounded `TopN` (Stage 5 brings families).
- `ds.engine.numpy(...)`; the count of subsets before the search and the
  refusal above 1e9 without `allow_large=True`.
- One rescoring routine; ties within a relative 1e-10 broken by
  lexicographic index; the seeded `ctx.rng`.
- Recording each step for `set.search.steps`: name and parameters, or
  `module:qualname`, the source hash and `to_dict()`; `"replayable":
  false` with a custom step. `engine="compiled"` is an error in 0.1, and
  names the custom step when there is one.

**Tests.**

- The engine's ranked list equals brute force over every subset of size
  1 to 4 of generated spaces (hypothesis): `brute` oracle, in
  `tests/test_engine.py`.
- A custom step that reimplements a default (a function and a subclass)
  gives the same list as the default: equivalent inputs, in
  `tests/test_steps.py`.
- The same seed gives the same list, a different batch size gives the
  same list, and exact ties come out in lexicographic order: in
  `tests/test_engine.py`.
- The subset count equals `math.comb` sums for spaces with and without
  `one_per_base`; spaces of limit − 1, limit and limit + 1 subsets
  straddle the refusal (counted, never enumerated): in
  `tests/test_size.py`.
- A custom step's record holds its qualified name and source hash and
  marks the search not replayable: in `tests/test_steps.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The size limit's row in `.agents/assurance.md` names its test.
- The quick profile is green.

**Design.** [§6](design.md#6-search-engines),
[§6.1](design.md#61-numpy-engine), [§6.3](design.md#63-custom-searches),
[§6.4](design.md#64-the-size-of-the-search).

## Stage 4 — Rules and attrition

**Issue.** [#9](https://github.com/pedrobtz/py-dazsubset/issues/9), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `quick`.

**Goal.** Every 0.1 rule of the design filters subsets as a brute-force
predicate would, serialises as data, and counts what it rejects.

**Work.**

- `require` (series and term), `exclude`, `one_per_base`, `at_least` and
  `at_most` (by tag or list), `max_abs_corr`, `max_vif`, signs from the
  declaration and `ds.sign(..., chain=)`, `ds.custom`.
- `to_dict()` and `ds.rule_from_dict()` for every rule.
- Attrition per size: admitted by the structural rules, rejected by each
  rule, rejected as collinear, scored, kept.
- Refusal of a sign on a series that may enter more than once.

**Tests.**

- Each rule's verdict on every subset of generated spaces equals an
  independent predicate written in plain Python over term metadata and
  statsmodels fits (hypothesis): brute-force oracle, in
  `tests/test_rules.py`.
- `rule_from_dict(r.to_dict())` equals `r` for every rule (hypothesis):
  round trip, in `tests/test_rules.py`.
- Attrition counts equal brute-force counts, and admitted equals rejected
  plus scored for every size: in `tests/test_attrition.py`.
- A sign on a series without `one_per_base` is refused by name: in
  `tests/test_rules.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The quick profile is green.

**Design.** [§7.2](design.md#72-rules), [§10.3](design.md#103-audit-trail)
(attrition).

## Stage 5 — Criteria and families

**Issue.** [#10](https://github.com/pedrobtz/py-dazsubset/issues/10), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `quick`.

**Goal.** Subsets are ranked by BIC or EBIC as the design defines them,
and kept by family, so the shortlist holds alternatives, not lags of one
model.

**Work.**

- `ds.bic()` and `ds.ebic(gamma=)` as `Score` steps, with τ_k from the
  enumeration's count under the structural rules; AIC and BIC reported
  as statsmodels computes them.
- The `Families(top, variants)` keep step; `top` counts families overall.
- The reference rows: constant and fixed terms, then fixed and required
  terms.

**Tests.**

- AIC and BIC of every subset equal statsmodels' `aic` and `bic` of the
  same fit: statsmodels oracle, in `tests/test_criteria.py`.
- τ_k equals the brute-force count of admissible subsets, and EBIC equals
  BIC + 2γ log τ_k: brute-force oracle, in `tests/test_criteria.py`.
- The kept families and their variants equal a brute-force grouping of
  the full ranked list (hypothesis): in `tests/test_families.py`.
- The reference rows equal statsmodels fits of those terms: in
  `tests/test_criteria.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The quick profile is green.

**Design.** [§8.1](design.md#81-stage-1-scores-for-every-subset),
[§14.2](design.md#142-open-questions) (Q12),
[§15](design.md#15-decisions) (D24).

## Stage 6 — Finalists' refit

**Issue.** [#11](https://github.com/pedrobtz/py-dazsubset/issues/11), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `quick`.

**Goal.** Each finalist is refitted by statsmodels with HAC errors and
becomes a `dazmodel` model through `dm.from_statsmodels`, with a check
that the refit is the model the search scored.

**Work.**

- The refit on the raw rows of the common sample, holdout excluded:
  `statsmodels.OLS`, `cov_type="HAC"`, `maxlags = floor(4 (n/100)^(2/9))`
  or the caller's value, recorded.
- The RSS check against stage 1 to a relative 1e-8, failing with both
  values.
- Export with `dm.from_statsmodels(res, name=, data=, target=, terms=)`;
  `inputs.<series>.expected_sign`, `fit` (scores) and `provenance`
  (`producer`, `inference: "post_selection_naive"`).
- `Finalist.to_statsmodels()` returning the refit.

**Tests.**

- The refit's parameters and HAC covariance equal a statsmodels fit
  written independently in the test from the same columns: statsmodels
  oracle, in `tests/test_refit.py`.
- An RSS perturbed by a relative 0.5e-8, 1e-8 and 2e-8 straddles the
  check: in `tests/test_refit.py`.
- The exported model loads in `dazmodel` and its predictions on new data
  equal the refit's `predict`: `dazmodel` and statsmodels oracles, in
  `tests/test_refit.py`.
- `provenance.inference` and every `expected_sign` are written: in
  `tests/test_refit.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The RSS check's row in `.agents/assurance.md` (Limits) names its test.
- The quick profile is green.

**Design.** [§10.1](design.md#101-how-a-finalist-becomes-a-model).

## Stage 7 — Search, result and the file

**Issue.** [#12](https://github.com/pedrobtz/py-dazsubset/issues/12), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `full` — the search id must be the same on every OS and Python
version, and the installed wheel's file must load in `dazmodel`
everywhere, before Stage 8 freezes them in examples.

**Goal.** `ds.search(space, df, ...)` runs end to end and writes one
`dazmodel` file with its sidecar, and every model a reviewer asks about
has an answer.

**Work.**

- `ds.search` with the arguments of design §12; the result: `table()`
  with the reference rows, `by_size()`, `attrition()`, `explain()`,
  positions and ranks, `compare()`, `to_modelset(n=)`, `save(path, n=)`;
  `progress=`; Ctrl-C giving an incomplete result that refuses to save.
- The file: `set.kind: "search"`, models named `<target>-<rank>`,
  `entries` with `rank` and `tie_group`, `set.search` and the unhashed
  `set.run`.
- The search id, the `dazsubset.frame/1` fingerprint, and the sidecar
  (`<stem>.results.jsonl`, Parquet with pyarrow) with its SHA-256 in
  `set.search`.

**Tests.**

- A saved file loads with `dm.load`, which validates its schema, ids and
  checks, and validates against `dazmodel`'s published JSON Schema with
  `jsonschema`: `dazmodel` and `jsonschema` oracles, in
  `tests/test_file.py`.
- The search id equals the hash of `dm.canonical` of the inputs the
  design lists, computed in the test; it is the same in two processes,
  with two batch sizes and with `set.run` changed: equivalent inputs, in
  `tests/test_audit.py`.
- The sidecar's SHA-256 recomputed with `hashlib` equals the stored one,
  and its rows equal the result's full list: in `tests/test_file.py`.
- `explain` gives the rank of a kept model and the first rejecting rule
  of a rejected one, as the brute-force predicates do: brute-force
  oracle, in `tests/test_explain.py`.
- A step that raises `KeyboardInterrupt` gives an incomplete result whose
  `save` is refused: in `tests/test_search.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The `emits` rows of `.agents/assurance.md` name these tests.
- A full-profile run is green on the pull request.

**Design.** [§10.2](design.md#102-the-file),
[§10.3](design.md#103-audit-trail), [§12](design.md#12-python-api-sketch).

## Stage 8 — Examples and documentation site

**Issue.** [#13](https://github.com/pedrobtz/py-dazsubset/issues/13), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `quick`.

**Goal.** A synthetic quarterly data set with a known model, an executed
Get started page and the API reference, as `py-dazmodel`'s site.

**Work.**

- `tools/make_examples.py`: `examples/macro.csv`, quarterly series from a
  documented, seeded generating model with persistent drivers, and
  `examples/default_rate_search.json` with its sidecar from a real
  search.
- `docs/great-docs.yml` with the reference groups, `README.md` as the home
  page, `docs/user_guide/get-started.qmd` run for real with its output
  pasted; numpy-style docstrings on every public name.
- `.github/workflows/docs.yml`: build on pull requests, deploy to GitHub
  Pages from `main`.
- The full profile's package job runs the example search from the
  installed wheel.

**Tests.**

- The generating model's family is among the top families of the
  example search: the generator's known model, in
  `tests/test_examples.py`.
- Rerunning `tools/make_examples.py` reproduces `examples/`: in
  `tests/test_examples.py`.
- Every Python block of `get-started.qmd` and the README prints the output
  pasted after it: in `tests/test_guide.py`.
- Every public name is in a reference group and documents each
  parameter: in `tests/test_docs.py`.

**Exit criteria.**

- Every test above exists and was seen to fail.
- The docs workflow builds the site on the pull request.
- The quick profile is green.

**Design.** [§12](design.md#12-python-api-sketch).

## Stage 9 — Assurance

**Issue.** [#14](https://github.com/pedrobtz/py-dazsubset/issues/14), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `quick`.

**Goal.** No new features. Every boundary, object and limit has its
oracle, and the gaps found are filed.

**Work.**

- Every row of `.agents/assurance.md` filled: the candidate columns and
  sample, moments and fits, the pivot test, the engine, each rule, the
  criteria, the refit, the file, the search id and the sidecar; the
  limits (pivot tolerance, size refusal, RSS check, tie tolerance).
- Mutation testing with mutmut on the moments, the pivot test, the rules
  and the criteria, on a schedule and on a `mutation` label
  (`.github/workflows/mutation.yml`); survivors read.
- The hypothesis `full` profile run in the full profile's test jobs.

**Tests.**

- Each survivor that marks a missing oracle gets a test or an issue
  labelled `gap`.

**Exit criteria.**

- Every row of `.agents/assurance.md` filled.
- Every remaining `gap #<issue>` closed or moved under After 0.1.0 with
  a reason.

**Design.** [§15](design.md#15-decisions).

## Stage 10 — Full CI

**Issue.** [#15](https://github.com/pedrobtz/py-dazsubset/issues/15), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `full`.

**Goal.** No new features. Everything the full profile finds on `main` is
fixed.

**Work.**

- Start from the full run on the last feature merge.
- Fix every platform, Python-version and lowest-dependencies failure.
- Coverage floor set in CI at the level reached (at least 95%).

**Tests.**

- None new beyond the fixes' regressions.

**Exit criteria.**

- A full-profile run is green on the pull request and on the merge
  commit.

**Design.** [§4.1](design.md#41-features-by-version).

## Stage 11 — v0.1.0 readiness

**Issue.** [#16](https://github.com/pedrobtz/py-dazsubset/issues/16), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `full`.

**Goal.** The package is ready to publish.

**Work.**

- `dazmodel` from PyPI with a lower bound, the git source removed, and
  every dependency's lower bound checked by the lowest-direct job.
- `version = "0.1.0"`; `CHANGELOG.md` 0.1.0 section.
- `.github/workflows/release.yml`: build, then publish with PyPI trusted
  publishing on a `v*` tag, behind a `pypi` environment; a manual
  TestPyPI dispatch that installs the upload into a clean environment
  and runs the example search.
- README: installation from PyPI, badges.

**Tests.**

- Installed-wheel smoke run, in the full profile's package job.

**Exit criteria.**

- `twine check --strict` passes on the sdist and wheel.
- The TestPyPI package installs and runs the example search.
- A full-profile run is green on the merge commit.

**Design.** [§4.1](design.md#41-features-by-version),
[§15](design.md#15-decisions) (D23).

**Status (2026-12-18).** Everything but the switch to `dazmodel` from
PyPI is on the stage's pull request: version 0.1.0, the changelog
section (dated on release day), `release.yml`, the README, `py.typed`
and the packaging review, with the `py-dazmodel` pin moved to 909d3e3.
The switch (the git source removed, `dazmodel>=0.1.0` from PyPI, `uv
lock`) is the pull request's last commit, made once `dazmodel` 0.1.0 is
on PyPI; the TestPyPI criterion waits for it and for the trusted
publishers.

## Stage 12 — Review

**Issue.** [#17](https://github.com/pedrobtz/py-dazsubset/issues/17), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazsubset/issues/4).

**CI.** `full`.

**Goal.** No new features. The release candidate is reviewed twice.

**Work.**

1. Critical review of code, tests and style (`/code-review` and
   `review-testing`), with a statistical review of the moments, criteria
   and refit against design §5, §8.1 and §10.1. Blocking and required
   findings become sub-issues of this issue, fixed in pull requests that
   close them.
2. Packaging review after those fixes: metadata, sdist and wheel
   contents, README rendering on PyPI, supported versions matching CI.

**Tests.**

- Each fix carries a regression test.

**Exit criteria.**

- Every blocking and required finding closed; packaging review clean;
  `CHANGELOG.md` reflects user-visible fixes.
- A full-profile run green on `main`, whose head becomes the release
  commit.

No pull request closes this issue; it closes when both reviews are done.

**Design.** [§15](design.md#15-decisions).

## After 0.1.0

- [§8.2](design.md#82-stage-2-finalists-02-refit-in-01): holdout scores,
  finalist diagnostics, finalist-only rules (`max_p`, `sign_stable`),
  scenario paths and effect sizes (0.2).
- [§5.4](design.md#54-cross-validation-02): CV on the shortlist (0.2);
  the fold moments are built and tested in Stage 2.
- [§8.3](design.md#83-robustness-of-the-search-itself-02): the search
  null, inclusion shares and tie groups beyond singletons (0.2).
- [§10.3](design.md#103-audit-trail): `ds.replay` (0.2).
- [§9](design.md#9-challenging-a-production-model-02): `challenge`, once
  `dazmodel` has challenge sets (0.2).
- [§6.2](design.md#62-compiled-engine-03): the compiled kernel, threads
  and prefix pruning, AICc, CV for every subset (0.3, Q2).
- [§11](design.md#11-integration-with-dazflow): the `dazflow` plugin, a
  decision in `dazflow`'s design (Q5, Q6, Q9).
- [§8.1](design.md#81-stage-1-scores-for-every-subset) and
  [§14.2](design.md#142-open-questions) Q16: Mallows' Cp, adjusted R²
  and the greedy methods `forward`, `backward` and `seqrep` (0.2, D47).
- [§14.2](design.md#142-open-questions): Q13 to Q17.

## Blocking open questions

- **`dazmodel` 0.1.0 on PyPI** blocks Stage 11: a PyPI package cannot
  depend on a git source. Until then every stage depends on a pinned
  `py-dazmodel` commit. No feature stage waits on it.
- **Trusted publisher.** The PyPI release needs a trusted publisher on
  PyPI (repository `pedrobtz/py-dazsubset`, workflow `release.yml`,
  environment `pypi`) and on TestPyPI (environment `testpypi`),
  registered by the maintainer before Stage 11's TestPyPI criterion can
  hold.
