# CLAUDE.md

<!-- markdownlint-disable-next-line MD013 -->
This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`dazsubset` finds small, interpretable linear regressions for time
series (2 to 5 terms out of tens to a few hundred candidates) by
searching subsets under rules the user declares: required series, one
form per series, tag quotas, correlation and VIF limits, expected signs.
It scores every subset from moments on one common sample, keeps the top
families of models, refits the finalists with statsmodels, and writes
them through `dm.from_statsmodels` as one `dazmodel` file (RFC 0090,
`pedrobtz/py-dazmodel`) for review and production. It also challenges a
model already in production with a search around it (design §9, 0.2).
Python 3.12+, with NumPy, pandas, statsmodels and `dazmodel`; the only
compiled part is the search kernel `dazsubset._kernel` (0.3, C99 or
Rust, Q2), and the NumPy engine, built from replaceable steps
(§6.3), works where no wheel exists. MIT. It handles no cross-sections,
GLMs, panel models, interactions or lagged targets, does no automatic
feature engineering, and gives a shortlist with evidence, not a final
model (design §4).

## Shared conventions

<!-- r-skills: shared-rules -->

The shared rules come from the [r-skills](https://github.com/pedrobtz/r-skills)
plugin's `rules/`, loaded at session start because of the marker above: the
common part and the Python part. Never copy them here. Where this file and a
shared rule disagree, this file wins. Cloud sessions run without them.

## Where things are decided

- `.agents/design.md` is the single source of truth for what the package
  is and why: scope by version (§4.1), formulation (§5), engines and
  custom steps (§6), candidates and rules (§7), ranking and validation
  (§8), challenges (§9), output and audit trail (§10), `dazflow` (§11),
  API (§12), open questions (§14.2) and decisions (§15, D1 to D46). A
  decision changes the design, with a dated one-line reason. It was
  adopted from RFC 0089 in `pedrobtz/packages`, which becomes a pointer
  here, and revised on 2026-12-17 after a critical review.
- `.agents/roadmap.md` owns the order of work: stages, exit criteria, CI
  tiers and issue links. Each stage is a sub-issue of `v0.1.0`, closed by
  one pull request titled like the stage, with `Closes #<n>`.
- The file format, transformations, ids and scoring are `dazmodel`'s
  (its design §5 to §8 and §10.2). `dazsubset` adds nothing to the
  format; a field it needs is proposed in `py-dazmodel` (Q17). Where the
  two designs disagree on a `dazmodel` call or field, `dazmodel`'s design
  wins. Cite its sections (dazmodel §n), not RFC 0090's, whose numbering
  the revision changed.

## Current state

Names (#61, 2026-12-18, D46): `ds.search(method="exhaustive")`, the
only method of 0.1, recorded in `set.search` and hashed into the search
id (which moved every id once); the naive engine renamed the NumPy
engine (`ds.engine.numpy()`, `NumpyEngine`, `engine="numpy"`), no alias.
Review suggestions (#51 to #63, 2026-12-18, D41 to D45): the public
parameters renamed before 0.1.0 (`ds.engine.numpy(enumerate_step=,
filter_step=, fit_step=, score_step=, keep_step=)`, `value` for the
rules' limits and `ds.sign`, `mom` for the moments), the engine's checks
before the first batch (an uncounted size needs `allow_large`, K < n for
every size, a search with no subset refused), `engine="compiled"` a
`NotImplementedError`, one term's VIF exactly 1, `BoundCandidates`
read-only and `to_statsmodels()` a copy, and every Raises and Returns
section checked by `tests/test_docs.py`.
Stage 10 (#15, 2026-12-17): full CI, green on every leg of the full
profile; the coverage floor, 99%, set in the quick and full test jobs
(`--cov-fail-under`); and #28: the refit's RSS check allows the
rounding the stage-1 RSS carries on its own scale,
`max(1e-8 RSS, 1e-13 TSS (1 + ‖b‖₁)²)` (D36).
Stage 11 (#16, 2026-12-18): version 0.1.0, `dazmodel>=0.1.0` from PyPI, `.github/workflows/release.yml` (TestPyPI on dispatch,
then the example search from the upload; PyPI on a `v*` tag; trusted
publishing, environments `testpypi` and `pypi`), `py.typed`, the README
from PyPI. `release.yml` refuses to publish while `dazmodel` has a git
source.
Stage 9 (#14, 2026-12-17): assurance, no new feature. Mutation testing
with mutmut on the moments, the fits and their pivot test, the rules and
the criteria (`.github/workflows/mutation.yml`, `[tool.mutmut]`), its
survivors read in `.agents/assurance.md` (Mutation), and tests for the
survivors and the coverage gaps that marked a missing oracle.
Stage 8 (#13, 2026-12-17): the documentation site (great-docs,
`docs/great-docs.yml`, README as the home page, the executed
`docs/user_guide/get-started.qmd`, a reference group for every public
name, `.github/workflows/docs.yml`), numpy docstrings with every
parameter on every public name, and `examples/`: synthetic quarterly
series from a known model (`macro.csv`) and the page's saved search
(`default_rate_search.json`, JSON Lines sidecar), both written by
`tools/make_examples.py`. Stage 7 (#12, 2026-12-17): `ds.search(space, df, k, ...)` and its
result `ds.SearchResult` (a read-only sequence of finalists with
`table`, `by_size`, `attrition`, `explain` giving `ds.Explanation`,
`compare`, `to_modelset`, `save`), the search id, the data
fingerprint, the `dazmodel` file with `set.search` and `set.run`, its
sidecar (Parquet with pyarrow, else JSON Lines) and its SHA-256,
`progress=` and Ctrl-C (D32 to D34). Stage 6 (#11): the finalists'
refit and export, `ds.finalists(mom, df, ranking, rules=, maxlags=)`
giving `ds.Finalist`s (`to_statsmodels()`, the HAC refit;
`to_dazmodel()`, the model through `dm.from_statsmodels`), the RSS
check and `ds.RefitError` (D31). Stage 5 (#10): the criteria (`ds.bic`, `ds.ebic`, the
default `ds.steps.EBIC`), the default keep step `ds.steps.Families`
(`variants=` beside `top=`), and on `Ranking` the AIC and BIC, the
families (`family`, `leaders()`), n, τ_k (`tau`) and the reference rows
(`reference`). Stage 4 (#9): the rules of
design §7.2 as data (`ds.require`, ..., `ds.custom`,
`ds.rule_from_dict`, `ds.rules`, `ds.RuleError`), applied by the engine
(`rules=`), and the attrition counts (`Ranking.attrition`). Stage 3 (#8)
gave the NumPy engine from its five steps (`ds.engine.numpy`,
`ds.steps`, `ds.Fitted`), the size refusal, the rescoring with its tie
rule and the step records. Stage 2 (#7) gave `ds.moments` and the fits from moments
(`Moments`, `SubsetFit`, `BatchFit`), with the pivot test and fold
statistics (`restrict`). Stage 1 (#6) gave the
`Candidates` declaration, its binding to a frame (`BoundCandidates`:
terms, columns and one common sample, `sample_cost()`) and the refusals
of design §5.2 and §7.1. Stage 0 (#5) gave the package, its CI and the
brute-force test helper. The roadmap in `.agents/roadmap.md`, written by
`pkg-roadmap`, takes it to v0.1.0. `dazmodel` comes from PyPI
(`dazmodel>=0.1.0`); `uv lock --upgrade-package dazmodel` moves the lock.

## Versions and dependents

`v0.1.0` issue: created by `pkg-roadmap`. 0.1 needs `dazmodel` 0.1.0
or later (on PyPI), whose schema already accepts `set.kind: "search"`;
`challenge` (0.2) needs its challenge sets. Dependents: none yet.
`dazflow` (RFC 0079, 0.1.0 released 2026-11-26) may call it from its
`build` step as a search plugin, which is `dazflow`'s decision (Q5).

## Commands

```sh
uv sync                                  # the package, its dependencies and the dev group
uv run pytest                            # random order (pytest-randomly prints the seed)
uv run pytest -n auto --cov=dazsubset --cov-fail-under=99   # what CI's quick profile runs
HYPOTHESIS_PROFILE=full uv run pytest    # ten times the hypothesis examples
uv run ruff check .
uv run ruff format --check .             # `uv run ruff format .` to apply
uv build                                 # sdist and wheel; the sdist leaves out .agents/, docs/, CLAUDE.md
uv run python tools/make_examples.py     # rewrite examples/ (then check the guide's output)
uv run great-docs build                  # the site, in docs/_site/; needs Quarto on PATH
HYPOTHESIS_PROFILE=mutation uv run mutmut run   # mutation testing ([tool.mutmut]), then
uv run mutmut results                    # the survivors; `mutmut show <name>` prints one's diff
```

mutmut copies the package into `mutants/` (ignored) and forks one
process per mutant. Run it with `HYPOTHESIS_PROFILE=mutation`, as the
workflow does, so a test gives the same verdict against every mutant. On
macOS, set `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` and
`VECLIB_MAXIMUM_THREADS=1` too, as in `py-dazmodel`: a forked child that
calls scipy (through statsmodels) can otherwise crash. Linux, where the
workflow runs, needs neither.

Warnings are errors in pytest (`filterwarnings = ["error"]`). The build
backend is hatchling while the package is pure Python; it changes when
the compiled engine is planned (Q2).

Lint and pytest come from the shared `tests.yml` of
[`py-actions`](https://github.com/pedrobtz/py-actions).
CI is `.github/workflows/ci.yml`, adapted from `py-dazmodel`'s: the
`quick` profile (ruff and pytest with coverage, at least 99%, on Ubuntu,
Python 3.13)
on pull requests, the `full` profile (Ubuntu and Windows × 3.12 to 3.14,
macOS × 3.12 and 3.14, lowest direct dependencies, highest
dependencies, sdist and wheel with `twine check`) on pushes to `main`, on dispatch and on pull requests
labelled `full-ci`. A pull request of Markdown and `.agents/` only, other
than `README.md`, skips every job after `changes`. The full profile's
package job also installs the wheel in a fresh environment and runs
`tests/test_examples.py` there.

The highest-dependencies job (`highest`, Ubuntu, Python 3.14) runs
`uv lock --upgrade` and the suite on the newest release of every
dependency, where the other test jobs run on `uv.lock`'s. Its first step
prints what moved. `.github/workflows/upstream.yml` runs the same job
every Monday and on dispatch, so a new `dazmodel`, NumPy, pandas or
statsmodels release is tested with no push here: `dazsubset` reads two
private `dazmodel` functions (`_dazmodel.py`, until Q17), so a `dazmodel`
release can break it without changing the file format. A red run there
means fixing `dazsubset`, or bounding the dependency, in a patch release.

The site is `.github/workflows/docs.yml`, as `py-dazmodel`'s: great-docs
(locked in the dev group) and Quarto 1.11.9 build it on pull requests
that touch what it is made from, and deploy it to GitHub Pages from
`main`. The guide pages are not executed by the build: their output is
pasted, and `tests/test_guide.py` runs every Python block and compares
(numbers to 1e-9). After a change that moves a printed number, rerun the
page and paste the new output; after a change to `tools/make_examples.py`
or to the search, rerun the script too.

Mutation (`.github/workflows/mutation.yml`, roadmap Stage 9): mutmut on
`_moments.py`, `_fit.py`, `_rules.py` and `_criteria.py` against the
test modules `[tool.mutmut]` lists, weekly, on dispatch and on a pull
request labelled `mutation` (never otherwise, and not on a pull request
of Markdown and `.agents/` only). It gates nothing: the survivors are in
the job summary and an artefact, to be read. `.agents/assurance.md`
(Mutation) lists the equivalent survivors with their reasons; a new
survivor that marks a missing oracle gets a test, or an issue labelled
`gap`.

## Architecture

Grows as stages land; see `.agents/design.md` §6, §7 and §13.

- `_candidates.py`: `Candidates`, the frozen declaration (no data, D16),
  `Trend` and `trend`; `to_dict()` / `from_dict()`, equality by
  `dm.canonical(to_dict())`.
- `_space.py`: `Candidates.bind(df)` gives `BoundCandidates` (read-only,
  D45) with
  `target`, `fixed`, `terms` (`Term`), `sample` (`Sample`), `X`, `y`, `F`,
  `frame` and `sample_cost()`. It finds each column's periods by
  arithmetic first, then computes the columns with `dazmodel`'s chains on
  exactly the levels the sample and holdout read. It refuses two terms of
  one name (#44) and a target constant on the sample (#43); `constant`
  and `CONSTANT` (2^16 ε of a column's size, D37) say what constant
  means, for the moments too.
- `_dazmodel.py`: the only module that calls private `dazmodel`
  functions (the equation's term spelling and the target-chain
  correction), until Q17 makes them public.
- `_moments.py`: `moments(space, df)` gives `Moments`: the standardised
  rows `[1, F̃, X̃, ỹ]`, `block`, `union`, `restrict` (a fold, recentred on
  its own rows), `G`, `c`, `s` (sums, fixed terms partialled out by the
  Schur complement), `fit` and `fit_batch`, which put `_fit.ols` on the
  caller's scale.
- `_fit.py`: `cholesky` (batched, with the pivot test: pivot = Cholesky
  pivot / n), triangular `forward`, `backward` and `inverse`, and `ols`,
  the standardised-scale batch fit an engine calls (no `numpy.linalg` on
  a subset's matrix); `SubsetFit` and `BatchFit`, the results.
- `_steps.py` (public as `ds.steps`): `Context` (with `rules`), `Batch`
  (`k` counts the required terms too), `Fitted`; the base classes
  `Step`, `Enumerate` (with `count(ctx)`), `Filter`, `Fit`, `Score`,
  `Keep` (with `kept()` and `shortlist(ranking, ctx)`); the defaults
  `Combinations` (base first, mixed radix in NumPy, only the families the
  structural rules admit), `Rules` (`ctx.rules.verdict == 0`), `OLS`,
  `EBIC` (default) and `BIC`, `RSS`, `Families` (default; holds the
  best 2 × variants of every family, a family being the bits of its
  series) and `TopN`; `_reach`, the tie margin both keep steps hold;
  `bic()`, `ebic()`; `count_subsets`.
- `_criteria.py`: statsmodels' `llf`, `aic`, `bic` from an RSS, n and K;
  `parameters` (K, refused at n); `gamma` (checked); `Reference` and
  `reference(moments, rules)`, the reference rows.
- `_rules.py` (public as `ds.rules`, constructors at the top level): the
  frozen rule classes with `to_dict()`, `rule_from_dict`, and
  `ruleset(rules, mom, sizes)`, which resolves names and gives the
  `RuleSet` steps read as `ctx.rules`: `required`, `excluded`,
  `searchable`, `sign` (in force), `labels`; `admits` (structural),
  `count(k)` (exact, by a count over series, remembered: τ_k), `families` (for
  `Combinations`) and `verdict` (the first rule each row fails, in the
  fixed order `max_abs_corr`, custom, collinear, `max_vif`, signs).
- `_engine.py` (public as `ds.engine`): `numpy(enumerate_step=, ...,
  keep_step=)`, the NumPy engine (a module-level `numpy` beside `import
  numpy as np`: call the package `np` there), and `NumpyEngine` (binds the rules, `check_sizes` and
  `check_size` before the first batch: no residual, no subset at any
  size, above `LIMIT` or not counted, D42; adds the required
  terms to each row, runs each batch through the rules, a custom filter,
  the fit, score and keep, tallying the attrition, then `rescore` and
  `order`, the one tie rule); `Ranking` (with `attrition`, `aic`, `bic`,
  `family`, `leaders()`, `n`, `tau`, `reference`), `Attrition`;
  `record` for `set.search.steps`; `resolve(engine, custom=)`, the 0.1
  refusal of `"compiled"` (`NotImplementedError`, D44). For `ds.search`: `NumpyEngine._run` (the
  search with `progress` and a `stop` it reads before each batch, giving
  a `Run` with `complete`; a batch's counts are merged only once it has
  been through every step), `with_score` (`rank=`, refused when the
  engine was given its own score), `make_contexts` and `judge` (one
  subset through the data rules, filter, fit and score, for `explain`).
- `_refit.py`: `finalists(mom, df, ranking, rules=, maxlags=)`, the
  refit of each entry (statsmodels OLS of the bound `y` on `const`, `F`
  and the subset's columns, HAC with `newey_west(n)` lags by default),
  `check_rss` against `stage1_rss` (the OLS fit from the moments, whatever
  the fit step) with `rounding_scale` (D36), and the export by
  `dm.from_statsmodels` (its parity failure on the fitted values a
  `RefitError` too; `refits` goes on past a failure, D40) with
  `expected_sign`, `fit.score` and `provenance`; `Finalist` holds the
  results and the model (`to_dazmodel(name=, provenance=)` rebuilds it
  through `Model.from_dict`).
- `_audit.py`: the audit trail (design §10.3, D34): `fingerprint`
  (`dazsubset.frame/1:`), `inputs` (the `dazsubset.search/1` document,
  `method` among them, D46)
  and `search_id`; `rows` and `sidecar` (JSON Lines, or Parquet when
  pyarrow imports), `sha256`, `count` (τ_k as JSON holds it).
- `_search.py`: `search(...)`, which checks the arguments (`method` in
  `METHODS`, `("exhaustive",)`, D46), binds, hashes
  the inputs, runs `_run` under `_Interrupt` (a SIGINT handler in the
  main thread during the batches only) and refits `ranking.leaders()`,
  a failed refit going to `refit_errors` with a `RuntimeWarning` (D40);
  `SearchResult` (tables, `explain` through `_rules.first_structural`
  then `_engine.judge`, the set block, `save` serialising the file in
  memory, then writing the sidecar, `<file name>.results.<format>`, and
  the file to temporaries and moving both into place, D39) and
  `Explanation`; `MAX_MODELS`, `dazmodel`'s 1,000 a file.
- `_records.py`: `qualified`, `source_hash` and `state`, how a custom step
  or rule is named and hashed; `state` hashes what a partial, closure or
  defaults bind (D38) and refuses a bound value that is not JSON data.
- `_errors.py`: `CandidatesError(series=, period=)`, `RuleError(series=)`,
  `RefitError(refit=, stage1=, terms=)` (a `RuntimeError`).

## Invariants that are easy to break

All are fixed by the design; each breaks a promise the package makes.

- **Engines return the same ranked subsets.** `numpy` and `compiled`
  differ only in speed (§6): each returns its top N plus a margin, one
  Python routine rescores them, and ties within a relative 1e-10 go to
  the lexicographic index, so the result depends on neither engine nor
  thread count. The method (`"exhaustive"`) is what is searched, the
  engine only how (D46). Custom steps (§6.3) run in the NumPy engine
  only; with the compiled engine they are an error, never a silent
  switch.
- **Stage 1 works on moments, on one common sample.** Every subset is
  scored from the moments of the same consecutive periods, holdout
  excluded (§5.1, §5.2); the raw rows are read again only to refit the
  finalists. Pairwise-complete moments, or a step that needs rows for
  every subset, break both the statistics and the cost model.
- **Cross-validation recentres each fold** from its own moments (§5.4).
  Subtracting a fold from moments centred once fits the wrong model.
- **Stage 1 never supplies numbers to the file.** Finalists are refitted
  by statsmodels OLS with HAC and written through `dm.from_statsmodels`;
  the refit's RSS must match stage 1 to a relative 1e-8, or to
  `1e-13 TSS (1 + ‖b‖₁)²`, the moments' own rounding, when that is
  larger (§10.1, D36). A
  custom `fit` or `score` changes the shortlist only. The one change to
  statsmodels' numbers is the covariance, written `(C + Cᵀ)/2` (D35),
  since its HAC sandwich can miss `dazmodel`'s 1e-10 symmetry.
- **Collinear subsets are rejected, not solved.** The Cholesky pivot
  `1 − R²_j` below 1e-8 rejects a subset (§5.3); never call `solve` on an
  untested matrix.
- **No `np.einsum` sums over an axis of length 0** (no fixed term, the
  empty subset, a sweep's first step): write that sum as 0. NumPy 2.5's
  einsum can read an empty operand's uninitialised buffer, which gave NaN
  intercepts on Windows (D26); `tests/test_moments.py` backs empty
  operands with NaN and fails such a call.
- **Rules are data, and so is everything hashed.** Rules and steps are
  recorded in `set.search`, which the set id hashes; anything that
  depends on the machine or timing goes to the unhashed `set.run`
  (§10.2). A custom step marks the search `"replayable": false`.
- **Sign rules reject; they never constrain estimation**, and signs are
  −1, 0 or 1 per series, as `dazflow` and `dazmodel` hold them (§7.1).
  A sign on a series that may enter one model twice is refused (§7.2).
- **The rules always hold, and count in one order** (§7.2, D29): the
  engine applies them to every batch, a custom filter step only after
  them; a subset is counted by the first of `max_abs_corr`, the custom
  rules, collinear, `max_vif`, signs, the filter, so
  `admitted = Σ rejected + collinear + scored`. Required terms are in
  every row and not in k.
- **Term names are `dazmodel`'s equation form** (`growth(hpi,
  lag=4)[t-2]`). Names are hashed into model ids; another spelling gives
  the same equation another id (§7.1).
- **Every model written says it was selected:** `provenance.inference`
  is `"post_selection_naive"` (§8.3), because its p-values ignore the
  search.

## Testing

`tests/`, one file per area (`test_<area>.py`), named in each roadmap
stage. `tests/conftest.py` loads the hypothesis profile from
`HYPOTHESIS_PROFILE` (`quick` by default, `full` in the full CI
profile, `mutation`, derandomised, in the mutation workflow).
`tests/brute.py` is the brute-force oracle, imported as
`import brute`: `subsets(p, sizes)` (by size, then lexicographic),
`fit` and `fit_all(X, y, sizes, F=None, method="lstsq" | "statsmodels")`
returning `Fit` records (`params` as constant, fixed terms, subset;
`alpha`, `gamma`, `beta`, `rss`, `sigma2`, `cov`, `cov_beta`, `rank`,
`collinear`), and `generate(seed, n, p, f=0, collinear=False)`;
`tests/test_brute.py` holds it to statsmodels. `tests/spaces.py` binds
`generate`'s arrays as a declaration (`frame_of`, `space_of`,
`generated`) and gives `kappa`, the condition number of the terms'
correlation matrix. The engine's tests compare rankings size by size
with `brute.fit_all` sorted by RSS: position i holds a subset whose
brute-force RSS is the i-th smallest, so near ties may swap.
`tests/rulebrute.py` is the rules' oracle: `Space.of(mom)` (columns and
term metadata), the structural predicate `admits` and `models` by
brute force, `partial_corr` (lstsq residuals on `[1, F]`, then
`np.corrcoef`), `vifs` (statsmodels), `params` (statsmodels OLS),
`signs`, `collinear` and `first_rejection`, in the attrition's order;
`between` draws a threshold between two neighbouring values so rounding
cannot decide a verdict. Rule tests search with `top` above every count
and `keep_step=ds.steps.TopN()`, so the scored set is compared whole;
tests of Stage 3's behaviour pin `score_step=RSS()` and
`keep_step=TopN()` (the old defaults). A custom enumeration without
`count(ctx)` is searched with `allow_large=True` (D42), and a property
test whose rules leave no subset at any size asserts the refusal against
its oracle's empty count. `tests/test_criteria.py` holds AIC, BIC and EBIC to
statsmodels' `aic` and `bic` plus `2γ log τ_k`, τ_k counted by
`rulebrute.models`, with a model's own κ for the tolerance (spaces of
several terms per series hold exactly collinear triples, so the space's
κ is unbounded); `tests/test_families.py`'s `brute_families` groups the
brute-force ranking by series by hand.

Comparisons with statsmodels follow design §5.1 ("Precision", D25):
1e-10 on spaces with κ ≤ 1e4 (`hypothesis.assume`), 10 κ ε above, and a
value near zero on its natural scale (a coefficient against a
one-standard-deviation effect, a covariance against the two standard
errors), as `tests/test_moments.py`'s `close` and `Oracle` do. An
elementwise relative tolerance on a value near zero fails on correct
fits. `Oracle` hands statsmodels the target less its mean and the
columns standardised, then maps the estimates back: on a raw target, or
a raw column, thousands of standard deviations from zero or of spreads
far apart, statsmodels' own estimates miss the bound (#23, #69).
`rulebrute.collinear` is design §5.3's pivot test (`1 - R²_j` below
1e-8, by `lstsq` residuals), not a rank test (#71). The refit (§10.1) is the opposite
case: it hands statsmodels the raw target, since the model written is
the fit of that column (D31), so a test compares a refit with the fit
from the moments on its RSS only, and its coefficients with statsmodels
fitted on the same raw columns (`tests/test_refit.py`). statsmodels 0.15 also warns when `variance_inflation_factor` sees
a condition number above 1e4; ignore it only where a test builds one.

`tests/test_search.py` gives the declaration the search tests share
(`declaration`, `data`, `run`: series a, b, c through `""` and
`diff(lag=1)` at lags 0 and 1, twelve terms). `tests/test_explain.py`
judges every model of one to three terms by brute force (`rulebrute`,
then `test_families.ranked` and a grouping by hand); `tests/test_audit.py`
holds golden values for the fingerprint and the search id on a frame of
exactly representable numbers, so a change that moves either hash is
seen. `tests/test_file.py` runs each sidecar test twice, with pyarrow
and with it hidden from the package (`_audit._parquet` patched to give
None: hiding the module in `sys.modules` would also break pandas, which
has loaded pyarrow already, #32); pyarrow is in the dev group only. The refit's HAC covariance is
symmetrised before export (#29, D35); `tests/test_refit.py` holds a case
either side of `dazmodel`'s 1e-10 symmetry tolerance.

`tests/test_examples.py` imports `tools/make_examples.py` as `make`: its
`TRUE` model and `TRUE_FAMILY` are the oracle for the example search, on
the committed file and on other draws (seeds 1 to 3); `comparable` drops
what depends on the machine or on the last bits of a fit (model and set
ids, `set.run`, the producer, the sidecar hash) and keeps the search id.
`tests/test_guide.py` runs the page and the README in a folder holding
`macro.csv`; `tests/test_docs.py` reads `docs/great-docs.yml` against
each public module's `__all__`.

The design's oracles: the NumPy engine for the compiled one (§6);
statsmodels refits for stage-1 fits (§10.1) and for every fold of the
cross-validation (§5.4); `dm.from_statsmodels`' parity check for the
file. `.agents/assurance.md` names the test that carries each one.
