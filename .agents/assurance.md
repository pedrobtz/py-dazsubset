# Assurance

How this package meets the shared `assurance.md` rules, adapted for Python
as `py-dazmodel`'s file is (the template is `templates/assurance.md` in
`pedrobtz/packages`; the headings and table columns are kept so the
portfolio's check can read the file).

- **Statuses:** a cell is a fact, `gap #<issue>` or `n/a: <reason>`.
- **Python, not R.** The package is pure Python until the compiled kernel
  (`dazsubset._kernel`, 0.3, design §6.2 and Q2). `compiled` is declared
  then, with the checks the kernel's language allows; until then
  sanitizers, valgrind, rchk, gctorture and alloc-failure have nothing to
  run on. `mutation` is mutmut, on a schedule (roadmap Stage 9).
- **Oracle** names what knows the answer; **Carried by** names the test
  that compares against it. A test that only runs the code is not one.
- Written at Stage 0 (#5), when the package had no behaviour: every row
  below was a `gap` on the stage issue that builds the boundary, object or
  limit and adds its oracle, and each stage fills its own (Stage 1, #6:
  the frame in and the term names; Stage 2, #7: the pivot tolerance and
  the moments object). Stage 9 (#14) checks that none is left.

## Kinds

`emits`

Evidence, one line per kind (no code marks here: the check reads every
one in this section as a kind):

- emits: the result's save writes a dazmodel file that dazmodel and
  other readers load, and its sidecar of every subset scored (design
  §10.2, §10.3).

## Required checks

`Where` names the workflow file under `.github/workflows/` that runs the
check. `(own)`: the workflow is this repository's, not a call to r-actions.

| Check    | Status  | Where |
| -------- | ------- | ----- |
| mutation | gap #14 |       |

## Boundaries

One row per boundary the package crosses, in each direction it crosses it.

<!-- markdownlint-disable MD013 -->
| Boundary | Oracle | Carried by |
| --- | --- | --- |
| a frame in: candidate columns, the common sample and the holdout (design §5.2, §7.1) | the same terms built by hand with pandas; `dropna` on the columns the search reads; the same space bound without a series, for `sample_cost()`; the series and period a test put each fault at | `tests/test_candidates.py::test_columns_equal_the_terms_built_by_hand`, `::test_every_chain_of_design_6_is_built_as_pandas_builds_it`; `tests/test_sample.py::test_the_common_sample_is_dropna_on_every_column_read_minus_the_holdout`, `::test_each_period_sample_cost_reports_is_gained_by_dropping_that_series`, and the refusal tests there |
| term names in `dazmodel`'s equation form (design §7.1), and the target chains it has a correction for | `Model.equation()` of a model exported with that term by `dm.from_statsmodels`, whose parity check also rebuilds each column from the raw frame; its refusal of a target chain | `tests/test_candidates.py::test_names_are_the_spelling_of_dazmodel_equation`; `tests/test_sample.py::test_a_target_chain_is_refused_exactly_when_dazmodel_has_no_correction` |
| a finalist into statsmodels: the HAC refit and the RSS check (design §10.1) | a statsmodels fit written independently in the test from the same columns | gap #11 |
| a finalist into `dazmodel` through `dm.from_statsmodels` (design §10.1) | `dazmodel` loads it and predicts as the refit's `predict` does | gap #11 |
| the file written by `res.save` (design §10.2) | `dm.load`, and `jsonschema` on `dazmodel`'s published JSON Schema | gap #12 |
| the search id (design §10.3) | the hash of `dm.canonical` of the listed inputs, computed in the test; equal across processes and batch sizes | gap #12 |
| the sidecar and its SHA-256 (design §10.3) | `hashlib` on the written file; its rows equal the result's full list | gap #12 |
<!-- markdownlint-enable MD013 -->

## Objects

One row per object that keeps state between calls. Python frees memory
itself, so **Fork** reads "a second process or worker using the same
object", **Unwind** reads "an exception part-way through", and **Owner**
reads "who writes or frees what it holds".

<!-- markdownlint-disable MD013 -->
| Object | Sequences | Fork | Unwind | Owner |
| --- | --- | --- | --- | --- |
| `ds.Moments` and its fits (`ds.SubsetFit`, `ds.BatchFit`) | n/a: no lifecycle; every array is read-only, so no call changes what a later one reads (`tests/test_moments.py::test_moments_hold_their_binding_and_read_only_arrays`); `restrict` returns a new object | n/a: no process receives one in 0.1; read-only arrays are safe to share between threads (0.3) | a refusal raises before the object exists (`tests/test_collinearity.py::test_collinear_fixed_terms_are_refused_by_name`, `::test_a_fold_on_which_a_fixed_dummy_is_constant_is_refused`) | n/a: holds arrays only, no file or handle |
| the search result (`ds.search`'s return) | gap #12 | gap #12 | gap #12 | n/a: holds no file or handle; `save` opens and closes its own |
<!-- markdownlint-enable MD013 -->

## Limits

One row per limit or threshold. "Straddled by" is the test at, just below
and just above it.

<!-- markdownlint-disable MD013 -->
| Limit | Unit | Straddled by |
| --- | --- | --- |
| the Cholesky pivot tolerance, default 1e-8 (design §5.3) | pivot `1 − R²_j`: `tol` × 0.5, `tol`, `tol` × 2 | `tests/test_collinearity.py::test_the_pivot_tolerance_straddles_its_limit` (a pivot of 1e-8 built with a known 1 − R², `tol` set so it is that multiple exactly, and the next float above refusing it), `::test_the_default_tolerance_refuses_a_pivot_below_1e_8` (0.5e-8 refused and 2e-8 kept under the default) |
| the refusal of more than 1e9 subsets without `allow_large=True` (design §6.4) | subsets counted: limit − 1, limit, limit + 1 | gap #8 |
| ties within a relative 1e-10, broken by lexicographic index (design §6) | relative score difference | gap #8 |
| the refit's RSS against stage 1, relative 1e-8 (design §10.1) | relative RSS difference: 0.5e-8, 1e-8, 2e-8 | gap #11 |
<!-- markdownlint-enable MD013 -->
