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
  the moments object; Stage 3, #8: the size refusal, the tie tolerance
  and the engine object; Stage 4, #9: the rules as data, their
  thresholds and the sign refusal; Stage 5, #10: γ, the rows a
  criterion needs, `top` and `variants`, and the keep steps' margin;
  Stage 6, #11: the refit, its export, `maxlags` and the RSS check;
  Stage 7, #12: the file, the search id, the fingerprint, the sidecar,
  the search result, `n` at save and the 64 MiB limit; Stage 8, #13: the
  examples, the guide's output and the reference).
  Stage 9 (#14) checked that none is left, added the mutation workflow
  and read its survivors (Mutation, below), read the coverage gaps of the
  whole package, and added the limits they found (τ_k's 2^53, a family
  key's 64 series a word). No `gap` row remains.
  Stage 10 (#15) amended the RSS check (D36, #28) and found gap #37,
  the export of a nearly collinear finalist. The Review stage (#17)
  fixed #39 to #50 with tests for each (D37 to D40): the constant
  tolerance's row is new, and the rows of the frame, the export, the
  search id, the fingerprint, the file and the search result name them.

## Kinds

`emits`

Evidence, one line per kind (no code marks here: the check reads every
one in this section as a kind):

- emits: the result's save writes a dazmodel file that dazmodel and
  other readers load, and its sidecar of the full kept list (design
  §10.2, §10.3): tests/test_file.py, whose file test loads the file with
  dazmodel and validates it under dazmodel's published JSON Schema, and
  whose sidecar test reads the sidecar back, in both of its formats,
  against the kept list and the SHA-256 the file records.

## Required checks

`Where` names the workflow file under `.github/workflows/` that runs the
check. `(own)`: the workflow is this repository's, not a call to r-actions.

| Check    | Status  | Where |
| -------- | ------- | ----- |
| mutation | done    | mutation.yml (own): mutmut on `_moments.py`, `_fit.py`, `_rules.py` and `_criteria.py`, weekly, on dispatch and on a pull request labelled `mutation`; survivors read below (Mutation); [first run](https://github.com/pedrobtz/py-dazsubset/actions/runs/50143544582) |

## Boundaries

One row per boundary the package crosses, in each direction it crosses it.

<!-- markdownlint-disable MD013 -->
| Boundary | Oracle | Carried by |
| --- | --- | --- |
| a frame in: candidate columns, the common sample and the holdout (design §5.2, §7.1) | the same terms built by hand with pandas; `dropna` on the columns the search reads; the same space bound without a series, for `sample_cost()`; the series and period a test put each fault at | `tests/test_candidates.py::test_columns_equal_the_terms_built_by_hand`, `::test_every_chain_of_design_6_is_built_as_pandas_builds_it`; `tests/test_sample.py::test_the_common_sample_is_dropna_on_every_column_read_minus_the_holdout`, `::test_each_period_sample_cost_reports_is_gained_by_dropping_that_series`, and the refusal tests there, a constant target among them (`::test_issue_43_a_target_constant_on_the_sample_is_refused_at_bind`, `::test_issue_43_a_target_that_moves_once_or_only_in_the_holdout`); two terms of one name refused, by the names written by hand (`tests/test_candidates.py::test_issue_44_two_terms_with_one_name_are_refused_naming_both_series`) |
| term names in `dazmodel`'s equation form (design §7.1), and the target chains it has a correction for | `Model.equation()` of a model exported with that term by `dm.from_statsmodels`, whose parity check also rebuilds each column from the raw frame; its refusal of a target chain | `tests/test_candidates.py::test_names_are_the_spelling_of_dazmodel_equation`; `tests/test_sample.py::test_a_target_chain_is_refused_exactly_when_dazmodel_has_no_correction` |
| the rules as JSON data in `set.search` (design §7.2), and back | `json.dumps` and `json.loads` of `to_dict()` read by `ds.rule_from_dict`; the JSON objects design §7.2 writes, by hand; a custom rule's source hashed by `hashlib` over `inspect.getsource` | `tests/test_rules.py::test_every_rule_round_trips_through_json`, `::test_each_rule_is_the_json_object_the_design_writes`, `::test_a_custom_rule_is_recorded_by_name_and_source_and_rebuilt_by_import`, `::test_a_custom_rule_that_cannot_be_rebuilt_is_refused`, `::test_data_that_is_not_a_rule_is_refused` |
| a finalist into statsmodels: the HAC refit and the RSS check (design §10.1) | statsmodels OLS with HAC errors fitted in the test on the columns built by hand with pandas from the raw frame, `maxlags` by the Newey-West rule written in the test; the raw target handed over unchanged | `tests/test_refit.py::test_the_refit_is_statsmodels_hac_on_columns_built_by_hand`, `::test_required_terms_are_refitted_with_the_searched_ones`, `::test_maxlags_takes_the_callers_value_and_records_it`, `::test_the_refit_fits_the_raw_target_far_from_zero_and_passes_the_rss_check`, `::test_the_stage_1_rss_is_the_ols_fit_from_the_moments_whatever_the_fit_step`; the rounding the check allows (D36) against the exact RSS of the same floats in rational arithmetic, `::test_issue_28_the_moments_rss_rounds_on_tss_times_one_plus_b_squared` |
| a finalist into `dazmodel` through `dm.from_statsmodels` (design §10.1) | `dm.load` of the saved model, whose holdout path on the model's scale and interval half-widths equal the refit's `get_prediction` on the same rows built by hand, plus dazmodel §8.3's anchoring of statsmodels' last residual; `from_statsmodels`' parity check refusing another frame; the signs by hand | `tests/test_refit.py::test_the_exported_model_loads_and_predicts_as_the_refit_does`, `::test_a_frame_other_than_the_one_bound_is_refused_by_the_export`, `::test_every_model_says_it_was_selected_and_carries_its_expected_signs`, `::test_finalists_are_ranked_and_named_after_the_target_series`; a finalist whose raw columns are badly scaled, refused by the export's parity check (offset 1e6) or failing the RSS check (1e8), kept out of the finalists as a `RefitError` with the ranking whole, against the moments' RSS at offset 0 (`::test_issue_42_a_finalist_whose_raw_refit_fails_is_marked_and_the_ranking_kept`, `::test_issue_42_the_export_s_parity_failure_is_a_refit_error_naming_the_terms`, D40); a nearly collinear finalist whose coefficients offset, refused by the export's parity check: gap #37 |
| the file written by `res.save` (design §10.2, D34) | `dm.load`, and `jsonschema`'s Draft 2020-12 validator on `dazmodel`'s published JSON Schema (`dazmodel-1.json`, read from the installed package); the result's own finalists, counts, τ_k and n for what `set.search` holds | `tests/test_file.py::test_the_file_loads_and_is_valid_under_dazmodels_schema` (JSON Lines and Parquet sidecars), `::test_set_search_holds_n_tau_and_the_counts`, `::test_to_modelset_is_the_set_save_writes_without_the_sidecars_name`, `::test_issue_40_the_sidecar_is_named_after_the_files_full_name`, `::test_issue_40_two_files_of_one_stem_keep_their_own_sidecars` (each sidecar's `hashlib` SHA-256 against the one its own file records) |
| the search id (design §10.3, D34) | the hash of `dm.canonical` of the inputs, written out in the test with the step records as literals, and of `set.search.inputs` read back from the file; a golden id on a frame of exactly representable values; the same id from another Python process with another hash seed, and from other batch sizes, whose `set.run` differs | `tests/test_audit.py::test_the_search_id_is_the_hash_of_the_inputs_the_file_holds`, `::test_the_search_id_and_the_fingerprint_are_the_golden_values`, `::test_the_search_id_is_the_same_in_another_process`, `::test_the_batch_size_reaches_set_run_but_neither_id`, `::test_each_input_moves_the_search_id`, `::test_what_does_not_change_the_inputs_does_not_move_the_id`, `::test_a_record_that_is_not_json_data_is_refused_before_the_search`; partials, closures and defaults bound to other values move the id and equal ones do not, a value that is not JSON data refused (`::test_issue_47_steps_and_rules_bound_to_other_values_get_other_ids`, `::test_issue_47_a_step_bound_to_a_value_that_is_not_data_is_refused`, `::test_issue_47_the_state_covers_what_a_callable_is_bound_to`, D38); the method, `"exhaustive"`, among the inputs hashed (`::test_issue_61_the_method_is_in_the_search_id`, D46; the golden id moved on 2026-12-18) |
| the data fingerprint (design §10.3, D34) | the hash of `dm.canonical` of the frame's periods and columns, built in the test; a golden fingerprint | `tests/test_audit.py::test_the_fingerprint_is_the_hash_of_the_periods_and_the_columns_read`, `::test_the_fingerprint_does_not_depend_on_the_column_order_or_the_dtype`, `::test_the_fingerprint_moves_with_a_value_or_the_periods`; an infinity outside the sample as the text `"inf"` or `"-inf"`, the golden value kept (`::test_issue_45_an_infinite_level_outside_the_sample_is_fingerprinted`) |
| the sidecar and its SHA-256 (design §10.3, D34) | `hashlib.sha256` of the sidecar's bytes read back from disk; its rows read by `json.loads` line by line or by `pyarrow.parquet`, equal to the result's full kept list; the JSON Lines bytes written out by hand | `tests/test_file.py::test_the_sidecar_holds_the_kept_list_and_its_hash_is_in_the_file` (both formats), `::test_the_sidecar_bytes_depend_on_the_values_alone`, `::test_a_missing_number_is_null_in_the_sidecar` |
| `examples/`: synthetic series and the search the guide saves (roadmap Stage 8) | the generating model of `tools/make_examples.py` (`TRUE`): its residuals on the file's numbers, and its family first in the committed search and among the top three on other draws; the script rerun, byte for byte for `macro.csv` and to 1e-8 for the search; `dm.load` and `hashlib` for the committed file and sidecar | `tests/test_examples.py::test_the_generating_model_holds_on_the_files_numbers`, `::test_the_example_search_ranks_the_generating_model_first`, `::test_other_draws_of_the_generator_find_its_family_among_the_top_families`, `::test_rerunning_the_script_writes_the_committed_examples`, `::test_the_committed_search_loads_and_its_sidecar_is_the_one_it_records`; the full profile's package job runs them from the installed wheel |
| the guide's and the README's printed output (roadmap Stage 8) | a run of every Python block in page order, in a folder holding `macro.csv`, compared with the output pasted after it, numbers to 1e-9; the file the page saves against the committed example | `tests/test_guide.py::test_get_started_runs_on_the_example_and_prints_its_output`, `::test_readme_python_runs_on_the_example_and_prints_its_output`, `::test_the_page_is_run_for_real` |
| the API reference, `docs/great-docs.yml` (roadmap Stage 8) | each public module's `__all__`, and `inspect.signature` of every public function and class against its numpy `Parameters` section; the site's pages built by great-docs in `docs.yml` | `tests/test_docs.py::test_every_public_name_is_in_a_reference_group`, `::test_every_reference_entry_is_listed_once_and_resolves`, `::test_every_public_name_has_a_docstring_with_each_parameter` |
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
| `ds.engine.NumpyEngine` and its steps (design §6.3) | a keep step accumulates, so each search works on a deep copy of it made at the start: two searches in a row give the same list and leave the caller's keep step empty (`tests/test_steps.py::test_a_keep_step_starts_each_search_afresh`); what `Families` holds does not depend on the batch size or the order of the enumeration (`tests/test_families.py::test_families_do_not_depend_on_the_order_of_the_enumeration_or_the_batch`); the context and every batch are frozen with read-only arrays (`tests/test_steps.py::test_the_context_holds_the_moments_and_the_terms_as_arrays`, `::test_later_steps_see_only_the_rows_the_filter_and_the_fit_kept`; its signs are the signs in force, `::test_issue_46_a_custom_step_reads_the_signs_in_force`) | n/a: no process receives one in 0.1 | a step that raises part-way leaves the caller's keep step as it was, and the same engine then runs again to the same list (`tests/test_steps.py::test_a_keep_step_starts_each_search_afresh`) | n/a: holds steps and a batch size, no file or handle |
| `ds.Finalist` (design §10.1, D31) | n/a: no lifecycle; frozen, and `to_dazmodel(name=, provenance=)` returns a new model, leaving the finalist's own as it was (`tests/test_refit.py::test_finalists_are_ranked_and_named_after_the_target_series`) | n/a: no process receives one in 0.1 | `finalists` returns every finalist or raises: a failed RSS check or export returns none (`tests/test_refit.py::test_a_refit_that_is_not_the_model_scored_fails_with_both_rss`) | n/a: holds a statsmodels results object and a `dazmodel` model, no file or handle |
| the search result (`ds.search`'s return, design §12, D33) | read-only: setting or deleting an attribute is refused and its mappings are read-only views (`tests/test_search.py::test_the_result_is_a_read_only_sequence_of_finalists`); `explain` keeps one context per size, and its answers agree with brute force over every model in turn (`tests/test_explain.py::test_explain_agrees_with_brute_force_on_every_model`); `to_modelset` and `save` give the same set id (`tests/test_file.py::test_to_modelset_is_the_set_save_writes_without_the_sidecars_name`) | n/a: no process receives one in 0.1 | Ctrl-C part-way leaves a result marked incomplete that `save` and `to_modelset` refuse, writing nothing (`tests/test_search.py::test_a_keyboard_interrupt_leaves_an_incomplete_result_that_refuses_to_save`, `::test_ctrl_c_stops_the_search_at_the_next_batch_and_restores_the_handler`); a second Ctrl-C ends the call and the SIGINT handler is restored either way (`::test_a_second_ctrl_c_ends_the_call_and_restores_the_handler`); a finalist whose refit fails leaves the result whole, with the failure in `refit_errors` (`tests/test_refit.py::test_issue_42_a_finalist_whose_raw_refit_fails_is_marked_and_the_ranking_kept`); a file `dazmodel` refuses leaves no file and no sidecar (`tests/test_file.py::test_a_file_above_dazmodels_size_limit_is_refused_before_anything_is_written`); a save that fails writing or moving the file or the sidecar leaves the earlier pair byte for byte, its hash consistent, and no temporary (`tests/test_file.py::test_issue_39_a_save_that_fails_leaves_the_earlier_file_and_sidecar_as_they_were`), and a directory is refused before anything is written (`::test_issue_39_a_path_that_is_a_directory_is_refused_before_anything_is_written`) | n/a: holds no file or handle; `save` writes the sidecar and the file to temporaries beside them, each opened, flushed and closed in a `with`, then moves them into place with `os.replace` (D39) |
<!-- markdownlint-enable MD013 -->

## Limits

One row per limit or threshold. "Straddled by" is the test at, just below
and just above it.

<!-- markdownlint-disable MD013 -->
| Limit | Unit | Straddled by |
| --- | --- | --- |
| a column constant up to rounding, `std <= 2^16 eps max\|x\|` on the sample (design §5.1, D37, #41) | the ratio of the standard deviation to 2^16 eps of the largest absolute value: 0.5 (constant: exactly zero, refused in every subset) and 2 (standardised and fitted); a chain's rounding (the differences of 5 + 0.1 t, 23 eps) and 3 + 1e-13 t as a fixed term (1,700 eps) refused | `tests/test_collinearity.py::test_issue_41_the_constant_tolerance_straddles_2_16_eps`, `::test_issue_41_a_candidate_constant_up_to_rounding_is_refused_in_every_subset`, `::test_issue_41_a_fixed_term_constant_up_to_rounding_is_refused_by_name`; the target at the same tolerance, `tests/test_sample.py::test_issue_43_a_target_constant_on_the_sample_is_refused_at_bind` |
| the Cholesky pivot tolerance, default 1e-8 (design §5.3) | pivot `1 − R²_j`: `tol` × 0.5, `tol`, `tol` × 2 | `tests/test_collinearity.py::test_the_pivot_tolerance_straddles_its_limit` (a pivot of 1e-8 built with a known 1 − R², `tol` set so it is that multiple exactly, and the next float above refusing it), `::test_the_default_tolerance_refuses_a_pivot_below_1e_8` (0.5e-8 refused and 2e-8 kept under the default) |
| the refusal of more than 1e9 subsets without `allow_large=True` (design §6.4) | subsets counted: limit − 1, limit, limit + 1 | `tests/test_size.py::test_the_refusal_straddles_1e9_subsets_counted_never_enumerated` (series sizes giving exactly 999,999,999, 1e9 and 1,000,000,001 two-term subsets under one per base, counted against `math.comb`, never enumerated), `::test_the_engine_refuses_a_space_above_the_limit_before_enumerating` (the engine on 56 subsets with the limit at 55, 56 and 57: refused before its enumerate step is called, and run with `allow_large=True`), `::test_the_refusal_counts_the_subsets_the_structural_rules_admit` (24 subsets under `one_per_base` and a required series, counted by itertools, with the limit at 23, 24 and 25) |
| a size the enumerate step cannot count, refused without `allow_large=True` (design §6.4, D42, #52) | count: known (searched), None (refused, nothing enumerated), None with `allow_large` (searched, counts None) | `tests/test_size.py::test_issue_52_a_size_the_step_cannot_count_needs_allow_large` |
| a search of which the rules admit no subset at any size is refused (D42, #52) | τ_k summed over the sizes: 0 refused (k above the terms left, required, excluded, a quota), 1 searched (a range with an empty size) | `tests/test_size.py::test_issue_52_a_search_of_no_subset_at_any_size_is_refused`, `::test_issue_52_a_range_with_some_empty_sizes_runs`, `::test_issue_52_search_refuses_a_size_above_the_terms_before_refitting` |
| `max_abs_corr(value)`, r = `value` from 0 to 1: a pair above r is rejected, one at r passes (design §5.3, §7.2) | absolute partial correlation given the fixed terms: r × (1 − 1e-6), the value itself and the next float below it, r × (1 + 1e-6); r = 0 and 1 | `tests/test_rules.py::test_max_abs_corr_straddles_its_limit` (four cases of D28, against NumPy's correlation of the residuals on the constant and the trend), `::test_a_correlation_equal_to_the_limit_passes`, `::test_a_vif_equal_to_the_limit_passes` (exactly orthogonal columns at r = 0, tilted ones rejected), `::test_the_limits_of_the_values_are_accepted` (r = 1 rejects nothing), `::test_rule_values_are_checked` (−0.1, 1 + 1e-12, NaN refused) |
| `max_vif(value)`, v = `value` of 1 or more: a term above v is rejected, one at v passes (design §5.3, §7.2) | VIF, `1/(1 − R²)` in `[1, F, X_S]`: v × (1 − 1e-7), v × (1 + 1e-7); exactly 1 at v = 1, and for a model's only term without fixed terms (D43) | `tests/test_rules.py::test_max_vif_straddles_its_limit` (against statsmodels' `variance_inflation_factor`, with 0, 1 and 2 fixed terms), `::test_a_vif_equal_to_the_limit_passes` (orthogonal columns of 64 rows, VIF exactly 1, admitted at v = 1; tilted by 0.01, rejected), `::test_rule_values_are_checked` (1 − 1e-12, inf and NaN refused), `::test_issue_55_one_term_without_fixed_terms_has_a_vif_of_exactly_1` (twelve seeds that rounding split either side of 1), `::test_issue_55_a_fixed_or_a_required_term_gives_one_term_a_vif_above_1` |
| `at_least(value)` and `at_most(value)`, m = `value` (design §7.2) | terms counted, required ones included: m − 1, m, m + 1 | `tests/test_rules.py::test_quotas_straddle_their_limit` (a model of two rates terms and one of b against m = 1 to 3 by tag and 0 to 2 by list), `::test_a_required_term_counts_in_a_quota`, `::test_rule_values_are_checked` (−1, 1.5 and True refused) |
| a sign on a series that may enter a model more than once is refused (design §7.2, D14) | most terms of the series one model can hold: 1 allowed, 2 refused | `tests/test_rules.py::test_a_sign_on_a_series_that_may_enter_twice_is_refused_by_name` (declared and by rule, by series and by form), `::test_a_sign_is_allowed_where_its_series_enters_at_most_once` (`one_per_base`, `at_most(1)` by list and by tag, its other terms excluded), `::test_a_sign_is_allowed_on_a_series_of_one_term_or_at_size_one` |
| ties within a relative 1e-10, broken by lexicographic index (design §6) | relative score difference from the group's best: 0.5e-10, the last float that ties, the next float, 2e-10 | `tests/test_engine.py::test_ties_within_a_relative_1e_10_straddle_the_limit`, `::test_a_score_exactly_at_the_tie_tolerance_ties` (a power-of-two tolerance, so b − a equals it exactly: inclusive), `::test_a_tie_group_is_anchored_at_its_best_score`, `::test_exact_ties_come_out_in_lexicographic_order` |
| EBIC's γ, a finite number of at least 0 (design §8.1, D24) | γ: −1e-300 and −0.1 refused, 0 accepted (and equal to BIC), NaN, inf, True, a string and None refused | `tests/test_criteria.py::test_gamma_is_a_finite_number_of_at_least_0`, `::test_gamma_0_gives_bic` |
| a criterion needs fewer coefficients than rows, K < n (design §8.1, D30) | K = terms + 1 + f against n: n − 1 scored, n refused naming both; n + 1 cannot be scored, the pivot test refuses it first (§5.3) | `tests/test_size.py::test_issue_52_every_size_leaves_a_residual_before_the_first_batch` (K = n at the last size refused before the first, with the RSS and BIC scores, D42), `tests/test_criteria.py::test_a_criterion_needs_more_rows_than_parameters` (n = 14, three fixed terms, nine and ten terms); a finalist at K = n is refused as well (`tests/test_refit.py::test_a_finalist_needs_more_rows_than_coefficients`); `explain` gives statsmodels' AIC and BIC at K = n − 1 and NaN at n and n + 1 (`tests/test_explain.py::test_issue_49_explain_at_k_coefficients_against_n_rows`, n = 7) |
| `top` and `variants`, integers of at least 1 (design §8.1, §12) | 0 and −1 refused, 1 kept; True, 1.5 and 2.0 refused | `tests/test_families.py::test_the_families_step_checks_its_parameters`, `::test_the_engine_checks_variants`, `::test_the_kept_families_and_variants_equal_a_brute_force_grouping` (top and variants from 1) |
| a keep step's margin: 2 × `top` families or subsets, 2 × `variants` members, and every score within 2e-10 relative of the last (design §6.3, D30) | subsets held: a tie group of five within 4e-13 against a margin of 2, the first the worst; 2 × `top` families of 2 × `variants` handed back | `tests/test_engine.py::test_a_tie_group_wider_than_the_margin_keeps_its_first_subset` (`TopN` and `Families`, batches of 1 and all), `tests/test_families.py::test_the_families_step_hands_back_its_top_and_a_margin` (against the brute-force grouping) |
| the refit's RSS against stage 1, `max(1e-8 RSS_1, 1e-13 TSS (1 + ‖b‖₁)²)` (design §10.1, D31, D36) | relative RSS difference: 0.5e-8 and 1e-8 (equality) pass, the next float above and 2e-8 fail, on both sides, and NaN fails; the rounding term at 1e4 exactly the same way; on the public path the stage-1 RSS moved by ±0.5e-8 passes and by 2e-8 fails naming both values; at R² up to 1 − 1e-12 and at a pivot of 2e-7 the check passes, and a refit without a column or a row short still fails | `tests/test_refit.py::test_the_rss_check_straddles_a_relative_1e_8` (stage 1 = 1e8, so the limit is exactly 1.0), `::test_issue_28_the_rss_check_straddles_1e_13_of_its_rounding_scale`, `::test_a_refit_that_is_not_the_model_scored_fails_with_both_rss`, `::test_issue_28_the_rss_check_holds_when_r2_is_near_1`, `::test_issue_28_a_refit_of_other_columns_still_fails_when_r2_is_near_1` |
| `dazmodel`'s covariance symmetry, 1e-10 of sqrt(\|Σii Σjj\|) (dazmodel §5.3; design §10.1, D35, #29) | statsmodels' HAC asymmetry of the refit: about 4e-15 (below) and 3e-10 (above, refused before the fix) | `tests/test_refit.py::test_issue_29_the_hac_covariance_is_written_symmetrised` (the file, through `dm.load`, equal to statsmodels' covariance on the columns built by hand, symmetrised by hand; diagonal and standard errors unchanged; each entry within \|C − Cᵀ\|/2), `::test_issue_29_a_search_whose_finalists_have_an_asymmetric_hac_covariance_is_saved` (`ds.search` and `save` on the frame that met it) |
| `n` at `res.save` and `res.to_modelset`, 1 to 1,000 models (design §10.2, D34; dazmodel §7.3) | models: 0 and 1,001 refused, 1 written, 1,000 accepted (writing every finalist when there are fewer); True, 2.0 and `"2"` refused; the constant equal to `models.maxItems` of `dazmodel`'s schema | `tests/test_file.py::test_n_is_one_to_dazmodels_limit_of_models_a_file`, `::test_n_writes_the_first_finalists_and_all_when_there_are_fewer` (a file of 1,000 models would need 1,000 refits; `dazmodel` refuses 1,001 itself) |
| the file's 64 MiB, `dazmodel`'s reader limit (design §10.2; dazmodel §7.3) | bytes: `dazmodel._container.MAX_BYTES` set to the file's size − 1 (refused, nothing written, the sidecar included), its size and its size + 1 (written) | `tests/test_file.py::test_a_file_above_dazmodels_size_limit_is_refused_before_anything_is_written` |
| τ_k in `set.search.tau`, an exact integer below 2^53 and a float from there (design §10.3; dazmodel §7.1's canonical form refuses an integer of 2^53 or more) | τ_k counted: 2^53 − 1 written as that integer, 2^53 and 2^53 + 1 as floats; `dm.canonical` refusing the integer 2^53 | `tests/test_file.py::test_tau_is_an_exact_integer_below_2_53_and_a_float_from_there` (τ_k set on `RuleSet.count`, the file read back by `dm.load`; Stage 9, from the coverage gaps) |
| a family's key, one 64-bit word per 64 series (`Families`, design §8.1) | series: 63 and 64 in one word, 65 the first of two, 128 and 129 likewise; the key unit is the series, not the term | `tests/test_families.py::test_two_family_keys_are_equal_exactly_when_their_sets_of_series_are` (keys equal exactly when Python's frozensets of the series are, 1 to 129 series of two terms), `::test_families_of_up_to_and_over_64_series_equal_a_brute_force_grouping` (63, 64 and 65 series, the whole shortlist against the brute-force grouping; Stage 9, from the coverage gaps) |
| the refit's `maxlags`, an integer of at least 0 (design §10.1, D31) | lags: −1 refused, 0 and 1 accepted and recorded; True, 1.5, 2.0 and `"3"` refused; the default at n = 10, 52, 100, 101 and 1000 | `tests/test_refit.py::test_maxlags_is_an_integer_of_at_least_0`, `::test_maxlags_takes_the_callers_value_and_records_it`, `::test_the_default_maxlags_is_the_newey_west_rule` (against the rule's values by hand) |
<!-- markdownlint-enable MD013 -->

## Mutation

mutmut 3.10 (`[tool.mutmut]` in `pyproject.toml`, `.github/workflows/mutation.yml`),
first run 2026-12-17 (Stage 9, #14), on the 2,302 mutants of the four modules
the roadmap names: the moments (`_moments.py`), the fits and their pivot test
(`_fit.py`), the rules (`_rules.py`) and the criteria (`_criteria.py`), against
the tests of `tests/test_moments.py`, `test_collinearity.py`, `test_rules.py`,
`test_attrition.py`, `test_size.py`, `test_criteria.py` and `test_explain.py`.
The first run left 227 survivors, and 56 mutants that no test reached:
`first_structural`, whose oracle is `res.explain` (`tests/test_explain.py`,
added to the run). Every survivor that marked a missing oracle got a test in
Stage 9, seen failing against the mutant (the tests that say `Mutation testing
(Stage 9)`): the whole message of each refusal, with its numbers (the fixed
term's pivot and place, a rule's name and value, the positions allowed, the
count of a signed series' terms, K and n); `RuleSet.admits` against the
structural predicate on every model, the required terms absent included; a
term nearly explained by the fixed terms, first or last in a model of two or
three; a term whose own pivot equals tol; a correlation rounded above 1; a
coefficient of exactly 0 against its expected sign; a signed series whose one
term is required, or beside another series' required term, and one that
`at_least` does not hold to one term; two and three required series in τ_k;
the empty subset of a target the fixed terms nearly explain; a fit with one
residual degree of freedom; rules given NumPy numbers and unsorted series; a
custom rule of a dotted qualname. Rerun with them on GitHub
([run 50143544582](https://github.com/pedrobtz/py-dazsubset/actions/runs/50143544582),
44 minutes with 4 children), the 2,302 mutants score 2,191 killed (95.2%) and
111 survivors, every one equivalent:

<!-- markdownlint-disable MD013 -->
| Module | Killed | Equivalent | Why the rest is equivalent |
| --- | --- | --- | --- |
| `_moments.py` (the moments and their fits) | 538 of 561 | 23 | `to_numpy(dtype=None)` for float64 (the binding's columns are float64 whatever the frame's dtype: int64, Int64, Float64 and float32 checked); `columns[1, constant]` for row 0 (a constant column's rows are equal); `slice(None, f)` and `slice(f)` for `slice(0, f)`; the shapes of the zero `Linv`, `W` and `w` without fixed terms, and `gt = zeros((B, 1))` there (read only when there are fixed terms, or multiplied by zero-length arrays); `np.einsum` subscripts in capitals (the same labels); `zip`'s `strict` dropped or False (the lengths are equal); an empty batch cast with `astype(None)` (cast to intp again before the fit); the repeat test at width 1 (no pair) and `np.sort` without `axis=1` (the last axis is the default) |
| `_fit.py` (the batched Cholesky and the pivot test) | 282 of 306 | 24 | `shape[+1]` and `shape[-2]` for `shape[-1]` (square matrices); `np.zeros` without `dtype` (float64 is the default); `np.einsum` in capitals; `flags.writeable = None` (False); `None` for `np.nan` in a float array (NaN either way); a refused row's placeholder root 2.0 for 1.0 (never read); `j - 1 < k` and `j + 1 <= k` (the extra step assigns an empty slice); `ols` forming `G_SS⁻¹` when not asked (no caller reads it then) |
| `_rules.py` (the rules) | 1,207 of 1,263 | 56 | `admits`: `ok = ` for `ok &= ` on the first test (`ok` is all True before it), `np.sort` without `axis=1`, the repeat test at width 1; `verdict`: the correlation test at width 1 (no pair: the worst is 0, never above r), the pair loops over `range(n)`, `range(a + 1)` or `range(a - 1, n)` (the correlation matrix is symmetric with a zero diagonal: the same maximum), `replace` without `mask=None` (no batch has a mask before the filter), `ols` asked for `G_SS⁻¹` always (read only under `max_vif`); `count`: the memo's key; `_count`: a quota's cap at `hi + 2` (a count past `hi` fails either way), `bincount` without `minlength` (a series past the last with a searchable term adds nothing), `zip`'s `strict`, `c` past `v` (`math.comb(v, c)` is 0) or past `k - t` (those states are dropped at the end); `_partial_corr`: `dtype` dropped (G is float64), `np.where(has, d, 2.0)` (those rows and columns are set to 0 after), `errstate` dropped or reset (no division by 0: each root is at least √(tol n), or 1); `ruleset`: `dtype` and `reshape` of `base`, `member_base` and `sign` (the same values), `searchable[required] = None` (False), `member` when there is no candidate (the binding refuses such a frame), `max_corr = ""` (read only under `max_abs_corr`, which sets it), `reachable = None` (an added axis, the same `any`); `_listed(None)` in `at_least` and `at_most`, and `_listed` returning any iterable as it is (`_Quota` materialises it); `first_structural`'s count of an empty model (`res.explain` refuses a model of no term) |
| `_criteria.py` (the criteria) | 164 of 172 | 8 | `llf`'s `dtype` dropped (an RSS is float); the reference row's `idx` without `dtype=np.intp`, `ginv` dropped, None or True (not read), and its RSS taken when the fit is refused (it is NaN then) |
<!-- markdownlint-enable MD013 -->


Outside the four modules, the review of 7bcf7aa (#57) found `2.0 * TIE` in
`_steps._reach`, the margin a keep step holds past its m-th score, surviving
as `1.0 * TIE`. Equivalent in exact arithmetic, recorded 2026-12-18 and kept
at 2×: a subset x the rescoring ranks within the first `top` (or `variants`)
is in a tie group anchored at some a ≤ s_x with s_x ≤ a + TIE |a|. If
a > s_m, the m = 2 × `top` scores at or below s_m all fall in earlier groups,
so x ranks m-th or later, past the shortlist; hence a ≤ s_m, and since
a + TIE |a| increases with a (its slope is 1 ± TIE), s_x ≤ s_m + TIE |s_m|:
1× holds x. For `Families` the same holds of a family's best member against
the m-th family's best, m = 2 × `top`, and of a member against its family's
m-th, m = 2 × `variants`, since a family is ranked by its first member, which
is in the group of its best score. The second TIE is slack for what exact
arithmetic leaves out: the rounding of `_reach` and of `order`'s
`b - a <= TIE |a|` (about ε), and any difference between the score a batch
gave and the rescoring's of the same row, which no test can bound and the
design does not promise away (design §6.3, "A keep step holds the ties past
its margin"). A case that drops a first-ranked subset at 1× would need such
a difference of order TIE, so none can be built from the engine's own steps.
