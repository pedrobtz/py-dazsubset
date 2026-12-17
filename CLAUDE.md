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
Rust, Q2), and the naive NumPy engine, built from replaceable steps
(§6.3), works where no wheel exists. MIT. It handles no cross-sections,
GLMs, panel models, interactions or lagged targets, does no automatic
feature engineering, and gives a shortlist with evidence, not a final
model (design §4).

Like `py-dazmodel`, `py-dazflow` and `py-dazdiff`, this is a Python
package, so the r-skills shared rules (R package, CRAN, testthat) do not
apply and are not imported.

## Where things are decided

- `.agents/design.md` is the single source of truth for what the package
  is and why: scope by version (§4.1), formulation (§5), engines and
  custom steps (§6), candidates and rules (§7), ranking and validation
  (§8), challenges (§9), output and audit trail (§10), `dazflow` (§11),
  API (§12), open questions (§14.2) and decisions (§15, D1 to D24). A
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

Empty repository as of 2026-12-17: the design, this file and an
unexecuted Get started page. No `pyproject.toml`, source, tests or CI
yet. The roadmap in `.agents/roadmap.md`, written by `pkg-roadmap`, takes
it to v0.1.0.

## Versions and dependents

`v0.1.0` issue: created by `pkg-roadmap`. 0.1 needs `dazmodel` 0.1.0
(not released yet), whose schema already accepts `set.kind: "search"`;
`challenge` (0.2) needs its challenge sets. Dependents: none yet.
`dazflow` (RFC 0079, 0.1.0 released 2026-11-26) may call it from its
`build` step as a search plugin, which is `dazflow`'s decision (Q5).

## Commands

None yet. The layout follows `py-dazmodel`: `src/dazsubset/`, uv, ruff
and pytest, so once `pyproject.toml` exists the loop is `uv sync`,
`uv run pytest`, `uv run ruff check .` and `uv run ruff format .`. The
build backend depends on the kernel language (Q2), so it is chosen when
the compiled engine is planned.

## Architecture

To be written as stages land; see `.agents/design.md` §6, §7 and §13.

## Invariants that are easy to break

All are fixed by the design; each breaks a promise the package makes.

- **Engines return the same ranked subsets.** `naive` and `compiled`
  differ only in speed (§6): each returns its top N plus a margin, one
  Python routine rescores them, and ties within a relative 1e-10 go to
  the lexicographic index, so the result depends on neither engine nor
  thread count. Custom steps (§6.3) run in the naive engine only; with
  the compiled engine they are an error, never a silent switch.
- **Stage 1 works on moments, on one common sample.** Every subset is
  scored from the moments of the same consecutive periods, holdout
  excluded (§5.1, §5.2); the raw rows are read again only to refit the
  finalists. Pairwise-complete moments, or a step that needs rows for
  every subset, break both the statistics and the cost model.
- **Cross-validation recentres each fold** from its own moments (§5.4).
  Subtracting a fold from moments centred once fits the wrong model.
- **Stage 1 never supplies numbers to the file.** Finalists are refitted
  by statsmodels OLS with HAC and written through `dm.from_statsmodels`;
  the refit's RSS must match stage 1 to a relative 1e-8 (§10.1). A
  custom `fit` or `score` changes the shortlist only.
- **Collinear subsets are rejected, not solved.** The Cholesky pivot
  `1 − R²_j` below 1e-8 rejects a subset (§5.3); never call `solve` on an
  untested matrix.
- **Rules are data, and so is everything hashed.** Rules and steps are
  recorded in `set.search`, which the set id hashes; anything that
  depends on the machine or timing goes to the unhashed `set.run`
  (§10.2). A custom step marks the search `"replayable": false`.
- **Sign rules reject; they never constrain estimation**, and signs are
  −1, 0 or 1 per series, as `dazflow` and `dazmodel` hold them (§7.1).
- **Term names are `dazmodel`'s equation form** (`growth(hpi,
  lag=4)[t-2]`). Names are hashed into model ids; another spelling gives
  the same equation another id (§7.1).
- **Every model written says it was selected:** `provenance.inference`
  is `"post_selection_naive"` (§8.3), because its p-values ignore the
  search.

## Testing

None yet. The design's oracles: the naive engine for the compiled one
(§6); statsmodels refits for stage-1 fits (§10.1) and for every fold of
the cross-validation (§5.4); `dm.from_statsmodels`' parity check for the
file.
