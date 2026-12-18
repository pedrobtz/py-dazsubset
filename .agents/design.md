# dazsubset: design

Adopted from
[RFC 0089](https://github.com/pedrobtz/packages/blob/c56474e8e18e6d09e9a88c1a0b2f516832e0a1b4/rfcs/not-started/0089-dazsubset-constrained-subset-regression-search.md)
on 2026-12-17. This file is the single source of truth for the design;
the RFC is now a pointer here.

Revised 2026-12-17 after a critical review (findings R1 to R24, kept
with their experiments outside the repository): cross-validation from
block moments, one common sample with a holdout, collinearity by pivot,
no branch-and-bound engine, a specified `dazmodel` output, a search null
that keeps the target's dynamics, families of models, signs and names
as `dazmodel` and `dazflow` hold them, an audit trail, and one scope per
version. Each decision is in §15 with its date; custom search steps
(§6.3) were added the same day at the maintainer's request.

- **Status:** Started. The repository is `pedrobtz/py-dazsubset`; no
  code yet. The roadmap is `.agents/roadmap.md`.
- **Packages:** `dazsubset`, with its compiled kernel inside the same
  wheel (`dazsubset._kernel`, 0.3). Python 3.12 or later, with NumPy,
  pandas, statsmodels and `dazmodel` (`pedrobtz/py-dazmodel`, RFC 0090)
  as dependencies; the kernel in C99 or Rust (Q2). MIT.
- **Sources:** the package documentation of `mlxtend` 0.23.4
  (`ExhaustiveFeatureSelector`) and the `abess` paper
  ([arXiv:2110.09697](https://arxiv.org/abs/2110.09697)), read on
  2026-12-16; the R packages in §3 from their reference manuals as known
  on that date. The `dazflow` design and code on `main` at `d2ed727`
  (§6, §7.3, §7.4, §7.6, §10.1, `src/dazflow/steps/build.py`) and the
  `dazmodel` design (`py-dazmodel/.agents/design.md`, cited as "dazmodel
  §n") were read on 2026-12-17. Every performance figure is a target,
  not a measurement, unless it says it was measured.

## 1. What dazsubset is

`dazsubset` finds small, economically interpretable linear regressions
for time series, 2 to 5 terms chosen from tens to a few hundred
candidates, by searching subsets under rules the user declares. It
writes its finalists as a `dazmodel` file, which serves both the review
and production.

It has three parts:

1. **Search engines** behind one interface: a batched NumPy engine,
   built from replaceable steps (§6), and a compiled kernel for speed.
2. **Rules** for macro and risk modelling: required series, one form per
   series, quotas by tag, correlation and VIF limits, expected signs
   (§7).
3. **Output as one `dazmodel` file** with a `set` block: the ranked
   finalists for review, from which one model is selected or extracted,
   unchanged, for production (§10).

It also challenges a model already in production with a search around
it (§9), and is meant to serve `dazflow` (RFC 0079) as a fast screen in
its `build` step (§11).

**Two regimes.** With one form per series, as `dazflow`'s `explore`
leaves them, the space is about 100 candidates and C(100, 5) ≈ 7.5e7
subsets. When the search chooses chains and lags jointly, 26 series × 3
chains × 4 lags give 312 candidates, and even with one form per series
k = 5 has 1.6e10 subsets (§6.4, §13). The design states both; the
second needs the compiled engine and few declared variants.

**Words.** A **series** is a column of the data (`gdp`). A **term** is a
series through a chain and a lag, as `dazmodel` names it
(`growth(gdp, lag=4)[t-2]`). The **candidates** are the terms the search
may choose. A **model** is a set of terms with the constant and the fixed
terms. A **family** is the set of series a model uses. A **finalist** is
a model refitted and diagnosed in stage 2 (§8.2).

## 2. Motivation

In finance, econometrics and risk management the target model is rarely
the most accurate one. It is a short equation a committee can read:
default rates driven by unemployment and house prices, deposit outflows
by the policy rate spread. Typical uses are stress-testing satellite
models (CCAR, EBA and ICAAP-style scenario translation), IFRS 9 macro
overlays, PPNR and deposit models, and factor attribution.

These models share four requirements:

- **Parsimony:** 2 to 5 terms, because each one must be defended to
  validators and regulators.
- **Economic sense:** signs must match theory, near-duplicate series
  must not appear together, and some series are mandatory.
- **Auditability:** every candidate considered, every rule applied and
  every ranking criterion must be reproducible, and "why is this model
  not in the list" must have an answer.
- **Portability:** the chosen equation moves from the analyst's notebook
  to a scenario engine, often a different system.

Today practitioners write loops over `itertools.combinations` calling
`statsmodels.OLS`, which is slow and hard to audit. R covers parts of
this (`leaps`, `MuMIn::dredge`, `olsrr`) but has no constraint language
either. Python's `mlxtend` refits an estimator with cross-validation per
subset and is too slow for tens of millions of subsets. `abess` returns
one best subset per size, without top-N lists or economic constraints.

## 3. Prior art

No existing package combines fast exhaustive search, top-N output,
economic constraints and a portable model format.

| Package | Language | Search | Top-N | Constraints | Model format |
| --- | --- | --- | --- | --- | --- |
| `leaps::regsubsets` | R | Exhaustive (branch-and-bound), forward, backward, sequential replacement | Yes (`nbest`) | Force in and force out only | R object |
| `MuMIn::dredge` | R | All subsets of a global model | Yes, ranked by AICc, with model averaging | `subset=` expression, `fixed=` | R object |
| `olsrr` | R | All possible, best subset, stepwise | Yes | None | R object |
| `glmulti` | R | Exhaustive or genetic algorithm | Yes | Exclusions | R object |
| `abess` | Python, R | Splicing best subset (C++) | No, one per size | Forced and group variables | sklearn estimator |
| `mlxtend` | Python | Exhaustive and sequential, any sklearn estimator | Full score table | `fixed_features`, `feature_groups` | Python object |
| `scikit-learn` | Python | Sequential selection, RFE, lasso path, OMP | No | None | pickle, ONNX |

`MuMIn::dredge` is the closest in spirit; its `subset` argument is a
precedent for the rules of §7.

## 4. Scope

### 4.1 Features by version

| Feature | Section | 0.1 | 0.2 | 0.3 | Later |
| --- | --- | :---: | :---: | :---: | :---: |
| Candidates: per-series chains and lags, tags, signs, fixed terms | §7.1 | ✓ | | | |
| One common sample, `space.bind(df).sample_cost()` | §5.2 | ✓ | | | |
| NumPy engine from replaceable steps, pivot collinearity | §5.3, §6.1, §6.3 | ✓ | | | |
| Rules `require`, `exclude`, `one_per_base`, `at_least`, `at_most`, `max_abs_corr`, `max_vif`, signs | §7.2 | ✓ | | | |
| BIC and EBIC; families; reference rows | §8.1 | ✓ | | | |
| Finalists refitted with HAC and written through `dm.from_statsmodels` | §10.1 | ✓ | | | |
| Search id, attrition counts, `explain`, `res.save` with its sidecar | §10.3 | ✓ | | | |
| Holdout scores, finalist diagnostics and finalist-only rules | §8.2 | | ✓ | | |
| Mallows' Cp and adjusted R² as scores and table columns (D47) | §8.1 | | ✓ | | |
| Greedy methods `method="forward"`, `"backward"`, `"seqrep"`, marked `"exhaustive": false` (Q16, D47) | §6.4 | | ✓ | | |
| CV on the shortlist from block moments | §5.4 | | ✓ | | |
| Search null, inclusion shares, tie groups | §8.3 | | ✓ | | |
| `ds.replay` | §10.3 | | ✓ | | |
| `challenge` (needs `dazmodel` challenge sets) | §9 | | ✓ | | |
| Compiled kernel, threads, prefix pruning | §6.2 | | | ✓ | |
| AICc; CV for every subset | §8.1, §5.4 | | | ✓ | |
| The `dazflow` search plugin (`dazflow`'s decision, Q5) | §11 | | | | ✓ |
| R bindings on the kernel (Q8) | | | | | ✓ |

### 4.2 Non-goals

- Cross-sectional data. 0.x is time series only: a frame indexed by
  consecutive periods of frequency M, Q or Y, which `dazmodel` needs
  for lags and difference chains (dazmodel §5.3).
- GLMs, panel models, non-linear models and interactions, which
  `dazmodel` scores later or not at all (dazmodel §4).
- A lagged target among the candidates: `dazmodel` does not score a
  model's own past predictions (dazmodel §8.1), so the target series is
  refused as a candidate.
- Automatic feature engineering beyond declared chains and lags.
- Statistics builders for DuckDB, Spark or Polars. The data has about
  100 rows; the gain of sufficient statistics is the cost per subset,
  not per row. The caller converts to pandas.
- A scikit-learn selector: an array has no periods, chains or lags.
- Replacing expert judgement: the package produces a shortlist with
  evidence, not a final model.
- A model registry or approval workflow; the file is designed to sit in
  one.

## 5. Problem formulation

Every OLS fit in the search depends on the data only through moments of
the candidate columns, so stage 1 never touches the raw rows.

### 5.1 Block moments

Each candidate column and the transformed target are shifted by their
full-sample mean and divided by their standard deviation, for numerical
conditioning only: OLS with an intercept is invariant to both. The
sample is cut into B contiguous blocks (one block per period by
default). The augmented moments of a block b are `M_b = Z_bᵀ Z_b` with
`Z = [1, X̃, ỹ]`: the count, the sums and the cross-products,
(p + 2) × (p + 2). The moments of any union U of blocks are the sum of
its `M_b`, which is `Z_Uᵀ Z_U`; the package keeps the standardised rows
and forms `M_U` from them when a fold needs it, which at n ≈ 100 is
cheaper than storing one matrix per period.

For a set of rows with moments M and count n, the centred statistics are

```text
G = M_xx − m_x m_xᵀ / n,   c = M_xy − m_x m_y / n,   s = M_yy − m_y² / n
```

and the fit of a subset S with an intercept is

```text
β̂_S = G_SS⁻¹ c_S,   α̂ = (m_y − m_x,Sᵀ β̂_S) / n,   RSS_S = s − c_Sᵀ β̂_S
```

The full-sample search uses the sum of all blocks.

- **Fixed terms** (§7.1) are partialled out of G, c and s by the Schur
  complement of their block, the same algebra as the intercept
  (Frisch–Waugh), so the engines never see them. They are not counted
  in k.
- **Standard errors** under homoskedasticity come from the same
  quantities: `Var(β̂_S) = σ̂² G_SS⁻¹` with `σ̂² = RSS_S / (n − k − 1 −
  f)`, f the number of fixed terms. HAC and other robust errors need the
  residuals, so they are computed only for finalists (§8.2).

Settled 2026-12-17 (Stage 2), where this section left the API open:

- **`ds.moments(space, df, tol=1e-8)`** binds the declaration (§7.1) and
  returns a `ds.Moments`: the binding (`bound`, with `terms`, `fixed`,
  `target` and `sample`), the standardised rows `[1, F̃, X̃, ỹ]` (`rows`)
  with what each column was shifted by and divided by (`shift`,
  `scale`), and for the blocks in use their moments `M` and `G`, `c`,
  `s` and `n`. `G`, `c` and `s` are sums, as the formulas above write
  them: `G`'s diagonal is n on the full sample without fixed terms, and
  G / n is the correlation table only then. Reason: the formulas of this
  section, `Var(β̂_S) = σ̂² G_SS⁻¹` included, then hold as written.
- **Standardisation:** every column of `[F, X, y]`, the fixed terms too,
  is shifted by its mean on the sample and divided by its standard
  deviation with divisor n. A column constant on the sample is shifted
  by its value and not scaled, so it is exactly zero and the pivot test
  (§5.3) refuses every subset that holds it; dividing by a standard
  deviation made of rounding would give it unit variance. Amended
  2026-12-18 (#41, D37): constant means constant up to rounding, a
  standard deviation of at most 2^16 ε (about 1.5e-11) of the column's
  largest absolute value; a target so on the sample is refused at
  binding (#43).
- **Blocks** are the sample's periods, by position 0 to n − 1, holdout
  excluded: `mom.block(b)` is `M_b`, and `mom.union(blocks)` is `M_U`
  for distinct positions, a mask or a slice, formed from the rows.
  Reason: a coarser block would only save the memory the rows already
  save.
- **A fold's statistics** are `mom.restrict(blocks)`, the `Moments` of a
  union of blocks: its `G`, `c` and `s` come from its own `M_U` by the
  formulas above, with the fixed terms partialled out on its rows (§5.4,
  D3). The rows keep the full sample's shift and scale.
- **Fits.** `mom.fit(subset)` takes positions, term names or `ds.Term`s
  and gives a `ds.SubsetFit`; `mom.fit_batch(idx)`, idx of shape (B, k),
  gives a `ds.BatchFit` whose row i is `fits[i]`. Each holds `ok`, the
  pivots and pivot VIFs (§5.3) and, on the caller's scale, α, the fixed
  terms' γ, β, RSS, σ̂² and the homoskedastic covariance of β; a refused
  subset's estimates are NaN. The empty subset is the model of the
  constant and the fixed terms; σ̂² and the covariance are NaN when
  n − k − 1 − f is 0. Every array is read-only.
- **Fixed terms** collinear with the constant or with the fixed terms
  before them on the rows in use, by the pivot test of §5.3 on their
  block, are refused with `ds.CandidatesError` naming the term: nothing
  can be partialled out of a singular block.
- **Precision.** A fit from moments solves the normal equations, so its
  coefficients are accurate to about κ ε, κ the condition number of the
  correlation matrix of the subset's and the fixed terms (up to about
  1/`tol` after the pivot test) and ε = 2.2e-16; statsmodels' SVD route
  reaches about √κ ε on a target centred on its mean. On the raw target
  its coefficients' error on their natural scale grows with |ȳ| / sd_y,
  the target's distance from zero in standard deviations, which the fit
  from moments does not see, since it standardises the target; so the
  tests hand statsmodels the target less its mean and add the mean back
  to its intercept, a shift that changes no other estimate. The RSS is
  accurate to about ε s / RSS, which κ does not enter. The tests hold
  every fit to statsmodels at 1e-10 where κ ≤ 1e4, and at 10 κ ε above
  it. A value near zero is compared on its natural scale: a coefficient
  against the effect of one standard deviation of its term, a covariance
  against the product of the two standard errors, the intercept against
  the terms it sums, each mean times its coefficient and that
  coefficient's scale. Reason: measured on 2026-12-17 against exact
  rational solutions, a moment fit erred by 7.6e-11 at κ = 2.7e5, where
  statsmodels erred by 2.5e-13, and statsmodels itself erred by a
  relative 3e-10 on a coefficient of 2.4e-4; a flat elementwise 1e-10
  would test the data, not the algebra. The centred target, 2026-12-17
  (#23): a level target 7,100 standard deviations from zero, where
  against 60-digit solutions the moment fit erred on a trend's
  coefficient by 2 ε of a one-standard-deviation effect and statsmodels
  by 6.2e5 ε (1.4e-10) on the raw target, 31 ε on the centred one; in
  27,000 draws of the chains test, the raw target failed 5 (|ȳ| / sd_y
  from 3,600 to 7,300) and the centred one none, its worst at 0.35 of
  the tolerance, which is unchanged.
  The finalists' check (§10.1) is on RSS, which this leaves untouched,
  and the refit itself hands statsmodels the raw target, not the centred
  one (§10.1, "Settled", D31).

### 5.2 The sample

One G is a Gram matrix only if every column uses the same rows, so one
search has one sample: the consecutive periods on which the target
through its chain, every candidate through its chain and lag, and every
fixed term are present, minus the holdout. An interior gap is an error
naming the series and the period. Pairwise-complete moments are not an
option: they are the moments of no data set, can be indefinite, and
their "RSS" is no model's RSS. `dazflow` settled the same way (dazflow
§7.4, "One sample").

- `space.bind(df).sample` gives the start, end and n.
- `space.bind(df).sample_cost()` lists, per series, the periods the common sample
  loses to it (late start, longest chain, longest lag), so a short
  series or a long lag is dropped knowingly.
- **Holdout.** `holdout=h` (a number of periods, or a first period)
  removes the last h periods from every statistic of stage 1, from the
  folds and from the null. Stage 2 scores each finalist on them (§8.2).
- The sample and the holdout are recorded in `set.search` and in each
  model's `fit.sample`.
- Crisis periods cannot be dropped, since `dazmodel` needs consecutive
  periods; they are handled by dummy series declared as fixed terms.

Settled 2026-12-17 (Stage 1):

- **A gap** is a missing value between a series' first and last observed
  levels, wherever it falls; an infinite value is present, and refused
  by the chain where it is read. A series without values is refused.
- **A chain's domain** is checked on exactly the levels the sample and
  the holdout read, through `dazmodel`'s chains, so a bad level before
  the sample is not an error and one the holdout reads is.
- **The holdout** as a count leaves at least one period in the sample; as
  a first period, it is a period after the first and at most the last on
  which every column is present.
- **`sample_cost()`** is a frame indexed by the candidate and fixed
  series, costliest first: `first` and `last` observed levels, `reads`
  (the longest chain and lag), `lost` and `periods`, the sample periods
  dropping that series alone would gain. The target is not listed; it
  cannot be dropped.

Settled 2026-12-17 (Stage 7), D32:

- **`ds.search` binds the declaration on the frame as given**, before
  any rule applies: `exclude` keeps a series or a term out of every
  model, and does not drop the series before binding, so it does not
  give back the periods the series costs the common sample (§7.2,
  "Settled"). To win them back, drop the column from the frame;
  `sample_cost()` lists what each series costs. Reason: one sample per
  declaration and frame, so searches that differ only in their rules
  score their models on the same rows and compare, and `explain` fits an
  excluded model on those rows and names the rule that keeps it out.

### 5.3 Collinearity

With the columns scaled to unit variance, the Cholesky pivot of the j-th
term added to a subset is `d_j = 1 − R²_j`, the share of its variance
the terms before it leave unexplained. A subset, or in the compiled
engine a prefix and its whole subtree, with `d_j < tol` (default 1e-8, a
VIF of 1e8) is rejected as collinear rather than solved. The test costs
nothing beyond the Cholesky step, so the O(k²) update of §6.2 stands.

The default candidate space produces exact collinearity: `x[t]`,
`x[t-1]` and `diff(x, lag=1)[t]` are linearly dependent. An LU solve
returns arbitrary coefficients for that triple without an error, and
sign rules would then act on noise; the pivot test refuses it. The NumPy
engine applies the same test through a batched Cholesky, never `solve`
on an untested matrix.

The same pivot is the VIF of the added term, `1/d_j`, so `max_vif(value)`
prunes a prefix with `d_j < 1/value` and checks the other terms' VIFs at the
leaf. `max_abs_corr` reads the candidates' partial correlations given
the constant and the fixed terms, `G_ij / √(G_ii G_jj)` on the search
sample, which is G / n only when there are no fixed terms; it is
pairwise, so it prunes a prefix, and a term with a pivot below `tol` has
no entry, since the pivot test refuses it (D28).

Settled 2026-12-17 (Stage 2):

- **The pivot** of the j-th term is its Cholesky pivot of `G_SS` divided
  by n, the number of rows. On the full sample, where the columns have
  unit variance, that is `1 − R²_j` of the term on the constant, the
  fixed terms and the terms before it, and `1/d_j` is statsmodels'
  `variance_inflation_factor` of the term in that model. Dividing by the
  term's own diagonal instead would read a term the fixed terms explain
  as rounding over rounding. On a fold the rows keep the full sample's
  scale, so the pivot is `1 − R²_j` on the fold times the term's
  variance there relative to the sample: a term that barely moves in the
  training rows is refused rather than solved from rounding.
- **The limit:** a subset is refused when a pivot is below `tol`
  (`d_j < tol`); a pivot equal to `tol` passes. `tol` is a finite number
  above 0, set for the moments and their fits by
  `ds.moments(..., tol=)` and overridden per fit by `fit(..., tol=)`.
- **Never `solve`:** the factor, the solves and `G_SS⁻¹` are triangular
  sweeps on the tested factor (`dazsubset._fit`), the fixed terms'
  factor included, so no `numpy.linalg` routine sees a subset's matrix;
  a test runs the fits with those routines replaced by failures.
- **No sum over nothing:** no `np.einsum` in the fits contracts an axis
  of length 0 (no fixed term, the empty subset, a sweep's first step);
  such a sum is written as 0 (D26).

### 5.4 Cross-validation (0.2)

A fold is a training set and a test set, each a union of blocks.
`ds.blocked(K)` tests one of K contiguous stretches and trains on the
others minus `gap` periods on each side; `ds.expanding(first=, step=)`
trains on the blocks before each origin minus `gap` and tests the next
period, as `dazflow`'s `select` scores (dazflow §7.6). The fit comes
from the training set's own centred statistics (§5.1), never from a
difference of moments centred once, which fits the training rows about
a mean that includes the test rows. The test error is

```text
SSE = M_yy − 2 θᵀ M_zy + θᵀ M_zz θ,   θ = (α̂, β̂),
```

with the test set's moments. `gap` defaults to the periods the target's
chain consumes, so no test target shares a level with a training
target. The NumPy engine and a test that refits every fold in
statsmodels are the oracle.

Cross-validation multiplies the cost of stage 1 by the number of folds,
so in 0.2 it is computed for the shortlist only, as a column (§8.1); CV
for every subset waits for the compiled engine.

Built 2026-12-17 (Stage 2), ahead of 0.2 because the review's R1 is in
this algebra: a fold's training statistics are `mom.restrict(blocks)`
(§5.1), tested against statsmodels on the training rows alone for
blocked, expanding and arbitrary training sets. `ds.blocked`,
`ds.expanding`, `gap` and the test-set SSE wait for 0.2.

## 6. Search engines

The method says what is searched and the engine how it is computed
(D46). The one method of 0.1, `method="exhaustive"`, tries every subset
the rules admit, best-subset selection as `leaps::regsubsets(method =
"exhaustive")` names it; `set.search` and the search id record it
(§10.2, §10.3). The engines are its implementations: the NumPy engine,
`ds.engine.numpy()` (`engine="numpy"`, §6.1), now, and the compiled one
(`engine="compiled"`, §6.2) in 0.3.

The engines implement one interface: they take the moments, the
candidate metadata and the rules, and return the same ranked subsets;
they differ only in speed. Each returns its top N plus a margin, and
the final order comes from one rescoring routine in Python, with ties
within a relative 1e-10 broken by lexicographic index. Two engines may
differ only when the N-th and (N+1)-th scores are within that
tolerance, and the tests allow for it. The NumPy engine is the
reference the compiled one is tested against. Stage 3 settled the tie
rule and the rescoring (§6.3, "Settled").

| Engine | Implementation | Enumeration | Cost per subset | Target, k = 5, one core | Role |
| --- | --- | --- | --- | --- | --- |
| `numpy` | NumPy, batched Cholesky | Base first (§6.4), batches of 10^5 to 10^6 | O(k³) | ≥ 1 M subsets/s | Reference, custom steps (§6.3), no build step |
| `compiled` | C or Rust kernel, multithreaded (0.3) | Depth-first prefix tree, incremental Cholesky | O(k²) amortised | ≥ 20 M subsets/s | Default once it exists |

### 6.1 NumPy engine

The reference implementation is a few lines around one batched solve:

```python
def search_numpy(G, c, s, n, k, top=50, batch=500_000, tol=1e-8):
    best = TopN(top)
    for idx in subsets(G.shape[0], k, batch):           # (B, k), built in NumPy
        Gs = G[idx[:, :, None], idx[:, None, :]]        # (B, k, k), diagonal ≤ n
        cs = c[idx]                                     # (B, k)
        L, ok = cholesky_checked(Gs, n, tol)            # ok: every pivot / n ≥ tol (§5.3)
        beta = cholesky_solve(L[ok], cs[ok])
        rss = s - np.einsum("bk,bk->b", beta, cs[ok])
        best.push(idx[ok], rss, beta)
    return best
```

Rules are applied as boolean masks on each batch. The engine is slow on
deep rule sets because it cannot prune. Measured on 2026-12-17 with the
design's first snippet, generating indices with
`list(islice(combinations(...)))` ran at 0.47 to 0.75 M subsets/s for
k = 5 to 3; the 1 M target needs index generation in NumPy.

### 6.2 Compiled engine (0.3)

The kernel walks a depth-first tree where each node adds one term to the
current prefix. Each step appends one column to a Cholesky factor of
`G_SS` in O(k²), so siblings share their prefix's work.

- **Pruning:** structural rules and the pivot test (§5.3) are checked at
  each node. A prefix that already violates one (two terms of one
  series, a correlation or VIF above the limit, a collinear term) cuts
  its whole subtree. Rules that need β (signs) or the full inverse
  (other terms' VIFs) are evaluated only for leaves whose score beats
  the heap's current N-th best, so the common path stays at the O(1)
  RSS update.
- **Top-N:** bounded heaps by family (§8.1).
- **Parallelism:** root branches are split across threads with work
  stealing. Results are merged and rescored (§6), so output does not
  depend on thread count.
- **Language:** a C99 kernel behind a stable C ABI is the most portable,
  callable from Python (cffi), R (`.Call`) and Julia. A Rust kernel
  through PyO3 and extendr gives the same reach with safer concurrency
  (rayon). Recommendation: Rust with an `extern "C"` surface (Q2).
- Where no wheel exists for a platform, the NumPy engine still works.

### 6.3 Custom searches

Added 2026-12-17: model developers want to try their own enumeration,
fit, criterion or shortlist without writing a kernel, so the NumPy engine
is made of five replaceable steps.

Each batch of subsets passes through the same five steps:

| Step | Default | Called as | Returns | Custom examples |
| --- | --- | --- | --- | --- |
| `enumerate` | `ds.steps.Combinations()` | `(ctx)` | iterator of index arrays, shape (B, k) | the neighbourhood of an incumbent (§9), a random sample of subsets |
| `filter` | the rules (§7.2) | `(batch, ctx)` | boolean mask, shape (B,) | a house rule on pairs of series |
| `fit` | `ds.steps.OLS()` | `(batch, ctx)` | `ds.Fitted(beta, rss, ginv=None)`: (B, k), (B,), optional (B, k, k) | ridge on `G_SS + λI`, weighted moments |
| `score` | `ds.steps.EBIC(gamma=0.5)` | `(batch, ctx)` | score, shape (B,); lower is better | a penalty per tag, a criterion from fold moments |
| `keep` | `ds.steps.Families(top, variants)` | `(batch, ctx)` | nothing; it accumulates | at most m families per series in the shortlist |

A **batch** holds `idx` and `k`, then the fields each step fills in, in
order: `mask`, `beta`, `rss`, `ginv`, `score`. Later steps see only the
rows the filter kept. The **context** `ctx` is read-only: the moments
(`G`, `c`, `s`, `n`, the blocks), the candidate metadata as arrays
(series, chain, lag, tags, signs; §7.1), the subset size and a seeded
`numpy.random.Generator`.

A step is any callable with its step's signature. A plain function is
the short form; subclassing the step's base class (`ds.steps.Enumerate`,
`Filter`, `Fit`, `Score`, `Keep`) adds parameters, a name and
`to_dict()`. A step that is not replaced keeps its default:

```python
import numpy as np
import dazsubset as ds

def tag_penalty(batch, ctx):                      # a function
    n_tags = sum(mask[batch.idx].any(axis=1) for mask in ctx.tags.values())
    return ds.steps.EBIC()(batch, ctx) + 2.0 * n_tags

class Ridge(ds.steps.Fit):                        # a subclass
    def __init__(self, lam):
        self.lam = lam

    def __call__(self, batch, ctx):
        Gs = ctx.G[batch.idx[:, :, None], batch.idx[:, None, :]]
        Gs = Gs + self.lam * np.eye(batch.k)
        cs = ctx.c[batch.idx]
        beta = np.linalg.solve(Gs, cs[..., None])[..., 0]
        return ds.Fitted(beta=beta, rss=ctx.s - np.einsum("bk,bk->b", beta, cs))

engine = ds.engine.numpy(fit_step=Ridge(0.1), score_step=tag_penalty)
res = ds.search(space, df, k=(2, 4), rules=rules, engine=engine)
```

Rules for steps:

- **The built-in engine is the defaults put together.**
  `ds.engine.numpy()` with no arguments is the reference engine of §6.1,
  so a custom search differs from it only in the steps it replaces, and
  the tests compare the two.
- **Steps are vectorised and deterministic.** A step works on the whole
  batch, and any randomness comes from `ctx.rng`, so a search reruns
  from its seed. `keep` breaks ties as §6 does.
- **Custom steps run in the NumPy engine only** (`ds.engine.numpy()`,
  D46). A custom step with
  `engine="compiled"` is an error naming the step, never a silent
  fallback: a Python callback from a threaded kernel at 20 M leaves per
  second is not workable. `ds.custom(fn)` (§7.2) is a rule with a
  filter's signature, recorded among the rules.
- **Every step is recorded.** `set.search.steps` lists the five steps: a
  built-in step by name and parameters, a custom one by `module:qualname`,
  the SHA-256 of its source where `inspect` can read it, and its
  `to_dict()` if it has one. A search with a custom step is marked
  `"replayable": false`: `ds.replay` (§10.3) reruns it only where that
  code imports, and says so.
- **Custom steps change the screen, not the output.** Stage 2 and the
  `dazmodel` file refit the finalists with statsmodels OLS (§10.1), so a
  custom `fit` or `score` changes which models are shortlisted, not how
  they are estimated or written (D21).

Settled 2026-12-17 (Stage 3), where this section left the API open:

- **Where the names live.** `ds.engine.numpy`, `ds.engine.NumpyEngine`
  and `ds.engine.Ranking`; the base classes, the defaults, `Batch` and
  `Context` in `ds.steps`; `ds.Fitted` at the top. Reason: a step's
  author imports one module for the protocol.
- **The engine.** `ds.engine.numpy(enumerate_step=, filter_step=,
  fit_step=, score_step=, keep_step=, batch=500_000)` (renamed
  2026-12-18, D41: `enumerate=`, `filter=`, `fit=`, `score=` and `keep=`
  until then) gives a `NumpyEngine`, called as
  `engine(mom, k, top=50, seed=0, allow_large=False)` (with `rules=`
  since Stage 4 and `variants=3` since Stage 5): `k` a size or a
  pair (lo, hi), both included, sizes from 1; it returns a `Ranking`
  (`idx`, `terms`, `k`, `score`, `rss` on the caller's scale, `counts`
  per size; `by_size(k)`, `take(positions)`). `rules=` (§12) is a call
  argument since Stage 4 (§7.2, "Settled"). `top` is a call argument, as
  §12 has it, and reaches the keep step as `ctx.top`. The batch size is
  the engine's, never a step parameter: it does not change the result,
  and it goes to the unhashed `set.run` (§10.2). Reason: the search id
  must not change with the batch size (§10.3).
- **The context** is one frozen `Context` per size: `moments` (and
  through it `G`, `c`, `s`, `n`, `p`, `tol`, `blocks`, `terms`, `names`),
  `k`, `sizes`, `top`, `variants` (since Stage 5), `batch`, `rng` (one generator seeded with `seed`,
  serving the sizes in order) and the metadata as read-only arrays over
  the terms: `series`, `base` (the series' position, by name), `lag`,
  `chain` (text form), `sign`, and `tags`, a read-only mapping of tag to
  a boolean mask.
- **The batch** is a frozen `Batch`: the engine makes a new one after
  each step, narrowed to the rows still in play, each array read-only;
  `mask` is the filter's verdict on the rows enumerated. Rows are
  sorted ascending by the engine, and a row out of range, of the wrong
  width or holding a term twice is an error naming the step.
- **Refusal by the fit.** A row of `Fitted.rss` that is NaN refuses the
  subset, as `OLS` does for a collinear one (§5.3); no later step sees
  it. `beta` and `rss` are on the standardised scale of the moments;
  `OLS` gives no `ginv`, which the ranking does not read.
- **A keep step is a `ds.steps.Keep`,** never a plain function: it is
  called as `(batch, ctx)` and returns nothing, and the engine then reads
  `kept()`, the index arrays it holds (its top N plus a margin), and
  calls `shortlist(ranking, ctx)` on the rescored list. The engine works
  on a deep copy made at the start of each search. Reason: a function
  has nowhere the engine can read back what it accumulated. The other
  four steps take a plain function.
- **The rescoring** is one routine: the kept subsets of each size,
  distinct and in lexicographic order, are fitted and scored again by
  the engine's own fit and score steps and sorted by score. A tie group
  starts at its best score a and holds every later b with
  `b − a ≤ 1e-10 |a|`; inside it subsets go by size, then by
  lexicographic index. Reason: anchoring at the best score makes the
  groups a function of the scores, not of a chain of near ties, and the
  order of the rows rescored cannot depend on how they were batched.
- **The Stage 3 defaults.** `Combinations()` (§6.4; until Stage 4 it took
  `one_per_base`, now a rule), `Rules()` (the rules, §7.2), `OLS()`,
  `RSS()`, a provisional score comparable within one size only, and
  `TopN()`, the best `ctx.top` of each size, holding 2 × `ctx.top` by
  score and then lexicographic index while it runs. Since Stage 5 the
  defaults are `EBIC(gamma=0.5)` and `Families()` of the table above,
  and `RSS`, `BIC` and `TopN` remain the package's own steps (below).
- **Records.** `engine.to_dict()` is `{"steps": [...], "replayable":
  bool}`, the five steps in order. A step of one of the package's own
  classes (not a subclass) is `{"step", "name", "params"}`, `name` its
  class in `ds.steps`; any other is `{"step", "custom":
  "module:qualname", "sha256"}` plus `params` from its `to_dict()` when
  it has one, the hash over `inspect.getsource` of the function or of
  the step's class, None where there is no source. The base classes'
  `to_dict()` is the instance's public attributes. Amended 2026-12-18
  (#47, D38): a callable bound to values adds `state`, the SHA-256 of
  those values as JSON data; a `functools.partial` is named and hashed
  after the function it wraps.
- **The compiled engine in 0.1.** `engine="compiled"` is a
  `NotImplementedError` saying it is 0.3's (a `ValueError` until
  2026-12-18, D44); given a custom step (a custom engine step, or a
  `ds.custom` rule), the error names it by
  `module:qualname`. The private `dazsubset._engine.resolve` holds this
  for `ds.search` (Stage 7).

Settled 2026-12-17 (Stage 4):

- **The rules always hold.** The engine applies them to every batch
  through `ctx.rules.verdict` (the default filter, `ds.steps.Rules`, is
  that verdict as a mask), and a custom `filter` step runs after them, on
  the subsets they admit: it narrows the search and never switches a
  rule off. Reason: a house rule is an extra rule, and a filter that
  silently dropped `require` or the signs would change the search
  without saying so.
- **The context** gains `rules`, a `ds.rules.RuleSet`: the rules bound
  to the terms, with `required`, `excluded`, `searchable` (the terms the
  enumeration chooses from), `one_per_base`, `sign` (in force), `labels`,
  `admits`, `count` and `verdict`. A custom enumeration reads them.
- **Required terms** are added by the engine to every row an enumerate
  step yields, so a batch's rows hold `ctx.k` searched terms and the
  required ones, `Batch.k` counting both, while `ctx.k` and
  `Ranking.k` count the searched terms only (§8.1).

Settled 2026-12-17 (Stage 5), D30:

- **`top` and `variants` are the search's.** The engine is called as
  `engine(mom, k, rules=None, top=50, variants=3, seed=0,
  allow_large=False)`, and both reach the keep step as `ctx.top` and
  `ctx.variants`, as `ds.search` takes them (§12). The table's
  `ds.steps.Families(top, variants)` takes both as optional parameters:
  left out (the default), they are the search's; given, they are the
  step's own and win, and are recorded with it. `TopN()` keeps
  `ctx.top` subsets of each size. Reason: one value passed once, by
  `ds.search` or by the caller of the engine, reaches the default keep
  step, and a custom one reads the same context.
- **The defaults** are `EBIC(gamma=0.5)` and `Families()`, recorded as
  `{"name": "EBIC", "params": {"gamma": 0.5}}` and `{"name":
  "Families", "params": {"top": null, "variants": null}}`. `BIC()`,
  `RSS()` and `TopN()` stay the package's own steps, recorded by name
  and replayable. `ds.bic()` and `ds.ebic(gamma=0.5)` at the top level
  give the two criteria (§12's `rank=`).
- **A keep step holds the ties past its margin.** `TopN` and
  `Families` hold, beyond their best m by score (m = 2 × `top` or 2 ×
  `variants`), every subset whose score is within 2 × 1e-10 relative of
  the m-th. Reason: inside a tie group the order is by size and index,
  not by score, so models that span the same columns, which tie but for
  rounding (`{c[t], c[t-1]}` and `{c[t], diff(c)[t]}`), could lose the
  subset the tie rule puts first when the group is wider than the
  margin; the full profile found one (`tests/test_engine.py`, the
  test of a tie group wider than the margin).

### 6.4 The size of the search

The space grows as the number of variants per series to the power k.
With `one_per_base`, a family of k series has v^k members, v the
variants per series, so the rule leaves most of the space: for 26 series
× 12 variants (p = 312) it keeps 90%, 80% and 69% of the subsets at
k = 3, 4 and 5 (computed 2026-12-17).

- **Enumeration is base first.** The engines enumerate families of
  series, then the variants inside each family. `one_per_base` and the
  family heaps (§8.1) then cost nothing extra, and Q3 is settled (D18).
- **Large spaces are refused by default.** `search` counts the subsets
  the structural rules admit before it starts, and refuses a space above
  1e9 subsets for the NumPy engine and 1e11 for the compiled one, naming
  the count, unless `allow_large=True`.
- **Guidance:** declare few variants. Each chain or lag per series
  multiplies the space by its count to the power k; a lag window per
  series (§7.1) is the cheapest cut.

Settled 2026-12-17 (Stage 3):

- **Who counts.** The engine asks its enumerate step for
  `count(ctx)` for each size before the first batch, and refuses when
  the sum is above 1e9 and `allow_large` is False, naming the count. A
  custom enumeration without `count` is not counted; amended 2026-12-18
  (#52, D42), it is refused unless `allow_large`, as a count above the
  limit is, and so is, before any size is enumerated, a size with no
  residual or a search of which the structural rules admit no subset at
  any size. `Combinations` counts from the series' sizes alone: C(p, k), or under
  `one_per_base` the k-th elementary symmetric sum of the sizes, as
  exact integers. The limit is inclusive: exactly 1e9 subsets run.
- **`one_per_base`** was a parameter of `ds.steps.Combinations` until
  the rule existed; since Stage 4 `Combinations()` takes no parameter
  and reads `ctx.rules`.
- **Under the structural rules** (Stage 4), `Combinations` chooses from
  the searchable terms and yields only the families the quotas and the
  required series admit, so it enumerates exactly the class §8.1's τ_k
  counts, and `count(ctx)` is `ctx.rules.count(k)`: a count over the
  series of how many terms each gives, tracking the size, each quota's
  count and the required series met, exact and without enumerating.
  Reason: the refusal and τ_k count the subsets the structural rules
  admit (§6.4, §8.1), not the unrestricted space.
- **Base-first order.** `Combinations` goes by the number of series r,
  then each way of spreading k terms over r series, then each set of r
  series in name order, then the combinations of their terms; with
  `one_per_base`, r = k only. Each family's indices are built in NumPy
  by mixed radix, in batches of exactly `batch` rows but the last.

## 7. Candidates and rules

Rules encode what makes a model economically defensible. Each one is
declared once, applies at the earliest stage that can enforce it, and is
recorded in the output.

### 7.1 Candidates

`ds.Candidates` is a declaration without data, so the same declaration
is reused every quarter, stored in the file, and bound to a frame by
`search(space, df)` or `challenge(incumbent, space, df)`:

```python
import dazsubset as ds

space = ds.Candidates(
    target="default_rate", target_chain="logit, diff(lag=1)",
    chains={"rates": ["diff(lag=1)"], "hpi": ["growth(lag=4)"],
            "*": ["", "diff(lag=1)"]},
    lags={"hpi": range(0, 5), "*": range(0, 3)},
    tags={"rates": ["policy_rate", "swap_10y"],
          "housing": ["hpi", "mortgage_rate"]},
    signs={"unemployment": 1, "hpi": -1},
    fixed=["covid_2020q2", ds.trend(start="2005Q1")],
    holdout=8,
)
```

- **Target.** One target and one chain per search (D7), in `dazmodel`'s
  text form; the chain must be one for which dazmodel §8.4 has a
  correction. Comparing target transformations is a separate,
  out-of-sample exercise on the level scale.
- **Chains and lags** are mappings from a series or a tag to a list of
  chains (each a `dazmodel` text form, `""` for none, or a `dm.Chain`)
  and a range of lags, with `"*"` for every other series. The default is
  no chain and lags 0 to 4. A candidate whose chain fails its domain on
  the sample (dazmodel §6) is an error naming the series and the
  period, never a silently dropped column.
- **Fixed terms** are always in the model and never searched: the
  constant, a `dazmodel` trend, and dummy series. They are partialled
  out once (§5.1) and written as terms.
- **Signs** are metadata, −1, 0 or 1 per series, as `dazflow`
  (`SeriesMeta.expected_sign`) and `dazmodel`
  (`inputs.<series>.expected_sign`) hold them, and are written to each
  model's `inputs`. Every `dazmodel` operation increases with the
  current value, so one sign per series holds across its chains and
  under an increasing target chain. The test is `estimate × sign > 0`,
  as `dazflow`'s (`build.py:505` to `513`); significance is a separate
  rule. A level term in a model of a differenced target (an
  error-correction term) can expect the opposite sign:
  `ds.sign(series, value, chain=...)` overrides one form.
- **Term names** are `dazmodel`'s equation form, `growth(hpi, lag=4)[t-2]`,
  with defaults left out and `const` for the constant (dazmodel §9,
  `Model.equation`). Names are hashed into model ids, so the same
  equation from `dazflow` and from `dazsubset` must be spelled the same
  way; a public `dm.term_name(series, chain, lag)` is proposed to
  `py-dazmodel` so every producer agrees (Q17).

Settled 2026-12-17 (Stage 1), where this section left the API open:

- **Binding.** `space.bind(df)` returns a `ds.BoundCandidates`, which
  holds `sample` and `sample_cost()` (§5.2), the terms (`target`, `fixed`,
  `terms`, each a `ds.Term` with `name`, `series`, `chain`, `lag`,
  `tags`, `sign`) and the columns on the sample (`y`, `F`, `X`; `frame`
  adds the holdout). `search` and `moments` bind for themselves. Reason:
  the declaration holds no data (D16), so the sample lives on its
  binding, not on `Candidates`.
- **Which series.** Every column of the frame other than the target and
  the fixed series is a candidate; a series, tag or key the declaration
  names and the frame lacks is refused. A series key wins over a tag
  key, a tag key over `"*"`; a series in two tags whose chains or lags
  differ is refused. A tag may not share a series' name.
- **Column order:** series by name, then each chain in the order
  declared, then lags ascending. Reason: ties are broken by index (§6),
  so the order must not depend on the frame's column order, which the
  data fingerprint (§10.3) ignores.
- **The frame** is indexed by a pandas `PeriodIndex` of frequency M,
  Q-DEC or Y-DEC, consecutive, each period once. Period text labels,
  which `dazmodel` also reads, are refused with the conversion to write:
  pandas does the period arithmetic. A trend needs its `start`.
- **Names** come from `dazmodel`'s own spelling of a term in
  `Model.equation()`, and the target-chain check from its own correction
  rule (dazmodel §8.4), both private functions of the pinned commit,
  called only from `dazsubset._dazmodel`, until Q17 makes them public.
  Reason: a second spelling could drift from the one hashed into ids;
  the tests compare both with `dazmodel`'s public behaviour.
- **Refusals** are `ds.CandidatesError`, a `ValueError` with `series` and
  `period` attributes (None where there is none), named in the message.

### 7.2 Rules

| Rule | Example | Enforced at |
| --- | --- | --- |
| `require(series)` | At least one term of unemployment (exactly one under `one_per_base`) | Enumeration |
| `require(term)` | `diff(unemployment, lag=1)[t]` itself | Enumeration (always in the prefix) |
| `exclude(series or term)` | Drop a series with a known break | Candidate generation |
| `one_per_base()` | At most one term of each series | Enumeration (§6.4) |
| `at_least(value, tag= or of=)` | At least one rates term | Prefix pruning and final check |
| `at_most(value, tag= or of=)` | At most 2 housing terms; `at_most(1, of=["gdp", "gdi"])` excludes the pair | Prefix pruning |
| `max_abs_corr(value)` | No two terms with abs(corr) > 0.8 | Prefix pruning (partial correlation given the fixed terms, §5.3) |
| `max_vif(value)` | No term with a VIF above 5 | Prefix pruning (pivot) and leaf (§5.3) |
| Signs (§7.1) | Unemployment coefficient > 0 for default rates | Leaf |
| `max_p(0.05)` (0.2) | Every searched term significant: two-sided normal p from the HAC covariance, as `dazflow` gates (`build.py:146`, `484`) | Finalists (§8.2) |
| `sign_stable(window=)` (0.2) | Sign unchanged in rolling or expanding windows | Finalists (§8.2) |

Sign rules **reject** models whose fitted sign is wrong; they do not
impose sign-constrained estimation. Rejection is standard
macro-modelling practice, and estimation with a coefficient held at zero
would hide a wrong-signed relationship. A sign on a series that may enter
the model more than once (no `one_per_base`) is refused in 0.1: the
coefficients of `x[t]` and `x[t-1]` routinely alternate, and what theory
constrains is their sum.

```python
rules = [
    ds.require("unemployment"),
    ds.one_per_base(),
    ds.at_least(1, tag="rates"),
    ds.at_most(2, tag="housing"),
    ds.max_abs_corr(0.8),
    ds.max_vif(5),
]
```

Rules are pure data: each serialises to a small JSON object
(`{"rule": "max_abs_corr", "value": 0.8, "given": "fixed"}`; a later
`"given": "none"` can be added without changing existing ids), stored
in `set.search`, so a search reruns from its file and its data (§10.3).
`ds.custom(fn)` is the escape hatch: `fn(batch, ctx)` returns a boolean
mask (§6.3), it runs in the NumPy engine only, and the search it is in
is not replayable from the file alone.

Settled 2026-12-17 (Stage 4), where this section left the API open:

- **Names.** The constructors are at the top level (`ds.require`,
  `ds.exclude`, `ds.one_per_base`, `ds.at_least`, `ds.at_most`,
  `ds.max_abs_corr`, `ds.max_vif`, `ds.sign`, `ds.custom`), each giving
  a frozen object of `ds.rules` (`Require`, `Exclude`, `OnePerBase`,
  `AtLeast`, `AtMost`, `MaxAbsCorr`, `MaxVIF`, `Sign`, `Custom`, all
  `ds.rules.Rule`); `ds.rule_from_dict` reads one back. A value a rule
  refuses, and a rule the candidates cannot hold, is `ds.RuleError`, a
  `ValueError` with a `series` attribute (the series, term or tag at
  fault, or None). Reason: one exception for the rules, as
  `CandidatesError` is for the declaration.
- **The JSON objects:** `{"rule": "require", "name"}`, `{"rule":
  "exclude", "name"}`, `{"rule": "one_per_base"}`, `{"rule":
  "at_least" | "at_most", "value", "tag"}` or `{..., "of": [series,
  sorted]}`, `{"rule": "max_abs_corr", "value", "given": "fixed"}`,
  `{"rule": "max_vif", "value"}`, `{"rule": "sign", "series", "sign",
  "chain"}` (`null` for every form, otherwise `dazmodel` operation
  objects, as `Candidates.to_dict` writes chains) and `{"rule":
  "custom", "custom": "module:qualname", "sha256"}`, the step record's
  form (§6.3). `rule_from_dict` refuses unknown and missing keys, and
  rebuilds a custom rule by importing it, refusing it when its source's
  SHA-256 differs, or when its record's `state` (D38) is not that of the
  function imported. Values are numbers (`value` a float for the two
  thresholds, an integer for quotas), so equal rules have equal JSON.
- **Names resolve at the search.** A rule names series and terms (in
  `dazmodel`'s equation form), not positions; the engine binds them to
  the moments' terms, and refuses by name a series, term, tag or chain
  the candidates lack, and a name that is both a series and a term.
  `require(series)` admits a model with any term of the series, one of
  its k; `require(term)` puts the term in every model and, as §8.1 says,
  not in k. `of=` lists series. A quota counts the required terms. On
  moments already bound, `exclude` keeps a term out of every model; it
  does not give back the periods the series cost the common sample.
  `ds.search` binds before any rule applies, so the same holds there
  (§5.2, D32).
- **Contradictions are refused:** a required term excluded, a required
  series whose every term is excluded, two required terms of one series
  under `one_per_base`, a rule given twice, two `max_abs_corr` or two
  `max_vif`, and two `sign` rules for one series and form. A quota no
  model meets admits nothing; it is not an error, unless no size of the
  search then has a subset, which the engine refuses (D42).
- **Limits.** `max_abs_corr(value)`, from 0 to 1, rejects a pair above
  it: a correlation of exactly `value` passes. `max_vif(value)`, 1 or
  more and finite, rejects a term whose VIF, `n (G_SS⁻¹)_jj`, is above
  it (statsmodels' `variance_inflation_factor` in the design `[1, F,
  X_S]`): a VIF of exactly `value` passes, as §5.3's `d_j < 1/value`
  prunes. Quotas take integers from 0. Reason: §7.2's examples read
  "above". Amended 2026-12-18 (#55, D43): the VIF of a model's only term
  with no fixed terms is exactly 1, so `max_vif(1)` admits every
  one-term model the pivot test does. Amended 2026-12-18 (#61, D41): the
  constructors' parameter is `value`, as `to_dict()` writes it (`m`, `r`
  and `v` until then).
- **Signs.** The declaration's signs (§7.1) hold in every search; a
  `sign(series, value)` rule overrides the series and `sign(series,
  value, chain=)` one form of it, the form's override winning whatever the
  order. A sign is checked as `estimate × sign > 0` on the OLS fit from
  the moments, the fit the file writes (§10.1), whatever the fit step.
  "May enter the model more than once" is read exactly: the most terms
  of the series one model can hold (its required terms, plus its
  searchable ones up to the largest k, at most one under
  `one_per_base`, at most `value` under an `at_most(value)` that counts it) is two
  or more; such a sign is refused, naming the series.
- **The order of rejection** is fixed, not the order given: the
  structural rules define what is admitted; then `max_abs_corr`, the
  `custom` rules in the order given, the pivot test (collinear),
  `max_vif` and the signs; then a custom filter step; then the fit's
  refusal. A subset is counted by the first that rejects it. The pivot
  test is run with the rules when `max_vif` or a sign needs the fit, so
  a collinear subset is then counted before the filter step; otherwise
  the fit refuses it after the filter. Reason: cheap tests before the
  fit, as the compiled engine checks a node (§6.2), and a rule that
  reads β cannot judge a subset whose β the pivot test refuses.
- **Attrition** is `Ranking.attrition`, per size a frozen
  `ds.engine.Attrition`: `admitted` (the subsets the structural rules
  admit, as enumerated), `rejected` (each data rule by its label,
  `max_abs_corr`, `custom:<module>:<qualname>`, `max_vif`, `signs`,
  then `filter` for a custom filter step, every rule in force listed,
  zeros included), `collinear`, `scored` and `kept` (the shortlist's
  subsets of that size), with `to_dict()` for `set.search.counts`
  (§10.3). `admitted = Σ rejected + collinear + scored` for every size.
  Reason: the identity is what a reviewer checks first.

## 8. Evaluation, ranking and validation

Evaluation runs in two stages: a cheap score on every subset from the
moments, then a refit and diagnostics, on the raw rows, for the models
the first stage keeps.

### 8.1 Stage 1: scores for every subset

| Criterion | Definition | Use |
| --- | --- | --- |
| BIC | statsmodels' definition from the Gaussian log-likelihood, K = k + 1 + f | Ranking across sizes |
| EBIC | BIC + 2γ log τ_k | Ranking across sizes, counting the size of the search (default) |
| AICc (0.3) | AIC + 2K(K + 1)/(n − K − 1), K = k + 2 + f (the intercept, the variance and the fixed terms) | Small samples |
| Mallows' Cp (0.2) | RSS/σ̂² − n + 2K, σ̂² given by the caller or from the largest admissible model when it is estimable (n > its K); refused otherwise, since with p > n there is no full model to take it from | Comparison with `leaps`, a column or a score step |
| Adjusted R² (0.2) | 1 − (RSS/(n − K))/(TSS/(n − 1)), K = k + 1 + f | A column; as a ranking it favours large models, so not a default |
| CV RMSE (0.2) | §5.4, on the shortlist only | A column, not the ranking |

- **EBIC's class size and γ.** τ_k is the number of subsets of k
  searched terms that the structural rules (those that read no data:
  `require`, `exclude`, `one_per_base`, quotas) admit, which the
  enumeration counts anyway; Chen and Chen (2008) define τ as the size of
  the class searched. Fixed and required terms are not chosen, so they
  are not in k. γ defaults to 0.5 and is an argument,
  `ds.ebic(gamma=0.5)`; γ = 0 is BIC. γ changes only comparisons across
  sizes. At n = 80 and p = 312 an added term must cut the RSS by 5% at
  γ = 0, 10 to 12% at 0.5 and 14 to 18% at 1. The file records γ, n and
  τ_k for each k (Q12, settled).
- **The reported values are statsmodels'.** `res.table()` shows AIC and
  BIC as statsmodels computes them, so a reviewer who opens the refit's
  `summary()` sees the same numbers. The ranking is unchanged by the
  constant they add.
- **Default ranking: EBIC.** CV RMSE over expanding one-step origins is
  shown as a column for the shortlist from 0.2. The one-standard-error
  rule is dropped: it chooses a size, not a ranking, and five dependent
  folds on n = 80 do not estimate its standard error (D12, settles Q4).
- **Families.** A model's family is its set of series. Lags of a macro
  series are highly correlated, so a plain top N would be one model in
  many lags. Stage 1 keeps the best `variants` (default 3) models of each
  family, and the best `top` families (default 50) ranked by their best
  member. The file's finalists are the best member of each of the top
  families. The other kept variants are in the full list and are shown
  per finalist as "also fits with".
- **`top` counts families overall**, in the ranking criterion;
  `res.by_size(k)` gives the list for one size.
- **Reference rows.** `res.table()` carries, unranked, the model with
  only the constant and the fixed terms, and the model with only the
  fixed and required terms, as `dazflow` always fits its benchmarks
  (`build.py:104`).

Settled 2026-12-17 (Stage 5), D30:

- **The scores are statsmodels' numbers.** `ds.steps.BIC` scores
  `-2 llf + K log n` with statsmodels' Gaussian `llf` of the RSS on the
  caller's scale, K = the terms (the required ones included) + 1 + f;
  `ds.steps.EBIC(gamma)` adds `2γ log τ_k`, τ_k being
  `ctx.rules.count(ctx.k)` (§6.4), counted once per size. γ is a finite
  number of at least 0. A size whose K reaches n is refused with a
  `ValueError` naming n and K: no residual is left, and statsmodels'
  likelihood is then infinite. Reason: the score, the reported BIC and
  the refit's `summary()` are then one number.
- **What the ranking carries.** Each `Ranking` entry has `aic` and
  `bic` as statsmodels computes them from the rescoring's RSS, whatever
  the score step; the ranking has `n` and `tau` (τ_k for each size),
  and γ is in the score step's record (`set.search.steps`), so the file
  records γ, n and τ_k from these three (Stage 7).
- **A family** is the set of series of all of a model's terms, the
  required ones included, whatever its size: without `one_per_base`,
  `{a[t], b[t]}` and `{a[t], a[t-1], b[t]}` are one family.
  `Families` holds the best 2 × `variants` members of every family it
  sees, so what it keeps depends on neither the batch size nor the
  order of the enumeration; it hands back the members of its best
  2 × `top` families; its memory grows with the number of families
  seen (sets of series), not of subsets. Its shortlist is, in rank
  order, the first `variants` members of each of the first `top`
  families of the rescored list, and `Ranking.family` gives each
  entry's family as the 1-based rank of its best member;
  `Ranking.leaders()` gives the finalists, the best member of each.
  Reason: a family's best members are known exactly only when every
  member has been seen, and the enumeration order is a step's to change
  (§6.3), so a bound on families rather than on members keeps the
  result exact.
- **The reference rows** are `Ranking.reference`, each a
  `ds.engine.Reference` (`kind`, `terms`, `n`, `params` = K, `rss`,
  `llf`, `aic`, `bic`, `to_dict()`), fitted from the moments: `"fixed"`
  (the constant and the fixed terms) always, then `"required"` (the
  fixed and the required terms) when the rules require terms by name.
  A required series names no single model, so it adds no row, and
  without required terms the second row would repeat the first. Their
  EBIC is their BIC (τ_0 = 1).

### 8.2 Stage 2: finalists (0.2, refit in 0.1)

Stage 2 walks the stage-1 list in rank order and refits each model on
the raw rows (§10.1) until `top` models pass the finalist-only rules
(§7.2) or the list ends. It reports how many it examined and why each
failure failed; failed models stay visible with their reasons, as
`dazflow` keeps every failed candidate with its gate (`build.py:211` to
`231`). In 0.1 there are no finalist-only rules, so the finalists are
the top families.

Diagnostics, each a value with a pass or a flag:

- HAC (Newey–West) and HC3 standard errors, t-statistics and p-values.
- VIF and condition number.
- Residual tests: Durbin–Watson, Ljung–Box, Breusch–Pagan, Jarque–Bera,
  Ramsey RESET.
- Residual stationarity: ADF and KPSS on each finalist's residuals. The
  search crosses levels and differences with no notion of integration
  order, and levels of I(1) series against a persistent target top an
  RSS ranking; this flag is the guard, and per-series chains (§7.1) the
  prevention.
- Stability: coefficients in rolling and expanding windows, sign
  changes, Chow or CUSUM break tests.
- **Holdout** (§5.2): one-step errors on the model's scale, and the path
  in levels from the end of the sample through `dazmodel`'s `predict`.
- **Scenarios:** with `scenarios=` (as `dazmodel`'s `predict` takes
  them), each finalist's projection per scenario, a flag when a more
  severe scenario projects a milder path, and `dazmodel`'s out-of-range
  notes. A model with the best EBIC whose adverse path falls below its
  baseline is rejected in committee; `dazflow`'s `select` gates on the
  same (dazflow §7.6).
- **Effect sizes:** the move of the target, on the model's scale, for a
  one-standard-deviation move of each term, which is the standardised β
  times the target's standard deviation.

**Serial correlation.** Finalists are OLS with HAC errors in 0.1; one
that fails Ljung–Box is flagged. Refitting a flagged finalist with AR(1)
errors once `dazmodel` scores them, or ranking under AR errors exactly
(quasi-differenced moments on a grid of ρ), is Q15. `dazflow` falls back
to ARIMAX(1,0,0) when OLS fails a check (`build.py:97` to `101`), so a
screen by OLS alone differs from its build step (§11.3).

### 8.3 Robustness of the search itself (0.2)

- **Search null.** The search is rerun B times (default 99, seeded) on a
  target simulated under "no candidate beyond the fixed and required
  terms matters", keeping the target's own dynamics. The target is
  regressed on the fixed and required terms; an AR(p) is fitted to the
  residuals (p by AIC, at most 4 for quarterly and 12 for monthly data);
  new residual series are simulated from it by resampling its
  innovations (an AR sieve bootstrap) and added back to the fitted
  values. `null="shift"` uses circular shifts of the residuals instead.
  Each rerun applies the same rules and ranking. The output gives the
  rank of the real best score among the null best scores, and the
  number of models searched. Only c and s change between draws, so G
  and every Cholesky prefix are reused. The null runs on sizes up to
  `null_k` (default every size when the space has fewer than 1e9
  subsets; otherwise the caller chooses). Shuffling y is not offered: on
  unrelated AR(1) series with ρ = 0.9 an i.i.d. shuffle called 100% of
  searches significant at a nominal 5%, and blocks of 4 called 81%,
  against 7% for the sieve and 10% for the shift (simulated 2026-12-17,
  n = 80, 30 candidates).
- **Inclusion shares** across the kept families: the share containing
  each series and, within a series, each term. **Akaike weights**
  exp(−Δ/2) from the ranking criterion are reported as descriptive, since
  the list is filtered and truncated. Model-averaged coefficients are not
  offered: lists that mix chains and lags of a series would average
  numbers on different scales.
- **Tie groups.** Walking the ranked list, a model joins the current
  group when its score is within the tolerance of the group's best
  (default ΔEBIC ≤ 2, or the null-calibrated margin), else it starts a
  new group. Groups are formed over families and written to
  `set.entries[id].tie_group`.

**Inference.** Reported p-values ignore the search; rules that filter on
sign or significance make them more optimistic still. Every model
written has `provenance.inference: "post_selection_naive"` (dazmodel
§5.5). Sample splitting (later) selects on the first part of the sample
and estimates and tests on the rest; on n = 80 it halves the estimation
sample.

## 9. Challenging a production model (0.2)

A model in production is re-checked when new periods arrive: does it
still hold, and is there a close variant that does better? Reviewers
want challengers that keep most of the incumbent, not a search from
scratch. A model that changes completely needs a full re-approval and a
new economic story; replacing one term is a change that can be argued.

### 9.1 Three questions, in order

The incumbent is a `dazmodel` model (`dm.load(path).default`). "New
periods" are those after its `fit.sample.end`, not after
`state.origin`, since `dazmodel` re-anchors an approved model without
changing its id (dazmodel §5.2); a model without `fit` needs `since=`.

1. **Does the incumbent still hold as approved?** Its frozen
   coefficients are scored on the new periods with the series' actual
   values, in two ways: one-step errors on the model's scale, with
   actual lagged levels and no anchoring, compared with the in-sample
   residual standard deviation and used by the predictive Chow test
   (with the refit's nonrobust covariance, the one its F reference
   needs); and the path in levels that `dazmodel`'s `predict` gives,
   which is what production produced. Two field names for these are
   proposed to `py-dazmodel` (Q17), since dazmodel §5.7 has one `rmse`.
2. **Does it hold re-estimated?** Three fits are compared: the approved
   one; the same sample on the new data vintage (the revision effect);
   and the extended sample (the new-data effect). Whether history was
   revised comes from comparing `provenance.data` with the new frame's
   fingerprint (§10.3); `dazmodel` refuses a `history` that disagrees
   with `state.anchor`, so revised data is scored from the refits, not
   through the approved model's anchor. Each coefficient's change is
   `(β_new − β_old) / sqrt(se_old² − se_new²)` under nonrobust
   covariance (the Hausman form for nested samples): divided by
   `se_old` alone it has a standard deviation of about 0.22 when n goes
   from 80 to 84, and would never flag (simulated 2026-12-17). Sign
   flips, lost significance and recursive coefficients over the new
   periods are reported too.
3. **Is there a better neighbour?** The search runs over the incumbent's
   neighbourhood (§9.2) on the extended sample, and challengers are ranked
   against the refitted incumbent on the same sample, folds and criteria.

Incumbents with a non-identity link or AR errors are refused. Fixed
terms are carried over, and challengers inherit the target chain. Every
incumbent term is added to the candidate space if it is missing, and
listed in the result; a series missing from the new data is an error
naming it.

### 9.2 The neighbourhood

For an incumbent set S0, a challenger S is at distance
max(|S \ S0|, |S0 \ S|): adding, dropping or swapping one term is one
change. Changing a term's lag or chain is a swap within its series, so
it is covered when the candidate space holds the other lags and chains
(§7.1) and `one_per_base` applies. `k=` bounds the size (adding two
terms to k = 4 gives 6).

| Change | Meaning | Count for k = 4, p = 100 |
| --- | --- | ---: |
| Keep | S0 refitted | 1 |
| Drop | Remove one term | 4 |
| Add | Add one candidate | 96 |
| Swap | Replace one term by a candidate | 384 |
| **At most one change** | | **485** |
| **At most two changes** | | **51,227** |

Both are small: the neighbourhood is enumerated directly (a custom
`enumerate` step, §6.3, in the NumPy engine) and scored from the same
moments as a full search. Every other rule still applies, so a swap that
breaks a sign or the correlation limit is not a challenger. A `keep`
list names incumbent terms that may not be dropped, such as one a
regulator asked for.

### 9.3 Ranking challengers

- **Same footing.** The refitted incumbent and every challenger use the
  extended sample, the same folds and the same criterion. The criterion
  is BIC (γ = 0): the neighbourhood is small, and Kass and Raftery's
  scale is stated for BIC differences.
- **Incumbent advantage, calibrated.** The null model is the refitted
  incumbent: targets are simulated from its fitted values plus resampled
  residual dynamics (§8.3), and for each draw the best neighbour's gain
  over the incumbent is recorded. A challenger replaces the incumbent
  only when its gain exceeds the 95th percentile of those gains;
  otherwise the incumbent stays, and the output says so (D13, settles
  Q10). A fixed ΔBIC of 2 is the fallback when `null=None`, and a
  Diebold–Mariano test is not used, since add and drop challengers are
  nested in or nest the incumbent.
- **Fewer changes first.** Among challengers within the margin of each
  other, the one with fewer changes ranks first, and a swap within a
  series before a swap across series.

### 9.4 Output

The result is a `dazmodel` file with `set.kind: "challenge"` and an
`incumbent` block (dazmodel §5.7): the production model's id, its
frozen out-of-time scores, its refit and its stability measures. The
refitted incumbent is the first model, with `"changes": []`; every
challenger's entry lists its `changes`, such as
`{"op": "swap", "out": "growth(hpi, lag=4)[t-2]", "in": "diff(mortgage_rate, lag=1)[t-1]"}`.
`dazsubset` writes `provenance.supersedes`, the incumbent's id, on every
model of a challenge set when it creates it (annotations are not
hashed), so the model a reviewer adopts carries its lineage.

```python
import dazmodel as dm
import dazsubset as ds

incumbent = dm.load("default_rate_v1.json").default
ch = ds.challenge(incumbent, space, df_new, max_changes=1,
                  keep=["unemployment"], rules=rules, seed=1)

ch.out_of_time()      # question 1: frozen coefficients on the new periods
ch.stability()        # question 2: approved, revised and extended fits
ch.table()            # question 3: challengers, their changes, the margin
ch.save("default_rate_review_2026Q4.json")
```

## 10. Output: one `dazmodel` file

The model format has its own package, `dazmodel`, so that `dazflow` can
write and score models without depending on a package with a compiled
kernel, and so the format's releases do not follow the search's.
`dazsubset` adds nothing to the format; a field it needs is proposed in
`py-dazmodel`.

### 10.1 How a finalist becomes a model

Stage 1 chooses subsets; it never supplies numbers to a file. Each
finalist is refitted from the raw rows by `statsmodels.OLS` on the
unstandardised candidate columns, built with `dazmodel`'s chains and the
term's lag, on the common sample with the holdout excluded (D9), with
`cov_type="HAC"` and `maxlags = floor(4 (n/100)^(2/9))`, `dazflow`'s
default (`_builtin.py:205` to `206`; configurable and recorded). It is
exported with `dm.from_statsmodels(res, name=, data=, target=, terms=)`,
which refuses the export unless the document reproduces the fit to
1e-10, and fills `state`, `inputs.range`, `checks`, the correction of the
target's chain and the anchoring (dazmodel §10.1). `dazsubset` then sets
`inputs.<series>.expected_sign`, `fit` (its scores and diagnostics) and
`provenance`.

- The refit's RSS must equal the stage-1 RSS to a relative 1e-8, or to
  the rounding the stage-1 RSS carries when that is larger (D36), or the
  search fails with both values: a standing check of the engines against
  statsmodels.
- The covariance is HAC from 0.1, so the reported t-statistics and the
  stored matrix agree and a model's id does not change between versions
  (`spec.uncertainty` is hashed, dazmodel §5.3).
- The anchoring is the adapter's, `{"rule": "decay", "decay": 0.5}`, in
  0.1 (D8).
- Writing a refit on a longer sample is an explicit step,
  `ds.refit(model, df)`, recorded separately with
  `provenance.supersedes`; it changes the id and is not the equation the
  evidence is about.

Settled 2026-12-17 (Stage 6), where this section left the API open:

- **`ds.finalists(mom, df, ranking, *, rules=None, maxlags=None)`**
  refits each entry of a ranking, in its order, and returns a tuple of
  `ds.Finalist` ranked 1, 2, ...; `ranking.leaders()` gives the
  finalists of §8.2. It takes the frame the moments were bound from,
  since they hold the columns and not the levels `dm.from_statsmodels`
  rebuilds them from (D16), and the search's rules, for the signs they
  set over the declaration's. Reason: §12's lower-level pieces are
  public for other front ends, and `ds.search` calls this one.
- **The refit** is statsmodels' `OLS` of the bound target on `const`,
  the fixed terms and the subset's terms, the required ones included,
  each column named as the search names it and indexed by the sample's
  periods, holdout excluded, with `cov_type="HAC"` and
  `cov_kwds={"maxlags": L}` and statsmodels' other defaults (no
  small-sample correction, the normal distribution), as `dazflow`'s
  `ols` form fits. `maxlags` is an integer of at least 0, by default
  `floor(4 (n/100)^(2/9))`; it is recorded by `dazmodel` in
  `spec.uncertainty.covariance.maxlags` and `fit.params.cov_kwds`, and
  in `Finalist.maxlags`.
- **The target is not centred** (#23, decided here): statsmodels is
  handed the target column as the search binds it. Reason: the model
  written is the fit of that column, which `from_statsmodels` checks
  against the frame through the target chain and `to_statsmodels()`
  gives the reviewer; a fit on the centred target would need its
  intercept moved afterwards, which no statsmodels results object
  holds. Its coefficients then carry statsmodels' own accuracy, about
  1e-10 on a coefficient's natural scale for a level target thousands
  of standard deviations from zero (§5.1, "Precision"), within the rerun
  contract's 1e-9 (§10.3); the RSS is second order in that error, so the
  check below holds. Tests compare a refit with the fit from the moments
  on its RSS only, and its coefficients with statsmodels fitted on the
  same raw columns.
- **The RSS check** passes when `|RSS_refit − RSS_1| ≤ 1e-8 RSS_1`
  (amended by D36: `≤ max(1e-8 RSS_1, 1e-13 TSS (1 + ‖b‖₁)²)`), at
  equality too, as the rules' thresholds (D29); RSS_1 is the OLS fit of
  the subset from the moments (`Moments.fit`), whatever the fit step: a
  custom fit changes the shortlist only (D21), and its RSS is not
  OLS's. A failure is a `ds.RefitError` (a `RuntimeError`, since it is a
  fault of the package, not of the data) with `refit`, `stage1` and
  `terms`. A subset the moments refuse as collinear (§5.3), or with no
  residual degree of freedom (K ≥ n), is a `ValueError`: neither has a
  refit. Amended 2026-12-18 (#42, D40): the export's parity failure on
  the fitted values is a `ds.RefitError` too, and `ds.search` keeps the
  ranking, recording a failed leader in `res.refit_errors` rather than
  raising.
- **The export** is `dm.from_statsmodels(res, name=, data=df,
  target={"series", "chain"}, terms=)`, `terms` mapping `const` to
  `{"type": "const"}` and each term's name to `Term.to_dazmodel()`.
  Then `inputs.<series>.expected_sign` is written for each candidate
  series in the model: the sign in force for its term (the
  declaration's, with the `ds.sign` rules over it; 0 for none), and none
  for a fixed series, which has no declared sign. `fit.score` is the
  stage-1 score, whose criterion `set.search` records with the ranking.
  `provenance` is `{"producer": "dazsubset <version>", "inference":
  "post_selection_naive"}`, replacing the adapter's producer (the
  versions of both packages go to `set.run`, §10.2).
- **`ds.Finalist`** has `rank`, `idx`, `terms`, `k`, `score`, `family`,
  `rss` (the stage-1 RSS) and `maxlags`; `to_statsmodels()` returns the
  refit (the same results object each call), and
  `to_dazmodel(name=None, *, provenance=None)` the model, named
  `<target>-<rank>` after the target series by default (§10.2), with
  more `provenance` keys when given (`search`, `data`); `producer` and
  `inference` are refused there, since they are `dazsubset`'s.

Settled 2026-12-17 (#29), D35:

- **The covariance is symmetrised before export.** statsmodels' HAC
  sandwich `H⁻¹ S H⁻¹` is symmetric only to rounding: for a coefficient
  nearly collinear with another (a series far from zero with a small
  variance, beside the constant) it missed `dazmodel`'s 1e-10 of
  `sqrt(|Σii Σjj|)` (dazmodel §5.3) by a factor of three, and
  `from_statsmodels` refused about one search in 300. The refit's
  `cov_params_default`, which statsmodels' `cov_params()` reads and its
  robust covariances set, is replaced by `(C + Cᵀ)/2` on the results the
  wrapper holds, right after the fit, so `from_statsmodels` writes it and
  `Finalist.to_statsmodels()` gives the same matrix. The file's
  covariance then differs from statsmodels' by rounding only, at most
  `|C − Cᵀ|/2` per entry; the diagonal, and so every standard error,
  t-statistic and p-value, is statsmodels' exactly, and the parity check
  on the fitted values is untouched. Every refit is symmetrised, below
  the tolerance too, so the rule has no threshold of its own.
  `from_statsmodels` takes no covariance argument, and the matrix cannot
  be changed after it, since the model is validated inside the call;
  that the adapter should do this itself is proposed under Q17.

### 10.2 The file

One file per search, with `set.kind: "search"`, which `dazmodel` 0.1
already accepts (dazmodel §5.6):

- **`models`:** the finalists in rank order, default 5 (`n=` at
  `res.save`, at most `dazmodel`'s 1,000 models and 64 MiB per file,
  dazmodel §7.3). Each is named `<target>-<rank>` (`default_rate-1`);
  the reviewer renames at extraction.
- **`entries`:** `rank` and `tie_group` for every model, singletons
  included; `changes` only in challenge sets.
- **`search`** (hashed into the set id): the search id, the candidates
  declaration, the rules, the five steps (§6.3), k, the ranking and its
  parameters, the sample and holdout, the seed, the null settings and
  result, the attrition counts (§10.3), inclusion shares, and the
  SHA-256 of the sidecar.
- **An unhashed key of `set`** (`set.run`): everything that depends on
  the machine or on timing: versions of `dazsubset`, `dazmodel`, NumPy
  and statsmodels, the engine, threads, seconds and evaluated-node
  counts.
- Every model has `provenance.producer`, `provenance.search` (the search
  id), `provenance.data` (the fingerprint) and `provenance.inference`.

A reviewer records the choice with `ms.select(...)`; the selected file
is deployable as it stands, and `m.save` extracts one model, id
included, for production (dazmodel §5.6).

Settled 2026-12-17 (Stage 7), D34:

- **`set`** is `{"kind": "search", "entries", "search", "full_results",
  "run"}`. `entries` gives each model `rank` and `tie_group`, which in
  0.1 is the model's rank: every model is its own tie group until
  §8.3's tie groups (0.2). `full_results` names the sidecar beside the
  file; `save` writes it, and `to_modelset`, which has no path, does
  not.
- **`set.search`** (hashed): `id`; `method`, `"exhaustive"` (D46), as
  `inputs` holds it; `inputs`, the document the search id
  hashes (§10.3, "Settled"); `replayable`; `n`; `tau`, τ_k by size (an
  integer below 2^53, a float from there, as `dm.canonical` holds
  numbers); `counts`, `Attrition.to_dict()` by size; `finalists`, the
  number refitted; and `results`, the sidecar's `format`, `rows` and
  `sha256`. The null and the inclusion shares are 0.2's (§8.3); until
  then `inputs` holds `"null": null` and there are no shares. γ is in
  the score step's record, `top` and `variants` in `inputs.ranking`.
- **`set.run`** (unhashed): `versions` (`dazsubset`, `dazmodel`, NumPy,
  pandas, statsmodels, pyarrow or null, and Python), `engine`, `batch`,
  `threads` (1 for the NumPy engine), `started` (UTC, to the second),
  `seconds`, `evaluated` (the subsets enumerated) and `platform`.
  `dazmodel` keeps a key of `set` it does not know, and does not hash
  it.
- **Models** are the first `n` finalists, `n` from 1 to 1,000 (default
  5; all of them when there are fewer), each
  `Finalist.to_dazmodel(provenance={"search": id, "data": fingerprint})`.
  A search with no finalist has no file (`ValueError`), and one above
  64 MiB is refused by `dazmodel` before anything is written, the
  sidecar included.

### 10.3 Audit trail

- **Search id.** `"sha256:"` plus the hash of `dm.canonical` of the
  search's inputs: the data fingerprint, target and chain, candidates,
  fixed terms, rules, steps, k, ranking, sample, holdout, seed and null
  settings. It is the same on every machine, unlike the set id, which
  hashes estimates.
- **Data fingerprint.** `dazsubset.frame/1:` plus the hash of
  `dm.canonical` of `{"format", "periods", "columns": {name: [values or
  null]}}` for the columns the search reads. The `dazflow` plugin passes
  `Dataset.fingerprint()` through instead (dazflow §5.1.1).
- **Rerun contract.** A rerun on the same data gives the same ranked
  subsets and estimates to a relative 1e-9; model ids are not promised,
  since statsmodels' fits differ across machines by about 1e-10 (dazflow
  D47). `ds.replay(path, df)` checks the fingerprint, reruns and reports
  the differences, as `dazflow`'s replay does (dazflow §10.1).
- **Attrition.** `set.search.counts`, per size: subsets admitted by the
  structural rules, rejected by each rule, rejected as collinear,
  scored, kept, in the order of §7.2 ("Settled", Stage 4).
  `res.explain(terms)` fits that one model and gives its
  score, its rank if it was scored, and the first rule that rejects it:
  the answer to "why is this model not in the list".
- **The sidecar.** `res.save(path)` writes the file and
  `<name>.results.jsonl` (Parquet when pyarrow is installed) with the
  full kept list, and stores the sidecar's SHA-256 in `set.search`, since
  `set.full_results` is not hashed and the list could otherwise be
  altered or lost unnoticed. Amended 2026-12-18 (#39, #40, D39):
  `<name>` is the file's whole name (`x.json.results.jsonl`), and the
  two are written together or not at all.

Settled 2026-12-17 (Stage 7), D34:

- **The inputs** the search id hashes, which `set.search.inputs` holds,
  are `{"format": "dazsubset.search/1", "method", "data", "candidates",
  "rules", "steps", "k", "ranking", "sample", "tol", "seed", "maxlags",
  "null"}`: the method (`"exhaustive"`, added 2026-12-18, D46); the
  fingerprint; `Candidates.to_dict()` (target and chain, candidates,
  fixed terms, holdout); the rules' and the steps' records (§6.3, §7.2);
  `[lo, hi]`; `{"top", "variants"}`; `Sample.to_dict()`; the pivot
  tolerance; the seed; the refits' HAC lags; and the null. `tol` and
  `maxlags` are added to the list above, since both change the file
  (which subsets are refused as collinear, the standard errors written).
  The batch size, the engine's name and `progress` are not inputs: they
  change neither the ranking nor the refits (D27). A record that is not
  JSON data (a custom step whose `to_dict()` gives a NaN) is refused
  before the search, with a `ValueError`.
- **The fingerprint** covers every series the search reads (the target,
  the fixed series and every candidate series, an excluded one included,
  D32) over every period of the frame: the periods as text (`"2005Q1"`),
  the values as floats, a missing one as null. Neither the column order
  nor the dtype reaches it. Amended 2026-12-18 (#45): an infinity is the
  text `"inf"` or `"-inf"`, since the binding refuses one only where a
  chain reads it (§5.2) and JSON holds none; a finite frame's
  fingerprint is unchanged.
- **`res.explain(terms)`** returns a `ds.Explanation`, judging the model
  as the search does: its size first (`"not searched"`), then the
  structural rules in a fixed order (`exclude`, `require`,
  `one_per_base`, `at_least`, `at_most`, each kind in the order given),
  then the data rules, the pivot test, the filter step and the fit in
  the order the counts use (`"rejected"`), then the keep step:
  `"finalist"` (a kept family's best member), `"kept"` (another member)
  or `"not kept"`. It has `terms`, `k`, `status`, `rejected_by` (the
  rule's name or the counts' label), `rule` (the rule object where one
  rule rejects: the `ds.sign` rule that sets the sign, None for a
  declared sign), `reason` (a sentence with the numbers), `score` (the
  engine's score; NaN when not scored), `rss`, `aic` and `bic` (the OLS
  fit from the moments), `rank`, `entry` and `family`. Terms are names,
  positions or `ds.Term`s, in any order, the required ones included.
- **The sidecar** holds one row per entry of the kept list, in rank
  order: `entry`, `rank` (null for a variant), `family`, `k`, `terms`,
  `score`, `aic`, `bic` and `rss` (a non-finite number as null), but
  not the reference rows, which are `table()`'s. JSON Lines is one
  object a line in that key order, numbers in shortest round-trip form,
  UTF-8, each line ending in `\n`; Parquet holds the same columns. The
  sidecar is Parquet when pyarrow can be imported, and pyarrow is not a
  dependency of `dazsubset`.

## 11. Integration with `dazflow`

`dazsubset` stays a separate package that `dazflow` can call. It is not
merged into `dazflow`.

### 11.1 What `dazflow` does today

`dazflow` 0.1.0 was released on 2026-11-26. Its `build` step (its design
§7.4, D39) lists every set of 1 to `max_size` drivers (default 2)
without an excluded pair, and fits every set through statsmodels: OLS
with HAC errors first and ARIMAX(1,0,0) when OLS fails a check
(`build.py:629` to `636`). Signs, significance and VIF are checked after
fitting; nothing is pruned. `select` (§7.6) then refits every candidate
at each rolling origin and keeps the indistinguishable best with arch's
model confidence set.

That is right for tens of candidates. `explore` (§7.3) has already fixed
one lag and one chain per driver and dropped the drivers that fail
alone. With 30 kept drivers and `max_size: 4`, `build` would fit 31,930
sets, and `select` would refit each at about 40 origins: some 1.3
million statsmodels fits.

### 11.2 Why not inside `dazflow`

- `dazflow` is a pure-Python wheel; the kernel would bring native builds
  and per-platform wheels.
- `dazflow`'s design §1 has the statistics come from established
  packages, and `dazflow` add the workflow, records and documents. A fast
  subset search is one of those packages.
- `dazsubset` is useful without `dazflow`: in notebooks, for other
  teams, and through R bindings (Q8).

### 11.3 How they fit

| `dazsubset` | `dazflow` |
| --- | --- |
| Stage 1: every subset scored from moments; top families kept | Missing; added by this integration |
| Stage 2: refit and finalist diagnostics | `build`'s forms and checks |
| Ranking and robustness | `select`'s rolling-origin scores and confidence set |
| A `dazmodel` file for review | `build`'s and `select`'s tables and document |

1. **A search component in `build`.** A search is not one of `dazflow`'s
   component kinds (dazflow §6), so this needs a new protocol there, and
   `BuildConfig.search`, a `Literal` today (`build.py:127`), becomes a
   registry key. A plugin, or a `dazflow[search]` extra, then adds
   `search: dazsubset`. It screens the whole space and returns the top
   driver sets, default 50; `build` fits only those. The plugin converts
   at the boundary, so no `dazsubset` object crosses a step boundary.
2. **The screen differs from today's build.** A set whose OLS sign or
   significance fails can pass `build` with AR errors, so a screen that
   applies `expected_signs` by OLS drops sets `build` would keep. The
   plugin defaults to ranking only, with signs as an option whose loss is
   documented. Its trend terms depend on the set (`build.py:626` to
   `628`), so the screen needs fixed terms (§7.1) to fit the same design.
3. **Configuration maps onto rules.** `exclusions` become
   `at_most(1, of=[a, b])` rules.
4. **Joint lags (Q6).** `explore` picks each driver's lag alone.
   `dazsubset` could take lags 0 to `max_lag` per driver with
   `one_per_base` and choose them jointly. That is larger than what
   `explore` passes on: a candidate's id in `dazflow` is
   `<form>:<drivers>` (`build.py:630`) and `BuildResult.lags` holds one
   lag per driver, so two sets differing only in a lag would share an id.
5. **Select's evidence.** After a full-sample screen, `select`'s
   rolling-origin errors are computed on periods the screen already used
   and flatter the survivors. The plugin screens on the sample before
   `select`'s first origin, or the document states that selection
   preceded evaluation.
6. **Periodic reviews.** A challenge (§9) maps onto a `dazflow` run that
   starts from the production model: `build` takes `incumbent:` (a
   `dazmodel` file) and `search: near` with `max_changes`. Where the
   incumbent comes from (`previous:`, model versions) is Q9.

The chosen model leaves `dazflow` as a `dazmodel` file (dazmodel §10.3),
so `dazflow` needs `dazsubset` only for searching. Each of these is a
decision for `dazflow`'s design (Q5).

## 12. Python API sketch

One entry point runs the search; the result writes a `dazmodel` file and
converts to familiar types.

```python
import dazmodel as dm
import dazsubset as ds

space = ds.Candidates(target="default_rate", target_chain="logit, diff(lag=1)",
                      chains={"*": ["", "growth(lag=4)"]}, lags={"*": range(5)},
                      tags={"rates": ["policy_rate", "swap_10y"]},
                      signs={"unemployment": 1}, holdout=8)

res = ds.search(
    space, df,
    k=(1, 4),               # searched terms; fixed terms are extra
    rules=[ds.require("unemployment"), ds.one_per_base(), ds.max_abs_corr(0.8)],
    rank="ebic",            # or ds.ebic(gamma=0.5), "bic"
    top=50,                 # families kept, refitted and diagnosed
    variants=3,             # members kept per family
    method="exhaustive",    # what is searched: every subset the rules admit
    engine="numpy",         # how: "numpy" | "compiled" | ds.engine.numpy(...)
    seed=1,
)

res.table()                         # rank, terms, scores, flags, reference rows
res.by_size(3)                      # the list for one size
res.explain(["diff(unemployment, lag=1)[t]", "policy_rate[t-1]"])
res.attrition()                     # per rule and size
res[0].to_statsmodels().summary()   # the rank-1 finalist's refit
res.compare(res[0], res[1])         # side by side
res.save("default_rate_search.json", n=5)     # the file and its sidecar

ms = dm.load("default_rate_search.json")
ms = ms.select("default_rate-1", reviewer="pb", reason="signs as expected")
ms.default.save("default_rate_v1.json")        # extract the reviewed model
```

`res` is a sequence of finalists in rank order: `res[0]` has rank 1, and
`Finalist.rank` is the 1-based rank `dazmodel` writes. `res.to_modelset(n=5)`
returns the `dm.ModelSet` that `save` writes. A long search reports
progress through `progress=` (a callable, or `True` for a bar), and
Ctrl-C stops it at the next batch, leaving a result marked incomplete
that cannot be saved.

Settled 2026-12-17 (Stage 7), D33, where this section left the API open:

- **`ds.search(space, df, k, *, rules=None, rank=None, top=50,
  variants=3, engine="numpy", seed=0, allow_large=False, maxlags=None,
  progress=None)`** returns a `ds.SearchResult`. `rank=None` is the
  engine's own score step, EBIC with γ 0.5 for `"numpy"`; `"ebic"`,
  `"bic"`, `ds.ebic(gamma=)` and `ds.bic()` replace it; any other value
  is refused, and so is `rank` with an engine given its own score step,
  as §6.3's `ds.engine.numpy(fit_step=..., score_step=...)` is. `maxlags` is the
  refits' HAC lags (§10.1). The `ds.custom` rules reach the choice of
  engine, so `engine="compiled"` names one (§6.3); the search is
  replayable only when neither a step nor a rule is custom.
  Amended 2026-12-18: `engine=` keeps its name, the engine's steps are
  `ds.engine.numpy(enumerate_step=, ..., keep_step=)`, the rules'
  constructors take `value`, and the lower-level calls take `mom` (D41);
  an uncounted size needs `allow_large`, and a size without residual or a
  search with no subset is refused before the first batch (D42);
  `engine="compiled"` is a `NotImplementedError` (D44).
  Amended 2026-12-18 (D46): `method="exhaustive"`, keyword-only, after
  `progress`, the only value in 0.1 (any other is a `ValueError` naming
  it, checked before the frame is bound), recorded in `set.search` and
  hashed into the search id; the engine is `"numpy"`, the NumPy engine
  `ds.engine.numpy()` (class `NumpyEngine`), which was `"naive"`,
  `ds.engine.naive()` and `NaiveEngine`, with no alias.
- **The finalists** are the best members of the kept families (§8.2),
  refitted by `ds.finalists`; under a keep step without families, the
  first `top` of the list.
- **`ds.SearchResult`** is a read-only sequence of `ds.Finalist`:
  `res[i]`, slices as tuples, `len`. It has `id`, `fingerprint`,
  `inputs`, `complete`, `ranking` (the full kept list), `finalists`,
  `moments`, `sample`, `replayable`, `search` and `run` (`set.search`
  and `set.run`, §10.2).
- **`table()`** has one row per finalist, `rank`, `entry` (its position
  in the full list), `kind` (`"finalist"`), `family`, `k`, `terms`,
  `score`, `aic`, `bic`, `rss` and `also` (the terms of the other kept
  members of its family), then the reference rows, unranked (`kind`
  `"fixed"` and `"required"`, scored by their BIC when the score is BIC
  or EBIC, τ_0 being 1). The flags above are §8.2's diagnostics (0.2).
  `by_size(k)` is the full list of one size, a member that is not a
  finalist being a `"variant"`; `attrition()` is the counts as a frame
  indexed by `k`.
- **`compare(*finalists)`** has columns `(name, "estimate")` and
  `(name, "se")` for each model, and rows the union of their
  coefficients, then `n`, `rss`, `r2`, `aic`, `bic` and `score`.
- **`to_modelset(n=5)`** is the set `save(path, n=5)` writes, with the
  same set id, less `set.full_results`, which only `save` knows. `save`
  takes a path, since the sidecar goes beside it, and returns nothing.
- **`progress`** is called as `progress(done, total)` after each batch,
  with the subsets enumerated so far and the count made before the
  search (None when the enumerate step cannot count); `True` draws one
  line on stderr.
- **Ctrl-C.** In the main thread, the first SIGINT during the batches
  stops the search before its next batch, and a second ends the call
  with `KeyboardInterrupt`; a `KeyboardInterrupt` raised inside a batch,
  in any thread, stops it too. What the batches that ran kept is
  ranked and refitted, `complete` is False, and `save` and
  `to_modelset` raise `RuntimeError`. Reason: an incomplete list is no
  search the id describes, but its finalists are worth a look.

Lower-level pieces are public for other front ends:

```python
mom = ds.moments(space, df)                      # block moments and metadata
top = ds.engine.numpy()(mom, k=4, rules=rules, top=100)
fin = ds.finalists(mom, df, top.leaders(), rules=rules)   # refits (§10.1)
fin[0].to_dazmodel()                              # the rank-1 finalist as a model
```

Scoring is `dazmodel`'s (dazmodel §8, §9):

```python
m = dm.load("default_rate_v1.json").default
m.predict(scenarios)                      # mean and intervals, in levels
```

## 13. Architecture and performance targets

The data is read twice at most: once to build the moments, and once
more to refit the finalists. Everything in between works on matrices of
size p × p.

```mermaid
flowchart TD
    A["A pandas frame indexed by period"] --> B
    B["Candidates<br/>chains, lags, fixed terms; one common sample"] --> C
    C["Block moments<br/>once, plus folds from blocks"] --> D
    D["Search engine<br/>NumPy or compiled; rules and pivot prune"] --> E
    E["Stage 1 ranking<br/>EBIC by default; top families kept"] --> F
    F["Stage 2 finalists<br/>statsmodels refit, HAC, diagnostics, holdout"] --> G
    G["dazmodel file, set.kind search<br/>finalists with the search, reviewed"] -->|"select, or extract"| H
    H["The production model<br/>scored by dazmodel"]
    B -. "raw rows, finalists only" .-> F
```

The search engine is the only compiled part. Candidate building,
ranking and diagnostics are Python on top of NumPy and statsmodels; the
file is written through `dazmodel`.

Package layout:

- `dazsubset` (Python): candidates, moments, rules, steps, search
  orchestration, refits and diagnostics, writing the file through
  `dazmodel`.
- `dazsubset._kernel` (compiled, inside the same wheel, 0.3):
  enumeration, Cholesky updates, pruning, family heaps, threads.
- `dazmodel` (a separate pure-Python package): the file and scoring.

Targets at the throughput of §6 (1 M subsets/s NumPy, 20 M subsets/s
compiled per core), before rules:

| Space | k | Subsets | NumPy, 1 core | Compiled, 1 core | Compiled, 8 cores |
| --- | --- | ---: | ---: | ---: | ---: |
| p = 100 | 3 | 161,700 | 0.2 s | < 0.1 s | < 0.1 s |
| p = 100 | 4 | 3,921,225 | 4 s | 0.2 s | < 0.1 s |
| p = 100 | 5 | 75,287,520 | 75 s | 4 s | 0.5 s |
| 26 series × 12 variants, `one_per_base` | 3 | 4.5e6 | 4.5 s | 0.2 s | < 0.1 s |
| 26 series × 12 variants, `one_per_base` | 4 | 3.1e8 | 5 min | 16 s | 2 s |
| 26 series × 12 variants, `one_per_base` | 5 | 1.6e10 | refused (§6.4) | 14 min | 1.7 min |

Rules other than `one_per_base` cut these numbers by a factor that
depends on the data. Memory is small: the moments for 312 candidates are
about 0.8 MB, plus one matrix per fold in use, formed from the rows
(§5.1). The search null multiplies the stage-1 cost by B (§8.3), so
`null_k` bounds it.

## 14. Alternatives and open questions

### 14.1 Alternatives considered

- **Lasso or elastic net only.** Fast and well supported, but it returns
  a path rather than a ranked shortlist, cannot express sign or
  one-per-base rules naturally, and its selections are unstable with
  correlated macro series. Kept as a comparison method (later), not as
  the engine.
- **Branch and bound (Furnival–Wilson).** Exact and fast when n > p + 1
  and G is non-singular. Rejected: with lagged and transformed
  candidates p exceeds n and G is singular, so the bound (the RSS of the
  largest superset) is 0 and nothing is pruned; `leaps` itself needs
  n > p. Reconsidered only with a bound that respects the size limit
  (D5).
- **Mixed-integer optimisation (Bertsimas et al.).** Exact with
  constraints, but needs a MIP solver and returns one optimum, not a
  top-N. A possible later backend through HiGHS for k above 10.
- **Extending `abess` or `mlxtend`.** `abess` has no top-N or rule
  hooks; `mlxtend` refits an estimator per subset and cannot use
  sufficient statistics. A new package is simpler than retrofitting
  either.
- **Merging into `dazflow`.** Rejected in §11.2.
- **Keeping the model format in this package.** The first draft did;
  dazmodel §14 explains why it moved.
- **Cut from the first draft:** statistics builders for DuckDB, Spark and
  Polars, a scikit-learn selector, a Numba tier, the revolving-door
  (Gray code) order, model-averaged coefficients, the hierarchy rule for
  interactions (no interactions are built, and `dazmodel` scores them
  later), and the one-standard-error rule (D20).

### 14.2 Open questions

Settled questions keep their numbers and point to their decision.

1. **Q1, name:** settled, D1.
2. **Q2, kernel language:** C99 with a C ABI, or Rust behind an
   `extern "C"` surface. Rust is preferred for safe parallelism and
   shared R bindings; C is simpler to vendor. Needed before 0.3.
3. **Q3, enumeration order:** settled, D18.
4. **Q4, default ranking:** settled, D12.
5. **Q5, the `dazflow` plugin:** a search registry in `dazflow`'s
   `build` with `dazsubset` as a plugin, or a built-in simple search
   first (§11.3). A decision for `dazflow`'s design, now that its 0.1.0
   is out.
6. **Q6, joint lags:** whether `dazflow`'s `explore` should hand over
   every lag up to `max_lag` and let the search choose, which changes
   `dazflow`'s candidate ids and its common sample (§11.3, item 4).
7. **Q7, the format's open points:** closed; `dazmodel`'s D3, D5 and D6
   are settled there.
8. **Q8, R front end:** an R package on the same kernel, given the
   overlap with `leaps` and `MuMIn` users.
9. **Q9, reviews in `dazflow`:** whether a challenge is a `build`
   setting (§11.3, item 6) or its own step, and where the incumbent is
   read from.
10. **Q10, the incumbent's margin:** settled, D13.
11. **Q11, a custom fit in the output:** settled, D21.
12. **Q12, EBIC's γ:** settled, D24. γ defaults to 0.5. Chen and Chen
    (2008, Theorem 1) prove EBIC consistent for p = O(n^κ) when
    γ > 1 − 1/(2κ), with independent Gaussian errors and a fixed true
    model. Their §5 offers γ = 1 − log n/(2 log p), 0.62 for p = 312 and
    n = 80. The default does not use it: the result is asymptotic, the
    plug-in moves with the number of declared variants, and from 0.5 to
    0.62 the penalty per term rises by 0.9 to 1.4, less than the tie
    tolerance. With persistent series no γ protects: for ρ = 0.9,
    n = 80 and 312 lagged candidates, the best noise term beat the
    constant-only model in every draw at γ = 1 (simulated 2026-12-17).
    The null-calibrated margin (§8.3) answers that.
13. **Q13, the reviewer's document:** (a) tables only (`res.table()`,
    `res.diagnostics()`, `res.attrition()`), which `dazflow` renders;
    (b) `res.report(path)` writing one self-contained HTML or Markdown
    page: each finalist's equation, coefficients with HAC errors, effect
    sizes, the rules it passed, its diagnostics, actual against fitted,
    its family's alternatives and its scenario paths; the search's
    candidates, rules, attrition and null. Recommendation: (a) in 0.1,
    (b) in 0.2, since a reviewer working alone in a notebook is §11.2's
    stated audience.
14. **Q14, several targets:** PD by portfolio shares its candidates, so
    G is the same and only c and s change per target. (a) One search per
    target, the caller loops; (b) `ds.search(space, df, targets=[...])`
    sharing G and returning one file per target. Recommendation: (a) in
    0.1, with the moments built so that (b) only adds columns; the common
    sample must then be common to the targets too.
15. **Q15, AR errors:** (b) stage 2 refits a finalist that fails
    Ljung–Box with AR(1) errors (statsmodels) and writes `errors` once
    `dazmodel` scores them; ranks stay OLS. (c) Rank under AR(1) errors
    exactly: for a fixed ρ, GLS is OLS on quasi-differences, whose
    moments are `G₀₀ − ρ(G₀₁ + G₁₀) + ρ²G₁₁` with one more lag-1
    cross-moment matrix, so a grid of ρ costs a few searches.
    Recommendation: (b) with `dazmodel`'s AR errors, (c) kept as
    possible.
16. **Q16, spaces too large to enumerate:** settled toward greedy
    methods through `ds.search(method=)` (D47, 2026-12-18): `"forward"`,
    `"backward"` and `"seqrep"` (sequential replacement, as
    `leaps::regsubsets`), applying the same rules at every step and
    marking the result `"exhaustive": false`, beside the refusal of
    §6.4 for `method="exhaustive"`. Open for 0.2: what a greedy method's
    shortlist holds (the path, or the best per size and family it
    visited), and whether EBIC's τ_k still counts the class.
17. **Q17, proposals to `py-dazmodel`:** a public
    `dm.term_name(series, chain, lag)` so every producer spells terms
    alike (§7.1), and a public test of whether a target chain has a
    correction (dazmodel §8.4), both read privately until then (Stage 1,
    2026-12-17); two out-of-time fields for challenge sets, one-step
    errors on the model's scale and the level path (§9.1); and that
    `from_statsmodels` write `(C + Cᵀ)/2` of `cov_params()` itself, since
    any statsmodels sandwich covariance (HC0 to HC3, HAC) is symmetric
    only to rounding and can miss dazmodel §5.3's 1e-10; `dazsubset`
    symmetrises its own refits until then (D35, #29).

## 15. Decisions

Each decision has its date and, where it came from the review of
2026-12-17, the finding.

- **D1 (2026-12-16), name:** `dazsubset`, following the portfolio's
  `daz` Python packages (`dazapiz`, `dazdiff`, `dazflow`, `dazmodel`).
- **D2 (2026-12-17, R23), time series only** in 0.x, on a frame of
  consecutive periods (§4.2).
- **D3 (2026-12-17, R1), block moments:** cross-validation recentres
  each fold from per-block counts and sums (§5.4); downdating moments
  centred once fits the training rows about the wrong mean (a test RMSE
  of 0.4572 against the true 0.4673 in the review's experiment).
- **D4 (2026-12-17, R5), collinearity by pivot,** tolerance 1e-8, with
  `max_vif` pruning at the prefix (§5.3); engines agree to a stated
  tolerance, not bit for bit (§6).
- **D5 (2026-12-17, R4), no branch-and-bound engine** (§14.1).
- **D6 (2026-12-17, R2), the output:** finalists refitted by statsmodels
  OLS with HAC and `dazflow`'s lag rule, exported through
  `dm.from_statsmodels`, with the RSS checked against stage 1 (§10.1).
- **D7 (2026-12-17, R2), one target chain per search** (§7.1).
- **D8 (2026-12-17, R2), anchoring:** the adapter's default in 0.1.
- **D9 (2026-12-17, R7), one common sample and a holdout;** the fit
  written is the common-sample fit with the holdout excluded, and a
  longer refit is the explicit `ds.refit` (§5.2, §10.1).
- **D10 (2026-12-17, R8), families,** with `variants` per family
  (§8.1).
- **D11 (2026-12-17, R9), criteria** as §8.1 defines them: statsmodels'
  AIC and BIC, τ_k from the structural rules, K for AICc, `top`
  overall, reference rows.
- **D12 (2026-12-17, R9), ranking:** EBIC; CV a column on the shortlist;
  no one-standard-error rule. Settles Q4.
- **D13 (2026-12-17, R3, R10), nulls:** an AR sieve bootstrap by
  default, circular shifts as the option, no shuffle; the challenge null
  is the refitted incumbent and its margin the 95th percentile of the
  best neighbour's chance gain. Settles Q10.
- **D14 (2026-12-17, R13), signs** as −1, 0, 1 per series with a
  per-chain override; refused on a series that may enter twice (§7.1,
  §7.2).
- **D15 (2026-12-17, R17), names:** terms in `dazmodel`'s equation form,
  models `<target>-<rank>` (§7.1, §10.2).
- **D16 (2026-12-17, R19), `Candidates` holds no data;** data is passed
  once to `search` or `challenge` (§7.1).
- **D17 (2026-12-17, R14), audit trail:** search id, fingerprint,
  attrition counts, `explain`, the hashed sidecar, the rerun contract
  and `replay` (§10.3).
- **D18 (2026-12-17, R6), base-first enumeration** and the refusal of
  large spaces (§6.4). Settles Q3.
- **D19 (2026-12-17, R11), serial correlation and non-stationarity:**
  HAC and flags in 0.1 (Ljung–Box, ADF, KPSS), no lagged target, AR
  errors open (Q15).
- **D20 (2026-12-17, R19, R24), cuts** listed in §14.1.
- **D21 (2026-12-17), custom steps** for the naive engine (§6.3); they
  change the shortlist, not the refit or the file. Settles Q11.
- **D22 (2026-12-17, R10), challenge statistics:** new periods from
  `fit.sample.end`, three fits, two out-of-time scales, the Hausman form
  for coefficient changes, the refit's nonrobust covariance for the
  predictive Chow test (§9.1).
- **D23 (2026-12-17, R23), packaging:** Python 3.12 or later, as the
  sibling packages; statsmodels and pandas are hard dependencies; the
  kernel ships inside the wheel, and the naive engine works without it.
- **D24 (2026-12-17, Q12), EBIC's γ:** 0.5, fixed and settable, not a
  plug-in from p and n; γ, n and τ_k are recorded in the file. Chen and
  Chen's bound is asymptotic and assumes independent errors, and the
  plug-in would move with the declared variants (§8.1, §14.2).
- **D25 (2026-12-17, Stage 2), precision of fits from moments:** held to
  statsmodels at 1e-10 where κ ≤ 1e4 and at 10 κ ε above it, values near
  zero on their natural scale (§5.1, "Precision"). The normal equations
  are accurate to κ ε by construction, so a flat elementwise 1e-10 would
  fail on correct fits of correlated lags.
  Amended 2026-12-17 (#23): statsmodels is handed the target less its
  mean, since on a raw target far from zero its own coefficients miss
  the bound the moment fit meets (§5.1, "Precision").
- **D26 (2026-12-17, Stage 2), no einsum over an empty axis:** a sum
  over no term (no fixed term, the empty subset, the first step of a
  triangular sweep) is written as 0, never left to `np.einsum`. NumPy
  2.5.5's einsum can read an element of an operand along a contracted
  axis of length 0, and an empty array's buffer is uninitialised memory:
  on the full profile's Windows legs that memory held a NaN, and the
  intercept of a fold's fit with no fixed term came out NaN now and then.
  An empty operand backed by NaN reproduces it on every platform; the
  tests back every empty operand so, and fail a call that sums over an
  axis of length 0 (§5.3).
- **D27 (2026-12-17, Stage 3), the engine's protocol:** a keep step is a
  `ds.steps.Keep` that hands back `kept()` and picks its `shortlist`
  from the rescored list; one rescoring routine refits and rescores the
  kept subsets in lexicographic order; a tie is `b − a ≤ 1e-10 |a|` from
  the group's best score, then size and lexicographic index; the batch
  size is the engine's and is not recorded with the steps (§6.3, §6.4,
  "Settled"). A function cannot hand back what it kept, and an order
  that depended on the batching would break the search id (§10.3).
- **D28 (2026-12-17, Stage 4), max_abs_corr metric:** the partial
  correlation of two candidates given the constant and the fixed terms,
  `G_ij / √(G_ii G_jj)`, recorded as `"given": "fixed"`; the estimates
  see only the variation the fixed terms leave, so a shared trend or
  dummy is not duplication, and the rule then agrees with `max_vif`'s
  pivot; the plain table is reported, not enforced (§5.3, §7.2).
  Evidence (n = 80): two trending terms with independent cycles, trend
  fixed: plain +0.889, partial −0.056. Shared cycle, opposite trends:
  plain −0.785, partial +0.999 (G / n gave 0.107: not a correlation).
  Near duplicates: plain +0.999, partial +0.985. Both near the trend:
  plain 1.000, partial 0.030, caught by `max_vif` or the pivot instead.
- **D29 (2026-12-17, Stage 4), the rules' protocol:** the engine always
  applies the rules, a custom filter step after them; rejections are
  counted in a fixed order (`max_abs_corr`, custom rules, collinear,
  `max_vif`, signs, the filter step); required terms are added to every
  row and not counted in k; thresholds pass at equality; a sign is
  refused exactly where its series can enter one model twice (§6.3,
  §6.4, §7.2, "Settled"). A filter that replaced the rules, or an order
  that followed the list, would make the same rules count differently.
- **D30 (2026-12-17, Stage 5), criteria and families:** the engine takes
  `variants=` beside `top=`, both reaching the keep step through the
  context, and `ds.steps.Families(top=None, variants=None)` reads them
  unless given its own; BIC and EBIC are statsmodels' numbers on the
  caller's scale, K counting the required terms, a size with K ≥ n
  refused; the ranking carries AIC, BIC, the family, n, τ_k and the
  reference rows (a `"required"` row only for required terms); a family
  is a model's set of series at any size, held exactly; keep steps hold
  the ties past their margin (§6.3, §8.1, "Settled"). The table's
  `Families(top, variants)` and Stage 3's call argument then agree, and
  a margin by exact score lost the first of a tie group of models that
  span the same columns.
- **D31 (2026-12-17, Stage 6), the finalists' refit:**
  `ds.finalists(mom, df, ranking, rules=, maxlags=)` gives `ds.Finalist`s
  with `to_statsmodels()` and `to_dazmodel()`; statsmodels fits the raw
  target, not the centred one (#23); the RSS check is against the OLS
  fit from the moments whatever the fit step, passes at equality and
  fails with `ds.RefitError`; `expected_sign` is written for each
  candidate series, `fit.score` holds the stage-1 score and `producer`
  and `inference` are `dazsubset`'s (§10.1, "Settled"). The written model
  must be the fit of the column `from_statsmodels` checks against the
  frame, and a custom fit's RSS is not the model the file holds.
- **D32 (2026-12-17, Stage 7), `exclude` and the sample:** `ds.search`
  binds the declaration on the frame as given, so `exclude` does not
  drop a series before binding (§5.2, §7.2, "Settled"). One sample per
  declaration and frame lets searches that differ in their rules
  compare, and `explain` fit and name an excluded model; dropping the
  column gives the periods back.
- **D33 (2026-12-17, Stage 7), `ds.search` and its result:** the
  signature, with `rank=None` as the engine's own score step, `rank`
  refused beside an engine's own score step, and `maxlags=`; a read-only
  sequence of finalists with `table`, `by_size`, `attrition`,
  `explain`, `compare`, `to_modelset` and `save`; progress after each
  batch; Ctrl-C at the next batch, leaving a result that is not written
  (§12, "Settled"). §6.3's engine with its own score takes no `rank`,
  and one search has one ranking to record.
- **D34 (2026-12-17, Stage 7), the file and its audit trail:**
  `set.search` holds the hashed inputs as `inputs`, `tol` and `maxlags`
  added to §10.3's list, with n, τ_k, the counts and the sidecar's
  format, rows and SHA-256; `set.run` holds the versions and the
  timing; `tie_group` is the rank in 0.1; the sidecar is JSON Lines, or
  Parquet when the optional pyarrow is installed (§10.2, §10.3,
  "Settled"). Both added inputs change the file, and anyone can
  recompute the id from `set.search.inputs` alone.
- **D35 (2026-12-17, #29), the refit's covariance is symmetrised:**
  statsmodels' `cov_params_default` is replaced by `(C + Cᵀ)/2` right
  after the HAC fit, for every finalist, so the file and
  `to_statsmodels()` hold one matrix that differs from statsmodels' by
  rounding only, at most `|C − Cᵀ|/2`, with the diagonal unchanged
  (§10.1, "Settled"). The HAC sandwich is symmetric only to rounding,
  which for a coefficient nearly collinear with another exceeded
  `dazmodel`'s 1e-10 (dazmodel §5.3) and failed about one search in 300;
  `from_statsmodels` offers no route after the fit, and the adapter
  doing it is proposed under Q17.
- **D36 (2026-12-17, #28), the RSS check allows the moments' rounding:**
  the refit's RSS must equal the stage-1 RSS to
  `max(1e-8 RSS_1, 1e-13 TSS (1 + ‖b‖₁)²)`, TSS being `n s_y²`, the
  target's total sum of squares on the sample, and `b` the fit's fixed
  and searched coefficients standardised, `coef_j s_j / s_y`
  (`_refit.rounding_scale`); at equality too, and `ds.RefitError`
  otherwise (§10.1). The RSS from the moments is a quadratic form,
  `[1, −b]ᵀ M [1, −b] s_y²`, in standardised moments whose entries are
  rounded on the scale of n, so its error is about
  `ε TSS (1 + ‖b‖₁)²` whatever its own size, the natural scale of D25.
  A relative 1e-8 failed on rounding alone where that exceeds 1e-8 RSS:
  R² above about 1 − 1e-7 (#28; every draw at 1 − R² = 1e-10), and
  nearly collinear subsets whose coefficients offset, at any R² (2.6e-8
  at R² = 0.74, pivot 2e-7, ‖b‖₁ = 3e4). Against the exact RSS of the
  same floats in rational arithmetic (`tests/test_refit.py`) the moments
  are the side that errs, statsmodels' RSS from the rows being closer.
  In 13,452 fits (1 − R² from 1e-2 to 1e-10, targets at 0 and 7,000
  standard deviations, pivots down to 2e-8), the relative 1e-8 failed
  1,057; their difference was at most 1.7 ε TSS (1 + ‖b‖₁)², and the
  amended check failed none. 1e-13 is 450 ε. The relative 1e-8 still governs every fit whose RSS
  is above `1e-5 TSS (1 + ‖b‖₁)²`; below it a fault that changes the
  RSS by less than the allowance (a sample a row short at
  1 − R² < 1e-10) passes, which no check on an RSS known only to that
  rounding can catch, and shows on every other search.
- **D37 (2026-12-18, #41, #43), constant up to rounding:** a column of
  `[F, X, y]` is constant on the sample when its standard deviation
  (divisor n) is at most `CONSTANT = 2^16 ε`, about 1.5e-11, of its
  largest absolute value there (`_space.constant`): a candidate so is
  set to exactly zero and refused in every subset by the pivot test, as
  an exactly constant one was; a fixed term so is refused by name; a
  target so is refused by `bind` with `ds.CandidatesError` when the
  sample has two periods or more (§5.1). The differences of `5 + 0.1 t`
  have a spread of 5e-16 that standardisation turned into unit
  variance, so the term was scored and its refit failed; `3 + 1e-13 t`
  spreads over 1,700 ε, and the differences of a level near 1e4 over
  about 45,000 ε. 2^16 ε leaves a column 16 bits of resolution, far
  finer than any series measured; a constant target ran the whole search
  and then failed the export on a score of −∞.
- **D38 (2026-12-18, #47), the values a custom step or rule is bound
  to:** its record adds `state`, the SHA-256 of `dm.canonical` of the
  values it is bound to, when there are any: a `functools.partial`'s
  `args` and `keywords` (named and hashed after the function it wraps),
  a function's closure cells by name, its defaults and keyword defaults;
  NumPy values as their values, an array with its dtype and shape, a
  callable by its name, source hash and own state, an object with
  `to_dict()` by its class and that dict. A bound value that is not
  JSON data is refused before the search (a `ValueError` for a step, a
  `ds.RuleError` for a rule), and `rule_from_dict` refuses a record
  whose state the imported function does not have (§6.3, §7.2). Two
  partials of one function, or two closures of one factory, recorded
  one name and one source hash, so different filters shared a search id
  and a set id, against D17; a record without bound values is as
  before, so no id of a plain function moves. A callable object's own
  attributes are recorded only through its `to_dict()`, as before.
- **D39 (2026-12-18, #39, #40), the sidecar's name and the save:** the
  sidecar of `x.json` is `x.json.results.<format>`, the file's whole name,
  not its stem; `save` writes the sidecar and the file to temporary files
  beside them, flushed to disk, then moves the sidecar into place (the
  earlier one kept aside) and the file after it, putting the earlier
  sidecar back if the file cannot be moved, and refuses a path that is a
  directory before writing anything (§10.3). `x.json` and `x.dazmodel`
  shared `x.results.parquet`, so the second save replaced the first
  file's results unnoticed; and a save that failed at the file (a
  read-only file, a directory, Ctrl-C) left a sidecar whose hash its
  file did not record. `os.replace` is atomic on one file system, so a
  reader sees the earlier file or the new one, whole; the two moves are
  not one, and a crash between them leaves the new sidecar beside the
  earlier file, which its hash then shows.
- **D40 (2026-12-18, #42), a family leader whose refit fails:**
  `dm.from_statsmodels`' parity check failing on the fitted values alone
  (the columns rebuilt from the frame) is a `ds.RefitError` with the
  terms, as a failed RSS check is; `ds.finalists` raises the first, but
  `ds.search` goes on: such a leader is not a finalist, its error is in
  `res.refit_errors` (rank order), with a `RuntimeWarning` naming the
  terms; the finalists are ranked 1, 2, ... among the rest; `table` and
  `by_size` show it as `"refit failed"`, `explain` gives that status
  with the error, and `set.search.refit_failed` lists the terms, written
  only when there are any, so no other file changes. A failed RSS check
  whose raw design has a condition number above `RSS_TOL / ε` (about
  4.5e7) says to centre or rescale the series instead of "please report
  it" (§10.1, amending D31 and D33). The refit fits the raw columns (D31,
  D36): a column far from zero for its spread (`z + 1e6` on
  `brute.generate`'s seed 3) is well conditioned standardised, so the
  moments score it right, but not raw, and from 1e6 the parity check,
  from 1e8 statsmodels' pinv, failed after the whole search and lost
  the result. A check before the search cannot know which fitted
  coefficients the parity check will meet, and a family without a
  finalist is the honest answer; the next member is not promoted, since
  it was not the family's best.

- **D41 (2026-12-18, #61), the public parameters are renamed before
  0.1.0:** `ds.engine.naive` takes `enumerate_step=`, `filter_step=`,
  `fit_step=`, `score_step=` and `keep_step=`, the step's kind and
  `_step`, one scheme for the five; `ds.at_least`, `ds.at_most`,
  `ds.max_abs_corr` and `ds.max_vif` take `value`, the key their
  `to_dict()` writes; `ds.sign(series, value)`; `NaiveEngine.__call__`,
  `ds.finalists` and `ds.rules.ruleset` take `mom`, the spelling of §12.
  `ds.search`'s `engine=` stays: it is keyword-only, shadows no name in
  its scope, and is the word every page of the design and the guide uses
  (§12). Amended 2026-12-18 (D46): `engine=` now names the
  implementation (`"numpy"`, `"compiled"` in 0.3), beside `method=`,
  which names what is searched. No shim: nothing is released. The serialised forms do not
  change (`set.search.steps` records each step by its kind, a rule by
  its `to_dict()`), so no search id or set id moves. `enumerate` and
  `filter` shadowed builtins, `sign` its own function, and `m`, `r`, `v`
  differed from the records; renaming after 0.1.0 would need a
  deprecation.
- **D42 (2026-12-18, #52), what the engine checks before the first
  batch:** a size the enumerate step cannot count (no `count(ctx)`) is
  refused unless `allow_large`, as a count above `LIMIT` is; every
  size's K = terms (required ones included) + 1 + f must be below n,
  whatever the score step; and a search of which the structural rules
  admit no subset at any size (k above the terms left to choose from, a
  quota or `exclude` that empties it) is a `ValueError` naming the sizes
  and the terms left. A range with some empty sizes runs, their
  attrition `admitted` 0. Reason: an uncounted step escaped the limit; a
  size without residual failed after the smaller sizes had run, or, with
  the RSS score, at the refit after the whole search; and an empty
  search returned 0 finalists, which `save` then refused. Refusing, not
  warning, since warnings are errors in this package's tests and in
  many users' too, and an empty search is no result.
- **D43 (2026-12-18, #55), one term's VIF:** the VIF of a model's only
  term, with no fixed terms, is exactly 1, as `1/(1 − R²)` on the
  constant alone is; `n (G_SS⁻¹)_jj` gave it to rounding either side, so
  `max_vif(1)` rejected some one-term models against "a VIF equal to
  `value` passes" (§7.2). With fixed or required terms the VIF is
  computed as before.
- **D44 (2026-12-18, #63), the compiled engine in 0.1:**
  `engine="compiled"` is a `NotImplementedError`, so a caller can tell
  "not yet" from a malformed engine's `ValueError`; with a custom step or
  rule it stays a `ValueError` naming it, since custom steps never run
  in the compiled engine (§6.3).
- **D45 (2026-12-18, #54), read-only results:** a `BoundCandidates`
  (`Moments.bound`) refuses setting or deleting an attribute, its
  columns being copies already; `Finalist.to_statsmodels()` returns a
  deep copy on each call. Reason: assigning `mom.bound.terms` corrupted
  every later fit and refit, and changing the returned statsmodels
  results changed what `compare()` showed later.
- **D46 (2026-12-18, #61), the method and the engine are named apart:**
  `ds.search` takes `method="exhaustive"` (keyword-only, the only value
  in 0.1, anything else a `ValueError`), recorded in `set.search` and in
  the `dazsubset.search/1` inputs, so every search id moved once before
  0.1.0; the naive engine is the NumPy engine: `ds.engine.numpy()`,
  `NumpyEngine`, `engine="numpy"` and `set.run.engine: "numpy"`, with no
  alias for `naive`. `engine=` keeps its name (D41, amended). Reason:
  the method is what is searched — exhaustive; the engine is how it is
  computed — NumPy now, compiled in 0.3.

- **D47 (2026-12-18), `leaps` coverage for 0.2:** Mallows' Cp and
  adjusted R² join the criteria (§8.1) and greedy methods `forward`,
  `backward` and `seqrep` join `method=` (Q16), all for 0.2. Reason:
  `leaps::regsubsets` users expect them, both scores come from the same
  moments at no extra cost, and a greedy method is the labelled answer
  for spaces too large to enumerate; branch and bound stays rejected (D5).
## 16. Roadmap

The order of work, with exit criteria and CI tiers, is in
[roadmap.md](roadmap.md); what each version holds is §4.1.
