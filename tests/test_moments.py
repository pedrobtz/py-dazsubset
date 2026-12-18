"""Moments and the fits that come from them (design §5.1, §5.4 fold moments only).

Oracles: statsmodels OLS of the target on a constant, the fixed terms and a subset's
columns, fitted on the bound declaration's own columns with the target less its mean
(`Oracle`), on the sample's rows or a fold's training rows alone; the standardised
rows computed with pandas, and the least-squares residuals on the fixed terms for G,
c and s; the sum of the blocks' moments for a union; the same space with a candidate
rescaled and shifted, exactly in floating point (equivalent inputs, `affine`).

Fits from moments solve the normal equations, so their coefficients are accurate to
about κ ε, κ the condition number of the correlation matrix of the fixed and
candidate terms (design §5.1, "Precision"). The 1e-10 comparisons draw spaces with
κ ≤ 1e4; `test_ill_conditioned_fits_agree_to_ten_kappa_epsilon` covers the rest. A
value near zero is compared on its natural scale (`close`): a coefficient on the
scale of a one-standard-deviation effect, since statsmodels' own relative error on a
coefficient near zero is larger than 1e-10; a covariance on the scale of the two
standard errors; the intercept on the scale of the terms it sums (`scale_of_alpha`).
"""

from __future__ import annotations

import dataclasses
import itertools
from fractions import Fraction

import brute
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from frames import frame, trend
from hypothesis import assume, example, given
from hypothesis import strategies as st
from spaces import KAPPA, frame_of, generated, kappa, space_of

import dazsubset as ds

TOL = 1e-10
EPS = np.finfo(float).eps

# --- helpers ------------------------------------------------------------------------------


def subsets(p: int, sizes) -> list[np.ndarray]:
    """For each size, every subset of `range(p)` as a (B, k) array, lexicographic."""
    out = []
    for k in sizes:
        combos = list(itertools.combinations(range(p), k))
        out.append(np.array(combos, dtype=int).reshape(len(combos), k))
    return out


def close(actual, desired, scale, tol: float, what: str) -> None:
    """|actual - desired| <= tol (|desired| + scale), elementwise."""
    actual, desired = np.asarray(actual, float), np.asarray(desired, float)
    bound = tol * (np.abs(desired) + np.asarray(scale, float))
    err = np.abs(actual - desired)
    assert actual.shape == desired.shape, f"{what}: shape {actual.shape} != {desired.shape}"
    assert np.all(err <= bound), (
        f"{what}: {actual} != {desired}, worst {np.max(err / bound):.3g} x tol"
    )


def scale_of_alpha(y, F, X, gamma, beta) -> float:
    """The scale an intercept is compared on: the terms it is the sum of.

    alpha = mean(y) - gamma . mean(F) - beta . mean(X), so it carries each
    coefficient's error times its column's mean; a coefficient's error is bounded on
    the scale of a one-standard-deviation effect (`close`), so that scale times the
    mean enters too. A column whose mean is many standard deviations from zero makes
    the intercept imprecise in any route, statsmodels' included.
    """
    sd_y = y.std()
    return float(
        abs(y.mean())
        + sd_y
        + np.sum((np.abs(gamma) + sd_y / F.std(axis=0)) * np.abs(F.mean(axis=0)))
        + np.sum((np.abs(beta) + sd_y / X.std(axis=0)) * np.abs(X.mean(axis=0)))
    )


class Oracle:
    """statsmodels OLS on the bound columns, on the sample or on some of its rows.

    `fit(subset)` regresses the target on a constant, the fixed terms and the subset's
    columns; `check(fit, res)` asserts that a fit from moments equals it.

    statsmodels is given the target less its mean on those rows, and the mean is added
    back to its intercept: a shift of the target changes no other estimate. On the raw
    target, its coefficients' error on their natural scale grows with the target's
    distance from zero in standard deviations: 1.4e-10 for a target 7,100 standard
    deviations from zero, where the fit from moments, which standardises the target,
    erred by 2 ε (#23, design §5.1, "Precision").

    The fixed terms and the candidates are standardised on those rows too (less
    their mean, over their standard deviation), and the estimates mapped back:
    a coefficient over its column's standard deviation, a covariance over the two,
    the intercept rebuilt from the means. That changes the problem statsmodels solves
    by no more than a rounding per column, and makes its accuracy depend on κ, as the
    tolerance does, not on the raw columns' scales. Fitted raw, a column 2.1e5
    standard deviations from zero and spreads a factor 1e4 apart gave a covariance
    off by 1.2e-10 of its two standard errors and a fixed coefficient off by 1.4e-10
    of a one-standard-deviation effect, where the fit from moments matched exact
    rational arithmetic to 1e-15 (#69).
    """

    def __init__(self, bound: ds.BoundCandidates, rows=None):
        rows = slice(None) if rows is None else rows
        self.bound = bound
        self.y = bound.y.to_numpy()[rows]
        self.F = bound.F.to_numpy()[rows]
        self.X = bound.X.to_numpy()[rows]
        self.n = len(self.y)
        self.shift = float(self.y.mean())

    def _columns(self, subset):
        """The fixed terms and the subset's columns, with their means and deviations."""
        Z = np.column_stack([self.F, self.X[:, list(subset)]])
        return Z, Z.mean(axis=0), Z.std(axis=0)

    def fit(self, subset):
        Z, mean, sd = self._columns(subset)
        Z = np.column_stack([np.ones(self.n), (Z - mean) / sd])
        return sm.OLS(self.y - self.shift, Z).fit()

    def check(self, fit: ds.SubsetFit, res, tol: float = TOL) -> None:
        subset, f = list(fit.subset), self.F.shape[1]
        X, F, y = self.X[:, subset], self.F, self.y
        _, mean, sd = self._columns(subset)
        slopes = np.asarray(res.params)[1:] / sd
        cov = np.asarray(res.cov_params())[1:, 1:] / np.outer(sd, sd)
        gamma, beta = slopes[:f], slopes[f:]
        alpha = float(np.asarray(res.params)[0]) + self.shift - float(np.sum(slopes * mean))
        assert fit.ok
        assert fit.terms == tuple(self.bound.terms[j].name for j in subset)
        assert fit.n == int(res.nobs) == self.n
        assert fit.df_resid == int(res.df_resid)
        close(fit.beta, beta, y.std() / X.std(axis=0), tol, "beta")
        close(fit.gamma, gamma, y.std() / F.std(axis=0), tol, "gamma")
        close(fit.alpha, alpha, scale_of_alpha(y, F, X, gamma, beta), tol, "alpha")
        close(fit.rss, res.ssr, 0.0, tol, "rss")
        close(fit.sigma2, res.scale, 0.0, tol, "sigma2")
        cov = cov[f:, f:]
        sd_beta = np.sqrt(np.diag(cov))
        close(fit.cov, cov, np.outer(sd_beta, sd_beta), tol, "cov")

    def assert_equal(self, fit: ds.SubsetFit, tol: float = TOL) -> None:
        self.check(fit, self.fit(fit.subset), tol)


def test_close_fails_beyond_its_tolerance():
    # The helper every comparison here goes through: a wrong one would pass anything.
    close([1.0 + 0.9e-10], [1.0], 0.0, TOL, "x")
    with pytest.raises(AssertionError):
        close([1.0 + 1.1e-10], [1.0], 0.0, TOL, "x")
    with pytest.raises(AssertionError):
        close([2e-10], [0.0], 1.0, TOL, "x")
    with pytest.raises(AssertionError):
        close([1.0, 2.0], [1.0], 0.0, TOL, "x")


def test_the_oracle_fails_a_fit_off_by_more_than_its_tolerance():
    # #69 moved the oracle to standardised columns; a fit off by twice the tolerance,
    # on each estimate's natural scale, must still fail it, and the fit itself pass.
    mom = generated(5, n=40, p=3, f=1)
    oracle = Oracle(mom.bound)
    fit = mom.fit([0, 2])
    oracle.assert_equal(fit)
    y, F, X = oracle.y, oracle.F, oracle.X[:, [0, 2]]
    sd_beta = np.sqrt(np.diag(fit.cov))
    off = 2 * TOL
    beta = fit.beta + np.array([off * (abs(fit.beta[0]) + y.std() / X[:, 0].std()), 0.0])
    gamma = fit.gamma + off * (np.abs(fit.gamma) + y.std() / F.std(axis=0))
    cov = fit.cov.copy()
    cov[0, 1] = cov[1, 0] = cov[0, 1] + off * (abs(cov[0, 1]) + sd_beta[0] * sd_beta[1])
    scale = scale_of_alpha(y, F, X, fit.gamma, fit.beta)
    for what, wrong in [
        ("beta", {"beta": beta}),
        ("gamma", {"gamma": gamma}),
        ("cov", {"cov": cov}),
        ("alpha", {"alpha": fit.alpha + off * (abs(fit.alpha) + scale)}),
        ("rss", {"rss": fit.rss * (1 + off)}),
    ]:
        with pytest.raises(AssertionError, match=what):
            oracle.assert_equal(dataclasses.replace(fit, **wrong))


# --- rows, blocks and unions --------------------------------------------------------------


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(8, 40),
    p=st.integers(1, 4),
    f=st.integers(0, 2),
    data=st.data(),
)
def test_union_moments_equal_those_of_its_rows(seed, n, p, f, data):
    mom = generated(seed, n, p, f)
    bound = mom.bound
    columns = pd.concat([bound.F, bound.X, bound.y], axis=1)
    rows = np.column_stack(
        [np.ones(n), ((columns - columns.mean()) / columns.std(ddof=0)).to_numpy()]
    )
    union = sorted(data.draw(st.sets(st.integers(0, n - 1), min_size=1)))

    np.testing.assert_allclose(mom.rows, rows, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mom.shift, columns.mean().to_numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mom.scale, columns.std(ddof=0).to_numpy(), rtol=1e-12)
    for b in union:
        np.testing.assert_allclose(mom.block(b), np.outer(rows[b], rows[b]), rtol=1e-12, atol=1e-12)
    blocks = sum(mom.block(b) for b in union)
    np.testing.assert_allclose(mom.union(union), blocks, rtol=1e-12, atol=1e-12 * n)
    np.testing.assert_allclose(mom.union(union), rows[union].T @ rows[union], atol=1e-11 * n)
    np.testing.assert_array_equal(mom.M, mom.union(range(n)))
    if len(union) >= f + 3:  # enough rows to partial out the fixed terms
        np.testing.assert_array_equal(mom.restrict(union).M, mom.union(union))
    assert mom.M[0, 0] == n
    assert mom.n == n
    np.testing.assert_array_equal(mom.blocks, np.arange(n))


@pytest.mark.parametrize("f", [0, 2])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(10, 40), p=st.integers(1, 4), data=st.data())
def test_g_c_s_are_cross_products_of_the_residuals_on_the_fixed_terms(f, seed, n, p, data):
    # Design §5.1: G, c and s are the centred statistics with the fixed terms partialled
    # out by the Schur complement, which is Frisch-Waugh: the cross-products of the
    # standardised columns' residuals on a constant and the fixed terms, on the rows used.
    mom = generated(seed, n, p, f)
    union = sorted(data.draw(st.sets(st.integers(0, n - 1), min_size=f + 3)))
    for m, rows in [(mom, np.arange(n)), (mom.restrict(union), np.array(union))]:
        Z = mom.rows[rows]
        A = Z[:, : 1 + f]
        resid = Z[:, 1 + f :] - A @ np.linalg.lstsq(A, Z[:, 1 + f :], rcond=None)[0]
        RX, Ry = resid[:, :p], resid[:, p]
        scale = len(rows)
        np.testing.assert_allclose(m.G, RX.T @ RX, rtol=1e-10, atol=1e-10 * scale)
        np.testing.assert_allclose(m.c, RX.T @ Ry, rtol=1e-10, atol=1e-10 * scale)
        assert m.s == pytest.approx(Ry @ Ry, rel=1e-10, abs=1e-10 * scale)
        assert m.n == len(rows)


# --- fits on the sample -------------------------------------------------------------------


@pytest.mark.parametrize("f", [0, 1, 2])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(15, 60), p=st.integers(1, 5))
def test_every_subset_fit_equals_statsmodels(f, seed, n, p):
    mom = generated(seed, n, p, f)
    assume(kappa(mom.bound) <= KAPPA)
    oracle = Oracle(mom.bound)

    for idx in subsets(p, range(min(p, 4) + 1)):
        fits = mom.fit_batch(idx)
        assert len(fits) == len(idx)
        np.testing.assert_array_equal(fits.idx, idx)
        assert fits.ok.all()
        for i in range(len(idx)):
            oracle.assert_equal(fits[i])


@given(
    seed=st.integers(0, 2**16),
    target_chain=st.sampled_from(["", "diff(lag=1)", "logit, diff(lag=1)"]),
    holdout=st.integers(0, 4),
)
# #23: a target 7,100 standard deviations from zero, which statsmodels fits on its raw
# scale: its trend coefficient erred by 1.4e-10 of a one-standard-deviation effect.
@example(seed=1165, target_chain="", holdout=0)
# #69: a[t] 2.1e5 standard deviations from zero, which statsmodels fitted raw: its
# covariance of (a[t], diff(b, lag=1)[t-2]) erred by 1.18 times the tolerance, and with
# no holdout the dummy's coefficient by 1.17 times.
@example(seed=3681, target_chain="", holdout=1)
@example(seed=3681, target_chain="", holdout=0)
def test_fits_on_chains_lags_and_a_trend_equal_statsmodels(seed, target_chain, holdout):
    # The columns of a real binding: chains, lags, a fixed dummy and a trend. Lags of a
    # persistent series are correlated, so each subset's tolerance is the larger of 1e-10
    # and the 10 κ ε of design §5.1 ("Precision").
    df = frame(seed, ["y", "a", "b", "dummy"], n=40)
    df["dummy"] = (np.arange(len(df)) % 5 == 2).astype(float)
    space = ds.Candidates(
        "y",
        target_chain=target_chain,
        chains={"a": ["", "growth(lag=4)"], "*": ["diff(lag=1)"]},
        lags={"*": [0, 2]},
        fixed=["dummy", ds.trend(start="2001Q1")],
        holdout=holdout,
    )
    mom = ds.moments(space, df)
    bound = mom.bound
    oracle = Oracle(bound)
    np.testing.assert_array_equal(
        bound.F[ds.trend(start="2001Q1").name], trend(bound.sample.periods, "2001Q1")
    )
    assert mom.p == 6
    for idx in subsets(mom.p, range(4)):
        fits = mom.fit_batch(idx)
        assert fits.ok.all()
        for i, subset in enumerate(idx):
            A = np.column_stack([oracle.F, oracle.X[:, subset]])
            A = (A - A.mean(axis=0)) / A.std(axis=0)
            oracle.assert_equal(fits[i], tol=max(TOL, 10 * np.linalg.cond(A.T @ A) * EPS))


@given(seed=st.integers(0, 2**32 - 1), d=st.sampled_from([1e-3, 1e-4, 1e-5, 1e-6, 1e-7]))
def test_ill_conditioned_fits_agree_to_ten_kappa_epsilon(seed, d):
    # Design §5.1, "Precision": beyond κ = 1e4 a fit from moments is accurate to about
    # κ ε. Two candidates whose 1 - R² is d have κ ≈ 2 / d, up to 2e7 here, all above the
    # pivot tolerance. statsmodels' SVD on the centred target is accurate to about √κ ε,
    # so it is the oracle.
    rng = np.random.default_rng(seed)
    n = 40
    q = np.linalg.qr(np.column_stack([np.ones(n), rng.standard_normal((n, 3))]))[0]
    u = 3.0 + 2.0 * q[:, 1]
    v = -1.0 + 5.0 * (np.sqrt(1 - d) * q[:, 1] + np.sqrt(d) * q[:, 2])
    w = rng.standard_normal(n)
    y = 1.0 + u - 2.0 * v + 0.5 * w + rng.standard_normal(n)
    mom = ds.moments(space_of(0), frame_of(np.column_stack([u, v, w]), y, np.empty((n, 0))))
    oracle = Oracle(mom.bound)
    tol = max(TOL, 10 * kappa(mom.bound) * EPS)
    assert tol > TOL or d >= 1e-4  # the smaller d are past the flat 1e-10

    for subset in [(0, 1), (1, 0), (0, 1, 2), (2, 1, 0)]:
        oracle.assert_equal(mom.fit(subset), tol=tol)


def test_one_subset_by_positions_names_or_terms_is_its_row_of_a_batch():
    mom = generated(11, n=30, p=4, f=1)
    names = [t.name for t in mom.terms]
    by_position = mom.fit([3, 0, 2])
    batch = mom.fit_batch(np.array([[1, 2, 3], [3, 0, 2]]))

    for other in (
        mom.fit([names[3], names[0], names[2]]),
        mom.fit((mom.terms[3], np.int64(0), names[2])),
        batch[1],
        batch[-1],
    ):
        assert other.subset == (3, 0, 2)
        assert other.terms == (names[3], names[0], names[2])
        for field in ("pivot", "alpha", "gamma", "beta", "rss", "sigma2", "cov"):
            np.testing.assert_allclose(
                getattr(other, field), getattr(by_position, field), rtol=1e-13, atol=0
            )
    # The order of the terms changes the order of beta and the pivots, not the model.
    swapped = mom.fit([0, 2, 3])
    np.testing.assert_allclose(swapped.beta, by_position.beta[[1, 2, 0]], rtol=1e-12)
    assert swapped.rss == pytest.approx(by_position.rss, rel=1e-12)
    assert by_position.k == 3 and by_position.f == 1 and by_position.n == 30


def test_a_batch_reports_what_its_rows_report():
    mom = generated(12, n=30, p=4, f=1)
    idx = np.array([[0, 1], [2, 3], [1, 3]])
    fits = mom.fit_batch(idx)

    assert fits.k == 2 and fits.df_resid == 30 - 2 - 1 - 1 and fits.n == 30 and fits.f == 1
    for i in range(len(idx)):
        row = fits[i]
        assert row.df_resid == fits.df_resid
        np.testing.assert_array_equal(fits.vif[i], row.vif)
        np.testing.assert_allclose(row.vif, 1.0 / row.pivot, rtol=1e-15)
        assert mom.fit(np.array(idx[i])).subset == row.subset  # a 1-D array is one subset
    with pytest.raises(TypeError, match="row number"):
        fits[0, 1]
    with pytest.raises(IndexError):
        fits[3]
    assert repr(fits) == "<BatchFit 3 subsets of 2 terms: 3 fitted, n=30>"
    assert repr(fits[0]).startswith("<SubsetFit [x0[t], x1[t]]: rss=")
    mom3, triple = _triple()
    assert repr(mom3.fit(triple)).endswith(": collinear, n=38>")


def _triple() -> tuple[ds.Moments, list[str]]:
    """x[t], x[t-1] and diff(x, lag=1)[t] on one frame: exactly collinear."""
    df = frame(1, ["y", "x"], n=40)
    space = ds.Candidates("y", chains={"*": ["", "diff(lag=1)"]}, lags={"*": [0, 1]})
    return ds.moments(space, df), ["x[t]", "x[t-1]", "diff(x, lag=1)[t]"]


def test_the_empty_subset_is_the_model_of_the_constant_and_the_fixed_terms():
    mom = generated(5, n=25, p=3, f=2)
    fit = mom.fit([])

    assert fit.ok and fit.k == 0 and fit.beta.shape == (0,) and fit.cov.shape == (0, 0)
    Oracle(mom.bound).assert_equal(fit)
    assert fit.rss == pytest.approx(mom.s * mom.scale[-1] ** 2, rel=1e-12)


def test_a_fit_with_no_residual_degree_of_freedom_is_exact_and_has_no_sigma2():
    # n = k + 1 + f: the fit interpolates, RSS is zero and sigma2 = RSS / 0 is not defined.
    X, y, F = brute.generate(2, n=6, p=4, f=1)
    mom = ds.moments(space_of(1), frame_of(X, y, F))
    fit = mom.fit([0, 1, 2, 3])
    Z = brute.design(X, (0, 1, 2, 3), F)
    exact = np.linalg.solve(Z, y)

    assert fit.ok and fit.df_resid == 0
    np.testing.assert_allclose(fit.beta, exact[2:], rtol=1e-8)
    assert fit.alpha == pytest.approx(exact[0], rel=1e-8)
    assert 0.0 <= fit.rss <= 1e-12 * float(y @ y)
    assert np.isnan(fit.sigma2) and np.isnan(fit.cov).all()


def test_a_fit_with_one_residual_degree_of_freedom_has_statsmodels_sigma2_and_cov():
    # Mutation testing (Stage 9): n = k + 2 + f, the smallest sample with a sigma2.
    X, y, F = brute.generate(3, n=7, p=4, f=1)
    mom = ds.moments(space_of(1), frame_of(X, y, F))
    fit = mom.fit([0, 1, 2, 3])
    res = sm.OLS(y, brute.design(X, (0, 1, 2, 3), F)).fit()
    assert fit.ok and fit.df_resid == 1 == res.df_resid
    assert fit.sigma2 == pytest.approx(res.scale, rel=1e-8)
    np.testing.assert_allclose(fit.cov, res.cov_params()[2:, 2:], rtol=1e-7)


def test_the_empty_subset_fits_a_target_the_fixed_terms_nearly_explain():
    # Mutation testing (Stage 9): the fixed terms leave the target an RSS far below 1 on
    # the standardised scale, which the empty subset's fit keeps as it is.
    X, y, F = brute.generate(5, n=25, p=2, f=1)
    y = 2.0 * F[:, 0] + 1e-3 * np.random.default_rng(5).standard_normal(25)
    mom = ds.moments(space_of(1), frame_of(X, y, F))
    assert mom.s < 1e-3
    res = sm.OLS(y, np.column_stack([np.ones(25), F])).fit()
    assert mom.fit([]).rss == pytest.approx(res.ssr, rel=1e-8)


def test_moments_refuse_what_is_not_a_declaration_naming_its_type():
    with pytest.raises(TypeError) as err:
        ds.moments("y", pd.DataFrame())
    assert str(err.value) == "moments takes a ds.Candidates declaration and a frame, not str"


# --- folds --------------------------------------------------------------------------------


@st.composite
def training_rows(draw, n: int) -> np.ndarray:
    """The training rows of a fold: blocked (all but one stretch and a gap on each side),
    expanding (the rows before an origin, minus a gap), or any set of rows."""
    kind = draw(st.sampled_from(["blocked", "expanding", "any"]))
    gap = draw(st.integers(0, 2))
    if kind == "blocked":
        width = draw(st.integers(1, n // 4))
        start = draw(st.integers(0, n - width))
        test = set(range(max(0, start - gap), min(n, start + width + gap)))
        rows = [i for i in range(n) if i not in test]
    elif kind == "expanding":
        origin = draw(st.integers(n // 2 + gap, n - 1))
        rows = list(range(origin - gap))
    else:
        rows = sorted(draw(st.sets(st.integers(0, n - 1), min_size=n // 2)))
    return np.array(rows)


@pytest.mark.parametrize("f", [0, 2])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(24, 60), p=st.integers(1, 4), data=st.data())
def test_a_fold_fit_equals_statsmodels_on_its_training_rows_alone(f, seed, n, p, data):
    # Design §5.4 and D3 (the review's R1): a fold is fitted from its own centred
    # statistics. Moments centred once on the whole sample and downdated by the test
    # rows fit the training rows about the wrong mean, and fail this test.
    mom = generated(seed, n, p, f)
    rows = data.draw(training_rows(n))
    assume(len(rows) >= 1 + f + min(p, 3) + 2 and kappa(mom.bound, rows) <= KAPPA)
    fold = mom.restrict(rows)
    oracle = Oracle(mom.bound, rows)  # statsmodels on the training rows alone

    assert fold.n == len(rows)
    np.testing.assert_array_equal(fold.blocks, rows)
    for idx in subsets(p, range(min(p, 3) + 1)):
        fits = fold.fit_batch(idx)
        assert fits.ok.all()
        for i in range(len(idx)):
            oracle.assert_equal(fits[i])


def test_a_fold_takes_its_blocks_as_positions_a_mask_a_range_or_a_slice():
    mom = generated(3, n=20, p=2, f=1)
    mask = np.zeros(20, dtype=bool)
    mask[4:16] = True
    want = mom.restrict(list(range(4, 16)))

    for blocks in (mask, range(4, 16), slice(4, 16), np.arange(15, 3, -1)):
        fold = mom.restrict(blocks)
        np.testing.assert_array_equal(fold.blocks, np.arange(4, 16))
        np.testing.assert_array_equal(fold.M, want.M)
        np.testing.assert_array_equal(fold.union(blocks), want.M)
    # A fold of a fold is still indexed by the sample's positions.
    np.testing.assert_array_equal(want.restrict([0, 1, 2, 3, 4]).blocks, np.arange(5))


# --- empty operands -----------------------------------------------------------------------


def nan_backed(einsum):
    """`einsum` as it would compute if every empty operand's buffer held NaN.

    An empty array has a buffer of uninitialised memory. NumPy 2.5's einsum can read
    an element of an operand along a contracted axis of length 0 (design D26), so
    what it returns depends on that memory: on Windows it held a NaN and the
    intercepts of fits with no fixed term came out NaN, now and then. Each empty
    operand is replaced by a view of NaN with its own shape and strides.
    """

    def backed(spec, *operands, **kwargs):
        ops = []
        for a in operands:
            if isinstance(a, np.ndarray) and a.size == 0:
                extent = sum(
                    (d - 1) * abs(s) for d, s in zip(a.shape, a.strides, strict=True) if d > 1
                )
                pool = np.full(extent // a.itemsize + 1, np.nan)
                a = np.lib.stride_tricks.as_strided(pool, shape=a.shape, strides=a.strides)
            ops.append(a)
        return einsum(spec, *ops, **kwargs)

    return backed


@pytest.mark.parametrize("f", [0, 2])
def test_no_fit_reads_an_empty_operand(f, monkeypatch):
    mom = generated(5, n=30, p=4, f=f)
    rows = np.r_[0:10, 14:30]
    batches = [*subsets(4, range(5)), np.empty((0, 2), dtype=int)]
    want = [
        [mom.fit_batch(idx) for idx in batches],
        [mom.restrict(rows).fit_batch(idx) for idx in batches],
    ]

    monkeypatch.setattr(np, "einsum", nan_backed(np.einsum))
    got = [
        [mom.fit_batch(idx) for idx in batches],
        [mom.restrict(rows).fit_batch(idx) for idx in batches],
    ]
    oracles = [Oracle(mom.bound), Oracle(mom.bound, rows)]
    for oracle, fits, wanted in zip(oracles, got, want, strict=True):
        for batch, before in zip(fits, wanted, strict=True):
            for name in ("ok", "pivot", "alpha", "gamma", "beta", "rss", "sigma2", "cov"):
                np.testing.assert_array_equal(getattr(batch, name), getattr(before, name), name)
            for i in range(len(batch)):
                oracle.assert_equal(batch[i])


def contracting_nothing(einsum):
    """`einsum`, failing a call that sums over an axis of length 0 (design D26)."""

    def checked(spec, *operands, **kwargs):
        inputs, output = spec.replace(" ", "").split("->")
        for labels, a in zip(inputs.split(","), operands, strict=True):
            for label, length in zip(labels, np.shape(a), strict=True):
                assert label in output or length, f"{spec} sums over {label} of length 0"
        return einsum(spec, *operands, **kwargs)

    return checked


@pytest.mark.parametrize("f", [0, 2])
def test_no_einsum_sums_over_an_axis_of_length_0(f, monkeypatch):
    monkeypatch.setattr(np, "einsum", contracting_nothing(np.einsum))
    mom = generated(5, n=30, p=4, f=f)
    for m in (mom, mom.restrict(np.r_[0:10, 14:30])):
        for idx in [*subsets(4, range(5)), np.empty((0, 2), dtype=int)]:
            m.fit_batch(idx)
        m.fit([])


# --- equivalent inputs --------------------------------------------------------------------


def affine(x: np.ndarray, a: float, b: float) -> tuple[np.ndarray, float, float, np.ndarray]:
    """x, a and b snapped so that `a * x + b` is exact in floating point, and that column.

    a keeps 8 significant bits, x and b are rounded to multiples of 2^-16: for
    |a| in [1e-3, 1e3], |b| < 1024 and |x| < 2^9 the product needs at most 32 bits and
    the sum at most 44, so neither rounds. Without the snap, a column 8e4 standard
    deviations from zero is a x + b to within 8.6e-12 of its standard deviation only,
    a different problem whose exact coefficients are 2.9e-10 away on their natural
    scale (#75). The exactness is checked in rational arithmetic, not assumed.
    """
    m, e = np.frexp(a)
    a = float(np.ldexp(np.round(np.ldexp(m, 8)), e - 8))
    x = np.round(x * 2.0**16) / 2.0**16
    b = round(b * 2**16) / 2**16
    out = a * x + b
    assert all(
        Fraction(v) == Fraction(a) * Fraction(u) + Fraction(b) for u, v in zip(x, out, strict=True)
    )
    return x, a, b, out


def assert_equivalent(one, two, j, a, b, y, F, X, X2, tol=TOL) -> None:
    """`two`, the fit after x_j -> a x_j + b, is `one`'s model, each value on its scale."""
    subset = one.subset
    expected = one.beta.copy()
    unit = y.std() / X[:, list(subset)].std(axis=0)
    if j in subset:
        pos = subset.index(j)
        expected[pos] /= a
        unit[pos] /= abs(a)
    close(two.beta, expected, unit, tol, "beta")
    shift = -expected[subset.index(j)] * b if j in subset else 0.0
    # Compared on the scale of the rescaled model's terms, where the error lives.
    scale = scale_of_alpha(y, F, X2[:, list(subset)], two.gamma, expected)
    close(two.alpha, one.alpha + shift, scale, tol, "alpha")
    close(two.gamma, one.gamma, y.std() / F.std(axis=0), tol, "gamma")
    close(two.rss, one.rss, 0.0, tol, "rss")
    close(two.pivot, one.pivot, 1.0, tol, "pivot")
    ratio = np.where(np.array(subset) == j, a, 1.0)
    sd = np.sqrt(np.diag(one.cov))
    close(two.cov * np.outer(ratio, ratio), one.cov, np.outer(sd, sd), tol, "cov")


@given(
    seed=st.integers(0, 2**32 - 1),
    j=st.integers(0, 2),
    exponent=st.floats(-3, 3),
    sign=st.sampled_from([-1.0, 1.0]),
    b=st.floats(-1e3, 1e3),
)
# A column 14,000 standard deviations from zero: the intercept inherits beta's error
# times that mean, as statsmodels' does (found by the full profile).
@example(seed=485, j=2, exponent=-2.0, sign=-1.0, b=257.0)
# #75: a column 8e4 standard deviations from zero, built as a x + b in floating point,
# missed the model by 2.94 times the tolerance; the fit from moments matched exact
# arithmetic on the column it was given to 1e-12, so the rounded column was the error.
@example(seed=2564, j=0, exponent=-3.0, sign=-1.0, b=256.0)
def test_rescaling_or_shifting_a_candidate_leaves_the_model_unchanged(seed, j, exponent, sign, b):
    # x_j -> a x_j + b is the same model: beta_j / a, alpha - beta_j b / a, every other
    # coefficient, the RSS, the pivots and the other terms' covariances unchanged. The
    # column is built exactly (`affine`), so no rounding of the input enters.
    X, y, F = brute.generate(seed, n=30, p=3, f=1)
    X2 = X.copy()
    X[:, j], a, b, X2[:, j] = affine(X[:, j], sign * 10.0**exponent, b)
    before = ds.moments(space_of(1), frame_of(X, y, F))
    assume(kappa(before.bound) <= KAPPA)
    after = ds.moments(space_of(1), frame_of(X2, y, F))
    for subset in [(0, 1, 2), (2, 0), (j,), ()]:
        assert_equivalent(before.fit(subset), after.fit(subset), j, a, b, y, F, X, X2)


def test_the_equivalence_fails_a_fit_off_by_more_than_its_tolerance():
    # #75 made the column exact, leaving the tolerance at 1e-10; a fit off by twice it,
    # on each value's natural scale, must still fail, and the fit itself pass.
    X, y, F = brute.generate(2564, n=30, p=3, f=1)
    X2 = X.copy()
    X[:, 0], a, b, X2[:, 0] = affine(X[:, 0], -1e-3, 256.0)
    one = ds.moments(space_of(1), frame_of(X, y, F)).fit((0, 1, 2))
    two = ds.moments(space_of(1), frame_of(X2, y, F)).fit((0, 1, 2))
    assert_equivalent(one, two, 0, a, b, y, F, X, X2)
    off = 2 * TOL
    beta = two.beta.copy()
    beta[0] += off * (abs(beta[0]) + y.std() / X2[:, 0].std())
    cov = two.cov.copy()
    sd = np.sqrt(np.diag(cov))
    cov[1, 2] = cov[2, 1] = cov[1, 2] + off * (abs(cov[1, 2]) + sd[1] * sd[2])
    scale = scale_of_alpha(y, F, X2, two.gamma, two.beta)
    for what, wrong in [
        ("beta", {"beta": beta}),
        ("gamma", {"gamma": two.gamma + off * (np.abs(two.gamma) + y.std() / F.std(axis=0))}),
        ("alpha", {"alpha": two.alpha + off * (abs(two.alpha) + scale)}),
        ("rss", {"rss": two.rss * (1 + off)}),
        ("pivot", {"pivot": two.pivot + off * (np.abs(two.pivot) + 1.0)}),
        ("cov", {"cov": cov}),
    ]:
        with pytest.raises(AssertionError, match=what):
            assert_equivalent(one, dataclasses.replace(two, **wrong), 0, a, b, y, F, X, X2)


# --- the object and its refusals ----------------------------------------------------------


def test_moments_hold_their_binding_and_read_only_arrays():
    mom = generated(4, n=20, p=3, f=1)
    fits = mom.fit_batch(np.array([[0, 1]]))

    assert isinstance(mom.bound, ds.BoundCandidates)
    assert mom.terms == mom.bound.terms and mom.fixed == mom.bound.fixed
    assert mom.target == mom.bound.target and mom.sample == mom.bound.sample
    assert (mom.n, mom.p, mom.f, mom.tol) == (20, 3, 1, 1e-8)
    assert "n=20" in repr(mom)
    arrays = (mom.rows, mom.shift, mom.scale, mom.blocks, mom.M, mom.G, mom.c)
    for array in (*arrays, fits.pivot, fits.beta, fits.cov, fits[0].beta):
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0.0


@pytest.mark.parametrize("tol", [0, -1e-8, float("nan"), float("inf"), "1e-8", True])
def test_a_tolerance_must_be_a_finite_number_above_zero(tol):
    X, y, F = brute.generate(1, n=20, p=3, f=0)
    df = frame_of(X, y, F)
    mom = ds.moments(space_of(0), df)
    error = TypeError if isinstance(tol, str | bool) else ValueError

    for call in (
        lambda: ds.moments(space_of(0), df, tol=tol),
        lambda: mom.fit([0], tol=tol),
        lambda: mom.fit_batch([[0]], tol=tol),
    ):
        with pytest.raises(error, match="tol"):
            call()
    # In a fit, None is the moments' own tolerance; the moments need a number.
    assert mom.fit([0], tol=None).ok
    with pytest.raises(TypeError, match="tol"):
        ds.moments(space_of(0), df, tol=None)


def test_moments_take_a_declaration_and_a_frame():
    X, y, F = brute.generate(1, n=20, p=2, f=0)
    df = frame_of(X, y, F)
    bound = space_of(0).bind(df)

    with pytest.raises(TypeError, match="Candidates"):
        ds.moments(bound, df)
    with pytest.raises(ds.CandidatesError):  # the binding's own refusals come through
        ds.moments(space_of(0), df.reset_index(drop=True))


@pytest.mark.parametrize(
    "subset, error, match",
    [
        ("x0[t]", TypeError, "sequence"),
        ([0, 0], ValueError, "twice"),
        (["x0[t]", 0], ValueError, "twice"),
        ([3], ValueError, "position 3"),
        ([-1], ValueError, "position -1"),
        (["nope[t]"], ValueError, "nope"),
        ([True], TypeError, "True"),
        ([0.0], TypeError, "0.0"),
        (0, TypeError, "sequence"),
    ],
)
def test_a_subset_is_distinct_terms_by_position_or_name(subset, error, match):
    mom = generated(1, n=20, p=3, f=0)
    with pytest.raises(error, match=match):
        mom.fit(subset)


@pytest.mark.parametrize(
    "idx, error, match",
    [
        ([0, 1], ValueError, "2-D"),
        ([[[0]]], ValueError, "2-D"),
        ([[0.0, 1.0]], TypeError, "integer"),
        ([[True, False]], TypeError, "integer"),
        ([[0, 3]], ValueError, "position 3"),
        ([[0, -1]], ValueError, "position -1"),
        ([[0, 1], [2, 2]], ValueError, "twice"),
    ],
)
def test_a_batch_is_rows_of_distinct_positions(idx, error, match):
    mom = generated(1, n=20, p=3, f=0)
    with pytest.raises(error, match=match):
        mom.fit_batch(idx)


def test_a_batch_may_be_empty_or_of_empty_subsets():
    mom = generated(1, n=20, p=3, f=0)
    assert len(mom.fit_batch(np.empty((0, 2), dtype=int))) == 0
    empty = mom.fit_batch([[], []])
    assert len(empty) == 2 and empty.k == 0 and empty.ok.all()


@pytest.mark.parametrize(
    "blocks, error, match",
    [
        ([], ValueError, "at least one"),
        ([0, 0], ValueError, "twice"),
        ([20], ValueError, "block 20"),
        ([-1], ValueError, "block -1"),
        (np.ones(19, dtype=bool), ValueError, "20"),
        ([0.5], TypeError, "positions"),
        ([[0, 1]], ValueError, "1-D"),
        (slice(5, 5), ValueError, "at least one"),
    ],
)
def test_a_union_is_distinct_blocks_of_the_sample(blocks, error, match):
    mom = generated(1, n=20, p=3, f=0)
    for call in (mom.union, mom.restrict):
        with pytest.raises(error, match=match):
            call(blocks)


@pytest.mark.parametrize("b", [20, -1, True, 1.0, [1]])
def test_a_block_is_one_position_of_the_sample(b):
    mom = generated(1, n=20, p=3, f=0)
    with pytest.raises((TypeError, ValueError), match="block"):
        mom.block(b)


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (
            lambda m: m.fit("x0[t]"),
            TypeError,
            "a subset is a sequence of terms (positions or names), not 'x0[t]'; one term is a "
            "list of one",
        ),
        (
            lambda m: m.fit([0, "x1[t]", 1]),
            ValueError,
            "a subset holds each term once: x1[t] twice ('x1[t]', 1)",
        ),
        (lambda m: m.fit([3]), ValueError, "position 3 is not a candidate term's, 0 to 2"),
        (
            lambda m: m.fit_batch([[0, 3]]),
            ValueError,
            "position 3 is not a candidate term's, 0 to 2",
        ),
        (
            lambda m: m.fit_batch([[0, 2], [0, 1], [2, 1], [1, 1]]),
            ValueError,
            "a subset holds each term once: row 3, [1, 1], twice",
        ),
        (
            lambda m: m.fit_batch([[2, 0, 1], [0, 1, 1]]),
            ValueError,
            "a subset holds each term once: row 1, [0, 1, 1], twice",
        ),
        (lambda m: m.union([]), ValueError, "a union of blocks holds at least one block"),
        (
            lambda m: m.union([20]),
            ValueError,
            "block 20 is not a position in the sample, 0 to 19",
        ),
        (
            lambda m: m.restrict([0, 3, 3]),
            ValueError,
            "a union holds each block once: block 3 twice",
        ),
        (
            lambda m: m.block(20),
            ValueError,
            "block 20 is not a position in the sample, 0 to 19",
        ),
    ],
)
def test_each_refusal_names_what_was_given_and_what_is_allowed(call, error, message):
    # Mutation testing (Stage 9): the whole message, with its range of positions. A
    # repeat that is not the first term sorted is found too.
    mom = generated(1, n=20, p=3, f=0)
    with pytest.raises(error) as err:
        call(mom)
    assert str(err.value) == message


def test_the_repr_says_the_rows_and_how_many_blocks_of_the_sample():
    mom = generated(1, n=20, p=3, f=1)
    assert repr(mom) == "<Moments y[t]: 3 terms, 1 fixed, n=20>"
    assert repr(mom.restrict(range(5))) == "<Moments y[t]: 3 terms, 1 fixed, n=5 of 20 blocks>"
    assert repr(mom.restrict(range(20))) == "<Moments y[t]: 3 terms, 1 fixed, n=20>"
