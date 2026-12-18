"""Collinearity: the pivot test and the pivot VIF (design §5.3).

Oracles: the rank statsmodels finds for a subset's design (a constant, the fixed
terms and the subset's columns); statsmodels' `variance_inflation_factor` for each
pivot; columns built with a known 1 - R² for the tolerance's straddle.
"""

from __future__ import annotations

import itertools

import brute
import numpy as np
import pandas as pd
import pytest
from frames import frame
from hypothesis import assume, given
from hypothesis import strategies as st
from spaces import KAPPA, frame_of, generated, kappa, space_of
from statsmodels.stats.outliers_influence import variance_inflation_factor

import dazsubset as ds

TOL = 1e-8


def triple_space() -> tuple[ds.Moments, list[str]]:
    """A binding whose terms include x[t], x[t-1] and diff(x, lag=1)[t]: linearly dependent."""
    df = frame(8, ["y", "a", "x", "dummy"], n=40)
    df["dummy"] = (np.arange(len(df)) % 6 == 1).astype(float)
    space = ds.Candidates(
        "y",
        chains={"x": ["", "diff(lag=1)"], "*": [""]},
        lags={"x": [0, 1], "*": [0]},
        fixed=["dummy", ds.trend(start="2000Q1")],
    )
    mom = ds.moments(space, df)
    return mom, ["x[t]", "x[t-1]", "diff(x, lag=1)[t]"]


def test_subsets_holding_the_exact_triple_are_refused_and_no_other():
    mom, triple = triple_space()
    bound = mom.bound
    names = [t.name for t in mom.terms]
    assert set(triple) <= set(names)
    X = bound.X.to_numpy()

    for k in range(1, 5):
        for subset in itertools.combinations(range(mom.p), k):
            fit = mom.fit(subset)
            oracle = brute.fit(X, bound.y.to_numpy(), subset, bound.F.to_numpy(), "statsmodels")
            holds = set(triple) <= {names[j] for j in subset}
            assert oracle.collinear == holds
            assert fit.ok == (not oracle.collinear), fit.terms
            if holds:
                # Refused, not solved: no estimate, and the pivot that failed is below tol.
                for field in ("alpha", "gamma", "beta", "rss", "sigma2", "cov"):
                    assert np.isnan(getattr(fit, field)).all(), field
                first = int(np.flatnonzero(~(fit.pivot >= TOL))[0])
                assert fit.pivot[first] < TOL
                assert np.isnan(fit.pivot[first + 1 :]).all()


def test_the_triple_is_refused_in_every_order_at_its_last_term():
    mom, triple = triple_space()
    for order in itertools.permutations(triple):
        fit = mom.fit(list(order))
        assert not fit.ok
        assert fit.pivot[0] >= TOL and fit.pivot[1] >= TOL
        assert abs(fit.pivot[2]) < 1e-12  # 1 - R² is zero but for rounding
        assert fit.vif[2] > 1e12


def pair(d: float, n: int = 40, seed: int = 0) -> tuple[ds.Moments, pd.DataFrame]:
    """Candidates u, v and w where 1 - R² of v on a constant and u is d; w is orthogonal."""
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(np.column_stack([np.ones(n), rng.standard_normal((n, 3))]))[0]
    u = 3.0 + 2.0 * q[:, 1]
    v = -1.0 + 5.0 * (np.sqrt(1.0 - d) * q[:, 1] + np.sqrt(d) * q[:, 2])
    w = q[:, 3]
    y = u - v + rng.standard_normal(n)
    df = frame_of(np.column_stack([u, v, w]), y, np.empty((n, 0)))
    return ds.moments(space_of(0), df), df


@pytest.mark.parametrize("factor, refused", [(0.5, True), (2.0, False)])
def test_the_default_tolerance_refuses_a_pivot_below_1e_8(factor, refused):
    mom, _ = pair(factor * TOL)
    fit = mom.fit([0, 1])

    assert fit.pivot[1] == pytest.approx(factor * TOL, rel=1e-4)
    assert fit.ok == (not refused)
    assert mom.fit([0, 2]).ok and mom.fit([1, 2]).ok


@pytest.mark.parametrize("factor, refused", [(0.5, True), (1.0, False), (2.0, False)])
def test_the_pivot_tolerance_straddles_its_limit(factor, refused):
    # Pivots at tol x 0.5, tol and tol x 2. The pair is built with 1 - R² = 1e-8; its
    # pivot is computed, then tol is set so the pivot is that multiple of it exactly
    # (factors are powers of two). A pivot equal to tol passes: refused is d_j < tol.
    mom, df = pair(TOL)
    pivot = float(mom.fit([0, 1], tol=1e-300).pivot[1])
    tol = pivot / factor

    for fits in (mom.fit([0, 1], tol=tol), mom.fit_batch(np.array([[0, 1]]), tol=tol)[0]):
        assert fits.pivot[1] == pivot
        assert fits.ok == (not refused)
        assert np.isnan(fits.beta).all() == refused
    # The same limit set on the moments, which their fits use by default.
    for_moments = ds.moments(space_of(0), df, tol=tol)
    assert for_moments.tol == tol
    assert for_moments.fit([0, 1]).ok == (not refused)
    # The next number above the pivot refuses it.
    assert not mom.fit([0, 1], tol=float(np.nextafter(pivot, np.inf))).ok


# statsmodels 0.15 warns that a VIF above 1e4 is computed from a poorly conditioned
# design: these pairs are built so, to check pivots down to 2e-8.
@pytest.mark.filterwarnings("ignore:The design matrix is poorly conditioned:UserWarning")
@pytest.mark.parametrize("d", [1e-1, 1e-3, 1e-5, 2e-8])
def test_a_pivot_is_one_minus_r_squared_as_statsmodels_computes_it(d):
    mom, _ = pair(d)
    exog = np.column_stack([np.ones(mom.n), mom.bound.X.to_numpy()[:, :2]])
    fit = mom.fit([0, 1])

    assert fit.pivot[0] == pytest.approx(1.0, rel=1e-12)
    assert fit.pivot[1] == pytest.approx(d, rel=1e-12 / d)
    assert fit.vif[1] == pytest.approx(variance_inflation_factor(exog, 2), rel=1e-12 / d)


@pytest.mark.parametrize("f", [0, 2])
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(15, 50), p=st.integers(1, 4))
def test_pivot_vifs_equal_statsmodels_variance_inflation_factor(f, seed, n, p):
    # The pivot VIF of the j-th term is 1 / (1 - R²) of that term on the constant, the
    # fixed terms and the terms before it: statsmodels' VIF of the last column of that
    # design.
    mom = generated(seed, n, p, f)
    bound = mom.bound
    assume(kappa(bound) <= KAPPA)
    F, X = bound.F.to_numpy(), bound.X.to_numpy()

    for k in range(1, p + 1):
        for subset in itertools.combinations(range(p), k):
            fit = mom.fit(subset)
            assert fit.ok
            for j in range(k):
                exog = np.column_stack([np.ones(n), F, X[:, list(subset[: j + 1])]])
                want = variance_inflation_factor(exog, exog.shape[1] - 1)
                assert fit.vif[j] == pytest.approx(want, rel=1e-10)
                assert fit.pivot[j] == pytest.approx(1.0 / want, rel=1e-10)


def test_a_candidate_constant_on_the_sample_is_refused_in_every_subset():
    X, y, F = brute.generate(3, n=30, p=3, f=1)
    X[:, 1] = 0.7
    mom = ds.moments(space_of(1), frame_of(X, y, F))

    assert mom.scale[1 + 1] == 1.0 and mom.shift[1 + 1] == 0.7  # columns: f0, x0, x1, x2, y
    np.testing.assert_array_equal(mom.rows[:, 1 + 1 + 1], 0.0)
    for k in range(1, 4):
        for subset in itertools.combinations(range(3), k):
            assert mom.fit(subset).ok == (1 not in subset)
    assert mom.fit([1]).pivot[0] == 0.0
    assert mom.fit([1]).vif[0] == np.inf


def test_a_candidate_equal_to_a_fixed_term_is_refused():
    X, y, F = brute.generate(4, n=30, p=3, f=1)
    X[:, 2] = 2.0 * F[:, 0] - 1.0
    mom = ds.moments(space_of(1), frame_of(X, y, F))

    assert mom.fit([0, 1]).ok
    assert not mom.fit([2]).ok and not mom.fit([0, 2]).ok
    assert abs(mom.fit([2]).pivot[0]) < 1e-12


@pytest.mark.parametrize(
    "case, name, series",
    [
        ("twice", "f1[t]", "f1"),
        ("constant", "f0[t]", "f0"),
        ("trend", "trend(start=2000Q1)[t]", None),
    ],
)
def test_collinear_fixed_terms_are_refused_by_name(case, name, series):
    X, y, F = brute.generate(5, n=30, p=2, f=2)
    df = frame_of(X, y, F)
    fixed = ["f0", "f1"]
    if case == "twice":
        df["f1"] = df["f0"]
    elif case == "constant":
        df["f0"] = 1.0
    else:  # a dummy that is the trend after it
        df["f0"] = np.arange(1.0, 31.0)
        fixed = ["f0", ds.trend(start="2000Q1")]
    space = ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]}, fixed=fixed)

    with pytest.raises(ds.CandidatesError, match="fixed term") as err:
        ds.moments(space, df)
    assert name in str(err.value)
    assert err.value.series == series


def test_a_fold_on_which_a_fixed_dummy_is_constant_is_refused():
    X, y, F = brute.generate(6, n=30, p=2, f=1)
    F[:, 0] = 0.0
    F[25, 0] = 1.0
    mom = ds.moments(space_of(1), frame_of(X, y, F))

    assert mom.fit([0, 1]).ok
    with pytest.raises(ds.CandidatesError, match="f0") as err:
        mom.restrict(range(20))
    assert err.value.series == "f0"
    assert mom.restrict(range(30)).fit([0]).ok


def test_no_numpy_linalg_routine_touches_a_subsets_matrix(monkeypatch):
    # Design §5.3: never `solve` on an untested matrix. The factor, the solves and the
    # inverse are triangular sweeps on the tested factor, so the moments (the fixed
    # terms' factor included), a fold and its fits run with every numpy.linalg solver
    # replaced by one that fails.
    def refuse(*args, **kwargs):
        raise AssertionError("numpy.linalg called by the moments or a fit")

    for name in ("solve", "inv", "pinv", "lstsq", "cholesky", "qr", "svd", "eig", "eigh", "det"):
        monkeypatch.setattr(np.linalg, name, refuse)
    mom, triple = triple_space()
    mom = mom.restrict(range(2, mom.n))
    fits = mom.fit_batch(np.array(list(itertools.combinations(range(mom.p), 3))))
    assert fits.ok.any() and not fits.ok.all()
    assert not mom.fit(triple).ok


def test_the_refusal_of_a_fixed_term_names_the_first_below_tol_and_where():
    # Mutation testing (Stage 9): the whole message, from the pivots the refusal is
    # given. A pivot equal to tol passes (design §5.3), so the term after it is named.
    X, y, F = brute.generate(5, n=30, p=2, f=2)
    mom = ds.moments(space_of(2), frame_of(X, y, F))
    with pytest.raises(ds.CandidatesError) as err:
        mom._refuse_fixed(np.array([TOL, 2.5e-9]), TOL, True)
    assert str(err.value) == (
        "the fixed term f1[t] is collinear with the constant and the fixed terms before it "
        "on the sample: its 1 - R² is 2.5e-09, below tol = 1e-08, so the fixed terms cannot "
        "be partialled out"
    )
    assert err.value.series == "f1"
    with pytest.raises(ds.CandidatesError) as err:
        mom._refuse_fixed(np.array([0.0, np.nan]), TOL, False)
    assert str(err.value) == (
        "the fixed term f0[t] is collinear with the constant on the blocks given: its 1 - R² "
        "is 0, below tol = 1e-08, so the fixed terms cannot be partialled out"
    )
    assert err.value.series == "f0"
    # On the real paths: the sample, and a fold (test_a_fold_on_which_...).
    F[:, 1] = F[:, 0]
    with pytest.raises(ds.CandidatesError, match=r"before it on the sample: its 1 - R²"):
        ds.moments(space_of(2), frame_of(X, y, F))
    F[:, 1] = 0.0
    F[25, 1] = 1.0
    with pytest.raises(ds.CandidatesError, match=r"before it on the blocks given: its 1 - R² is "):
        ds.moments(space_of(2), frame_of(X, y, F)).restrict(range(20))


# --- a column constant up to rounding (#41) ----------------------------------------------

EPS = float(np.finfo(np.float64).eps)


def test_issue_41_a_candidate_constant_up_to_rounding_is_refused_in_every_subset():
    # 5 + 0.1 t through diff(lag=1) is 0.1 up to the rounding of the levels: a standard
    # deviation of 5e-16 that standardisation turned into unit variance, so the term was
    # scored as a regressor and its refit failed. It is now the constant column of
    # design §5.1: shifted to exactly zero, so the pivot test refuses every subset that
    # holds it, and the search runs. Oracle: the column built by hand with pandas, whose
    # spread is rounding (below 2^16 eps of its size), and the exactly constant case.
    df = frame(8, ["y", "a", "b"], n=40)
    df["b"] = 5.0 + 0.1 * np.arange(40)
    diff = df["b"].diff().iloc[1:]
    assert 0 < diff.std(ddof=0) <= 2.0**16 * EPS * diff.abs().max()
    space = ds.Candidates("y", chains={"*": ["", "diff(lag=1)"]}, lags={"*": [0]})
    mom = ds.moments(space, df)
    j = [t.name for t in mom.terms].index("diff(b, lag=1)[t]")
    assert mom.scale[mom.f + j] == 1.0
    np.testing.assert_array_equal(mom.rows[:, 1 + mom.f + j], 0.0)
    for k in (1, 2):
        for subset in itertools.combinations(range(mom.p), k):
            assert mom.fit(subset).ok == (j not in subset)
    res = ds.search(space, df, k=(1, 2))
    assert all("diff(b, lag=1)[t]" not in f.terms for f in res)
    why = res.explain(["diff(b, lag=1)[t]"])
    assert why.rejected_by == "collinear" and "pivot" in why.reason and why.score != why.score


@pytest.mark.parametrize(("factor", "constant"), [(0.5, True), (2.0, False)])
def test_issue_41_the_constant_tolerance_straddles_2_16_eps(factor, constant):
    # x = 1 ± d alternating: standard deviation d, largest value 1 + d. At half the
    # tolerance the column is constant (exactly zero once shifted, so every subset with
    # it is refused); at twice it, it is standardised and fitted like any other.
    df = frame(9, ["y", "a", "x"], n=40)
    d = factor * 2.0**16 * EPS
    df["x"] = 1.0 + d * np.where(np.arange(40) % 2 == 0, 1.0, -1.0)
    x = df["x"].to_numpy()
    ratio = x.std() / (2.0**16 * EPS * np.abs(x).max())
    assert (ratio <= 1.0) == constant and 0.25 < ratio < 4.0
    mom = ds.moments(space_of(0), df)
    j = [t.name for t in mom.terms].index("x[t]")
    assert mom.fit([j]).ok != constant
    if constant:
        np.testing.assert_array_equal(mom.rows[:, 1 + j], 0.0)
        assert mom.scale[j] == 1.0
    else:
        assert mom.scale[j] == pytest.approx(x.std(), rel=1e-6)
        assert mom.fit([j]).pivot[0] == pytest.approx(1.0, abs=1e-12)


def test_issue_41_a_fixed_term_constant_up_to_rounding_is_refused_by_name():
    X, y, F = brute.generate(5, n=30, p=2, f=1)
    F[:, 0] = 3.0 + 1e-13 * np.arange(30)  # 1700 eps of 3, below 2^16 eps
    with pytest.raises(ds.CandidatesError, match=r"fixed term f0\[t\] is collinear") as err:
        ds.moments(space_of(1), frame_of(X, y, F))
    assert err.value.series == "f0"
