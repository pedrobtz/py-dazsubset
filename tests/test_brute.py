"""The brute-force helper agrees with statsmodels, so later stages can trust it.

Every later oracle that says "brute force" goes through `tests/brute.py`. A wrong
helper would turn a failing search into a passing one, so each of its routes is
compared here with a statsmodels fit written independently: named pandas
columns and `sm.add_constant`, not the helper's own design matrix.
"""

import itertools
import warnings

import brute
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from hypothesis import example, given
from hypothesis import strategies as st

METHODS = ["lstsq", "statsmodels"]


def independent_fit(X, y, subset, F, rank_deficient=False):
    """statsmodels OLS of y on a constant, the fixed terms, then the subset's columns.

    statsmodels >= 0.15 warns on a rank-deficient design; that warning is ignored only
    where the test expects one, so anywhere else it fails the test.
    """
    frame = pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])
    for i in range(F.shape[1]):
        frame[f"f{i}"] = F[:, i]
    names = [f"f{i}" for i in range(F.shape[1])] + [f"x{j}" for j in subset]
    exog = sm.add_constant(frame[names], has_constant="raise")
    with warnings.catch_warnings():
        if rank_deficient:
            warnings.filterwarnings("ignore", message=brute.RANK_DEFICIENT)
        return sm.OLS(pd.Series(y), exog).fit()


@given(
    p=st.integers(1, 9),
    lo=st.integers(1, 4),
    width=st.integers(0, 3),
)
def test_subsets_are_every_combination_by_size_then_lexicographic(p, lo, width):
    sizes = range(lo, lo + width + 1)
    # Oracle: every bit mask of p columns whose size is wanted, ordered by size, then
    # by the sorted tuple of its columns.
    masks = [m for m in range(2**p) if m.bit_count() in sizes]
    expected = sorted(
        (tuple(j for j in range(p) if m >> j & 1) for m in masks), key=lambda s: (len(s), s)
    )

    assert list(brute.subsets(p, sizes)) == expected


@pytest.mark.parametrize("method", METHODS)
@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(15, 60),
    p=st.integers(1, 5),
    f=st.integers(0, 2),
)
# #7: a covariance of -5.1e-6 beside variances near 4e4 differed from statsmodels' by a
# relative 5e-8 of itself, 1e-14 of the variances: found by the full profile.
@example(seed=7175, n=18, p=5, f=1)
def test_fits_equal_statsmodels_on_a_generated_space(method, seed, n, p, f):
    X, y, F = brute.generate(seed, n=n, p=p, f=f)
    sizes = range(1, min(p, 3) + 1)

    fits = brute.fit_all(X, y, sizes, F=F, method=method)

    assert [fit.subset for fit in fits] == list(brute.subsets(p, sizes))
    for fit in fits:
        res = independent_fit(X, y, fit.subset, F)
        assert not fit.collinear
        assert fit.n == n
        assert fit.n_fixed == f
        assert fit.rank == n - int(res.df_resid)
        np.testing.assert_allclose(fit.params, res.params.to_numpy(), rtol=1e-9, atol=1e-11)
        assert fit.alpha == pytest.approx(res.params["const"], rel=1e-9, abs=1e-11)
        np.testing.assert_allclose(
            fit.gamma, res.params[[f"f{i}" for i in range(f)]].to_numpy(), rtol=1e-9, atol=1e-11
        )
        np.testing.assert_allclose(
            fit.beta, res.params[[f"x{j}" for j in fit.subset]].to_numpy(), rtol=1e-9, atol=1e-11
        )
        assert fit.rss == pytest.approx(res.ssr, rel=1e-10)
        assert fit.sigma2 == pytest.approx(res.scale, rel=1e-10)
        # A covariance is compared on the scale of its two variances: elementwise, one
        # near zero beside large variances differs by more than 1e-8 of itself between
        # any two correct routes (design §5.1, "Precision").
        cov = res.cov_params().to_numpy()
        sd = np.sqrt(np.diag(cov))
        assert np.all(np.abs(fit.cov - cov) <= 1e-8 * (np.abs(cov) + np.outer(sd, sd)))
        np.testing.assert_allclose(fit.cov_beta, fit.cov[1 + f :, 1 + f :])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("f", [0, 1])
def test_subsets_holding_the_exact_collinear_triple_are_flagged(method, f):
    # Columns 0, 1 and 2 are x[t], x[t-1] and x[t] - x[t-1]: any subset that holds all
    # three loses one rank; no other subset does (design §5.3's triple).
    X, y, F = brute.generate(7, n=40, p=5, f=f, collinear=True)
    triple = {0, 1, 2}

    for fit in brute.fit_all(X, y, range(1, 5), F=F, method=method):
        holds = triple <= set(fit.subset)
        res = independent_fit(X, y, fit.subset, F, rank_deficient=holds)
        assert fit.collinear == holds
        assert fit.rank == 1 + f + len(fit.subset) - holds
        assert fit.rank == int(res.nobs) - int(res.df_resid)
        # The residuals are identified even when the coefficients are not.
        assert fit.rss == pytest.approx(res.ssr, rel=1e-9)
        if holds:
            assert np.isnan(fit.cov).all()
        else:
            np.testing.assert_allclose(fit.params, res.params.to_numpy(), rtol=1e-8, atol=1e-10)


def test_generate_is_seeded_and_shaped():
    a = brute.generate(3, n=30, p=4, f=2)
    b = brute.generate(3, n=30, p=4, f=2)
    c = brute.generate(4, n=30, p=4, f=2)

    for left, right in itertools.zip_longest(a, b):
        np.testing.assert_array_equal(left, right)
    assert not np.array_equal(a[0], c[0])
    assert [arr.shape for arr in a] == [(30, 4), (30,), (30, 2)]
