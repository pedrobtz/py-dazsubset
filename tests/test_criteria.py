"""The criteria of design §8.1: AIC, BIC and EBIC, τ_k, and the reference rows.

Oracles: statsmodels OLS fitted on the bound columns of each model (``aic``,
``bic``, ``llf``, ``ssr``), so a reviewer who opens the refit's ``summary()`` sees
the numbers the search reports; τ_k as the brute-force count of the models of k
searched terms the structural rules admit (`rulebrute.models`, over
`itertools.combinations`); EBIC by its formula, statsmodels' BIC + 2 gamma log τ_k, from
those two. Each search keeps every subset it scores (`TopN` with `top` above the
count), so the whole scored set is compared.

Fits from moments are accurate to about κ ε (design §5.1, "Precision", D25), so an
RSS is compared to a relative ``max(1e-10, 10 κ ε)`` and a criterion, n log RSS plus
constants, to n times that.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import rulebrute
import statsmodels.api as sm
from hypothesis import given
from hypothesis import strategies as st
from spaces import kappa
from test_rules import SERIES, TERMS, arrays, frame_space, structural

import dazsubset as ds

EPS = np.finfo(float).eps
ALL = 10_000  # a `top` above every count here


def statsmodels_fit(space: rulebrute.Space, model):
    """statsmodels OLS of the target on a constant, the fixed terms and the model's terms."""
    n = len(space.y)
    exog = np.column_stack([np.ones(n), space.F, space.X[:, list(model)]])
    return sm.OLS(space.y, exog).fit()


def tolerance(mom, model=None) -> float:
    """The relative precision of an RSS from moments (D25): on the space, or one model.

    The spaces of several terms per series hold exactly collinear triples, so their κ
    is unbounded; a model's own κ, of its fixed and candidate columns, is what its
    fit is accurate to.
    """
    if model is None:
        return max(1e-10, 10 * kappa(mom.bound) * EPS)
    space = rulebrute.Space.of(mom)
    A = np.column_stack([space.F, space.X[:, list(model)]])
    A = (A - A.mean(axis=0)) / A.std(axis=0)
    return max(1e-10, 10 * float(np.linalg.cond(A.T @ A)) * EPS)


def every(mom, rules=(), k=(1, 3), score_step=None, **kw):
    """Every scored subset, ranked by `score_step` (default EBIC), with TopN keeping them all."""
    engine = ds.engine.numpy(score_step=score_step, keep_step=ds.steps.TopN(), **kw)
    return engine(mom, k=k, rules=list(rules), top=ALL)


def tau(space, data, k):
    """The brute-force count of models of k searched terms the structural rules admit."""
    return len(rulebrute.models(space, data, k))


# --- AIC and BIC equal statsmodels' ------------------------------------------------------


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(14, 40),
    p=st.integers(1, 6),
    f=st.integers(0, 2),
    required=st.booleans(),
)
def test_aic_and_bic_of_every_subset_equal_statsmodels(seed, n, p, f, required):
    mom = arrays(seed, n, p, f)
    space = rulebrute.Space.of(mom)
    rules = [ds.require("x0[t]")] if required and p > 1 else []  # a term: in every model
    ranking = every(mom, rules, k=(1, min(3, p - len(rules))), score_step=ds.bic())
    tol = n * tolerance(mom)
    assert len(ranking) > 0
    if rules:
        assert all(0 in model for model in ranking.idx)
    for i, model in enumerate(ranking.idx):
        res = statsmodels_fit(space, model)
        np.testing.assert_allclose(ranking.rss[i], res.ssr, rtol=tolerance(mom))
        np.testing.assert_allclose(ranking.aic[i], res.aic, rtol=0, atol=tol, err_msg=f"{model}")
        np.testing.assert_allclose(ranking.bic[i], res.bic, rtol=0, atol=tol, err_msg=f"{model}")
        # BIC as the score is statsmodels' BIC, the required term counted in K.
        np.testing.assert_allclose(ranking.score[i], res.bic, rtol=0, atol=tol)
    assert ranking.n == n


def test_aic_and_bic_count_the_constant_the_fixed_and_the_required_terms():
    # K = k + 1 + f with the required term in the model: statsmodels' df_model + 1.
    mom = arrays(5, 30, 4, 2)
    space = rulebrute.Space.of(mom)
    ranking = every(mom, [ds.require("x3[t]")], k=2, score_step=ds.bic())
    assert len(ranking) == 3 and set(ranking.k.tolist()) == {2}
    for i, model in enumerate(ranking.idx):
        res = statsmodels_fit(space, model)
        assert res.df_model + 1 == len(model) + 1 + 2 == 6
        np.testing.assert_allclose(ranking.bic[i] - ranking.aic[i], 6 * (math.log(30) - 2))
        np.testing.assert_allclose(ranking.bic[i], res.bic, rtol=1e-12)
        np.testing.assert_allclose(ranking.score[i], res.bic, rtol=1e-12)


# --- τ_k and EBIC ------------------------------------------------------------------------


@given(seed=st.integers(0, 2**32 - 1), rules=structural(), data_rule=st.booleans())
def test_tau_k_is_the_brute_force_count_under_the_structural_rules(seed, rules, data_rule):
    mom = frame_space(seed)
    space = rulebrute.Space.of(mom)
    data = [r.to_dict() for r in rules]
    extra = [ds.max_vif(3.0)] if data_rule else []  # a data rule does not change τ_k
    try:
        ranking = ds.engine.numpy()(mom, k=(1, 3), rules=[*rules, *extra], top=1)
    except ds.RuleError:
        return
    except ValueError as err:  # nothing admitted at any size is refused (#52)
        assert "admit no subset" in str(err)
        assert all(tau(space, data, k) == 0 for k in (1, 2, 3))
        return
    for k in (1, 2, 3):
        assert ranking.tau[k] == tau(space, data, k), f"k={k}"


@pytest.mark.parametrize("one_per_base", [False, True])
@pytest.mark.parametrize("required", [["a", "b"], ["a", "b", "c"], ["a", "c[t]", "b"]])
def test_tau_k_counts_every_required_series(one_per_base, required):
    # Mutation testing (Stage 9): two or three required series, each tracked by its
    # own bit, against the brute-force count.
    mom = frame_space(3)
    space = rulebrute.Space.of(mom)
    rules = [ds.require(r) for r in required] + ([ds.one_per_base()] if one_per_base else [])
    data = [r.to_dict() for r in rules]
    ranking = ds.engine.numpy()(mom, k=(1, 4), rules=rules, top=1)
    counts = {k: tau(space, data, k) for k in (1, 2, 3, 4)}
    assert sum(counts.values()) > 0
    assert dict(ranking.tau) == counts


@given(
    seed=st.integers(0, 2**32 - 1),
    gamma=st.floats(0, 2),
    one_per_base=st.booleans(),
    require=st.sampled_from([None, *SERIES, *TERMS]),
    fixed=st.booleans(),
)
def test_ebic_is_statsmodels_bic_plus_2_gamma_log_tau_k(seed, gamma, one_per_base, require, fixed):
    mom = frame_space(seed, fixed=fixed)
    space = rulebrute.Space.of(mom)
    rules = ([ds.one_per_base()] if one_per_base else []) + (
        [ds.require(require)] if require else []
    )
    data = [r.to_dict() for r in rules]
    try:
        ranking = every(mom, rules, k=(1, 3), score_step=ds.ebic(gamma=gamma))
    except ds.RuleError:
        return
    for i, (model, k) in enumerate(zip(ranking.idx, ranking.k.tolist(), strict=True)):
        tol = len(space.y) * tolerance(mom, model)
        assert tol < 1e-6
        res = statsmodels_fit(space, model)
        expected = res.bic + 2 * gamma * math.log(tau(space, data, k))
        np.testing.assert_allclose(ranking.score[i], expected, rtol=0, atol=tol, err_msg=f"{model}")
        np.testing.assert_allclose(ranking.bic[i], res.bic, rtol=0, atol=tol)


def test_the_default_score_is_ebic_with_gamma_one_half():
    mom = frame_space(3)
    default = every(mom, [ds.one_per_base()], k=(1, 2))
    explicit = every(mom, [ds.one_per_base()], k=(1, 2), score_step=ds.ebic(gamma=0.5))
    assert default.idx == explicit.idx
    np.testing.assert_array_equal(default.score, explicit.score)
    assert type(ds.engine.numpy().steps["score"]) is ds.steps.EBIC
    assert ds.engine.numpy().steps["score"].gamma == 0.5


@pytest.mark.parametrize("one_per_base", [False, True])
def test_gamma_0_gives_bic(one_per_base):
    mom = frame_space(8, fixed=True)
    rules = [ds.one_per_base()] if one_per_base else []
    bic = every(mom, rules, k=(1, 3), score_step=ds.bic())
    ebic = every(mom, rules, k=(1, 3), score_step=ds.ebic(gamma=0))
    assert ebic.idx == bic.idx
    np.testing.assert_array_equal(ebic.score, bic.score)
    np.testing.assert_array_equal(ebic.bic, bic.bic)


def test_gamma_changes_only_comparisons_across_sizes():
    mom = frame_space(2)
    low = every(mom, [ds.one_per_base()], k=(1, 3), score_step=ds.ebic(gamma=0.0))
    high = every(mom, [ds.one_per_base()], k=(1, 3), score_step=ds.ebic(gamma=1.0))
    for k in (1, 2, 3):
        assert low.by_size(k).idx == high.by_size(k).idx
        shift = 2 * 1.0 * math.log(low.tau[k])
        np.testing.assert_allclose(high.by_size(k).score - low.by_size(k).score, shift)


def test_gamma_is_recorded_with_the_score_step_and_n_and_tau_with_the_ranking():
    mom = frame_space(4)
    engine = ds.engine.numpy(score_step=ds.ebic(gamma=0.25))
    assert engine.to_dict()["steps"][3] == {
        "step": "score",
        "name": "EBIC",
        "params": {"gamma": 0.25},
    }
    assert ds.engine.numpy(score_step=ds.bic()).to_dict()["steps"][3] == {
        "step": "score",
        "name": "BIC",
        "params": {},
    }
    ranking = engine(mom, k=(1, 2), rules=[ds.one_per_base()])
    assert ranking.n == mom.n
    assert dict(ranking.tau) == {1: 12, 2: 48}  # 3 series x 4 terms; 3 pairs x 16


@pytest.mark.parametrize("gamma", [-0.1, -1e-300, math.nan, math.inf, True, "0.5", None])
def test_gamma_is_a_finite_number_of_at_least_0(gamma):
    with pytest.raises((TypeError, ValueError), match="gamma"):
        ds.ebic(gamma=gamma)


def test_a_criterion_needs_more_rows_than_parameters():
    # n = 14, a constant and three fixed terms: 10 terms leave K = 14 = n, no residual.
    mom = arrays(9, 14, 10, 3)
    with pytest.raises(ValueError, match=r"n = 14.*K = 14") as err:
        ds.engine.numpy(score_step=ds.bic())(mom, k=10)
    assert str(err.value) == (  # the whole message (mutation testing, Stage 9)
        "a criterion needs more rows than coefficients: n = 14 rows and K = 14 coefficients "
        "(10 terms, the constant and 3 fixed terms) leave no residual (design §8.1); search "
        "smaller sizes"
    )
    ranking = ds.engine.numpy(score_step=ds.bic())(mom, k=9)  # K = 13 < n: scored
    assert len(ranking) > 0 and np.isfinite(ranking.score).all()


# --- the reference rows ------------------------------------------------------------------


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(14, 40),
    f=st.integers(0, 2),
    required=st.lists(st.integers(0, 4), max_size=2, unique=True),
)
def test_the_reference_rows_equal_statsmodels_fits_of_their_terms(seed, n, f, required):
    mom = arrays(seed, n, 5, f)
    space = rulebrute.Space.of(mom)
    rules = [ds.require(f"x{j}[t]") for j in required]  # terms; a series names no one term
    ranking = ds.engine.numpy()(mom, k=1, rules=rules)
    rows = ranking.reference
    assert [r.kind for r in rows] == ["fixed"] + (["required"] if required else [])
    tol = n * tolerance(mom)
    for row, model in zip(rows, [(), tuple(sorted(required))], strict=False):
        res = statsmodels_fit(space, model)
        assert row.terms == tuple(f"x{j}[t]" for j in model)
        assert row.n == n and row.params == 1 + f + len(model)
        np.testing.assert_allclose(row.rss, res.ssr, rtol=tolerance(mom))
        np.testing.assert_allclose(row.llf, res.llf, rtol=0, atol=tol)
        np.testing.assert_allclose(row.aic, res.aic, rtol=0, atol=tol)
        np.testing.assert_allclose(row.bic, res.bic, rtol=0, atol=tol)


def test_the_reference_rows_do_not_depend_on_the_steps():
    mom = frame_space(6, fixed=True)
    rules = [ds.require("a[t]"), ds.one_per_base()]
    a = ds.engine.numpy()(mom, k=1, rules=rules)
    b = ds.engine.numpy(score_step=ds.steps.RSS(), keep_step=ds.steps.TopN())(
        mom, k=(1, 2), rules=rules
    )
    assert a.reference == b.reference
    assert [r.kind for r in a.reference] == ["fixed", "required"]
    assert a.reference[1].terms == ("a[t]",)
    assert a.reference[0].to_dict() == {
        "kind": "fixed",
        "terms": [],
        "n": mom.n,
        "params": 2,
        "rss": a.reference[0].rss,
        "llf": a.reference[0].llf,
        "aic": a.reference[0].aic,
        "bic": a.reference[0].bic,
    }
