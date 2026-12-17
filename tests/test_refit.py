"""The finalists' refit and export (design §10.1, D31).

Oracles:

- statsmodels OLS with HAC errors fitted in the test on columns built by hand with
  pandas (`frames.hand`, `frames.trend`) from the raw frame, with `maxlags` from the
  Newey-West rule written here, ``floor(4 (n/100)^(2/9))``: the refit is that fit;
- the relative 1e-8 RSS check at exact floats on either side of its limit, and on
  the public path with the stage-1 RSS moved by a relative 0.5e-8 and 2e-8;
- `dm.load` of the saved model, whose predictions on the holdout equal the refit's
  `get_prediction` on the same rows built by hand, plus dazmodel's anchoring of the
  gap (dazmodel §8.3) with the gap read from statsmodels' last residual;
- the declaration's signs and the sign rules, by hand, for ``expected_sign``.
"""

from __future__ import annotations

import math

import brute
import dazmodel as dm
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from frames import frame, hand, trend
from spaces import frame_of, space_of
from test_search import data, declaration

import dazsubset as ds
from dazsubset import _refit

SERIES = ["y", "a", "b", "c", "dummy"]


def _space(target_chain: str = "", *, holdout: int = 6, signs=None) -> ds.Candidates:
    return ds.Candidates(
        "y",
        target_chain=target_chain,
        chains={"*": ["", "diff(lag=1)"]},
        lags={"*": [0, 1]},
        fixed=["dummy", ds.trend(start="2001Q3")],
        signs=signs or {},
        holdout=holdout,
    )


def _search(space, df, rules=None, **kw):
    mom = ds.moments(space, df)
    rules = [ds.one_per_base()] if rules is None else rules
    ranking = ds.engine.naive()(mom, (1, 2), rules=rules, top=4, variants=2, **kw)
    return mom, ranking


def newey_west(n: int) -> int:
    """dazflow's rule (`_builtin.py:195`), written again here."""
    return math.floor(4 * (n / 100) ** (2 / 9))


def by_hand(df: pd.DataFrame, bound: ds.BoundCandidates, idx, periods) -> pd.DataFrame:
    """The constant, the fixed terms and the subset's terms on `periods`, by pandas."""
    cols = {"const": pd.Series(1.0, index=df.index)}
    for term in [*bound.fixed, *(bound.terms[j] for j in idx)]:
        if term.type == "trend":
            cols[term.name] = trend(df.index, term.start)
        else:
            cols[term.name] = hand(df, term.series, str(term.chain), term.lag)
    return pd.DataFrame(cols).loc[periods]


def oracle(df, bound, idx, maxlags):
    """statsmodels OLS with HAC errors on the columns built by hand, on the sample."""
    periods = bound.sample.periods
    y = hand(df, "y", str(bound.target.chain), 0).loc[periods]
    return sm.OLS(y, by_hand(df, bound, idx, periods)).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )


def close(actual, desired, scale, tol, what):
    """|actual - desired| <= tol (|desired| + scale), elementwise."""
    actual, desired = np.asarray(actual, float), np.asarray(desired, float)
    err = np.abs(actual - desired)
    bound = tol * (np.abs(desired) + np.asarray(scale, float))
    assert np.all(err <= bound), f"{what}: worst {np.max(err / bound):.3g} x tol"


# --- the refit ------------------------------------------------------------------------------


@pytest.mark.parametrize("target_chain", ["", "logit, diff(lag=1)", "log"])
@pytest.mark.parametrize("holdout", [0, 6])
@pytest.mark.parametrize("seed", [1, 2])
def test_the_refit_is_statsmodels_hac_on_columns_built_by_hand(target_chain, holdout, seed):
    df = frame(seed, SERIES, n=60)
    mom, ranking = _search(_space(target_chain, holdout=holdout), df)
    bound = mom.bound
    n = bound.sample.n
    finals = ds.finalists(mom, df, ranking.leaders())
    assert len(finals) == len(ranking.leaders()) > 1
    for f in finals:
        res = f.to_statsmodels()
        want = oracle(df, bound, f.idx, newey_west(n))
        assert list(res.model.exog_names) == list(want.model.exog_names)
        assert list(res.model.data.row_labels) == list(bound.sample.periods)
        assert res.nobs == n
        assert res.cov_type == "HAC"
        assert res.cov_kwds["maxlags"] == f.maxlags == newey_west(n)
        se = np.sqrt(np.diag(want.cov_params()))
        close(res.params, want.params, se, 1e-9, "params")
        close(res.cov_params(), want.cov_params(), np.outer(se, se), 1e-9, "HAC covariance")
        close(res.ssr, want.ssr, 0.0, 1e-10, "RSS")


def test_required_terms_are_refitted_with_the_searched_ones():
    df = frame(3, SERIES, n=60)
    mom, ranking = _search(_space(), df, rules=[ds.one_per_base(), ds.require("a[t]")])
    for f in ds.finalists(mom, df, ranking.leaders()):
        assert "a[t]" in f.terms
        assert list(f.to_statsmodels().model.exog_names) == [
            "const",
            "dummy[t]",
            "trend(start=2001Q3)[t]",
            *f.terms,
        ]
        want = oracle(df, mom.bound, f.idx, newey_west(mom.n))
        close(f.to_statsmodels().ssr, want.ssr, 0.0, 1e-10, "RSS")


def test_the_refit_fits_the_raw_target_far_from_zero_and_passes_the_rss_check():
    # D31: statsmodels is handed the target as the search binds it, not centred. A
    # level target thousands of standard deviations from zero is where statsmodels'
    # own coefficients lose accuracy (design §5.1, "Precision"); the RSS is
    # second-order in that error, so the check of design §10.1 still holds.
    X, y, F = brute.generate(1165, n=80, p=4, f=1)
    y = y + 7000.0 * y.std()
    df = frame_of(X, y, F)
    mom = ds.moments(space_of(1), df)
    ranking = ds.engine.naive()(mom, (1, 3), top=5)
    for f in ds.finalists(mom, df, ranking.leaders()):
        res = f.to_statsmodels()
        np.testing.assert_array_equal(res.model.endog, mom.bound.y.to_numpy())
        assert abs(res.ssr - f.rss) <= 1e-8 * f.rss
    assert abs(mom.bound.y.mean()) / mom.bound.y.std() > 5000


@pytest.mark.parametrize(("n", "lags"), [(10, 2), (52, 3), (100, 4), (101, 4), (1000, 6)])
def test_the_default_maxlags_is_the_newey_west_rule(n, lags):
    assert _refit.newey_west(n) == lags == newey_west(n)


@pytest.mark.parametrize("maxlags", [0, 1, 7])
def test_maxlags_takes_the_callers_value_and_records_it(maxlags):
    df = frame(4, SERIES, n=60)
    mom, ranking = _search(_space(), df)
    for f in ds.finalists(mom, df, ranking.leaders(), maxlags=maxlags):
        assert f.maxlags == maxlags
        want = oracle(df, mom.bound, f.idx, maxlags)
        se = np.sqrt(np.diag(want.cov_params()))
        close(f.to_statsmodels().cov_params(), want.cov_params(), np.outer(se, se), 1e-9, "cov")
        model = f.to_dazmodel()
        assert model.spec["uncertainty"]["covariance"]["type"] == "HAC"
        assert model.spec["uncertainty"]["covariance"]["maxlags"] == maxlags
        assert model.fit["params"]["cov_kwds"]["maxlags"] == maxlags


@pytest.mark.parametrize(
    ("maxlags", "error"),
    [(-1, ValueError), (True, TypeError), (1.5, TypeError), (2.0, TypeError), ("3", TypeError)],
)
def test_maxlags_is_an_integer_of_at_least_0(maxlags, error):
    df = frame(4, SERIES, n=60)
    mom, ranking = _search(_space(), df)
    with pytest.raises(error, match="maxlags"):
        ds.finalists(mom, df, ranking.leaders(), maxlags=maxlags)


# --- the RSS check --------------------------------------------------------------------------


def test_the_rss_check_straddles_a_relative_1e_8():
    # stage 1 = 1e8, so the limit is 1e8 * fl(1e-8) = 1.0 exactly and every RSS
    # below is a float exactly: 0.5e-8, 1e-8 (passes, at equality), the next float
    # above, and 2e-8, on both sides.
    stage1 = 1e8
    assert _refit.RSS_TOL * stage1 == 1.0
    for refit in (stage1, stage1 + 0.5, stage1 + 1.0, stage1 - 0.5, stage1 - 1.0):
        _refit.check_rss(refit, stage1, ("x[t]",))
    above = np.nextafter(stage1 + 1.0, math.inf)
    below = np.nextafter(stage1 - 1.0, -math.inf)
    for refit in (above, below, stage1 + 2.0, stage1 - 2.0, math.nan):
        with pytest.raises(ds.RefitError) as err:
            _refit.check_rss(refit, stage1, ("x[t]", "z[t-1]"))
        assert err.value.refit == refit or math.isnan(refit)
        assert err.value.stage1 == stage1
        assert err.value.terms == ("x[t]", "z[t-1]")
        assert repr(stage1) in str(err.value)
        assert repr(float(refit)) in str(err.value)


@pytest.mark.parametrize(("moved", "fails"), [(0.5e-8, False), (-0.5e-8, False), (2e-8, True)])
def test_a_refit_that_is_not_the_model_scored_fails_with_both_rss(monkeypatch, moved, fails):
    df = frame(5, SERIES, n=60)
    mom, ranking = _search(_space(), df)
    leaders = ranking.leaders()
    true = _refit.stage1_rss

    def stage1(moments, idx):
        return true(moments, idx) * (1.0 + moved)

    monkeypatch.setattr(_refit, "stage1_rss", stage1)
    if not fails:
        for f in ds.finalists(mom, df, leaders):
            assert f.rss == true(mom, f.idx) * (1.0 + moved)
        return
    with pytest.raises(ds.RefitError, match="relative 1e-08") as err:
        ds.finalists(mom, df, leaders)
    want = oracle(df, mom.bound, leaders.idx[0], newey_west(mom.n))
    assert err.value.terms == leaders.terms[0]
    assert err.value.stage1 == true(mom, leaders.idx[0]) * (1.0 + moved)
    close(err.value.refit, want.ssr, 0.0, 1e-10, "the refit's RSS in the error")


def test_the_stage_1_rss_is_the_ols_fit_from_the_moments_whatever_the_fit_step():
    # D21: a custom fit changes the shortlist only. The check compares the refit with
    # the OLS fit from the moments, which the built-in engine scored.
    def halved(batch, ctx):
        fit = ds.steps.OLS()(batch, ctx)
        return ds.Fitted(beta=fit.beta, rss=fit.rss / 2.0)

    df = frame(6, SERIES, n=60)
    mom = ds.moments(_space(), df)
    ranking = ds.engine.naive(fit=halved)(mom, (1, 2), rules=[ds.one_per_base()], top=3)
    for f, rss in zip(ds.finalists(mom, df, ranking.leaders()), ranking.leaders().rss, strict=True):
        assert f.rss == mom.fit(f.idx).rss
        assert f.rss == pytest.approx(2.0 * rss, rel=1e-12)


# --- the export ------------------------------------------------------------------------------


def _drivers(model: dm.Model) -> list[str]:
    return sorted({t["series"] for t in model.spec["terms"] if t["type"] == "series"})


@pytest.mark.parametrize("target_chain", ["", "logit, diff(lag=1)", "log"])
def test_the_exported_model_loads_and_predicts_as_the_refit_does(tmp_path, target_chain):
    df = frame(7, SERIES, n=60)
    mom, ranking = _search(_space(target_chain, holdout=6), df)
    bound = mom.bound
    holdout = bound.sample.holdout_periods
    h = len(holdout)
    for f in ds.finalists(mom, df, ranking.leaders()):
        path = tmp_path / f"{f.rank}.json"
        dm.ModelSet([f.to_dazmodel()]).save(path)
        model = dm.load(path)[0]
        assert model.id == f.to_dazmodel().id
        assert model.name == f"y-{f.rank}"
        assert model.fit["sample"] == {
            "start": bound.sample.start,
            "end": bound.sample.end,
            "n": bound.sample.n,
        }
        res = f.to_statsmodels()
        assert dict(model.coefficients) == pytest.approx(dict(res.params), rel=0, abs=0)

        scenario = df.loc[holdout, _drivers(model)]
        got = model.predict({"s": scenario}, what="link", levels=[0.9])
        new = by_hand(df, bound, f.idx, holdout)
        want = res.get_prediction(new).summary_frame(alpha=0.1)
        gap = float(res.resid.iloc[-1])
        anchoring = gap * 0.5 ** np.arange(1, h + 1)  # dazmodel §8.3, decay 0.5
        scale = np.abs(want["mean"]).max() + res.resid.std()
        close(got.mean, want["mean"] + anchoring, scale, 1e-10, "the path on the model's scale")
        close(
            got.upper[0] - got.mean,
            want["obs_ci_upper"] - want["mean"],
            scale,
            1e-10,
            "the interval's half-width",
        )
        if target_chain == "":
            levels = model.predict({"s": scenario}, levels=())
            close(levels.mean, got.mean, scale, 1e-12, "the levels of an identity chain")


def test_a_frame_other_than_the_one_bound_is_refused_by_the_export():
    df = frame(8, SERIES, n=60)
    mom, ranking = _search(_space(), df)
    other = df.copy()
    other.iloc[30, other.columns.get_loc("a")] += 0.01
    other.iloc[30, other.columns.get_loc("b")] += 0.01
    other.iloc[30, other.columns.get_loc("c")] += 0.01
    with pytest.raises(dm.ValidationError):
        ds.finalists(mom, other, ranking.leaders())


def test_every_model_says_it_was_selected_and_carries_its_expected_signs():
    rng = np.random.default_rng(9)
    df = frame(9, SERIES, n=80)
    y = 1.0 + 2.0 * df["a"] - 3.0 * df["b"].diff() + 0.02 * rng.standard_normal(len(df))
    df["y"] = y.fillna(1.0)
    space = _space(signs={"a": 1, "b": 1})
    rules = [ds.one_per_base(), ds.sign("b", -1, chain="diff(lag=1)")]
    mom = ds.moments(space, df)
    ranking = ds.engine.naive()(mom, (1, 2), rules=rules, top=10, variants=2)
    expected = {("a", ""): 1, ("b", ""): 1, ("b", "diff(lag=1)"): -1, ("c", ""): 0}
    expected |= {("a", "diff(lag=1)"): 1, ("c", "diff(lag=1)"): 0}
    seen = set()
    for f in ds.finalists(mom, df, ranking.leaders(), rules=rules):
        model = f.to_dazmodel()
        assert model.provenance["inference"] == "post_selection_naive"
        assert model.provenance["producer"] == f"dazsubset {ds.__version__}"
        terms = [mom.terms[j] for j in f.idx]
        for term in terms:
            sign = expected[(term.series, str(term.chain))]
            assert model.inputs[term.series]["expected_sign"] == sign
            seen.add((term.series, sign))
        assert "expected_sign" not in model.inputs["dummy"]
        assert set(model.inputs) == {"dummy", *(t.series for t in terms)}
        for series in model.inputs:
            assert len(model.inputs[series]["range"]) == 2
    assert {("a", 1), ("b", -1)} <= seen


def test_finalists_are_ranked_and_named_after_the_target_series():
    df = frame(10, SERIES, n=60)
    mom, ranking = _search(_space("logit, diff(lag=1)"), df)
    leaders = ranking.leaders()
    finals = ds.finalists(mom, df, leaders)
    assert [f.rank for f in finals] == list(range(1, len(leaders) + 1))
    for i, f in enumerate(finals):
        assert f.idx == leaders.idx[i]
        assert f.terms == leaders.terms[i]
        assert f.k == leaders.k[i]
        assert f.score == leaders.score[i]
        assert f.family == leaders.family[i]
        model = f.to_dazmodel()
        assert model.name == f"y-{f.rank}"
        assert model.fit["score"] == f.score
        target = {"series": "y", "chain": [dict(o) for o in mom.target.chain]}
        assert model.to_dict()["spec"]["target"] == target
        renamed = f.to_dazmodel("default_rate-7", provenance={"search": "sha256:" + "0" * 64})
        assert renamed.name == "default_rate-7"
        assert renamed.id == model.id
        assert renamed.provenance["search"] == "sha256:" + "0" * 64
        assert renamed.provenance["inference"] == "post_selection_naive"
        assert f.to_dazmodel() is model
        assert "search" not in model.provenance
        assert "summary" not in repr(f)
        f.to_statsmodels().summary()


def test_a_ranking_without_families_has_finalists_without_one():
    df = frame(10, SERIES, n=60)
    mom = ds.moments(_space(), df)
    ranking = ds.engine.naive(keep=ds.steps.TopN())(mom, 1, top=2)
    finals = ds.finalists(mom, df, ranking)
    assert [f.family for f in finals] == [None] * len(ranking)


@pytest.mark.parametrize("key", ["producer", "inference"])
def test_the_producer_and_the_inference_are_not_the_callers(key):
    df = frame(10, SERIES, n=60)
    mom, ranking = _search(_space(), df)
    f = ds.finalists(mom, df, ranking.leaders())[0]
    with pytest.raises(ValueError, match=key):
        f.to_dazmodel(provenance={key: "naive"})


def test_a_name_alone_renames_the_model_and_provenance_must_be_a_mapping():
    # Stage 9, coverage: a new name with the provenance as it was, and a provenance
    # that is not a mapping refused by type, before any model is built.
    df = frame(10, SERIES, n=60)
    mom, ranking = _search(_space(), df)
    f = ds.finalists(mom, df, ranking.leaders())[0]
    model = f.to_dazmodel()
    renamed = f.to_dazmodel("default_rate-2")
    assert renamed.name == "default_rate-2"
    assert renamed.id == model.id
    expected = model.to_dict() | {"name": "default_rate-2"}
    assert renamed.to_dict() == expected
    for provenance in (["search", "x"], "search", 1):
        with pytest.raises(TypeError, match="provenance is a mapping"):
            f.to_dazmodel(provenance=provenance)


# --- the covariance (#29) --------------------------------------------------------------------


def _asymmetry(C: np.ndarray) -> float:
    """The largest |Cij - Cji| in units of sqrt(|Cii Cjj|), dazmodel's measure (§5.3)."""
    d = np.abs(np.diag(C))
    return float(np.max(np.abs(C - C.T) / np.sqrt(np.outer(d, d))))


def _skewed(C: np.ndarray, by: float) -> np.ndarray:
    """`C` with its entry (0, -1) moved by `by` sqrt(|C00 Cnn|): asymmetric by `by` more."""
    C = np.array(C, dtype=np.float64)
    C[0, -1] += by * math.sqrt(abs(C[0, 0] * C[-1, -1]))
    return C


def _skew_refits(monkeypatch, by: float, *, symmetrise: bool = True) -> list[np.ndarray]:
    """Make every refit's HAC covariance asymmetric by `by` more, before `_symmetrise`.

    Whether statsmodels' own rounding passes 1e-10 depends on the BLAS: seed 24683's
    was 3e-10 on macOS and 5.4e-11 on Linux and Windows (#35). The skew is written
    where `_symmetrise` reads, `cov_params_default` of the results the wrapper holds,
    so both sides of the tolerance are met on every platform. Returns the matrices
    skewed, in refit order; with ``symmetrise=False`` they are exported as they are.
    """
    seen = []
    symmetrise_ = _refit._symmetrise

    def skew(result):
        inner = result._results
        inner.cov_params_default = _skewed(inner.cov_params_default, by)
        seen.append(np.array(inner.cov_params_default))
        if symmetrise:
            symmetrise_(result)

    monkeypatch.setattr(_refit, "_symmetrise", skew)
    return seen


def _leader(seed: int):
    space, df = declaration(holdout=0), data(seed, n=36)
    mom = ds.moments(space, df)
    ranking = ds.engine.naive()(mom, (1, 2), top=1, variants=1)
    return df, mom, ranking.leaders()


@pytest.mark.parametrize(("by", "beyond"), [(None, False), (1e-12, False), (1e-9, True)])
def test_issue_29_the_hac_covariance_is_written_symmetrised(tmp_path, monkeypatch, by, beyond):
    # statsmodels' HAC sandwich is symmetric only to rounding: the leader of seed 1
    # differs from its transpose by about 4e-15 of sqrt(|Cii Cjj|), below dazmodel's
    # 1e-10 (dazmodel §5.3). A nearly collinear coefficient took it past 1e-10 on some
    # platforms only (#29, #35), so the test moves one entry by a known amount instead.
    df, mom, leaders = _leader(1)
    (idx,) = leaders.idx
    C = np.asarray(oracle(df, mom.bound, idx, newey_west(mom.n)).cov_params())
    assert _asymmetry(C) < 1e-10
    if by is not None:
        C = _skewed(C, by)
        seen = _skew_refits(monkeypatch, by)
    assert (_asymmetry(C) > 1e-10) is beyond
    (f,) = ds.finalists(mom, df, leaders)
    if by is not None:
        (refit,) = seen
        np.testing.assert_array_equal(refit, C)  # the package's refit is the oracle's

    path = tmp_path / "m.json"
    dm.ModelSet([f.to_dazmodel()]).save(path)
    written = np.array(dm.load(path)[0].spec["uncertainty"]["covariance"]["matrix"])
    np.testing.assert_array_equal(written, (C + C.T) / 2)
    np.testing.assert_array_equal(written, written.T)
    np.testing.assert_array_equal(np.diag(written), np.diag(C))
    # D35: the file differs from statsmodels by rounding only, at most |C - C'|/2.
    assert np.all(np.abs(written - C) <= np.abs(C - C.T) / 2 + np.spacing(np.abs(C)))
    # The refit a reviewer is given holds the matrix written, and statsmodels' errors.
    res = f.to_statsmodels()
    np.testing.assert_array_equal(np.asarray(res.cov_params()), written)
    np.testing.assert_array_equal(np.asarray(res.bse), np.sqrt(np.diag(C)))


@pytest.mark.parametrize(("by", "refused"), [(1e-12, False), (1e-9, True)])
def test_issue_29_dazmodel_refuses_the_covariance_unsymmetrised(monkeypatch, by, refused):
    # The oracle that #29 was real: exported as statsmodels gives it, a covariance
    # asymmetric past 1e-10 of sqrt(|Cii Cjj|) is refused by `dm.from_statsmodels`
    # (dazmodel §5.3), and one below it is not.
    df, mom, leaders = _leader(1)
    seen = _skew_refits(monkeypatch, by, symmetrise=False)
    if refused:
        with pytest.raises(ValueError, match="symmetric"):
            ds.finalists(mom, df, leaders)
    else:
        (f,) = ds.finalists(mom, df, leaders)
        written = np.array(f.to_dazmodel().spec["uncertainty"]["covariance"]["matrix"])
        np.testing.assert_array_equal(written, seen[0])
    (C,) = seen
    assert (_asymmetry(C) > 1e-10) is refused


def test_issue_29_a_search_whose_finalists_have_an_asymmetric_hac_covariance_is_saved(
    tmp_path, monkeypatch
):
    # About 1 search in 300 of these frames (seeds 0 to 299, top=3) met #29 on macOS,
    # seed 25 among them; every finalist is made asymmetric past 1e-10 here, so the
    # search is saved through `ds.search` and `save` whatever the platform's rounding.
    space, df = declaration(holdout=0), data(25, n=36)
    seen = _skew_refits(monkeypatch, 1e-9)
    res = ds.search(space, df, (1, 2), top=3)
    path = tmp_path / "search.json"
    res.save(path)
    loaded = dm.load(path)
    assert [m.id for m in loaded] == [f.to_dazmodel().id for f in res]
    assert len(seen) == len(res) == 3
    for f, model, C in zip(res, loaded, seen, strict=True):
        assert _asymmetry(C) > 1e-10
        oracle_C = oracle(df, res.moments.bound, f.idx, newey_west(res.moments.n)).cov_params()
        np.testing.assert_array_equal(C, _skewed(oracle_C, 1e-9))
        written = np.array(model.spec["uncertainty"]["covariance"]["matrix"])
        np.testing.assert_array_equal(written, (C + C.T) / 2)


# --- refusals --------------------------------------------------------------------------------


def test_the_arguments_are_checked():
    df = frame(11, SERIES, n=60)
    mom, ranking = _search(_space(), df)
    with pytest.raises(TypeError, match=r"ds\.Moments"):
        ds.finalists(mom.bound, df, ranking)
    with pytest.raises(TypeError, match="Ranking"):
        ds.finalists(mom, df, list(ranking.idx))
    with pytest.raises(TypeError, match="DataFrame"):
        ds.finalists(mom, df.to_dict(), ranking)
    other = ds.moments(_space(holdout=0), df.drop(columns="c"))
    with pytest.raises(ValueError, match="not of these moments"):
        ds.finalists(other, df, ranking.leaders())


def test_a_finalist_needs_more_rows_than_coefficients():
    # K = 4 terms + the constant = n = 5: scored by RSS, which needs no residual, but a
    # refit with no degree of freedom has no covariance (design §8.1, D30).
    index = pd.period_range("2000Q1", periods=5, freq="Q")
    rng = np.random.default_rng(12)
    df = pd.DataFrame(rng.standard_normal((5, 5)), index=index, columns=["y", *"abcd"])
    space = ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]})
    mom = ds.moments(space, df)
    ranking = ds.engine.naive(score=ds.steps.RSS(), keep=ds.steps.TopN())(mom, 4, top=1)
    with pytest.raises(ValueError, match="more rows than coefficients"):
        ds.finalists(mom, df, ranking)


def test_a_collinear_subset_has_no_refit():
    # A custom fit that refuses nothing scores the collinear triple x0, x1, x0 - x1
    # (design §5.3); the moments refuse it, so there is nothing to refit.
    def everything(batch, ctx):
        return ds.Fitted(beta=np.zeros(batch.idx.shape), rss=np.ones(len(batch.idx)))

    X, y, F = brute.generate(13, n=40, p=3, collinear=True)
    df = frame_of(X, y, F)
    mom = ds.moments(space_of(0), df)
    ranking = ds.engine.naive(fit=everything, keep=ds.steps.TopN())(mom, 3, top=1)
    assert ranking.idx == ((0, 1, 2),)
    with pytest.raises(ValueError, match="collinear"):
        ds.finalists(mom, df, ranking)
