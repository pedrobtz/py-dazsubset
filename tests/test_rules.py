"""The rules of design §7.2: each one's verdict on every subset, as data, and its limits.

Oracles (`tests/rulebrute.py`): for every subset of a generated space, a plain-Python
predicate over the terms' metadata for the structural rules; NumPy partial
correlations (residuals on ``[1, F]`` by lstsq, then `numpy.corrcoef`) for
`max_abs_corr`; statsmodels' `variance_inflation_factor` for `max_vif`; statsmodels
OLS estimates for the signs; `brute.fit`'s rank for collinearity. Each search keeps
every subset it scores (`top` above the count), so the scored set is compared whole.
Thresholds drawn from the data sit between two neighbouring values of the oracle's
statistic, never within rounding of one. The round trip is `json` through
`rule_from_dict`.
"""

from __future__ import annotations

import itertools
import json
import math
import types

import brute
import numpy as np
import pandas as pd
import pytest
import rulebrute
from frames import frame
from hypothesis import example, given
from hypothesis import strategies as st
from spaces import frame_of, space_of

import dazsubset as ds
from dazsubset import _engine, _rules

SERIES = ["a", "b", "c"]
TERMS = [
    name
    for s in SERIES
    for name in (f"{s}[t]", f"{s}[t-1]", f"diff({s}, lag=1)[t]", f"diff({s}, lag=1)[t-1]")
]
TAGS = {"rates": ["a", "b"], "housing": ["b", "c"]}
ALL = 10_000  # a `top` above every count here: the search keeps what it scores


def frame_space(seed, *, fixed=False, signs=None, n=36):
    """Series a, b, c, each through '' and diff(lag=1) at lags 0 and 1: twelve terms.

    The terms of one series hold design §5.3's exactly collinear triples. With
    `fixed`, a series d is a fixed term.
    """
    names = ["y", *SERIES, *(["d"] if fixed else [])]
    space = ds.Candidates(
        "y",
        chains={"*": ["", "diff(lag=1)"]},
        lags={"*": range(2)},
        tags=TAGS,
        signs=signs or {},
        fixed=["d"] if fixed else [],
    )
    return ds.moments(space, frame(seed, names, n=n))


def arrays(seed, n, p, f, *, collinear=False, signs=None):
    """`brute.generate`'s arrays as series x0, x1, ... of one term each, f0, ... fixed."""
    X, y, F = brute.generate(seed, n=n, p=p, f=f, collinear=collinear)
    space = ds.Candidates(
        "y",
        chains={"*": [""]},
        lags={"*": [0]},
        fixed=[f"f{i}" for i in range(f)],
        signs=signs or {},
    )
    return ds.moments(space, frame_of(X, y, F))


def search(mom, rules, k=(1, 3), **kw):
    """Every subset the rules let through: `TopN` with `top` above every count."""
    return ds.engine.numpy(**({"keep_step": ds.steps.TopN()} | kw))(mom, k=k, rules=rules, top=ALL)


def scored_by_size(ranking, k):
    return set(ranking.by_size(k).idx)


# --- the structural rules ----------------------------------------------------------------


@st.composite
def structural(draw):
    rules = []
    if draw(st.booleans()):
        rules.append(ds.require(draw(st.sampled_from(SERIES))))
    if draw(st.booleans()):
        rules.append(ds.require(draw(st.sampled_from(TERMS))))
    if draw(st.booleans()):
        rules.append(ds.exclude(draw(st.sampled_from(SERIES + TERMS))))
    if draw(st.booleans()):
        rules.append(ds.one_per_base())
    for quota in (ds.at_least, ds.at_most):
        if draw(st.booleans()):
            m = draw(st.integers(0, 3))
            if draw(st.booleans()):
                rules.append(quota(m, tag=draw(st.sampled_from(sorted(TAGS)))))
            else:
                of = draw(st.lists(st.sampled_from(SERIES), min_size=1, max_size=3, unique=True))
                rules.append(quota(m, of=of))
    return draw(st.permutations(rules))


def contradiction(space, rules):
    """Whether the oracle sees rules that no model can hold: a required term or series excluded."""
    excluded = set()
    for r in rules:
        if r["rule"] == "exclude":
            excluded |= rulebrute._named(space, r["name"])
    for r in rules:
        if r["rule"] == "require" and rulebrute._named(space, r["name"]) <= excluded:
            return True
    return False


@given(seed=st.integers(0, 2**32 - 1), rules=structural(), fixed=st.booleans())
def test_structural_rules_admit_exactly_what_their_predicate_admits(seed, rules, fixed):
    mom = frame_space(seed, fixed=fixed)
    space = rulebrute.Space.of(mom)
    data = [r.to_dict() for r in rules]
    try:
        ranking = search(mom, rules)
    except ds.RuleError:
        assert contradiction(space, data)
        return
    except ValueError as err:  # nothing admitted at any size is refused (#52)
        assert "admit no subset" in str(err)
        assert not any(rulebrute.models(space, data, k) for k in (1, 2, 3))
        return
    assert not contradiction(space, data)
    for k in (1, 2, 3):
        admitted = rulebrute.models(space, data, k)
        assert ranking.counts[k] == len(admitted), f"k={k}: the count"
        assert ranking.attrition[k].admitted == len(admitted), f"k={k}: admitted"
        scored = {m for m in admitted if not rulebrute.collinear(space, m)}
        assert scored_by_size(ranking, k) == scored, f"k={k}: the subsets scored"
        assert ranking.attrition[k].collinear == len(admitted) - len(scored)


@given(seed=st.integers(0, 2**32 - 1), rules=structural())
def test_admits_is_the_structural_predicate_on_any_model(seed, rules):
    # Mutation testing (Stage 9): `RuleSet.admits`, which a custom step reads as
    # ``ctx.rules``, judged on every model of one to four terms in either order, the
    # ones without the required terms or series included. The default enumeration
    # hands it only the models it admits, so the search alone cannot tell.
    mom = frame_space(seed)
    space = rulebrute.Space.of(mom)
    data = [r.to_dict() for r in rules]
    try:
        rs = ds.rules.ruleset(rules, mom, (1, 3))
    except ds.RuleError:
        assert contradiction(space, data)
        return
    for width in (1, 2, 3, 4):
        idx = np.array(list(itertools.combinations(range(space.p), width)), dtype=np.intp)
        expected = [rulebrute.admits(space, data, m) for m in idx.tolist()]
        assert rs.admits(idx).tolist() == expected, f"width {width}"
        assert rs.admits(idx[:, ::-1].copy()).tolist() == expected, f"width {width}, reversed"
    assert rs.admits(np.zeros((0, 2), dtype=np.intp)).tolist() == []


class Spy(ds.steps.Combinations):
    """The default enumeration, recording what it yields."""

    def __init__(self):
        self.seen = []

    def __call__(self, ctx):
        for idx in super().__call__(ctx):
            self.seen.append((ctx.k, idx.copy()))
            yield idx


@given(
    seed=st.integers(0, 2**32 - 1),
    rules=structural(),
    batch=st.sampled_from([1, 3, 50, 500_000]),
)
def test_the_enumeration_yields_each_admitted_subset_once_and_nothing_else(seed, rules, batch):
    mom = frame_space(seed)
    space = rulebrute.Space.of(mom)
    data = [r.to_dict() for r in rules]
    spy = Spy()
    try:
        ds.engine.numpy(enumerate_step=spy, batch=batch)(mom, k=(1, 3), rules=rules, top=1)
    except ds.RuleError:
        assert contradiction(space, data)
        return
    except ValueError as err:  # nothing admitted at any size is refused (#52)
        assert "admit no subset" in str(err)
        assert not any(rulebrute.models(space, data, k) for k in (1, 2, 3))
        return
    req = rulebrute.required(space, data)
    for k in (1, 2, 3):
        rows = [tuple(sorted((*r, *req))) for kk, idx in spy.seen if kk == k for r in idx.tolist()]
        assert len(rows) == len(set(rows)), f"k={k}: a subset yielded twice"
        assert set(rows) == set(rulebrute.models(space, data, k)), f"k={k}"


def test_a_required_term_is_in_every_model_and_not_counted_in_k():
    mom = frame_space(1)
    ranking = search(mom, [ds.require("b[t]"), ds.one_per_base()], k=(1, 2))
    b = mom.bound.X.columns.get_loc("b[t]")
    assert all(b in m for m in ranking.idx)
    assert {len(m) for m in ranking.by_size(1).idx} == {2}
    assert {len(m) for m in ranking.by_size(2).idx} == {3}
    # Under one_per_base, no other term of b enters: 8 terms of a and c remain.
    assert ranking.counts[1] == 8 and ranking.counts[2] == 16
    of_b = ("b[", "diff(b,")
    assert all(sum(t.startswith(of_b) for t in names) == 1 for names in ranking.terms)


# --- max_abs_corr ------------------------------------------------------------------------


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(14, 40),
    p=st.integers(2, 7),
    f=st.integers(0, 2),
    collinear=st.booleans(),
    at=st.floats(0, 1, exclude_max=True),
)
# #71: 1 - r² of 8.4e-10, full rank but below the pivot tolerance, so refused.
@example(seed=24795, n=14, p=2, f=0, collinear=False, at=0.0)
def test_max_abs_corr_admits_what_the_partial_correlation_admits(seed, n, p, f, collinear, at):
    mom = arrays(seed, n, p, f, collinear=collinear and p >= 3)
    space = rulebrute.Space.of(mom)
    pairs = [space.corr[a, b] for a in range(p) for b in range(a + 1, p)]
    r = rulebrute.between(pairs, at)
    if r is None:
        r = 1.0
    ranking = search(mom, [ds.max_abs_corr(r)])
    for k in (1, 2, 3):
        admitted = set(rulebrute.models(space, [], k))
        rejected = {m for m in admitted if rulebrute.worst_corr(space, m) > r}
        scored = {m for m in admitted - rejected if not rulebrute.collinear(space, m)}
        assert scored_by_size(ranking, k) == scored, f"k={k}, r={r}"
        assert ranking.attrition[k].rejected["max_abs_corr"] == len(rejected)


@pytest.mark.parametrize("deficit", [1e-9, 5e-9, 2e-8, 1e-6])
def test_the_collinear_oracle_is_the_pivot_test(deficit):
    # #71: collinear means a pivot 1 - R²_j below 1e-8 (design §5.3), not a rank
    # deficiency. Two columns whose 1 - r² is `deficit` exactly (orthonormal parts) are
    # collinear below 1e-8 and not above it, for the oracle and for the fit alike.
    n = 30
    q = np.linalg.qr(
        np.column_stack([np.ones(n), np.random.default_rng(1).standard_normal((n, 3))])
    )[0]
    u = q[:, 1]
    v = math.sqrt(1.0 - deficit) * q[:, 1] + math.sqrt(deficit) * q[:, 2]
    mom = ds.moments(space_of(0), frame_of(np.column_stack([u, v]), q[:, 3] + u, np.empty((n, 0))))
    space = rulebrute.Space.of(mom)
    np.testing.assert_allclose(rulebrute.pivots(space, (0, 1)), [1.0, deficit], rtol=1e-6)
    assert rulebrute.collinear(space, (0, 1)) is (deficit < 1e-8)
    assert mom.fit([0, 1]).ok is (deficit >= 1e-8)
    assert not rulebrute.collinear(space, (1,))


def trended(case, n=80, seed=0):
    """Two candidates and a fixed trend, the cases design D28 was decided on."""
    rng = np.random.default_rng(seed)
    t = np.arange(1.0, n + 1)

    def cycle():
        e = rng.standard_normal(n)
        out = np.empty(n)
        out[0] = e[0]
        for i in range(1, n):
            out[i] = 0.7 * out[i - 1] + e[i]
        return out

    if case == "independent cycles, shared trend":
        x0, x1 = t / 6 + cycle(), t / 6 + cycle()
    elif case == "shared cycle, opposite trends":
        c = cycle()
        x0, x1 = t / 40 + c, -t / 40 + c + 0.05 * rng.standard_normal(n)
    elif case == "near duplicates":
        x0 = t / 8 + cycle()
        x1 = x0 + 0.2 * rng.standard_normal(n)
    else:  # both nearly the trend
        x0, x1 = t + 0.1 * rng.standard_normal(n), t + 0.1 * rng.standard_normal(n)
    y = 0.3 * x0 - 0.2 * x1 + rng.standard_normal(n)
    index = pd.period_range("2000Q1", periods=n, freq="Q")
    df = pd.DataFrame({"y": y, "x0": x0, "x1": x1}, index=index)
    space = ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]}, fixed=[ds.trend("2000Q1")])
    return ds.moments(space, df), x0, x1


CASES = [
    # (case, |plain correlation| above 0.8, |partial| above 0.8)
    ("independent cycles, shared trend", True, False),
    ("shared cycle, opposite trends", False, True),
    ("near duplicates", True, True),
    ("both nearly the trend", True, False),
]


@pytest.mark.parametrize(("case", "plain_high", "partial_high"), CASES)
def test_max_abs_corr_reads_the_correlation_given_the_fixed_terms(case, plain_high, partial_high):
    mom, x0, x1 = trended(case)
    plain = abs(np.corrcoef(x0, x1)[0, 1])
    partial = rulebrute.Space.of(mom).corr[0, 1]
    assert (plain > 0.8) == plain_high and (partial > 0.8) == partial_high, (plain, partial)
    ranking = search(mom, [ds.max_abs_corr(0.8)], k=2)
    assert (ranking.attrition[2].rejected["max_abs_corr"] == 1) == partial_high


@pytest.mark.parametrize(("case", "plain_high", "partial_high"), CASES)
def test_max_abs_corr_straddles_its_limit(case, plain_high, partial_high):
    mom, _, _ = trended(case)
    c = rulebrute.Space.of(mom).corr[0, 1]
    above = search(mom, [ds.max_abs_corr(min(c * (1 + 1e-6), 1.0))], k=2)
    below = search(mom, [ds.max_abs_corr(c * (1 - 1e-6))], k=2)
    assert above.idx == ((0, 1),) and above.attrition[2].rejected["max_abs_corr"] == 0
    assert below.idx == () and below.attrition[2].rejected["max_abs_corr"] == 1


def test_a_correlation_equal_to_the_limit_passes():
    mom, _, _ = trended("near duplicates")
    c = float(ds.rules.ruleset([ds.max_abs_corr(1.0)], mom)._corr[0, 1])
    at = search(mom, [ds.max_abs_corr(c)], k=2)
    under = search(mom, [ds.max_abs_corr(float(np.nextafter(c, 0.0)))], k=2)
    assert at.idx == ((0, 1),) and under.idx == ()


def orthogonal(n=64, tilt=0.0):
    """Two candidates whose sample correlation is exactly 0 (n a power of two), or tilted."""
    t = np.arange(n)
    x0 = np.where(t % 2, 1.0, -1.0)
    x1 = np.where((t // 2) % 2, 1.0, -1.0) + tilt * x0
    y = x0 - x1 + np.where((t // 4) % 2, 1.0, -1.0)
    index = pd.period_range("2000Q1", periods=n, freq="Q")
    df = pd.DataFrame({"y": y, "x0": x0, "x1": x1}, index=index)
    return ds.moments(ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]}), df)


def test_a_vif_equal_to_the_limit_passes():
    # Orthogonal columns have VIFs of exactly 1, the least max_vif allows.
    assert search(orthogonal(), [ds.max_vif(1)], k=2).idx == ((0, 1),)
    assert search(orthogonal(tilt=0.01), [ds.max_vif(1)], k=2).idx == ()
    assert search(orthogonal(), [ds.max_abs_corr(0)], k=2).idx == ((0, 1),)
    assert search(orthogonal(tilt=0.01), [ds.max_abs_corr(0)], k=2).idx == ()


@pytest.mark.parametrize("seed", range(12))
def test_issue_55_one_term_without_fixed_terms_has_a_vif_of_exactly_1(seed):
    # Its VIF is 1/(1 - R^2) on the constant alone, exactly 1; n (G_SS^-1)_jj gave
    # 1 + 4e-16 or 1 - 3e-16, so max_vif(1) rejected some one-term models (D43).
    X, y, F = brute.generate(seed, n=30, p=6)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    got = search(mom, [ds.max_vif(1)], k=1).attrition[1]
    assert (got.rejected["max_vif"], got.scored) == (0, 6)


def test_issue_55_a_fixed_or_a_required_term_gives_one_term_a_vif_above_1():
    # Not exactly 1 then: the VIF is of the term on the fixed terms, or on the others.
    X, y, F = brute.generate(3, n=30, p=6, f=1)
    mom = ds.moments(space_of(1), frame_of(X, y, F))
    assert search(mom, [ds.max_vif(1)], k=1).attrition[1].scored == 0
    X, y, F = brute.generate(3, n=30, p=6)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    got = search(mom, [ds.max_vif(1), ds.require("x0[t]")], k=1).attrition[1]
    assert (got.rejected["max_vif"], got.scored) == (5, 0)


def test_a_term_the_fixed_terms_explain_has_no_correlation_and_is_collinear():
    # x2 is the fixed term f0 rescaled: nothing of it is left once f0 is partialled out,
    # so its correlations are not read, and the pivot test refuses it (design §5.3).
    X, y, F = brute.generate(4, n=30, p=3, f=1)
    X[:, 2] = 2.0 * F[:, 0] - 1.0
    mom = ds.moments(space_of(1), frame_of(X, y, F))
    got = search(mom, [ds.max_abs_corr(0.0)], k=2).attrition[2]
    assert got.rejected["max_abs_corr"] == 1  # (x0, x1), which are correlated
    assert got.collinear == 2 and got.scored == 0  # (x0, x2) and (x1, x2)


@pytest.mark.parametrize("j", [0, 2])
def test_a_term_nearly_explained_by_the_fixed_terms_has_no_correlation_whatever_its_place(j):
    # Mutation testing (Stage 9): x_j is f0 rescaled plus a trace of noise, so its own
    # pivot given f0, about 2e-11, is below tol, and its residual is that noise. Its
    # correlations are 0, first or last in a pair, and the pivot test refuses it: of
    # the pairs, the one without it is rejected by max_abs_corr(0), the two with it are
    # collinear; the model of all three is rejected by max_abs_corr(0), for its other pair.
    X, y, F = brute.generate(4, n=30, p=3, f=1)
    noise = np.random.default_rng(4).standard_normal(30)
    X[:, j] = 2.0 * F[:, 0] - 1.0 + 1e-5 * noise
    mom = ds.moments(space_of(1), frame_of(X, y, F))
    assert 0 < mom.G[j, j] / mom.n < 1e-10
    ranking = search(mom, [ds.max_abs_corr(0.0)], k=(2, 3))
    two, three = ranking.attrition[2], ranking.attrition[3]
    assert two.rejected["max_abs_corr"] == 1
    assert two.collinear == 2 and two.scored == 0
    assert three.rejected["max_abs_corr"] == 1 and three.collinear == 0


def test_a_term_whose_own_pivot_equals_tol_has_its_correlations_read():
    # Mutation testing (Stage 9): the pivot test admits a pivot equal to tol (design
    # §5.3), so max_abs_corr reads that term's correlations. tol is set to the smallest
    # of the terms' own pivots, G_jj / n, about 1: every pair is then collinear to the
    # pivot test, but max_abs_corr(0), which comes first, rejects every pair.
    X, y, F = brute.generate(6, n=30, p=3, f=0)
    df = frame_of(X, y, F)
    first = ds.moments(space_of(0), df)
    tol = float(np.min(np.diagonal(first.G) / first.n))
    mom = ds.moments(space_of(0), df, tol=tol)
    assert mom.fit([int(np.argmin(np.diagonal(first.G)))]).ok
    got = search(mom, [ds.max_abs_corr(0.0)], k=2).attrition[2]
    assert got.rejected["max_abs_corr"] == 3 and got.collinear == 0


def test_a_correlation_rounded_above_1_is_1():
    # Mutation testing (Stage 9): |G_01| / (√G_00 √G_11) of these moments rounds to
    # 1 + 2.2e-16 in IEEE arithmetic (each step correctly rounded, so on every platform);
    # by Cauchy-Schwarz a correlation is at most 1. The moments are given directly: those
    # of x1 = 3 x0 + 1 round differently under OpenBLAS and Accelerate.
    a, b, c = 30.000000000000004, 30.000000000000004, 29.999999999999996
    G = np.array([[a, b], [b, c]])
    assert b / (np.sqrt(a) * np.sqrt(c)) > 1.0
    moments = types.SimpleNamespace(G=G, n=30, tol=1e-8)
    assert _rules._partial_corr(moments).tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_a_pair_nearly_the_fixed_trend_is_caught_by_max_vif_not_max_abs_corr():
    mom, _, _ = trended("both nearly the trend")
    ranking = search(mom, [ds.max_abs_corr(0.8), ds.max_vif(5)], k=2)
    counts = ranking.attrition[2]
    assert dict(counts.rejected) == {"max_abs_corr": 0, "max_vif": 1} and counts.collinear == 0


# --- max_vif -----------------------------------------------------------------------------


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(14, 40),
    p=st.integers(1, 7),
    f=st.integers(0, 2),
    collinear=st.booleans(),
    at=st.floats(0, 1, exclude_max=True),
)
def test_max_vif_admits_what_statsmodels_vif_admits(seed, n, p, f, collinear, at):
    mom = arrays(seed, n, p, f, collinear=collinear and p >= 3)
    space = rulebrute.Space.of(mom)
    every = [m for k in (1, 2, 3) for m in rulebrute.models(space, [], k)]
    worst = {m: max(rulebrute.vifs(space, m)) for m in every if not rulebrute.collinear(space, m)}
    v = rulebrute.between(worst.values(), at)
    if v is None:
        v = 1.0 if not worst else max(worst.values()) * 2
    ranking = search(mom, [ds.max_vif(v)])
    for k in (1, 2, 3):
        admitted = rulebrute.models(space, [], k)
        fits = {m: w for m, w in worst.items() if len(m) == k}
        rejected = {m for m, w in fits.items() if w > v}
        assert scored_by_size(ranking, k) == set(fits) - rejected, f"k={k}, v={v}"
        assert ranking.attrition[k].rejected["max_vif"] == len(rejected)
        assert ranking.attrition[k].collinear == len(admitted) - len(fits)


@pytest.mark.parametrize("f", [0, 1, 2])
def test_max_vif_straddles_its_limit(f):
    mom = arrays(5, 30, 2, f)
    space = rulebrute.Space.of(mom)
    v = max(rulebrute.vifs(space, (0, 1)))
    assert v > 1.0
    above = search(mom, [ds.max_vif(v * (1 + 1e-7))], k=2)
    below = search(mom, [ds.max_vif(v * (1 - 1e-7))], k=2)
    assert above.idx == ((0, 1),) and above.attrition[2].rejected["max_vif"] == 0
    assert below.idx == () and below.attrition[2].rejected["max_vif"] == 1


# --- signs -------------------------------------------------------------------------------


def compare_signs(mom, rules, sizes):
    """The scored subsets against statsmodels' estimates, leaving out estimates near 0."""
    space = rulebrute.Space.of(mom)
    data = [r.to_dict() for r in rules]
    expected = rulebrute.signs(space, data)
    ranking = search(mom, rules, k=(sizes[0], sizes[-1]))
    for k in sizes:
        admitted = rulebrute.models(space, data, k)
        keep, reject, unsure = set(), set(), set()
        for m in admitted:
            if rulebrute.collinear(space, m):
                continue
            beta = rulebrute.params(space, m)
            effect = np.abs(beta) * rulebrute.scale(space, m)
            signed = [i for i, j in enumerate(m) if expected[j]]
            if any(effect[i] < 1e-8 for i in signed):
                unsure.add(m)  # an estimate within rounding of 0
            elif all(expected[m[i]] * beta[i] > 0 for i in signed):
                keep.add(m)
            else:
                reject.add(m)
        assert scored_by_size(ranking, k) - unsure == keep, f"k={k}"
        if not unsure:
            got = ranking.attrition[k].rejected.get("signs", 0)
            assert got == len(reject), f"k={k}"
    return ranking


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(14, 40),
    p=st.integers(1, 6),
    f=st.integers(0, 2),
    signs=st.lists(st.sampled_from([-1, 0, 1]), min_size=6, max_size=6),
    override=st.sampled_from([None, -1, 0, 1]),
    chain=st.sampled_from([None, ""]),
)
def test_signs_admit_what_the_statsmodels_estimates_admit(seed, n, p, f, signs, override, chain):
    # One term per series, so a sign needs no one_per_base; the declaration's signs
    # hold with no rule given, and a sign rule overrides one series.
    declared = {f"x{j}": signs[j] for j in range(p)}
    mom = arrays(seed, n, p, f, signs=declared)
    rules = [] if override is None else [ds.sign("x0", override, chain=chain)]
    compare_signs(mom, rules, [1, 2, 3])


@given(
    seed=st.integers(0, 2**32 - 1),
    a=st.sampled_from([-1, 1]),
    diff=st.sampled_from([-1, 0]),
    series_rule=st.booleans(),
    order=st.permutations(range(4)),
)
def test_a_sign_on_one_form_overrides_the_series_sign(seed, a, diff, series_rule, order):
    # The series' sign comes from the declaration, or from a sign rule over a declared
    # -a; the chain's rule wins over either, whatever the order of the rules.
    declared = -a if series_rule else a
    mom = frame_space(seed, signs={"a": declared, "b": -1})
    rules = [
        ds.one_per_base(),
        ds.sign("a", diff, chain="diff(lag=1)"),
        ds.sign("c", 1),
        ds.sign("a", a) if series_rule else ds.exclude("b[t-1]"),
    ]
    rules = [rules[i] for i in order]
    compare_signs(mom, rules, [1, 2])
    sign = dict(zip(mom.bound.X.columns, ds.rules.ruleset(rules, mom, (2,)).sign, strict=True))
    assert sign["a[t-1]"] == a and sign["diff(a, lag=1)[t-1]"] == diff and sign["c[t]"] == 1
    assert sign["b[t]"] == -1 and sign["b[t-1]"] == (-1 if series_rule else 0)


def test_the_signs_in_force_leave_out_excluded_terms():
    mom = arrays(1, 20, 3, 0, signs={"x0": 1})
    held = ds.rules.ruleset([ds.exclude("x0")], mom, (2,))
    assert held.sign.tolist() == [0, 0, 0] and "signs" not in held.labels
    assert ds.rules.ruleset([], mom, (2,)).labels == ("signs",)


def test_signs_reject_and_never_constrain_the_estimation():
    mom = arrays(2, 30, 3, 1)
    space = rulebrute.Space.of(mom)
    beta = rulebrute.params(space, (0, 1, 2))
    wrong = {f"x{j}": -int(np.sign(beta[j])) for j in range(3)}
    right = {f"x{j}": int(np.sign(beta[j])) for j in range(3)}
    assert (0, 1, 2) not in search(arrays(2, 30, 3, 1, signs=wrong), [], k=3).idx
    kept = search(arrays(2, 30, 3, 1, signs=right), [], k=3)
    assert kept.idx == ((0, 1, 2),)
    free = search(mom, [], k=3)
    assert kept.rss[0] == free.rss[0]  # the same fit: the signs only judged it


# --- custom rules ------------------------------------------------------------------------


def one_lagged_term(batch, ctx):
    """A house rule: at most one term at lag 1."""
    return (ctx.lag[batch.idx] == 1).sum(axis=1) <= 1


def one_lagged_term_plain(space, model):
    return sum(space.names[j].endswith("[t-1]") for j in model) <= 1


@given(seed=st.integers(0, 2**32 - 1), corr=st.booleans())
def test_a_custom_rule_admits_what_its_predicate_admits(seed, corr):
    mom = frame_space(seed)
    space = rulebrute.Space.of(mom)
    rules = [ds.custom(one_lagged_term), *([ds.max_abs_corr(0.9)] if corr else [])]
    data = [r.to_dict() for r in rules]
    label = f"custom:{__name__}:one_lagged_term"
    customs = [(label, one_lagged_term_plain)]
    ranking = search(mom, rules)
    for k in (1, 2, 3):
        admitted = rulebrute.models(space, data, k)
        why = {m: rulebrute.first_rejection(space, data, m, customs) for m in admitted}
        assert scored_by_size(ranking, k) == {m for m, w in why.items() if w is None}
        assert ranking.attrition[k].rejected[label] == sum(w == label for w in why.values())


def test_a_custom_rule_that_returns_the_wrong_thing_is_named():
    mom = frame_space(1)

    def bad(batch, ctx):
        return np.ones(len(batch.idx))

    with pytest.raises(TypeError, match="test_a_custom_rule_that_returns_the_wrong_thing"):
        search(mom, [ds.custom(bad)], k=2)


def test_the_compiled_engine_names_a_custom_rule():
    with pytest.raises(ValueError, match=f"{__name__}:one_lagged_term runs in the NumPy engine"):
        _engine.resolve("compiled", custom=[ds.custom(one_lagged_term)])


# --- quotas at their limits --------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "admitted"),
    [
        (ds.at_least(1, tag="rates"), True),
        (ds.at_least(2, tag="rates"), True),
        (ds.at_least(3, tag="rates"), False),
        (ds.at_most(3, tag="rates"), True),
        (ds.at_most(2, tag="rates"), True),
        (ds.at_most(1, tag="rates"), False),
        (ds.at_least(1, of=["b"]), True),
        (ds.at_least(2, of=["b"]), False),
        (ds.at_most(1, of=["b"]), True),
        (ds.at_most(0, of=["b"]), False),
    ],
)
def test_quotas_straddle_their_limit(rule, admitted):
    # a[t] and b[t] hold two rates terms and one of b.
    mom = frame_space(1)
    model = tuple(mom.bound.X.columns.get_loc(t) for t in ("a[t]", "b[t]"))
    # Sizes 2 and 3, so that no quota leaves the search empty (#52).
    assert (model in search(mom, [rule], k=(2, 3)).by_size(2).idx) == admitted


def test_a_required_term_counts_in_a_quota():
    mom = frame_space(1)
    ranking = search(mom, [ds.require("a[t]"), ds.at_most(1, tag="rates")], k=1)
    names = {t for m in ranking.terms for t in m}
    assert all(t.startswith(("c[", "diff(c")) or t == "a[t]" for t in names)
    assert ranking.counts[1] == 4


# --- signs on a series that may enter twice ---------------------------------------------


def test_a_sign_on_a_series_that_may_enter_twice_is_refused_by_name():
    mom = frame_space(1, signs={"b": 1})
    with pytest.raises(ds.RuleError, match="'b' has an expected sign") as err:
        search(mom, [], k=2)
    assert err.value.series == "b"
    with pytest.raises(ds.RuleError, match="'c' has an expected sign"):
        search(frame_space(1), [ds.sign("c", -1)], k=2)
    with pytest.raises(ds.RuleError, match="'c' has an expected sign"):
        search(frame_space(1), [ds.sign("c", 1, chain="diff(lag=1)")], k=2)


@pytest.mark.parametrize(
    "rules",
    [
        [ds.one_per_base()],
        [ds.at_most(1, of=["b"])],
        [ds.at_most(1, tag="rates")],
        [ds.exclude("b[t-1]"), ds.exclude("diff(b, lag=1)[t]"), ds.exclude("diff(b, lag=1)[t-1]")],
    ],
)
def test_a_sign_is_allowed_where_its_series_enters_at_most_once(rules):
    search(frame_space(1, signs={"b": 1}), rules, k=2)


def test_a_sign_is_allowed_on_a_series_of_one_term_or_at_size_one():
    search(frame_space(1, signs={"b": 1}), [], k=1)
    search(arrays(1, 20, 3, 0, signs={"x1": -1}), [], k=3)
    search(frame_space(1, signs={"b": 0}), [], k=2)  # no expectation, nothing to refuse


def test_a_sign_is_allowed_on_a_series_whose_one_term_is_required_or_beside_a_required_term():
    # Mutation testing (Stage 9): a required term counts once, for its own series only.
    search(arrays(1, 20, 3, 0, signs={"x1": -1}), [ds.require("x1[t]")], k=2)
    search(arrays(1, 20, 3, 0, signs={"x1": -1}), [ds.require("x0[t]")], k=2)


@pytest.mark.parametrize(
    ("rules", "signs", "message"),
    [
        (
            [],
            {"b": 1},
            "the series 'b' has an expected sign but may enter a model more than once (4 "
            "terms); the coefficients of its terms then routinely alternate, and theory "
            "constrains their sum (design §7.2): declare ds.one_per_base(), or exclude its "
            "other terms",
        ),
        (
            [ds.require("b[t]")],
            {"b": 1},
            "the series 'b' has an expected sign but may enter a model more than once (4 "
            "terms); the coefficients of its terms then routinely alternate, and theory "
            "constrains their sum (design §7.2): declare ds.one_per_base(), or exclude its "
            "other terms",
        ),
        (  # at_least does not hold a series to one term; only at_most does
            [ds.at_least(1, of=["b"])],
            {"b": 1},
            "the series 'b' has an expected sign but may enter a model more than once (4 "
            "terms); the coefficients of its terms then routinely alternate, and theory "
            "constrains their sum (design §7.2): declare ds.one_per_base(), or exclude its "
            "other terms",
        ),
        (
            [ds.one_per_base(), ds.sign("a", 1, chain="log")],
            {},
            "sign: no term of 'a' is through the chain 'log'",
        ),
        (
            [
                ds.one_per_base(),
                ds.sign("a", 1, chain="diff(lag=1)"),
                ds.sign("a", -1, chain="diff(lag=1)"),
            ],
            {},
            "sign: the sign of 'a' through 'diff(lag=1)' is given twice",
        ),
    ],
)
def test_each_refused_sign_says_why_in_full(rules, signs, message):
    # Mutation testing (Stage 9): the whole message, with the count of terms.
    with pytest.raises(ds.RuleError) as err:
        search(frame_space(1, signs=signs), rules, k=2)
    assert str(err.value) == message
    assert err.value.series == message.split("'")[1]


def test_something_that_is_not_a_rule_is_refused_with_the_rules_to_build_one():
    with pytest.raises(ds.RuleError) as err:
        search(frame_space(1), [ds.one_per_base(), 3], k=2)
    assert str(err.value) == (
        "3 is not a rule: build one with ds.require, ds.exclude, ds.one_per_base, "
        "ds.at_least, ds.at_most, ds.max_abs_corr, ds.max_vif, ds.sign or ds.custom, or "
        "read one with ds.rule_from_dict"
    )


def test_a_coefficient_of_exactly_0_is_not_of_the_expected_sign():
    # Mutation testing (Stage 9): x and y are patterns of ±1 whose cross-product is 0
    # exactly, so x's coefficient is 0.0, which is neither positive nor negative: the
    # sign rule rejects it (design §7.1, the sign of b must be the one expected).
    index = pd.period_range("2000Q1", periods=8, freq="Q")
    df = pd.DataFrame(
        {"y": [1.0, 1, -1, -1, 1, 1, -1, -1], "x": [1.0, -1, 1, -1, 1, -1, 1, -1]}, index=index
    )
    space = ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]}, signs={"x": 1})
    mom = ds.moments(space, df)
    assert mom.fit([0]).beta[0] == 0.0
    got = search(mom, [], k=1).attrition[1]
    assert got.rejected["signs"] == 1 and got.scored == 0


# --- rules refused -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rules", "match", "series"),
    [
        ([ds.require("z")], "'z' is neither a candidate series nor a candidate term", "z"),
        ([ds.exclude("a[t-9]")], "'a\\[t-9\\]' is neither", "a[t-9]"),
        ([ds.at_least(1, tag="energy")], "'energy' is not a tag", "energy"),
        ([ds.at_most(1, of=["a", "z"])], "'z' in of= is not a candidate series", "z"),
        ([ds.sign("z", 1)], "'z' is not a candidate series", "z"),
        ([ds.one_per_base(), ds.sign("a", 1, chain="log")], "no term of 'a' is through", "a"),
        ([ds.require("a[t]"), ds.exclude("a")], "'a\\[t\\]' is both required and excluded", "a[t]"),
        ([ds.require("a"), ds.exclude("a")], "every term of it is excluded", "a"),
        (
            [ds.one_per_base(), ds.require("a[t]"), ds.require("a[t-1]")],
            "two required terms of 'a'",
            "a",
        ),
        (
            [ds.one_per_base(), ds.sign("a", 1), ds.sign("a", -1)],
            "the sign of 'a' is given twice",
            "a",
        ),
    ],
)
def test_rules_the_candidates_cannot_hold_are_refused_by_name(rules, match, series):
    with pytest.raises(ds.RuleError, match=match) as err:
        search(frame_space(1), rules, k=2)
    assert err.value.series == series


@pytest.mark.parametrize(
    ("rules", "match"),
    [
        ([ds.one_per_base(), ds.one_per_base()], "given twice"),
        ([ds.max_vif(5), ds.max_vif(6)], "max_vif is declared once"),
        ([ds.max_abs_corr(0.5), ds.max_abs_corr(0.6)], "max_abs_corr is declared once"),
        (["one_per_base"], "is not a rule"),
        ([{"rule": "one_per_base"}], "is not a rule"),
        ("one_per_base", "rules is a list of rules"),
    ],
)
def test_rules_given_wrongly_are_refused(rules, match):
    with pytest.raises(ds.RuleError, match=match):
        search(frame_space(1), rules, k=1)


def test_a_name_that_is_both_a_series_and_a_term_is_refused():
    df = frame(1, ["y", "b", "b[t]"], n=20)
    mom = ds.moments(ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]}), df)
    assert [t.name for t in mom.terms] == ["b[t]", "b[t][t]"]
    with pytest.raises(ds.RuleError, match="'b\\[t\\]' is both a series and a term") as err:
        search(mom, [ds.require("b[t]")], k=1)
    assert str(err.value) == "require: 'b[t]' is both a series and a term's name"
    assert err.value.series == "b[t]"


def test_a_single_rule_is_a_list_of_one():
    mom = frame_space(1)
    assert search(mom, ds.one_per_base(), k=2).idx == search(mom, [ds.one_per_base()], k=2).idx


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: ds.require(""), "a name, a non-empty string"),
        (lambda: ds.exclude(3), "a name, a non-empty string"),
        (lambda: ds.at_least(-1, tag="rates"), "an integer of 0 or more"),
        (lambda: ds.at_most(1.5, tag="rates"), "an integer of 0 or more"),
        (lambda: ds.at_least(True, tag="rates"), "an integer of 0 or more"),
        (lambda: ds.at_least(1), "one of them"),
        (lambda: ds.at_most(1, tag="rates", of=["a"]), "one of them"),
        (lambda: ds.at_least(1, of="ab"), "a list of series"),
        (lambda: ds.at_least(1, of=[]), "lists no series"),
        (lambda: ds.at_most(1, of=["a", "a"]), "lists a series twice"),
        (lambda: ds.max_abs_corr(-0.1), "from 0 to 1"),
        (lambda: ds.max_abs_corr(1 + 1e-12), "from 0 to 1"),
        (lambda: ds.max_abs_corr(math.nan), "from 0 to 1"),
        (lambda: ds.max_abs_corr(True), "from 0 to 1"),
        (lambda: ds.max_abs_corr("0.8"), "from 0 to 1"),
        (lambda: ds.max_vif(1 - 1e-12), "from 1 to inf"),
        (lambda: ds.max_vif(math.inf), "from 1 to inf"),
        (lambda: ds.max_vif(math.nan), "from 1 to inf"),
        (lambda: ds.sign("a", 2), "-1, 0 or 1"),
        (lambda: ds.sign("a", True), "-1, 0 or 1"),
        (lambda: ds.sign("a", 1, chain="nope(lag=1)"), "is not a chain"),
        (lambda: ds.custom(3), "takes a function"),
    ],
)
def test_rule_values_are_checked(build, match):
    with pytest.raises(ds.RuleError, match=match):
        build()


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: ds.require(""), "require's series or term is a name, a non-empty string, not ''"),
        (lambda: ds.exclude(3), "exclude's series or term is a name, a non-empty string, not 3"),
        (
            lambda: ds.at_least(-1, tag="rates"),
            "at_least's value is a number of terms, an integer of 0 or more, not -1",
        ),
        (
            lambda: ds.at_most(1.5, tag="rates"),
            "at_most's value is a number of terms, an integer of 0 or more, not 1.5",
        ),
        (lambda: ds.at_least(1, tag=""), "at_least's tag is a name, a non-empty string, not ''"),
        (
            lambda: ds.at_most(1, of=["a", ""]),
            "a series in at_most's of= is a name, a non-empty string, not ''",
        ),
        (lambda: ds.at_least(1, of="ab"), "at_least's of= is a list of series, not 'ab'"),
        (lambda: ds.at_least(1, of=[]), "at_least's of= lists no series"),
        (lambda: ds.at_most(1, of=["a", "a"]), "at_most's of= lists a series twice: ['a', 'a']"),
        (lambda: ds.max_abs_corr(-0.1), "max_abs_corr's value is a number from 0 to 1, not -0.1"),
        (lambda: ds.max_abs_corr("0.8"), "max_abs_corr's value is a number from 0 to 1, not '0.8'"),
        (lambda: ds.max_vif("2"), "max_vif's value is a number from 1 to inf, not '2'"),
        (lambda: ds.sign("", 1), "sign's series is a name, a non-empty string, not ''"),
        (lambda: ds.sign("a", 2), "the sign of 'a' is -1, 0 or 1, not 2"),
    ],
)
def test_each_refusal_of_a_rules_value_says_which_value_of_which_rule(build, message):
    # Mutation testing (Stage 9): the whole message, which names the rule and the value.
    with pytest.raises(ds.RuleError) as err:
        build()
    assert str(err.value) == message
    assert err.value.series == ("a" if message.startswith("the sign of") else None)


def test_a_bad_chain_of_a_sign_names_the_series_and_the_chain():
    with pytest.raises(ds.RuleError) as err:
        ds.sign("a", 1, chain="nope(lag=1)")
    assert str(err.value).startswith("sign's chain for 'a': 'nope(lag=1)' is not a chain: ")


def test_rules_given_numpy_numbers_or_unsorted_series_hold_plain_canonical_values():
    # Mutation testing (Stage 9): a rule keeps the value it checked, as a Python int or
    # float, and its series sorted, so its record is JSON data in one spelling.
    cases = [
        (
            ds.at_least(np.int64(2), of=["b", "a"]),
            {"rule": "at_least", "value": 2, "of": ["a", "b"]},
        ),
        (ds.at_most(np.int8(1), tag="rates"), {"rule": "at_most", "value": 1, "tag": "rates"}),
        (
            ds.max_abs_corr(np.float32(0.5)),
            {"rule": "max_abs_corr", "value": 0.5, "given": "fixed"},
        ),
        (ds.max_vif(np.int64(10)), {"rule": "max_vif", "value": 10.0}),
        (ds.sign("a", np.int8(-1)), {"rule": "sign", "series": "a", "sign": -1, "chain": None}),
    ]
    for rule, record in cases:
        d = rule.to_dict()
        assert d == record
        assert json.loads(json.dumps(d)) == record
        for key in ("value", "sign"):
            if key in record:
                assert type(d[key]) is type(record[key])
    assert ds.at_most(1, of=("c", "a", "b")).of == ("a", "b", "c")
    assert ds.at_most(1, of=["b", "a"]) == ds.at_most(1, of=["a", "b"])


def test_the_limits_of_the_values_are_accepted():
    assert ds.max_abs_corr(0).value == 0.0 and ds.max_abs_corr(1).value == 1.0
    assert ds.max_vif(1).value == 1.0
    assert ds.at_least(0, tag="rates").value == 0
    mom = frame_space(1)
    one = search(mom, [ds.max_abs_corr(1.0)], k=2)
    assert one.attrition[2].rejected["max_abs_corr"] == 0  # every correlation is at most 1


# --- rules as data -----------------------------------------------------------------------

NAMES = st.text(min_size=1, max_size=8)
CHAINS = st.sampled_from([None, "", "diff(lag=1)", "log, diff(lag=1)", "growth(lag=4)"])


def _quota(kind):
    by_tag = st.builds(lambda m, t: kind(m, tag=t), st.integers(0, 10), NAMES)
    by_list = st.builds(
        lambda m, of: kind(m, of=of),
        st.integers(0, 10),
        st.lists(NAMES, min_size=1, max_size=4, unique=True),
    )
    return by_tag | by_list


RULES = st.one_of(
    NAMES.map(ds.require),
    NAMES.map(ds.exclude),
    st.just(ds.one_per_base()),
    _quota(ds.at_least),
    _quota(ds.at_most),
    st.floats(0, 1).map(ds.max_abs_corr),
    st.floats(1, 1e300).map(ds.max_vif),
    st.integers(1, 1000).map(ds.max_vif),
    st.builds(lambda s, g, c: ds.sign(s, g, chain=c), NAMES, st.sampled_from([-1, 0, 1]), CHAINS),
    st.just(ds.custom(one_lagged_term)),
)


@given(rule=RULES)
def test_every_rule_round_trips_through_json(rule):
    d = rule.to_dict()
    assert ds.rule_from_dict(d) == rule
    back = ds.rule_from_dict(json.loads(json.dumps(d, allow_nan=False)))
    assert back == rule and hash(back) == hash(rule) and back.to_dict() == d


@pytest.mark.parametrize(
    ("rule", "data"),
    [
        (ds.require("unemployment"), {"rule": "require", "name": "unemployment"}),
        (ds.exclude("a[t-1]"), {"rule": "exclude", "name": "a[t-1]"}),
        (ds.one_per_base(), {"rule": "one_per_base"}),
        (ds.at_least(1, tag="rates"), {"rule": "at_least", "value": 1, "tag": "rates"}),
        (
            ds.at_most(1, of=["gdp", "gdi"]),
            {"rule": "at_most", "value": 1, "of": ["gdi", "gdp"]},
        ),
        (ds.max_abs_corr(0.8), {"rule": "max_abs_corr", "value": 0.8, "given": "fixed"}),
        (ds.max_vif(5), {"rule": "max_vif", "value": 5.0}),
        (ds.sign("hpi", -1), {"rule": "sign", "series": "hpi", "sign": -1, "chain": None}),
        (
            ds.sign("hpi", 1, chain="diff(lag=1)"),
            {"rule": "sign", "series": "hpi", "sign": 1, "chain": [{"op": "diff", "lag": 1}]},
        ),
        (ds.sign("hpi", 1, chain=""), {"rule": "sign", "series": "hpi", "sign": 1, "chain": []}),
    ],
)
def test_each_rule_is_the_json_object_the_design_writes(rule, data):
    assert rule.to_dict() == data
    assert ds.rule_from_dict(data) == rule


def test_a_custom_rule_is_recorded_by_name_and_source_and_rebuilt_by_import():
    import hashlib
    import inspect

    d = ds.custom(one_lagged_term).to_dict()
    sha = hashlib.sha256(inspect.getsource(one_lagged_term).encode()).hexdigest()
    assert d == {"rule": "custom", "custom": f"{__name__}:one_lagged_term", "sha256": sha}
    assert ds.rule_from_dict(d).fn is one_lagged_term
    assert not ds.rules.ruleset([ds.custom(one_lagged_term)], frame_space(1), (1,)).replayable


class HouseRules:
    """Custom rules held by a class: their qualname has a dot."""

    @staticmethod
    def one_lagged_term(batch, ctx):
        return (ctx.lag[batch.idx] == 1).sum(axis=1) <= 1


def test_a_custom_rule_of_a_dotted_qualname_is_rebuilt_by_import():
    # Mutation testing (Stage 9): the qualname is followed attribute by attribute.
    rule = ds.custom(HouseRules.one_lagged_term)
    d = rule.to_dict()
    assert d["custom"] == f"{__name__}:HouseRules.one_lagged_term"
    assert ds.rule_from_dict(d).fn is HouseRules.one_lagged_term
    assert ds.rule_from_dict(json.loads(json.dumps(d))) == rule


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            {"rule": "custom", "custom": f"{__name__}:one_lagged_term", "sha256": "0" * 64},
            f"the custom rule {__name__}:one_lagged_term imports, but its source is not the one "
            "recorded (its SHA-256 differs)",
        ),
        (
            {"rule": "custom", "custom": f"{__name__}:<lambda>", "sha256": None},
            f"the custom rule {__name__}:<lambda> is not importable (a lambda or a local "
            "function), so it cannot be rebuilt from the file alone",
        ),
    ],
)
def test_a_custom_rule_that_cannot_be_rebuilt_says_why(data, message):
    with pytest.raises(ds.RuleError) as err:
        ds.rule_from_dict(data)
    assert str(err.value) == message


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (
            {"rule": "custom", "custom": f"{__name__}:one_lagged_term", "sha256": "0" * 64},
            "differs",
        ),
        ({"rule": "custom", "custom": f"{__name__}:no_such_rule", "sha256": None}, "not import"),
        ({"rule": "custom", "custom": "no_such_module_xyz:f", "sha256": None}, "not import"),
        ({"rule": "custom", "custom": f"{__name__}:<lambda>", "sha256": None}, "not importable"),
        ({"rule": "custom", "custom": "no colon", "sha256": None}, "module:qualname"),
    ],
)
def test_a_custom_rule_that_cannot_be_rebuilt_is_refused(data, match):
    with pytest.raises(ds.RuleError, match=match):
        ds.rule_from_dict(data)


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"rule": "maximum"}, "'maximum' is not a rule"),
        ({"value": 1}, "a mapping with a 'rule' name"),
        ("max_vif", "a mapping with a 'rule' name"),
        ({"rule": "max_vif"}, "lacks \\['value'\\]"),
        ({"rule": "max_vif", "value": 5, "given": "fixed"}, "unknown keys \\['given'\\]"),
        ({"rule": "max_abs_corr", "value": 0.8}, "lacks \\['given'\\]"),
        ({"rule": "max_abs_corr", "value": 0.8, "given": "none"}, "given the fixed terms"),
        ({"rule": "at_least", "value": 1}, "one of them"),
        ({"rule": "sign", "series": "a", "sign": 3, "chain": None}, "-1, 0 or 1"),
    ],
)
def test_data_that_is_not_a_rule_is_refused(data, match):
    with pytest.raises(ds.RuleError, match=match):
        ds.rule_from_dict(data)


# --- the rules bound to a search ---------------------------------------------------------


def test_the_rule_set_is_read_only_and_records_the_rules_as_given():
    mom = frame_space(1)
    rules = [ds.max_vif(5), ds.require("a[t]"), ds.custom(one_lagged_term)]
    held = ds.rules.ruleset(rules, mom, (1, 2))
    assert held.rules == tuple(rules) and held.to_dict() == [r.to_dict() for r in rules]
    assert held.custom == (rules[2],) and not held.replayable
    assert held.required == (mom.bound.X.columns.get_loc("a[t]"),)
    assert repr(held) == f"<RuleSet of 3 rules, required [{held.required[0]}]>"
    with pytest.raises(AttributeError, match="read-only"):
        held.one_per_base = True
    for array in (held.excluded, held.searchable, held.sign):
        assert not array.flags.writeable
    assert ds.rules.ruleset(None, mom).replayable
    with pytest.raises(NotImplementedError):
        ds.rules.Rule().to_dict()


def test_the_default_filter_is_the_verdict_as_a_mask():
    mom = frame_space(4, signs={"a": 1})
    rules = [ds.one_per_base(), ds.max_abs_corr(0.9), ds.max_vif(10), ds.at_most(1, tag="rates")]
    seen = []

    def spy(ctx):
        seen.append(ctx)
        yield from ()

    ds.engine.numpy(enumerate_step=spy)(mom, k=2, rules=rules, top=1, allow_large=True)
    ctx = seen[0]
    idx = np.array(list(itertools.combinations(range(mom.p), 2)))
    batch = ds.steps.Batch(idx=idx, k=2)
    codes = ctx.rules.verdict(batch, ctx)
    np.testing.assert_array_equal(ds.steps.Rules()(batch, ctx), codes == 0)
    assert set(codes.tolist()) >= {ds.rules.NOT_ADMITTED, 0}
    empty = ds.steps.Batch(idx=np.empty((0, 2), dtype=int), k=2)
    assert ctx.rules.verdict(empty, ctx).shape == (0,)
    assert ctx.rules.admits(empty.idx).shape == (0,)


def test_custom_rules_of_one_name_are_counted_apart():
    mom = frame_space(1)
    rules = [ds.custom(lambda b, c: b.idx[:, 0] > 0), ds.custom(lambda b, c: b.idx[:, 0] > 1)]
    counts = search(mom, rules, k=1).attrition[1]
    label = f"custom:{__name__}:test_custom_rules_of_one_name_are_counted_apart.<locals>.<lambda>"
    assert dict(counts.rejected) == {label: 1, f"{label}#2": 1}
    assert counts.scored == mom.p - 2


def test_a_space_with_every_term_excluded_is_refused():
    # Nothing to choose from at any size: refused before the first batch (#52, D42),
    # where it was an empty ranking.
    mom = frame_space(1)
    with pytest.raises(ValueError, match=r"admit no subset of sizes 1 to 2.*leave 0 of the 12"):
        search(mom, [ds.exclude(s) for s in SERIES], k=(1, 2))
