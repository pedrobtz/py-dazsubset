"""The attrition counts (design §10.3): what became of the subsets of each size.

Oracle: every model the structural rules admit (`rulebrute.models`, by brute force
over `itertools.combinations`) walked through the data rules in the order the
counts use, each rule decided as `tests/rulebrute.py` decides it (NumPy partial
correlations, statsmodels VIFs and estimates, a plain-Python twin of the custom
rule, `brute.fit`'s rank for collinearity); the first rule a model fails is the one
that counts it. The identity ``admitted == sum(rejected) + collinear + scored``
holds for every size, whatever the steps. Where a test checks ``kept`` against
``top`` per size, it keeps with `TopN`; under `Families` (the default) ``kept`` is
checked in `tests/test_families.py`.
"""

from __future__ import annotations

import json

import numpy as np
import rulebrute
from hypothesis import given
from hypothesis import strategies as st
from test_rules import arrays, frame_space, one_lagged_term, one_lagged_term_plain

import dazsubset as ds

LABEL = "custom:test_rules:one_lagged_term"


def lagged(batch, ctx):
    """A custom rule for the arrays' spaces: no model holds both x0 and x1."""
    idx = batch.idx
    return ~((idx == 0).any(axis=1) & (idx == 1).any(axis=1))


def lagged_plain(space, model):
    return not {0, 1} <= set(model)


def identity(attrition):
    a = attrition
    assert a.admitted == sum(a.rejected.values()) + a.collinear + a.scored, a


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(14, 40),
    p=st.integers(2, 6),
    f=st.integers(0, 2),
    collinear=st.booleans(),
    signs=st.lists(st.sampled_from([-1, 0, 1]), min_size=6, max_size=6),
    use=st.lists(st.booleans(), min_size=5, max_size=5),
    at=st.lists(st.floats(0, 1, exclude_max=True), min_size=2, max_size=2),
    top=st.integers(1, 20),
)
def test_attrition_counts_equal_brute_force_counts(seed, n, p, f, collinear, signs, use, at, top):
    declared = {f"x{j}": signs[j] for j in range(p)}
    mom = arrays(seed, n, p, f, collinear=collinear and p >= 3, signs=declared)
    space = rulebrute.Space.of(mom)
    every = [m for k in (1, 2, 3) for m in rulebrute.models(space, [], k)]
    fine = [m for m in every if not rulebrute.collinear(space, m)]
    rules = []
    if use[0]:
        pairs = [space.corr[a, b] for a in range(p) for b in range(a + 1, p)]
        r = rulebrute.between(pairs, at[0])
        rules.append(ds.max_abs_corr(1.0 if r is None else r))
    if use[1]:
        rules.append(ds.custom(lagged))
    if use[2]:
        v = rulebrute.between([max(rulebrute.vifs(space, m)) for m in fine], at[1])
        rules.append(ds.max_vif(1.0 if v is None else v))
    if use[3]:
        rules.append(ds.require("x0"))
    if use[4]:
        rules.append(ds.at_most(1, of=["x1", "x2"]) if p > 2 else ds.exclude("x1"))
    data = [r.to_dict() for r in rules]
    label = f"custom:{__name__}:lagged"
    customs = [(label, lagged_plain)] if use[1] else []
    ranking = ds.engine.numpy(keep_step=ds.steps.TopN())(mom, k=(1, 3), rules=rules, top=top)

    expected_labels = (
        (["max_abs_corr"] if use[0] else [])
        + ([label] if use[1] else [])
        + (["max_vif"] if use[2] else [])
        + (["signs"] if any(rulebrute.signs(space, data)) else [])
    )
    for k in (1, 2, 3):
        admitted = rulebrute.models(space, data, k)
        why = [rulebrute.first_rejection(space, data, m, customs) for m in admitted]
        got = ranking.attrition[k]
        if "signs" in expected_labels and _unsure(space, data, admitted, why):
            continue  # an estimate within rounding of 0: its sign is not decided
        assert list(got.rejected) == expected_labels
        assert got.admitted == len(admitted) == ranking.counts[k]
        for name in expected_labels:
            assert got.rejected[name] == why.count(name), (k, name)
        assert got.collinear == why.count("collinear")
        assert got.scored == why.count(None)
        assert got.kept == min(top, got.scored) == len(ranking.by_size(k))
        identity(got)


def _unsure(space, data, admitted, why):
    """Whether a model reached the sign test with an estimate within rounding of 0."""
    expected = rulebrute.signs(space, data)
    for m, w in zip(admitted, why, strict=True):
        if w in ("signs", None) and any(expected[j] for j in m):
            effect = np.abs(rulebrute.params(space, m)) * rulebrute.scale(space, m)
            if any(effect[i] < 1e-8 for i, j in enumerate(m) if expected[j]):
                return True
    return False


@given(seed=st.integers(0, 2**32 - 1), corr=st.floats(0.3, 1.0), fixed=st.booleans())
def test_attrition_follows_the_rules_in_their_order_on_terms_of_one_series(seed, corr, fixed):
    # Several terms per series, with design §5.3's exactly collinear triples, a
    # required term, one_per_base and signs: the order is max_abs_corr, the custom
    # rule, collinear, max_vif, signs.
    mom = frame_space(seed, fixed=fixed, signs={"a": 1})
    space = rulebrute.Space.of(mom)
    rules = [
        ds.max_vif(20),
        ds.custom(one_lagged_term),
        ds.require("c[t]"),
        ds.one_per_base(),
        ds.max_abs_corr(corr),
    ]
    data = [r.to_dict() for r in rules]
    ranking = ds.engine.numpy()(mom, k=(1, 2), rules=rules, top=5)
    customs = [(LABEL, one_lagged_term_plain)]
    for k in (1, 2):
        admitted = rulebrute.models(space, data, k)
        why = [rulebrute.first_rejection(space, data, m, customs) for m in admitted]
        if _unsure(space, data, admitted, why):
            continue
        got = ranking.attrition[k]
        assert list(got.rejected) == ["max_abs_corr", LABEL, "max_vif", "signs"]
        assert got.admitted == len(admitted)
        assert {k_: got.rejected[k_] for k_ in got.rejected} == {
            name: why.count(name) for name in got.rejected
        }
        assert (got.collinear, got.scored) == (why.count("collinear"), why.count(None))
        identity(got)


class Sample(ds.steps.Enumerate):
    """A custom enumeration: random rows of k terms, admitted by the rules or not."""

    def __call__(self, ctx):
        searchable = np.setdiff1d(np.arange(ctx.p), ctx.rules.required)
        for _ in range(3):
            rows = [ctx.rng.choice(searchable, ctx.k, replace=False) for _ in range(40)]
            yield np.array(rows, dtype=int).reshape(-1, ctx.k)


def odd_out(batch, ctx):
    """A custom filter step: drops rows whose first position is odd."""
    return batch.idx[:, 0] % 2 == 0


class NaNFit(ds.steps.Fit):
    """A custom fit that refuses every third row, as a fit refuses a collinear one."""

    def __call__(self, batch, ctx):
        fit = ds.steps.OLS()(batch, ctx)
        rss = np.array(fit.rss, dtype=float)
        rss[::3] = np.nan
        return ds.Fitted(beta=fit.beta, rss=rss)


@given(seed=st.integers(0, 2**32 - 1), sample=st.booleans(), nan=st.booleans())
def test_admitted_equals_rejected_plus_scored_for_every_size(seed, sample, nan):
    mom = frame_space(seed, signs={"b": -1})
    space = rulebrute.Space.of(mom)
    rules = [
        ds.one_per_base(),
        ds.exclude("a[t-1]"),
        ds.require("c[t]"),
        ds.at_least(1, tag="rates"),
        ds.max_abs_corr(0.95),
        ds.custom(one_lagged_term),
        ds.max_vif(50),
    ]
    data = [r.to_dict() for r in rules]
    enumerated = []

    class Recorded(Sample):
        def __call__(self, ctx):
            for idx in super().__call__(ctx):
                enumerated.append((ctx.k, idx.copy()))
                yield idx

    steps = {"filter_step": odd_out}
    if sample:
        steps["enumerate_step"] = Recorded()
    if nan:
        steps["fit_step"] = NaNFit()
    steps["keep_step"] = ds.steps.TopN()  # the best 3 of each size
    # Sample has no count(ctx), so it needs allow_large (#52).
    ranking = ds.engine.numpy(**steps)(mom, k=(1, 2), rules=rules, top=3, allow_large=sample)
    for k in (1, 2):
        got = ranking.attrition[k]
        assert list(got.rejected) == ["max_abs_corr", LABEL, "max_vif", "signs", "filter"]
        identity(got)
        assert got.kept == len(ranking.by_size(k)) <= 3
        if sample:
            # What the enumeration gave that the structural rules admit, with repeats.
            req = rulebrute.required(space, data)
            rows = [tuple(sorted((*r, *req))) for kk, idx in enumerated if kk == k for r in idx]
            assert got.admitted == sum(rulebrute.admits(space, data, m) for m in rows)
        else:
            admitted = rulebrute.models(space, data, k)
            assert got.admitted == len(admitted) == ranking.counts[k]
            # The filter step runs after the rules, on what they admit.
            why = [
                rulebrute.first_rejection(space, data, m, [(LABEL, one_lagged_term_plain)])
                for m in admitted
            ]
            if _unsure(space, data, admitted, why):
                continue
            passed = [m for m, w in zip(admitted, why, strict=True) if w is None]
            assert got.rejected["filter"] == sum(m[0] % 2 == 1 for m in passed)
            if not nan:
                assert got.scored == sum(m[0] % 2 == 0 for m in passed)


def test_the_attrition_is_json_data_per_size():
    mom = frame_space(3)
    ranking = ds.engine.numpy()(mom, k=(1, 2), rules=[ds.max_vif(5)], top=2)
    counts = {str(k): a.to_dict() for k, a in ranking.attrition.items()}
    assert json.loads(json.dumps(counts)) == counts
    assert set(counts["2"]) == {"admitted", "rejected", "collinear", "scored", "kept"}
    assert counts["2"]["rejected"] == {"max_vif": ranking.attrition[2].rejected["max_vif"]}
    assert ranking.attrition[2].k == 2
    assert ranking.take([0]).attrition == ranking.attrition


def odd_sum(batch, ctx):
    """A custom filter step: drops rows whose positions add up to an odd number."""
    return batch.idx.sum(axis=1) % 2 == 0


def test_the_rules_that_read_the_fit_count_the_collinear_before_the_filter():
    # Terms of one series hold exactly collinear triples, whose positions add up to
    # odd numbers. With max_vif, the rules run the pivot test, so a triple is counted
    # collinear before the filter step sees it; without a rule that reads the fit,
    # the filter step comes first and the fit refuses what it leaves.
    mom = frame_space(2)
    space = rulebrute.Space.of(mom)
    admitted = rulebrute.models(space, [], 3)
    collinear = [m for m in admitted if rulebrute.collinear(space, m)]
    assert collinear and all(sum(m) % 2 for m in collinear)
    fine = [m for m in admitted if m not in collinear]
    big = max(max(rulebrute.vifs(space, m)) for m in fine) * 2
    engine = ds.engine.numpy(filter_step=odd_sum)
    first = engine(mom, k=3, rules=[ds.max_vif(big)], top=1).attrition[3]
    assert first.collinear == len(collinear)
    assert first.rejected["filter"] == sum(sum(m) % 2 for m in fine)
    later = engine(mom, k=3, rules=[], top=1).attrition[3]
    assert later.rejected["filter"] == sum(sum(m) % 2 for m in admitted)
    assert later.collinear == 0
    identity(first)
    identity(later)
