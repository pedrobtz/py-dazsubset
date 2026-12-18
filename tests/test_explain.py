"""`res.explain(terms)` (design §10.3, D33): why a model is, or is not, in the list.

Oracle: brute force over every model of one to three terms. Its size decides first
whether it was searched; then the structural rules by `rulebrute`'s predicates,
tried in the fixed order exclude, require, one_per_base, at_least, at_most; then
`rulebrute.first_rejection` for the data rules and the pivot test, in the order the
counts use; then the kept list by `test_families.brute_families`, whose first
member of each family is the finalist of that rank. Its numbers are statsmodels'
OLS on the bound columns, and its score that fit's BIC plus 2 gamma log τ_k with τ_k
counted by brute force.
"""

from __future__ import annotations

import itertools
import math
from typing import ClassVar

import numpy as np
import pytest
import rulebrute
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from spaces import frame_of, space_of
from test_attrition import _unsure
from test_criteria import statsmodels_fit, tau
from test_families import ranked
from test_search import SERIES, data, declaration, run

import dazsubset as ds
from dazsubset import _fit

TERMS = [
    name
    for s in SERIES
    for name in (f"{s}[t]", f"{s}[t-1]", f"diff({s}, lag=1)[t]", f"diff({s}, lag=1)[t-1]")
]
SIZES = (1, 2)
GAMMA = 0.5

# Each example searches, refits and explains some three hundred models.
EXAMPLES = max(10, settings.default.max_examples // 10)


def structural_rejection(space, data, model):
    """The first structural rule a model fails, by kind in a fixed order, or None."""
    model = set(model)
    order = ["exclude", "require", "one_per_base", "at_least", "at_most"]
    for kind in order:
        for i, r in enumerate(data):
            if r["rule"] != kind:
                continue
            if not rulebrute.admits(space, [r], model):
                return i
    return None


def series_of(name):
    """The series of a series' or a term's name: ``diff(a, lag=1)[t-1]`` is a's."""
    if name in SERIES:
        return name
    return name.removeprefix("diff(")[0]


@st.composite
def rules(draw):
    """Rules that never contradict each other, in a random order."""
    out = []
    required = draw(st.sampled_from([None, *SERIES, *TERMS]))
    if required is not None:
        out.append(ds.require(required))
    if draw(st.booleans()):
        held = None if required is None else series_of(required)
        out.append(
            ds.exclude(draw(st.sampled_from([x for x in SERIES + TERMS if series_of(x) != held])))
        )
    one = draw(st.booleans())
    if one:
        out.append(ds.one_per_base())
    if draw(st.booleans()):
        quota = draw(st.sampled_from([ds.at_least, ds.at_most]))
        out.append(quota(draw(st.integers(0, 2)), tag=draw(st.sampled_from(["rates", "housing"]))))
    if draw(st.booleans()):
        out.append(ds.max_abs_corr(draw(st.floats(0.3, 0.95))))
    if draw(st.booleans()):
        out.append(ds.max_vif(draw(st.floats(1.5, 20.0))))
    if one and draw(st.booleans()):
        out.append(ds.sign(draw(st.sampled_from(SERIES)), draw(st.sampled_from([-1, 1]))))
    return draw(st.permutations(out))


def brute_verdicts(mom, given_rules, top, variants):
    """Every model of one to three terms as brute force judges it, and the kept list.

    Returns ``(verdicts, kept)``: for each model, ``("not searched", None)``,
    ``("structural", i)`` with i the position of the rule in `given_rules`,
    ``("rejected", label)`` or ``("scored", score)``; and the shortlist of
    `test_families`' grouping, as (model, family) in rank order, of the scored ones.
    None when a sign is within rounding of 0, so undecided.
    """
    brute = rulebrute.Space.of(mom)
    rec = [r.to_dict() for r in given_rules]
    required = set(rulebrute.required(brute, rec))
    log_tau = {k: math.log(tau(brute, rec, k) or 1) for k in SIZES}
    verdicts = {}
    for size in (1, 2, 3):
        for model in itertools.combinations(range(brute.p), size):
            k = len(set(model) - required)
            if k not in SIZES:
                verdicts[model] = ("not searched", None)
                continue
            first = structural_rejection(brute, rec, model)
            if first is not None:
                verdicts[model] = ("structural", first)
                continue
            why = rulebrute.first_rejection(brute, rec, model)
            if why in ("signs", None) and _unsure(brute, rec, [model], [why]):
                return None
            if why is not None:
                verdicts[model] = ("rejected", why)
                continue
            fit = statsmodels_fit(brute, model)
            verdicts[model] = ("scored", fit.bic + 2 * GAMMA * log_tau[k])
    entries = [(v[1], len(set(m) - required), m) for m, v in verdicts.items() if v[0] == "scored"]
    families, members, kept = {}, {}, []
    for _, _, m in ranked(entries):
        key = frozenset(brute.series[j] for j in m)
        families.setdefault(key, len(families) + 1)
        members[key] = members.get(key, 0) + 1
        if families[key] <= top and members[key] <= variants:
            kept.append((m, families[key]))
    return verdicts, kept


@settings(max_examples=EXAMPLES)
@given(
    seed=st.integers(0, 2**32 - 1),
    given_rules=rules(),
    top=st.integers(1, 4),
    variants=st.integers(1, 3),
)
def test_explain_agrees_with_brute_force_on_every_model(seed, given_rules, top, variants):
    space, df = declaration(holdout=0), data(seed, n=36)
    try:
        res = ds.search(space, df, SIZES, rules=given_rules, top=top, variants=variants)
    except ValueError as err:  # nothing admitted at any size is refused (#52)
        assert "admit no subset" in str(err)
        whole = rulebrute.Space.of(ds.moments(space, df))
        data_ = [r.to_dict() for r in given_rules]
        lo, hi = SIZES
        assert not any(rulebrute.models(whole, data_, k) for k in range(lo, hi + 1))
        return
    judged = brute_verdicts(res.moments, given_rules, top, variants)
    assume(judged is not None)
    verdicts, kept = judged
    brute = rulebrute.Space.of(res.moments)
    required = set(rulebrute.required(brute, [r.to_dict() for r in given_rules]))
    entries = {m: i + 1 for i, (m, _) in enumerate(kept)}
    leaders = {}
    for m, family in kept:
        leaders.setdefault(family, m)
    ranks = {m: family for family, m in leaders.items()}

    for model, (verdict, value) in verdicts.items():
        e = res.explain([brute.names[j] for j in model])
        assert e.terms == tuple(brute.names[j] for j in model)
        assert e.k == len(set(model) - required)
        if rulebrute.collinear(brute, model):
            assert math.isnan(e.rss) and math.isnan(e.bic), model
        else:
            fit = statsmodels_fit(brute, model)
            assert math.isclose(e.rss, fit.ssr, rel_tol=1e-8), model
            assert math.isclose(e.bic, fit.bic, rel_tol=1e-8, abs_tol=1e-8), model
            assert math.isclose(e.aic, fit.aic, rel_tol=1e-8, abs_tol=1e-8), model
        if verdict == "not searched":
            assert (e.status, e.rejected_by, e.rule) == ("not searched", None, None), model
            assert math.isnan(e.score)
        elif verdict == "structural":
            assert e.status == "rejected", model
            assert e.rejected_by == given_rules[value].rule, model
            assert e.rule is given_rules[value], model
            assert math.isnan(e.score)
        elif verdict == "rejected":
            assert (e.status, e.rejected_by) == ("rejected", value), model
        else:
            assert math.isclose(e.score, value, rel_tol=1e-8, abs_tol=1e-8), model
            assert e.entry == entries.get(model), model
            assert e.rank == ranks.get(model), model
            if model in ranks:
                assert e.status == "finalist", model
                assert res[e.rank - 1].idx == model
            elif model in entries:
                assert e.status == "kept", model
            else:
                assert e.status == "not kept", model
            assert e.rejected_by is None and e.rule is None
    assert [f.idx for f in res] == [leaders[f] for f in sorted(leaders)]


@pytest.mark.parametrize(
    ("given", "model", "name", "which"),
    [
        # Given last, exclude is tried first; then require before one_per_base.
        (
            [ds.at_most(0, of=["a"]), ds.one_per_base(), ds.exclude("a")],
            ["a[t]", "a[t-1]"],
            "exclude",
            2,
        ),
        (
            [ds.at_most(1, of=["a", "b"]), ds.one_per_base(), ds.require("c")],
            ["a[t]", "a[t-1]"],
            "require",
            2,
        ),
        # at_least(1), which the model passes: at_least(2) and one_per_base together
        # admit nothing, a search refused (#52).
        ([ds.at_least(1, of=["c"]), ds.one_per_base()], ["c[t]", "c[t-1]"], "one_per_base", 1),
        ([ds.at_most(0, tag="rates"), ds.at_least(1, of=["c"])], ["a[t]"], "at_least", 1),
        ([ds.at_most(1, of=["b"]), ds.at_most(0, of=["a"])], ["a[t]", "b[t]"], "at_most", 1),
        ([ds.at_most(0, of=["a"]), ds.at_most(0, of=["b"])], ["a[t]", "b[t]"], "at_most", 0),
        ([ds.require("b[t-1]")], ["b[t]"], "require", 0),
    ],
)
def test_the_structural_rules_are_tried_in_a_fixed_order(given, model, name, which):
    _, _, res = run(41, (1, 2), rules=given, top=1)
    e = res.explain(model)
    assert (e.status, e.rejected_by) == ("rejected", name)
    assert e.rule is given[which]
    assert e.reason.startswith("it ")


@pytest.mark.parametrize(
    ("given", "model", "reason"),
    [
        ([ds.require("c")], ["a[t]"], "it lacks a term of c, which require('c') asks for"),
        (
            [ds.require("b[t-1]")],
            ["b[t]"],
            "it lacks the term b[t-1], which require('b[t-1]') asks for",
        ),
        (
            [ds.at_least(1, of=["c"])],
            ["a[t]"],
            "it holds 0 terms at_least(1, of=['c']) counts, fewer than 1",
        ),
        (
            [ds.at_most(0, tag="rates")],
            ["a[t]"],
            "it holds 1 terms at_most(0, tag='rates') counts, more than 0",
        ),
        (
            [ds.at_least(2, tag="housing")],
            ["c[t]"],
            "it holds 1 terms at_least(2, tag='housing') counts, fewer than 2",
        ),
        (
            [ds.at_most(1, of=["a", "b"])],
            ["a[t]", "b[t]"],
            "it holds 2 terms at_most(1, of=['a', 'b']) counts, more than 1",
        ),
    ],
)
def test_a_structural_rejection_says_what_the_model_lacks_or_holds(given, model, reason):
    # Mutation testing (Stage 9): the whole sentence, with the count the quota reads.
    _, _, res = run(41, (1, 2), rules=given, top=1)
    e = res.explain(model)
    assert (e.status, e.rule) == ("rejected", given[0])
    assert e.reason == reason


def test_each_reason_says_why_with_the_numbers():
    rules = [ds.one_per_base(), ds.max_abs_corr(0.5), ds.max_vif(2.0), ds.exclude("c[t]")]
    _, _, res = run(42, (1, 2), rules=rules, signs={"a": 1}, top=2)
    mom = res.moments
    brute = rulebrute.Space.of(mom)
    rec = [r.to_dict() for r in rules]
    seen = {}
    for model in itertools.combinations(range(brute.p), 2):
        why = rulebrute.first_rejection(brute, rec, model)
        e = res.explain(list(model))
        if e.status == "rejected":
            seen.setdefault(e.rejected_by, e)
            if e.rejected_by not in ("exclude", "one_per_base"):
                assert e.rejected_by == why
    corr = seen["max_abs_corr"]
    assert corr.rule is rules[1]
    assert "partial correlation of" in corr.reason and "above max_abs_corr(0.5)" in corr.reason
    assert "keeps out of every model" in seen["exclude"].reason
    assert "allows one" in seen["one_per_base"].reason
    if "collinear" in seen:
        assert "pivot" in seen["collinear"].reason and "below 1e-08" in seen["collinear"].reason
    if "max_vif" in seen:
        assert seen["max_vif"].rule is rules[2]
        assert "has a VIF of" in seen["max_vif"].reason


def _four_columns(seed, x2, n=60):
    """x0, x1, x3 independent standard normal draws, and x2 made from them by `x2`."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4))
    X[:, 2] = x2(X)
    y = X @ np.array([1.0, -0.5, 0.3, 0.8]) + rng.standard_normal(n)
    return frame_of(X, y, np.empty((n, 0)))


def test_issue_48_max_vif_names_the_term_of_the_largest_vif_and_its_value():
    # In [x0, x1, x2] with x2 = x1 + 0.3 noise, x1 and x2 have VIFs near 12 and x0 near
    # 1: the reason must name the largest (argmin would name x0). Oracle: statsmodels'
    # variance_inflation_factor through rulebrute.vifs.
    df = _four_columns(48, lambda X: X[:, 1] + 0.3 * X[:, 3])
    df = df.drop(columns="x3")
    rules = [ds.max_vif(5.0)]
    res = ds.search(space_of(0), df, (1, 3), rules=rules, top=1)
    model = (0, 1, 2)
    vif = rulebrute.vifs(rulebrute.Space.of(res.moments), model)
    assert max(vif) > 5.0 and min(vif) < 1.5
    worst = int(np.argmax(vif))
    e = res.explain(["x0[t]", "x1[t]", "x2[t]"])
    assert (e.status, e.rejected_by, e.rule) == ("rejected", "max_vif", rules[0])
    name = res.moments.terms[model[worst]].name
    assert e.reason == f"{name} has a VIF of {vif[worst]:.6g}, above max_vif(5)"


@pytest.mark.parametrize("rules", [[], [ds.max_vif(1e6)]])
def test_issue_48_collinear_names_the_first_term_below_tol_and_its_pivot(rules):
    # In [x0, x2, x3] with x2 = x0 + b z, z orthogonal to the constant and x0, and
    # 1 - R² of x2 on them 5e-9: the pivot test refuses x2, the middle term (the
    # last, [-1], would name x3, whose pivot follows a refused one). Oracle: 1 - R² of
    # x2 on [1, x0] by least squares.
    target = 5e-9

    def x2(X):
        n = len(X)
        x0 = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std()
        Z = np.column_stack([np.ones(n), x0])
        z = X[:, 1] - Z @ np.linalg.lstsq(Z, X[:, 1], rcond=None)[0]
        z /= z.std()
        return X[:, 0] + X[:, 0].std() * math.sqrt(target / (1 - target)) * z

    df = _four_columns(49, x2).drop(columns="x1")
    # With a rule that reads the fit, the rules' verdict finds it collinear; without,
    # the fit does (#58: both paths of judge).
    res = ds.search(space_of(0), df, (1, 3), rules=rules, top=1)
    names = [t.name for t in res.moments.terms]
    assert names == ["x0[t]", "x2[t]", "x3[t]"]
    X = res.moments.bound.X.to_numpy()
    Z = np.column_stack([np.ones(len(X)), X[:, 0]])
    r = X[:, 1] - Z @ np.linalg.lstsq(Z, X[:, 1], rcond=None)[0]
    deficit = float(r @ r / ((X[:, 1] - X[:, 1].mean()) @ (X[:, 1] - X[:, 1].mean())))
    assert deficit == pytest.approx(target, rel=1e-4)
    e = res.explain(names)
    assert (e.status, e.rejected_by, e.rule) == ("rejected", "collinear", None)
    head = "its terms are collinear: x2[t]'s pivot, 1 - R² on the terms before it, is "
    assert e.reason.startswith(head)
    assert e.reason.endswith(", below 1e-08 (design §5.3)")
    shown = float(e.reason[len(head) :].split(",")[0])
    assert shown == pytest.approx(deficit, rel=5e-3)  # printed to 3 digits


def test_a_declared_sign_has_no_rule_and_a_sign_rule_is_named():
    space, df = declaration(), data(43)
    mom = ds.moments(space, df)
    # The signs opposite to the estimates of a[t] and b[t] alone, so that both fail.
    a = -int(np.sign(mom.fit(["a[t]"]).beta[0]))
    b = -int(np.sign(mom.fit(["b[t]"]).beta[0]))
    rule = ds.sign("b", b)
    res = ds.search(declaration(signs={"a": a}), df, 1, rules=[ds.one_per_base(), rule], top=1)
    ea, eb = res.explain(["a[t]"]), res.explain(["b[t]"])
    assert (ea.status, ea.rejected_by, ea.rule) == ("rejected", "signs", None)
    assert f"against its expected sign {a:+d} (declared)" in ea.reason
    assert (eb.status, eb.rejected_by) == ("rejected", "signs")
    assert eb.rule is rule
    assert f"against its expected sign {b:+d} (set by ds.sign)" in eb.reason


def test_the_sign_rule_of_a_form_wins_over_its_series():
    from dazsubset._search import _sign_rule

    form = ds.sign("a", 1, chain="diff(lag=1)")
    series = ds.sign("a", -1)
    _, _, res = run(44, 1, rules=[ds.one_per_base(), series, form], top=1)
    by_name = {t.name: t for t in res.moments.terms}
    assert _sign_rule([series, form], by_name["diff(a, lag=1)[t]"]) is form
    assert _sign_rule([series, form], by_name["a[t]"]) is series
    assert _sign_rule([series, form], by_name["b[t]"]) is None


def lagged(batch, ctx):
    """A custom rule: no model with a term at lag 1."""
    return ~(ctx.lag[batch.idx] == 1).any(axis=1)


def no_c(batch, ctx):
    """A custom filter step: no model with a term of c."""
    return ~np.isin(ctx.series[batch.idx], [ctx.series[ctx.names.index("c[t]")]]).any(axis=1)


def test_a_custom_rule_and_a_custom_filter_are_named():
    _, _, res = run(
        45,
        1,
        rules=[ds.one_per_base(), ds.custom(lagged)],
        engine=ds.engine.numpy(filter_step=no_c),
        top=1,
    )
    e = res.explain(["a[t-1]"])
    assert (e.status, e.rejected_by) == ("rejected", "custom:test_explain:lagged")
    assert e.rule.fn is lagged
    assert "custom rule test_explain:lagged" in e.reason
    f = res.explain(["c[t]"])
    assert (f.status, f.rejected_by, f.rule) == ("rejected", "filter", None)
    assert "filter step test_explain:no_c" in f.reason
    assert res.explain(["a[t]"]).status in ("finalist", "kept", "not kept")


def test_a_model_is_named_by_names_positions_or_terms_in_any_order():
    _, _, res = run(46, (1, 2), top=2)
    terms = res.moments.terms
    a = res.explain(["b[t]", "a[t-1]"])
    b = res.explain([terms.index(next(t for t in terms if t.name == "a[t-1]")), terms[4]])
    assert a == b
    assert a.terms == ("a[t-1]", "b[t]")
    best = res.explain(list(reversed(res[0].terms)))
    assert (best.status, best.rank, best.entry, best.family) == ("finalist", 1, 1, 1)
    assert best.score == res[0].score
    assert best.reason == "finalist 1, family 1's best member, entry 1"


def test_a_variant_and_a_model_not_kept_say_so():
    _, _, res = run(47, (1, 2), top=2, variants=2)
    r = res.ranking
    variant = next(i for i in range(len(r)) if r.idx[i] not in {f.idx for f in res})
    e = res.explain(list(r.idx[variant]))
    assert (e.status, e.entry, e.rank, e.family) == ("kept", variant + 1, None, r.family[variant])
    assert e.reason == f"kept at entry {variant + 1}, a variant of family {r.family[variant]}"
    worst = res.explain(["c[t-1]"])
    if worst.status == "not kept":
        assert "passes every rule" in worst.reason
        assert worst.entry is None and worst.rank is None


def test_a_model_of_a_size_not_searched_is_said_so_with_its_fit():
    _, _, res = run(48, (2, 2), top=1)
    e = res.explain(["a[t]"])
    assert (e.status, e.k) == ("not searched", 1)
    assert e.reason == "it has 1 searched terms; the search covered k = 2"
    assert math.isnan(e.score) and not math.isnan(e.rss)


@pytest.mark.parametrize(
    ("terms", "error", "match"),
    [
        ("a[t]", TypeError, "a list of one"),
        (None, TypeError, "a model's terms"),
        ([], ValueError, "one term or more"),
        (["a[t]", "a[t]"], ValueError, "a model holds each term once: a\\[t\\] twice"),
        (["a[t]", 0], ValueError, "twice"),
        (["z[t]"], ValueError, "not a candidate term"),
        (["d[t]"], ValueError, "not a candidate term"),
        ([12], ValueError, "position 12"),
        ([1.0], TypeError, "a term is a position"),
    ],
)
def test_explain_refuses_what_is_not_a_model_of_the_candidates(terms, error, match):
    _, _, res = run(49, 1, fixed=True, top=1)
    with pytest.raises(error, match=match):
        res.explain(terms)


def test_without_families_a_model_is_a_finalist_or_kept_by_its_entry():
    _, _, res = run(50, (1, 2), engine=ds.engine.numpy(keep_step=ds.steps.TopN()), top=2)
    r = res.ranking
    second = res.explain(list(r.idx[1]))
    assert (second.status, second.rank, second.entry, second.family) == ("finalist", 2, 2, None)
    assert second.reason == "finalist 2, entry 2"
    later = res.explain(list(r.idx[2]))
    assert (later.status, later.rank, later.entry) == ("kept", None, 3)
    assert later.reason == "kept at entry 3"


class RefusesC(ds.steps.Fit):
    """OLS from the moments, with ``G_SS⁻¹``, refusing every model with c[t] (NaN rss)."""

    def __call__(self, batch, ctx):
        std = _fit.ols(ctx.G, ctx.c, ctx.s, ctx.n, batch.idx, ctx.tol, ginv=True)
        c = ctx.names.index("c[t]")
        rss = np.where((batch.idx == c).any(axis=1), np.nan, std.rss)
        return ds.Fitted(beta=std.beta, rss=rss, ginv=std.ginv)


class SeesGinv(ds.steps.EBIC):
    """EBIC, recording the largest distance of each batch's ginv from ``inv(G_SS)``."""

    seen: ClassVar[list] = []

    def __call__(self, batch, ctx):
        Gs = ctx.G[batch.idx[:, :, None], batch.idx[:, None, :]]
        if len(batch.idx):
            SeesGinv.seen.append(float(np.max(np.abs(batch.ginv - np.linalg.inv(Gs)))))
        return super().__call__(batch, ctx)


def test_a_model_a_custom_fit_step_refuses_is_rejected_by_the_fit_step():
    # Stage 9, coverage. Oracle: the default engine's full list less the models with
    # c[t], whose scores the custom step, the same OLS, leaves as they were.
    keep = ds.engine.numpy(keep_step=ds.steps.TopN())
    _, _, full = run(51, (1, 2), engine=keep, top=1000)
    SeesGinv.seen = []
    refuses = ds.engine.numpy(fit_step=RefusesC(), score_step=SeesGinv(), keep_step=ds.steps.TopN())
    _, _, res = run(51, (1, 2), engine=refuses, top=1000)
    # The rows the fit step kept reach the score step with their G_SS⁻¹.
    assert SeesGinv.seen and max(SeesGinv.seen) < 1e-8
    expected = [i for i, terms in enumerate(full.ranking.terms) if "c[t]" not in terms]
    assert res.ranking.idx == tuple(full.ranking.idx[i] for i in expected)
    np.testing.assert_array_equal(res.ranking.score, full.ranking.score[expected])
    e = res.explain(["c[t]"])
    assert (e.status, e.rejected_by, e.rule) == ("rejected", "collinear", None)
    assert e.reason == "the fit step test_explain:RefusesC refuses it"
    f = full.explain(["c[t]"])
    assert f.status in ("finalist", "kept")


def test_a_model_the_top_n_keep_step_did_not_keep_says_so():
    # Stage 9, coverage. Oracle: the same search keeping every model, whose entry for
    # the model holds its score.
    engine = ds.engine.numpy(keep_step=ds.steps.TopN())
    _, _, res = run(52, (1, 2), engine=engine, top=2)
    _, _, full = run(52, (1, 2), engine=engine, top=1000)
    last = full.ranking.idx[-1]
    assert last not in res.ranking.idx
    e = res.explain(list(last))
    assert (e.status, e.entry, e.rank, e.family) == ("not kept", None, None, None)
    assert e.score == full.ranking.score[-1]
    assert e.reason == (
        f"it passes every rule, and scores {e.score:.6g}, but the keep step TopN() did not keep it"
    )


class Delegated(ds.steps.Keep):
    """Families by delegation, not by subclassing, and an empty array among its kept."""

    def __init__(self):
        self.inner = ds.steps.Families()

    def __call__(self, batch, ctx):
        return self.inner(batch, ctx)

    def kept(self):
        return [np.zeros((0, 1), dtype=np.intp), *self.inner.kept()]

    def shortlist(self, ranking, ctx):
        return self.inner.shortlist(ranking, ctx)

    def to_dict(self):
        return {}


def test_a_custom_keep_step_with_families_is_explained_as_families_are():
    # Stage 9, coverage: a keep step that forms families without being ds.steps.Families
    # (the search's top and variants then say how many it keeps), and an empty array
    # among the subsets it kept, which the rescoring skips. Oracle: the same search
    # with ds.steps.Families itself.
    _, _, ref = run(53, (1, 2), top=2, variants=1)
    _, _, res = run(53, (1, 2), engine=ds.engine.numpy(keep_step=Delegated()), top=2, variants=1)
    assert res.ranking.idx == ref.ranking.idx
    assert res.ranking.family.tolist() == ref.ranking.family.tolist()
    reasons = []
    for terms in (["a[t]"], ["b[t]"], ["c[t]"], ["a[t-1]"], ["b[t-1]"], ["c[t-1]"]):
        e, f = res.explain(terms), ref.explain(terms)
        assert (e.status, e.reason) == (f.status, f.reason)
        if e.status == "not kept":
            reasons.append(e.reason)
    assert reasons
    for reason in reasons:
        assert reason.endswith(", but its family is not among the best 2") or (
            "keeps its best 1 members, which score better" in reason
        )


@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_issue_49_explain_at_k_coefficients_against_n_rows(extra):
    # K = terms + 1 coefficients against n = 7 rows: at n - 1 the AIC and BIC are
    # statsmodels'; at n they have no residual (D30), so NaN, where a guard of K <= n
    # would raise from _criteria; at n + 1 the pivot test refuses the fit first.
    # Oracle: statsmodels OLS on the bound columns.
    import statsmodels.api as sm

    n = 7
    rng = np.random.default_rng(49)
    X = rng.standard_normal((n, n))
    y = X[:, 0] + rng.standard_normal(n)
    res = ds.search(space_of(0), frame_of(X, y, np.empty((n, 0))), 1, top=1)
    terms = [t.name for t in res.moments.terms][: n - 1 + extra]
    K = len(terms) + 1
    assert n + extra == K
    e = res.explain(terms)
    assert e.status == "not searched"
    if extra < 0:
        fit = sm.OLS(y, sm.add_constant(X[:, : len(terms)])).fit()
        assert e.rss == pytest.approx(fit.ssr, rel=1e-8)
        assert e.aic == pytest.approx(fit.aic, rel=1e-8)
        assert e.bic == pytest.approx(fit.bic, rel=1e-8)
    else:
        assert math.isnan(e.aic) and math.isnan(e.bic)
        assert math.isnan(e.rss) == (extra > 0)


def test_issue_58_judge_refuses_a_subset_the_structural_rules_do_not_admit():
    # explain checks the structural rules first; judge is handed only what they admit,
    # and says so when it is not.
    from dazsubset import _engine

    _, _, res = run(41, (1, 2), rules=[ds.one_per_base()], top=1)
    ctx = _engine.make_contexts(
        res.moments, (2,), res._ruleset, top=1, variants=3, seed=0, batch=10
    )[0]
    names = [t.name for t in res.moments.terms]
    row = sorted(names.index(t) for t in ("a[t]", "a[t-1]"))  # two terms of a
    with pytest.raises(ValueError, match="judge takes a subset the structural rules admit"):
        _engine.judge(res._engine.steps, row, ctx)
