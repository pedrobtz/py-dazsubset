"""The five steps of the naive engine: custom ones, the protocol and the records (design §6.3).

Oracles: the package's own steps, for custom steps that reimplement one as a plain
function or a subclass (equivalent inputs); `hashlib` on the exact source text a test
wrote to a module of its own, for a custom step's record; the terms' own attributes,
for the context's metadata arrays.

`run` pins the score and keep steps to `RSS` and `TopN` (the Stage 3 defaults) unless
a test passes its own, so the reimplementations below are compared with those; the
criteria and families have their own tests (`tests/test_criteria.py`,
`tests/test_families.py`), and `test_a_custom_score_that_reimplements_ebic_...`
compares a hand-written EBIC with the default engine.
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import sys

import brute
import numpy as np
import pytest
from frames import frame
from spaces import frame_of, space_of

import dazsubset as ds


@pytest.fixture(scope="module")
def mom():
    X, y, F = brute.generate(17, n=36, p=8, f=1)
    return ds.moments(space_of(1), frame_of(X, y, F))


STAGE3 = {"score_step": ds.steps.RSS(), "keep_step": ds.steps.TopN()}


def run(mom, **steps):
    # A custom enumeration may have no count(ctx), which needs allow_large (#52).
    allow = "enumerate_step" in steps
    return ds.engine.naive(**(STAGE3 | steps))(mom, k=(1, 4), top=8, allow_large=allow)


def assert_same(ranking, reference, exact=True):
    assert ranking.idx == reference.idx
    if exact:
        np.testing.assert_array_equal(ranking.score, reference.score)
    else:
        np.testing.assert_allclose(ranking.score, reference.score, rtol=1e-10)


# --- custom steps that reimplement a default ---------------------------------------------


def lexicographic(ctx):
    """Every subset of size ctx.k, by itertools, in batches of 10."""
    combos = itertools.combinations(range(ctx.p), ctx.k)
    while chunk := list(itertools.islice(combos, 10)):
        yield np.array(chunk)


def admit_all(batch, ctx):
    return np.ones(len(batch.idx), dtype=bool)


def lstsq_fit(batch, ctx):
    """OLS from the moments, solved by numpy.linalg, collinear subsets refused by rank."""
    idx = batch.idx
    Gs = ctx.G[idx[:, :, None], idx[:, None, :]]
    cs = ctx.c[idx]
    beta = np.full(idx.shape, np.nan)
    rss = np.full(len(idx), np.nan)
    for i in range(len(idx)):
        if np.linalg.matrix_rank(Gs[i]) == batch.k:
            beta[i] = np.linalg.lstsq(Gs[i], cs[i], rcond=None)[0]
            rss[i] = ctx.s - beta[i] @ cs[i]
    return ds.Fitted(beta=beta, rss=rss)


def rss_score(batch, ctx):
    return batch.rss


class Lexicographic(ds.steps.Enumerate):
    def __call__(self, ctx):
        yield from lexicographic(ctx)


class AdmitAll(ds.steps.Filter):
    def __call__(self, batch, ctx):
        return admit_all(batch, ctx)


class LstsqFit(ds.steps.Fit):
    def __call__(self, batch, ctx):
        return lstsq_fit(batch, ctx)


class RSSScore(ds.steps.Score):
    def __call__(self, batch, ctx):
        return batch.rss


class KeepAll(ds.steps.Keep):
    """Keeps every subset, then the best ctx.top of each size from the rescored list."""

    def __init__(self):
        self.rows = []

    def __call__(self, batch, ctx):
        self.rows.append(batch.idx.copy())

    def kept(self):
        return self.rows

    def shortlist(self, ranking, ctx):
        keep, seen = [], {}
        for i, k in enumerate(ranking.k):
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= ctx.top:
                keep.append(i)
        return ranking.take(keep)


@pytest.mark.parametrize(
    ("steps", "exact"),
    [
        ({"enumerate_step": lexicographic}, True),
        ({"filter_step": admit_all}, True),
        ({"fit_step": lstsq_fit}, False),
        ({"score_step": rss_score}, True),
        ({"enumerate_step": Lexicographic()}, True),
        ({"filter_step": AdmitAll()}, True),
        ({"fit_step": LstsqFit()}, False),
        ({"score_step": RSSScore()}, True),
        ({"keep_step": KeepAll()}, True),
        (
            {
                "enumerate_step": lexicographic,
                "filter_step": admit_all,
                "fit_step": lstsq_fit,
                "score_step": rss_score,
                "keep_step": KeepAll(),
            },
            False,
        ),
    ],
    ids=lambda v: (
        ",".join(f"{k}={type(s).__name__}" for k, s in v.items()) if isinstance(v, dict) else str(v)
    ),
)
def test_a_custom_step_that_reimplements_a_default_gives_the_same_list(mom, steps, exact):
    assert_same(run(mom, **steps), run(mom), exact=exact)


def ebic_score(batch, ctx):
    """EBIC by hand: statsmodels' -2 llf + K log n + 2 gamma log τ_k, gamma = 0.5."""
    n = ctx.n
    rss = batch.rss * ctx.moments.scale[-1] ** 2
    llf = -n / 2 * (np.log(2 * np.pi) + np.log(rss / n) + 1)
    K = batch.k + 1 + ctx.moments.f
    return -2 * llf + K * np.log(n) + 2 * 0.5 * np.log(ctx.rules.count(ctx.k))


class FamiliesByHand(ds.steps.Keep):
    """Keeps every subset; the shortlist groups the rescored list by series by hand."""

    def __init__(self):
        self.rows = []

    def __call__(self, batch, ctx):
        self.rows.append(batch.idx.copy())

    def kept(self):
        return self.rows

    def shortlist(self, ranking, ctx):
        series = [t.series for t in ctx.terms]
        order, count, keep = [], {}, []
        for i, row in enumerate(ranking.idx):
            key = frozenset(series[j] for j in row)
            if key not in order:
                order.append(key)
            count[key] = count.get(key, 0) + 1
            if order.index(key) < ctx.top and count[key] <= ctx.variants:
                keep.append(i)
        return ranking.take(keep)


@pytest.mark.parametrize(
    "steps",
    [
        {"score_step": ebic_score},
        {"keep_step": FamiliesByHand()},
        {"score_step": ebic_score, "keep_step": FamiliesByHand()},
    ],
    ids=["score", "keep", "both"],
)
def test_a_custom_step_that_reimplements_ebic_or_families_gives_the_default_list(mom, steps):
    reference = ds.engine.naive()(mom, k=(1, 4), top=6, variants=2)
    ranking = ds.engine.naive(**steps)(mom, k=(1, 4), top=6, variants=2)
    assert ranking.idx == reference.idx
    np.testing.assert_allclose(ranking.score, reference.score, rtol=1e-12)


def test_a_subset_enumerated_many_times_is_kept_once(mom):
    best = run(mom).by_size(2).idx[0]

    def repeats(ctx):
        # The best pair 50 times, in batches of every size, before and after the rest.
        if ctx.k == 2:
            yield np.array([best] * 30)
        yield from lexicographic(ctx)
        if ctx.k == 2:
            yield np.array([best] * 20)

    assert_same(run(mom, enumerate_step=repeats), run(mom))


def test_the_default_engine_is_the_defaults_put_together(mom):
    explicit = ds.engine.naive(
        enumerate_step=ds.steps.Combinations(),
        filter_step=ds.steps.Rules(),
        fit_step=ds.steps.OLS(),
        score_step=ds.steps.EBIC(gamma=0.5),
        keep_step=ds.steps.Families(),
    )
    assert explicit.to_dict() == ds.engine.naive().to_dict()
    assert_same(explicit(mom, k=(1, 4), top=8), ds.engine.naive()(mom, k=(1, 4), top=8))


def test_a_keep_step_starts_each_search_afresh(mom):
    keep = KeepAll()
    engine = ds.engine.naive(keep_step=keep)
    first = engine(mom, k=(1, 4), top=8)
    second = engine(mom, k=(1, 4), top=8)
    assert keep.rows == []  # the engine worked on its own copy
    assert_same(second, first)

    calls = []

    def fails_late(batch, ctx):
        calls.append(ctx.k)
        if ctx.k == 3:
            raise RuntimeError("a step failed part-way")
        return batch.rss

    with pytest.raises(RuntimeError, match="part-way"):
        ds.engine.naive(score_step=fails_late, keep_step=keep)(mom, k=(1, 4), top=8)
    assert calls == [1, 2, 3] and keep.rows == []  # nothing of the failed search stays
    assert_same(engine(mom, k=(1, 4), top=8), first)


# --- the batch and the context -----------------------------------------------------------


def test_later_steps_see_only_the_rows_the_filter_and_the_fit_kept():
    # Design §5.3's collinear triple: x[t], x[t-1] and diff(x)[t] of one series.
    X, y, F = brute.generate(5, n=30, p=5, collinear=True)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    seen = {"filter": [], "fit": [], "keep": []}

    def even_first(batch, ctx):
        seen["filter"].append(batch)
        return batch.idx[:, 0] % 2 == 0

    def spy_fit(batch, ctx):
        seen["fit"].append(batch)
        return ds.steps.OLS()(batch, ctx)

    class Spy(ds.steps.TopN):
        def __call__(self, batch, ctx):
            seen["keep"].append(batch)
            super().__call__(batch, ctx)

    ds.engine.naive(filter_step=even_first, fit_step=spy_fit, keep_step=Spy())(mom, k=3, top=100)
    # One batch of every subset; then the rescoring's batch of the kept ones.
    (enumerated,) = seen["filter"]
    every = np.array(list(itertools.combinations(range(5), 3)))
    np.testing.assert_array_equal(enumerated.idx, every)
    assert enumerated.mask is None and enumerated.beta is None

    searched, rescored = seen["fit"]
    admitted = every[every[:, 0] % 2 == 0]
    np.testing.assert_array_equal(searched.idx, admitted)
    np.testing.assert_array_equal(searched.mask, every[:, 0] % 2 == 0)
    assert searched.beta is None and searched.rss is None

    (kept,) = seen["keep"]
    assert [0, 1, 2] in admitted.tolist()
    np.testing.assert_array_equal(kept.idx, admitted[1:])  # (0, 1, 2) refused as collinear
    np.testing.assert_array_equal(rescored.idx, admitted[1:])
    assert kept.rss.shape == (len(kept.idx),) and kept.beta.shape == kept.idx.shape
    assert kept.score.shape == (len(kept),) and kept.ginv is None
    with pytest.raises(AttributeError):
        kept.score = None  # a batch is frozen
    for array in (kept.idx, kept.beta, kept.rss, kept.score):
        assert not array.flags.writeable


def test_the_context_holds_the_moments_and_the_terms_as_arrays():
    df = frame(8, ["y", "a", "b", "c"], n=30)
    space = ds.Candidates(
        "y",
        chains={"a": ["", "diff(lag=1)"], "*": [""]},
        lags={"*": range(2)},
        tags={"g": ["a", "c"]},
        signs={"a": 1, "b": -1},
    )
    mom = ds.moments(space, df)
    seen = []

    def spy(ctx):
        seen.append(ctx)
        yield from ()

    # Signs on series of several terms need one_per_base (design §7.2).
    engine = ds.engine.naive(enumerate_step=spy)
    engine(mom, k=(1, 2), rules=[ds.one_per_base()], top=4, seed=3, allow_large=True)
    ctx = seen[0]
    assert isinstance(ctx.rules, ds.rules.RuleSet) and ctx.rules.one_per_base
    assert [c.k for c in seen] == [1, 2] and ctx.sizes == (1, 2)
    assert ctx.moments is mom and ctx.top == 4 and ctx.batch == 500_000
    assert ctx.G is mom.G and ctx.c is mom.c and ctx.s == mom.s
    assert (ctx.n, ctx.p, ctx.tol) == (mom.n, mom.p, mom.tol)
    np.testing.assert_array_equal(ctx.blocks, mom.blocks)
    assert ctx.terms == mom.terms and ctx.names == tuple(t.name for t in mom.terms)
    assert ctx.series.tolist() == [t.series for t in mom.terms]
    assert ctx.base.tolist() == [["a", "b", "c"].index(t.series) for t in mom.terms]
    assert ctx.lag.tolist() == [t.lag for t in mom.terms]
    assert ctx.chain.tolist() == [str(t.chain) for t in mom.terms]
    assert ctx.sign.tolist() == [t.sign for t in mom.terms]
    assert set(ctx.tags) == {"g"}
    assert ctx.tags["g"].tolist() == ["g" in t.tags for t in mom.terms]
    assert isinstance(ctx.rng, np.random.Generator)
    for array in (ctx.series, ctx.base, ctx.lag, ctx.chain, ctx.sign, ctx.tags["g"]):
        assert not array.flags.writeable
    with pytest.raises(AttributeError):
        ctx.k = 3
    with pytest.raises(TypeError):
        ctx.tags["h"] = ctx.tags["g"]


def test_issue_46_a_custom_step_reads_the_signs_in_force():
    # ctx.sign is the sign each term must have, as the rules apply it: the declared
    # sign, overridden by ds.sign (by series, then by form), and 0 for an excluded
    # term. Oracle: the signs written by hand from the declaration and the rules.
    df = frame(8, ["y", "a", "b", "c"], n=30)
    space = ds.Candidates(
        "y",
        chains={"*": ["", "diff(lag=1)"]},
        lags={"*": [0]},
        signs={"a": 1, "b": -1, "c": 1},
    )
    mom = ds.moments(space, df)
    seen = []

    def spy(batch, ctx):
        seen.append(ctx)
        return np.ones(len(batch.idx), dtype=bool)

    rules = [
        ds.one_per_base(),
        ds.sign("a", -1),
        ds.sign("b", 1, chain="diff(lag=1)"),
        ds.exclude("c"),
    ]
    ds.engine.naive(filter_step=spy)(mom, k=1, rules=rules, top=4)
    # terms: a[t], diff(a)[t], b[t], diff(b)[t], c[t], diff(c)[t]
    want = {
        ("a", ""): -1,
        ("a", "diff(lag=1)"): -1,
        ("b", ""): -1,
        ("b", "diff(lag=1)"): 1,
        ("c", ""): 0,
        ("c", "diff(lag=1)"): 0,
    }
    assert seen
    for ctx in seen:
        assert ctx.sign.tolist() == [want[(t.series, str(t.chain))] for t in mom.terms]
        np.testing.assert_array_equal(ctx.sign, ctx.rules.sign)
        assert not ctx.sign.flags.writeable


# --- what a step must return -------------------------------------------------------------


def returns(value):
    def step(batch, ctx):
        return value(batch) if callable(value) else value

    return step


@pytest.mark.parametrize(
    ("steps", "match"),
    [
        ({"enumerate_step": lambda ctx: iter([np.array([[0, 9]])])}, "position 9"),
        ({"enumerate_step": lambda ctx: iter([np.array([[0, 0]])])}, "twice"),
        ({"enumerate_step": lambda ctx: iter([np.array([[0, 1, 2]])])}, r"\(B, 2\)"),
        ({"enumerate_step": lambda ctx: iter([np.array([[0.0, 1.0]])])}, "integer"),
        ({"enumerate_step": lambda ctx: 3}, "iterator"),
        ({"filter_step": returns(lambda b: np.ones(len(b.idx) + 1, bool))}, "mask of shape"),
        ({"filter_step": returns(lambda b: np.ones(len(b.idx)))}, "boolean"),
        ({"fit_step": returns(lambda b: (b.idx, b.idx[:, 0]))}, "Fitted"),
        (
            {
                "fit_step": returns(
                    lambda b: ds.Fitted(beta=b.idx[:, :1] * 1.0, rss=b.idx[:, 0] * 1.0)
                )
            },
            "beta of shape",
        ),
        (
            {"fit_step": returns(lambda b: ds.Fitted(beta=b.idx * 1.0, rss=np.ones(1)))},
            "rss of shape",
        ),
        (
            {
                "fit_step": returns(
                    lambda b: ds.Fitted(beta=b.idx * 1.0, rss=np.ones(len(b.idx)), ginv=np.ones(1))
                )
            },
            "ginv of shape",
        ),
        ({"score_step": returns(lambda b: np.ones(2))}, "score of shape"),
        ({"score_step": returns(lambda b: np.full(len(b.idx), np.nan))}, "NaN"),
    ],
)
def test_a_step_that_returns_the_wrong_thing_is_named(mom, steps, match):
    (key,) = steps
    kind = key.removesuffix("_step")
    with pytest.raises(
        (TypeError, ValueError), match=rf"{kind} step .*{match}|{match}.*{kind} step"
    ):
        ds.engine.naive(**steps)(mom, k=2, top=3, allow_large=True)


@pytest.mark.parametrize(
    ("steps", "match"),
    [
        ({"fit_step": 3}, "callable"),
        ({"score_step": ds.steps.OLS()}, "a fit step, not a score step"),
        ({"enumerate_step": ds.steps.TopN()}, "a keep step, not an enumerate step"),
        ({"keep_step": lambda batch, ctx: None}, "subclass of ds.steps.Keep"),
        ({"keep_step": ds.steps.RSS()}, "a score step, not a keep step"),
    ],
)
def test_a_step_of_the_wrong_kind_is_refused(steps, match):
    with pytest.raises(TypeError, match=match):
        ds.engine.naive(**steps)


# --- records -----------------------------------------------------------------------------

SOURCE = '''import numpy as np


def tagged_score(batch, ctx):
    """A custom score in a module of its own."""
    return batch.rss + 0.0


class Shrunk(object):
    pass
'''


@pytest.fixture
def module(tmp_path, monkeypatch):
    (tmp_path / "custom_steps_mod.py").write_text(SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("custom_steps_mod")
    yield mod
    sys.modules.pop("custom_steps_mod", None)


def test_the_default_steps_are_recorded_by_name_and_parameters():
    assert ds.engine.naive().to_dict() == {
        "steps": [
            {"step": "enumerate", "name": "Combinations", "params": {}},
            {"step": "filter", "name": "Rules", "params": {}},
            {"step": "fit", "name": "OLS", "params": {}},
            {"step": "score", "name": "EBIC", "params": {"gamma": 0.5}},
            {"step": "keep", "name": "Families", "params": {"top": None, "variants": None}},
        ],
        "replayable": True,
    }
    stage3 = ds.engine.naive(**STAGE3).to_dict()["steps"][3:]
    assert stage3 == [
        {"step": "score", "name": "RSS", "params": {}},
        {"step": "keep", "name": "TopN", "params": {}},
    ]
    engine = ds.engine.naive(enumerate_step=ds.steps.Combinations(), batch=3)
    # The batch size depends on the machine, not the search: it is not recorded.
    assert engine.to_dict() == ds.engine.naive().to_dict()
    assert engine.custom == ()


def test_a_custom_function_is_recorded_by_qualified_name_and_source_hash(module):
    first = SOURCE.index("def tagged_score")
    text = SOURCE[first : SOURCE.index("class Shrunk")].rstrip("\n") + "\n"
    engine = ds.engine.naive(score_step=module.tagged_score)
    record = engine.to_dict()
    assert record["replayable"] is False
    assert record["steps"][3] == {
        "step": "score",
        "custom": "custom_steps_mod:tagged_score",
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    assert record["steps"][:3] == ds.engine.naive().to_dict()["steps"][:3]
    assert engine.custom == (module.tagged_score,)


class Ridge(ds.steps.Fit):
    """A subclass with a parameter: its to_dict() is its public attributes."""

    def __init__(self, lam):
        self.lam = lam
        self._cache = None

    def __call__(self, batch, ctx):
        Gs = ctx.G[batch.idx[:, :, None], batch.idx[:, None, :]] + self.lam * np.eye(batch.k)
        cs = ctx.c[batch.idx]
        beta = np.linalg.solve(Gs, cs[..., None])[..., 0]
        return ds.Fitted(beta=beta, rss=ctx.s - np.sum(beta * cs, axis=1))


class Shifted(ds.steps.OLS):
    """A subclass of a built-in step is custom too."""

    def to_dict(self):
        return {"shift": 1}


def test_a_custom_subclass_is_recorded_with_its_to_dict(mom):
    import inspect

    record = ds.engine.naive(fit_step=Ridge(0.5)).to_dict()["steps"][2]
    assert record == {
        "step": "fit",
        "custom": f"{__name__}:Ridge",
        "sha256": hashlib.sha256(inspect.getsource(Ridge).encode("utf-8")).hexdigest(),
        "params": {"lam": 0.5},
    }
    record = ds.engine.naive(fit_step=Shifted()).to_dict()
    assert record["replayable"] is False
    assert record["steps"][2]["custom"] == f"{__name__}:Shifted"
    assert record["steps"][2]["params"] == {"shift": 1}
    ranking = ds.engine.naive(fit_step=Ridge(0.0))(mom, k=2, top=5)
    assert_same(ranking, ds.engine.naive()(mom, k=2, top=5), exact=False)


def test_a_step_without_readable_source_is_recorded_without_a_hash():
    namespace = {}
    exec(compile("def made(batch, ctx):\n    return batch.rss\n", "<made>", "exec"), namespace)
    made = namespace["made"]
    made.__module__ = "somewhere"
    record = ds.engine.naive(score_step=made).to_dict()
    assert record["steps"][3] == {"step": "score", "custom": "somewhere:made", "sha256": None}
    assert record["replayable"] is False


# --- the protocol's edges ----------------------------------------------------------------


class KeepEverything(ds.steps.Keep):
    """No shortlist of its own: the base class's keeps the whole rescored list."""

    def __init__(self):
        self.rows = []

    def __call__(self, batch, ctx):
        self.rows.append(batch.idx)

    def kept(self):
        return self.rows


def test_the_base_shortlist_keeps_every_rescored_subset(mom):
    ranking = ds.engine.naive(keep_step=KeepEverything())(mom, k=(1, 2), top=1)
    assert len(ranking) == 8 + 28
    assert sorted(ranking.idx) == sorted(
        [(j,) for j in range(8)] + list(itertools.combinations(range(8), 2))
    )


def test_an_enumeration_may_return_any_iterable_and_empty_batches(mom):
    lists = ds.engine.naive(
        enumerate_step=lambda ctx: [np.empty((0, ctx.k), int), np.array([[0, 1]])]
    )
    assert lists(mom, k=2, top=3, allow_large=True).idx == ((0, 1),)


def test_a_filter_that_admits_nothing_gives_an_empty_ranking(mom):
    ranking = ds.engine.naive(filter_step=lambda b, c: np.zeros(len(b.idx), bool))(mom, k=(1, 2))
    assert len(ranking) == 0 and ranking.idx == () and ranking.score.shape == (0,)
    assert dict(ranking.counts) == {1: 8, 2: 28}


class BadKept(KeepEverything):
    def kept(self):
        return [np.arange(3)]


class BadShortlist(KeepEverything):
    def shortlist(self, ranking, ctx):
        return list(ranking.idx)


class Unfinished(ds.steps.Score):
    pass


class UnfinishedKeep(ds.steps.Keep):
    def __call__(self, batch, ctx):
        pass


@pytest.mark.parametrize(
    ("steps", "error", "match"),
    [
        (
            {"keep_step": BadKept()},
            ValueError,
            r"keep step .*BadKept kept an array of shape \(3,\)",
        ),
        ({"keep_step": BadShortlist()}, TypeError, r"keep step .*BadShortlist gave a shortlist"),
        ({"score_step": Unfinished()}, NotImplementedError, None),
        ({"enumerate_step": type("E", (ds.steps.Enumerate,), {})()}, NotImplementedError, None),
        ({"filter_step": type("F", (ds.steps.Filter,), {})()}, NotImplementedError, None),
        ({"fit_step": type("F", (ds.steps.Fit,), {})()}, NotImplementedError, None),
        ({"keep_step": type("K", (ds.steps.Keep,), {})()}, NotImplementedError, None),
        ({"keep_step": UnfinishedKeep()}, NotImplementedError, None),
    ],
)
def test_a_keep_step_that_hands_back_the_wrong_thing_is_named(mom, steps, error, match):
    with pytest.raises(error, match=match):
        ds.engine.naive(**steps)(mom, k=2, top=3, allow_large=True)


def test_steps_and_engines_describe_themselves(mom):
    engine = ds.engine.naive(fit_step=Ridge(0.5), batch=7)
    assert engine.batch == 7 and engine.name == "naive"
    assert (
        dict(engine.steps)["fit"].name == "Ridge" and repr(engine.steps["fit"]) == "Ridge(lam=0.5)"
    )
    assert repr(ds.steps.Combinations()) == "Combinations()"
    assert f"fit_step={__name__}:Ridge" in repr(engine) and "enumerate_step=Combinations()" in repr(
        engine
    )
    ranking = ds.engine.naive(fit_step=Ridge(0.5), keep_step=ds.steps.TopN())(mom, k=(1, 2), top=2)
    assert repr(ranking) == "<Ranking of 4 subsets, sizes [1, 2]>"
    with pytest.raises(TypeError):
        engine.steps["fit"] = None


# --- the engine's checks of a step's rows (#51) ------------------------------------------


def test_issue_51_a_row_repeating_a_required_term_is_the_enumerate_steps_error(mom):
    # k = 1 and one required term: a step yielding the required term itself gives the
    # row [r, r], two terms wide, which is the step's bug, not a collinear subset.
    required = [t.name for t in mom.terms].index("x3[t]")

    def again(ctx):
        return iter([np.array([[required]])])

    engine = ds.engine.naive(enumerate_step=again)
    with pytest.raises(
        ValueError, match=r"enumerate step .*again gave a subset holding a term twice"
    ):
        engine(mom, k=1, rules=[ds.require("x3[t]")], allow_large=True)


@pytest.mark.parametrize("position", [-1, 8])
def test_issue_51_a_position_out_of_range_is_named_at_p(mom, position):
    # p = 8: positions 0 to 7 are the candidates'; -1 and p itself are not.
    assert mom.p == 8

    def outside(ctx):
        return iter([np.array([[0, position]])])

    with pytest.raises(
        ValueError,
        match=rf"enumerate step .*outside gave position {position}, not a candidate's, 0 to 7",
    ):
        ds.engine.naive(enumerate_step=outside)(mom, k=2, allow_large=True)


class KeptOutside(KeepEverything):
    def kept(self):
        return [np.array([[0, 8]])]


class KeptTwice(KeepEverything):
    def kept(self):
        return [np.array([[1, 1]])]


@pytest.mark.parametrize(
    ("keep", "match"),
    [(KeptOutside(), "gave position 8"), (KeptTwice(), "gave a subset holding a term twice")],
)
def test_issue_51_the_rescorings_checks_name_the_keep_step(mom, keep, match):
    # A kept row out of range or holding a term twice is the keep step's bug.
    with pytest.raises(ValueError, match=rf"the keep step .*{type(keep).__name__} {match}"):
        ds.engine.naive(keep_step=keep)(mom, k=2)
