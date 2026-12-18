"""The NumPy engine against brute force, its seed, its batches and its tie rule (design §6, §6.1).

Oracles: every subset of a generated space fitted from its rows by
`numpy.linalg.lstsq` (`brute.fit_all`) and sorted by RSS within each size; the
subsets' lexicographic order (`brute.subsets`) for exact ties; a generator seeded as
the engine is, for the draws a step makes from `ctx.rng`.

The brute-force comparisons run the engine with Stage 3's score and keep steps, `RSS`
and `TopN` (`stage3`), so a ranking is compared size by size; the criteria and the
families are compared with brute force in `tests/test_criteria.py` and
`tests/test_families.py`. Two subsets whose brute-force RSS agree to within the
precision of a fit from moments (design §5.1, "Precision") may come in either order,
so position i of the engine's list is checked to hold a subset whose brute-force RSS
is the i-th smallest of its size, and to have that RSS to 1e-10.
"""

from __future__ import annotations

import brute
import numpy as np
import pandas as pd
import pytest
from frames import frame
from hypothesis import given
from hypothesis import strategies as st
from spaces import frame_of, space_of

import dazsubset as ds
from dazsubset import _engine

RTOL = 1e-10


def stage3(**steps):
    """The NumPy engine scoring by RSS and keeping the best `top` of each size."""
    return ds.engine.numpy(**({"score_step": ds.steps.RSS(), "keep_step": ds.steps.TopN()} | steps))


# --- the brute-force ranking -------------------------------------------------------------


def brute_lists(X, y, F, sizes, top, admit=lambda subset: True):
    """For each size, the best `top` subsets by lstsq RSS, collinear ones left out."""
    lists = {}
    for k in sizes:
        fits = [
            f
            for f in brute.fit_all(X, y, [k], F if F.shape[1] else None)
            if not f.collinear and admit(f.subset)
        ]
        fits.sort(key=lambda f: (f.rss, f.subset))
        lists[k] = fits[:top]
    return lists


def assert_ranking_is_brute(ranking, lists, X, y, F):
    """Each size's list holds, at position i, a subset with the i-th smallest brute RSS."""
    every = {}
    for k, fits in lists.items():
        got = ranking.by_size(k)
        assert len(got) == len(fits), f"k={k}: {len(got)} subsets kept, brute force has {len(fits)}"
        assert len(set(got.idx)) == len(got), f"k={k}: a subset kept twice"
        for i, (subset, rss) in enumerate(zip(got.idx, got.rss, strict=True)):
            if subset not in every:
                every[subset] = brute.fit(X, y, subset, F if F.shape[1] else None)
            mine = every[subset]
            assert not mine.collinear, f"k={k}: the collinear subset {subset} was ranked"
            np.testing.assert_allclose(rss, mine.rss, rtol=RTOL, err_msg=f"RSS of {subset}")
            np.testing.assert_allclose(
                mine.rss, fits[i].rss, rtol=RTOL, err_msg=f"k={k}, position {i}: {subset}"
            )
        assert all(len(s) == k for s in got.idx)


# --- the ranked list equals brute force --------------------------------------------------


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(14, 40),
    p=st.integers(1, 8),
    f=st.integers(0, 2),
    lo=st.integers(1, 4),
    span=st.integers(0, 3),
    top=st.integers(1, 30),
    collinear=st.booleans(),
)
def test_the_ranked_list_equals_brute_force_over_every_subset(
    seed, n, p, f, lo, span, top, collinear
):
    collinear = collinear and p >= 3
    X, y, F = brute.generate(seed, n=n, p=p, f=f, collinear=collinear)
    mom = ds.moments(space_of(f), frame_of(X, y, F))
    sizes = range(lo, min(lo + span, 4) + 1)
    if sizes[0] > p:  # no subset of any size: refused before the first batch (#52)
        with pytest.raises(ValueError, match="admit no subset"):
            stage3()(mom, k=(sizes[0], sizes[-1]), top=top)
        return
    ranking = stage3()(mom, k=(sizes[0], sizes[-1]), top=top)
    assert_ranking_is_brute(ranking, brute_lists(X, y, F, sizes, top), X, y, F)
    assert ranking.terms == tuple(tuple(mom.terms[j].name for j in s) for s in ranking.idx)
    if collinear and 3 in sizes:
        assert (0, 1, 2) not in ranking.idx  # x[t], x[t-1] and their difference


@given(
    seed=st.integers(0, 2**32 - 1),
    one_per_base=st.booleans(),
    top=st.integers(1, 40),
    fixed=st.booleans(),
)
def test_the_ranked_list_equals_brute_force_with_several_terms_per_series(
    seed, one_per_base, top, fixed
):
    # Three series, each through two chains at lags 0 and 1: twelve terms in groups
    # of four, with design §5.3's exactly collinear triples inside each group.
    df = frame(seed, ["y", "a", "b", "c", "d"], n=36)
    space = ds.Candidates(
        "y",
        chains={"*": ["", "diff(lag=1)"]},
        lags={"*": range(2)},
        fixed=["d"] if fixed else [],
    )
    mom = ds.moments(space, df)
    bound = mom.bound
    X, y = bound.X.to_numpy(), bound.y.to_numpy()
    F = bound.F.to_numpy().reshape(len(y), -1)
    series = [t.series for t in mom.terms]

    def admit(subset):
        return not one_per_base or len({series[j] for j in subset}) == len(subset)

    rules = [ds.one_per_base()] if one_per_base else []
    ranking = stage3()(mom, k=(1, 3), rules=rules, top=top)
    assert_ranking_is_brute(ranking, brute_lists(X, y, F, range(1, 4), top, admit), X, y, F)


def test_the_list_is_ordered_by_score_then_size_and_index():
    X, y, F = brute.generate(3, n=30, p=6)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    ranking = stage3()(mom, k=(1, 3), top=5)
    keys = list(zip(ranking.score, ranking.k, ranking.idx, strict=True))
    assert keys == sorted(keys)
    assert [len(ranking.by_size(k)) for k in (1, 2, 3)] == [5, 5, 5]
    np.testing.assert_allclose(ranking.rss, ranking.score * mom.scale[-1] ** 2, rtol=1e-15)


# --- the seed, the batch size and ties ---------------------------------------------------


def random_subsets(ctx):
    """An enumeration that draws 40 subsets of size ctx.k from ctx.rng (duplicates and all)."""
    rows = np.stack([ctx.rng.choice(ctx.p, size=ctx.k, replace=False) for _ in range(40)])
    yield rows


def test_the_same_seed_gives_the_same_list_and_ctx_rng_is_seeded_from_it():
    X, y, F = brute.generate(11, n=30, p=8)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    engine = stage3(enumerate_step=random_subsets)
    # random_subsets has no count(ctx), so it needs allow_large (#52).
    first = engine(mom, k=(2, 3), top=10, seed=5, allow_large=True)
    again = engine(mom, k=(2, 3), top=10, seed=5, allow_large=True)
    other = engine(mom, k=(2, 3), top=10, seed=6, allow_large=True)
    assert first.idx == again.idx
    np.testing.assert_array_equal(first.score, again.score)
    assert first.idx != other.idx

    # The oracle: the same draws from a generator seeded with 5, sizes in order.
    rng = np.random.default_rng(5)
    drawn = {
        k: {tuple(sorted(int(j) for j in rng.choice(8, size=k, replace=False))) for _ in range(40)}
        for k in (2, 3)
    }
    for k in (2, 3):
        mine = brute_lists(X, y, F, [k], 10, admit=lambda s, k=k: s in drawn[k])[k]
        assert first.by_size(k).idx == tuple(f.subset for f in mine)


@pytest.mark.parametrize("batch", [1, 2, 7, 64, 1000])
def test_a_different_batch_size_gives_the_same_list(batch):
    X, y, F = brute.generate(21, n=40, p=9, f=1)
    mom = ds.moments(space_of(1), frame_of(X, y, F))
    reference = ds.engine.numpy()(mom, k=(1, 4), top=12)
    ranking = ds.engine.numpy(batch=batch)(mom, k=(1, 4), top=12)
    assert ranking.idx == reference.idx
    np.testing.assert_array_equal(ranking.score, reference.score)
    np.testing.assert_array_equal(ranking.rss, reference.rss)


def flat(batch, ctx):
    """A score of 0 for every subset: all of them tie."""
    return np.zeros(len(batch.idx))


@pytest.mark.parametrize("batch", [1, 5, 500_000])
def test_exact_ties_come_out_in_lexicographic_order(batch):
    X, y, F = brute.generate(4, n=30, p=7)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    ranking = stage3(score_step=flat, batch=batch)(mom, k=(1, 3), top=6)
    expected = []
    for k in (1, 2, 3):
        expected += list(brute.subsets(7, [k]))[:6]
    assert ranking.idx == tuple(expected)


def scores_of(values):
    """A score step giving term j of a one-term subset the score values[j]."""
    values = np.asarray(values, dtype=float)

    def score(batch, ctx):
        return values[batch.idx[:, 0]]

    return score


def ties(a: float, b: float, tie: float = 1e-10) -> bool:
    """Design §6's tie: b within a relative `tie` of a, the better score."""
    return b - a <= tie * abs(a)


def the_last_tie(a: float) -> float:
    """The largest float b > a that ties with a, by `ties`."""
    b = a + 1e-10 * abs(a)
    while ties(a, np.nextafter(b, np.inf)):
        b = np.nextafter(b, np.inf)
    while not ties(a, b):
        b = np.nextafter(b, -np.inf)
    return b


@pytest.mark.parametrize("a", [1.0, 3.7, -250.0])
def test_ties_within_a_relative_1e_10_straddle_the_limit(a):
    X, y, F = brute.generate(9, n=30, p=3)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    limit = the_last_tie(a)
    cases = {
        "0.5e-10": (a + 0.5e-10 * abs(a), True),
        "the last float that ties": (limit, True),
        "the next float": (np.nextafter(limit, np.inf), False),
        "2e-10": (a + 2e-10 * abs(a), False),
    }
    assert _engine.TIE == 1e-10
    for what, (b, tied) in cases.items():
        # Term 0 scores b, worse than term 1's a: a tie puts term 0 first by index.
        ranking = ds.engine.numpy(score_step=scores_of([b, a, a + 1.0]))(mom, k=1, top=3)
        expected = ((0,), (1,), (2,)) if tied else ((1,), (0,), (2,))
        assert ranking.idx == expected, f"{what}: b - a = {b - a!r}"


@pytest.mark.parametrize("a", [1.0, 2.0, -4.0, 0.75])
def test_a_score_exactly_at_the_tie_tolerance_ties(monkeypatch, a):
    # With a tolerance that is a power of two, b - a can equal it times |a| exactly.
    tie = 2.0**-33
    monkeypatch.setattr(_engine, "TIE", tie)
    X, y, F = brute.generate(9, n=30, p=3)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    at = a + tie * abs(a)
    assert at - a == tie * abs(a)
    for b, tied in [(at, True), (np.nextafter(at, np.inf), False)]:
        ranking = ds.engine.numpy(score_step=scores_of([b, a, a + 1.0]))(mom, k=1, top=3)
        assert ranking.idx == (((0,), (1,), (2,)) if tied else ((1,), (0,), (2,))), b - a


def test_a_tie_group_is_anchored_at_its_best_score():
    X, y, F = brute.generate(9, n=30, p=3)
    mom = ds.moments(space_of(0), frame_of(X, y, F))
    # Term 2 is best; term 1 within 0.6e-10 of it, term 0 within 0.6e-10 of term 1
    # but 1.2e-10 from term 2: terms 2 and 1 tie, term 0 starts the next group.
    values = [1.0 + 1.2e-10, 1.0 + 0.6e-10, 1.0]
    ranking = ds.engine.numpy(score_step=scores_of(values))(mom, k=1, top=3)
    assert ranking.idx == ((1,), (2,), (0,))


@pytest.mark.parametrize("keep", ["TopN", "Families"])
@pytest.mark.parametrize("batch", [1, 500_000])
def test_a_tie_group_wider_than_the_margin_keeps_its_first_subset(keep, batch):
    # Found by the full profile in Stage 5 (#10): models that span the same columns,
    # such as {c[t], c[t-1]} and {c[t], diff(c)[t]}, tie but for rounding, and a keep
    # step that held its margin by the exact score dropped the lexicographically
    # first. Here five one-term models of one series score within rounding, the
    # first worst, the margin is 2 and the list keeps 1: the tie puts term 0 first.
    from test_rules import frame_space

    mom = frame_space(1)
    values = np.full(mom.p, 5.0)
    values[:4] = [1.0 + 4e-13, 1.0, 1.0 + 1e-13, 1.0 + 2e-13]
    step = ds.steps.TopN() if keep == "TopN" else ds.steps.Families()
    engine = ds.engine.numpy(score_step=scores_of(values), keep_step=step, batch=batch)
    ranking = engine(mom, k=1, top=1, variants=1)
    assert ranking.idx == ((0,),)


# --- refusals ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mom():
    X, y, F = brute.generate(2, n=30, p=5)
    return ds.moments(space_of(0), frame_of(X, y, F))


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"k": 0}, ValueError, "k is"),
        ({"k": -1}, ValueError, "k is"),
        ({"k": True}, TypeError, "k is"),
        ({"k": 1.0}, TypeError, "k is"),
        ({"k": (3, 2)}, ValueError, "k is"),
        ({"k": (0, 2)}, ValueError, "k is"),
        ({"k": (1, 2, 3)}, TypeError, "k is"),
        ({"k": "2"}, TypeError, "k is"),
        ({"k": 2, "top": 0}, ValueError, "top is"),
        ({"k": 2, "top": 2.0}, TypeError, "top is"),
        ({"k": 2, "top": False}, TypeError, "top is"),
        ({"k": 2, "seed": -1}, ValueError, "seed is"),
        ({"k": 2, "seed": 1.5}, TypeError, "seed is"),
        ({"k": 2, "seed": None}, TypeError, "seed is"),
        ({"k": 2, "allow_large": 1}, TypeError, "allow_large is"),
    ],
)
def test_the_engine_call_refuses_bad_arguments(mom, kwargs, error, match):
    with pytest.raises(error, match=match):
        ds.engine.numpy()(mom, **kwargs)


def test_the_engine_reads_moments_only(mom):
    with pytest.raises(TypeError, match="Moments"):
        ds.engine.numpy()(pd.DataFrame(), k=1)


@pytest.mark.parametrize("batch", [0, -5, 2.5, True, None])
def test_the_batch_size_is_a_positive_integer(batch):
    with pytest.raises((TypeError, ValueError), match="batch is"):
        ds.engine.numpy(batch=batch)


def test_sizes_beyond_the_space_give_nothing(mom):
    ranking = ds.engine.numpy()(mom, k=(5, 6), top=3)
    assert ranking.idx == ((0, 1, 2, 3, 4),)
    assert dict(ranking.counts) == {5: 1, 6: 0}


# --- the compiled engine in 0.1 ----------------------------------------------------------


def house_rule(batch, ctx):
    return np.ones(len(batch.idx), dtype=bool)


def test_issue_63_the_compiled_engine_is_not_implemented_in_0_1():
    # "Not yet" is NotImplementedError, apart from a malformed engine's ValueError (D44).
    with pytest.raises(NotImplementedError, match=r"compiled engine.*0\.3") as err:
        _engine.resolve("compiled")
    assert not isinstance(err.value, ValueError)
    with pytest.raises(ValueError, match="numpy") as err:
        _engine.resolve("fast")
    assert not isinstance(err.value, NotImplementedError)


def test_the_compiled_engine_with_a_custom_step_names_the_step():
    with pytest.raises(ValueError, match=r"test_engine:house_rule.*NumPy engine only"):
        _engine.resolve("compiled", custom=[house_rule])
    engine = ds.engine.numpy(filter_step=house_rule)
    with pytest.raises(ValueError, match=r"test_engine:house_rule.*NumPy engine only"):
        _engine.resolve("compiled", custom=engine.custom)


def test_resolve_gives_the_numpy_engine():
    engine = _engine.resolve("numpy")
    assert isinstance(engine, ds.engine.NumpyEngine)
    assert engine.to_dict() == ds.engine.numpy().to_dict()
    mine = ds.engine.numpy(score_step=flat)
    assert _engine.resolve(mine) is mine
    with pytest.raises(ValueError, match="numpy"):
        _engine.resolve("fast")
    with pytest.raises(TypeError, match="engine is"):
        _engine.resolve(3)


def test_issue_61_the_engine_is_numpy_and_naive_is_not_an_alias():
    # Oracle: the user's decision of 2026-12-18 (D46): renamed before 0.1.0, no alias.
    assert ds.engine.numpy is not np and callable(ds.engine.numpy)
    assert ds.engine.numpy().name == "numpy"
    assert not hasattr(ds.engine, "naive") and not hasattr(ds.engine, "NaiveEngine")
    with pytest.raises(ValueError, match=r"engine is 'numpy', 'compiled'.*not 'naive'"):
        _engine.resolve("naive")
