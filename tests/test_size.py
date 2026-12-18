"""The size of the search: the count, base-first enumeration and the refusal (design §6.4).

Oracles: `math.comb` sums (C(p, k) without `one_per_base`; C(m, k) v^k for m series
of v terms each, and C(p, 2) minus each series' C(v, 2) pairs with it); itertools'
combinations of the terms, filtered to one term per series, for what `Combinations`
enumerates. The refusal is straddled at the limit by counting, never enumerating:
counts of 1e9 - 1, 1e9 and 1e9 + 1 come from series sizes the test chose.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from frames import frame
from hypothesis import given
from hypothesis import strategies as st

import dazsubset as ds
from dazsubset import _engine, _steps

LIMIT = 10**9


def space_of_groups(sizes):
    """A space whose series s<i> has sizes[i] terms (lags 0 to sizes[i] - 1)."""
    names = [f"s{i}" for i in range(len(sizes))]
    lags = {n: range(v) for n, v in zip(names, sizes, strict=True)}
    return ds.Candidates("y", chains={"*": [""]}, lags=lags)


def enumerated(mom, k, one_per_base, batch):
    seen = []

    def spy(batch_, ctx):
        seen.append(batch_.idx.copy())
        return np.ones(len(batch_.idx), dtype=bool)

    engine = ds.engine.naive(filter_step=spy, batch=batch)
    ranking = engine(mom, k=k, rules=[ds.one_per_base()] if one_per_base else [], top=1)
    rows = np.concatenate(seen) if seen else np.empty((0, k), dtype=int)
    return rows, ranking, [len(r) for r in seen]


# --- the count ---------------------------------------------------------------------------


@given(
    sizes=st.lists(st.integers(1, 12), min_size=1, max_size=10),
    k=st.integers(1, 6),
)
def test_the_count_equals_math_comb_sums(sizes, k):
    p = sum(sizes)
    assert _steps.count_subsets(sizes, k, one_per_base=False) == math.comb(p, k)
    # One term per series: a sum over the k-sets of series of the product of their sizes.
    expected = sum(math.prod(c) for c in itertools.combinations(sizes, k))
    assert _steps.count_subsets(sizes, k, one_per_base=True) == expected
    if k == 2:
        pairs = math.comb(p, 2) - sum(math.comb(v, 2) for v in sizes)
        assert _steps.count_subsets(sizes, 2, one_per_base=True) == pairs


@pytest.mark.parametrize(("m", "v", "k"), [(26, 12, 3), (26, 12, 4), (26, 12, 5), (300, 1, 4)])
def test_the_count_of_equal_series_is_comb_times_a_power(m, v, k):
    # Design §13's table: 26 series of 12 variants under one_per_base.
    assert _steps.count_subsets([v] * m, k, one_per_base=True) == math.comb(m, k) * v**k
    assert _steps.count_subsets([v] * m, k, one_per_base=False) == math.comb(m * v, k)


@pytest.mark.parametrize("one_per_base", [False, True])
def test_the_engine_counts_each_size_from_the_series(one_per_base):
    sizes = [3, 1, 2, 4]
    mom = ds.moments(space_of_groups(sizes), frame(1, ["y", "s0", "s1", "s2", "s3"], n=20))
    rules = [ds.one_per_base()] if one_per_base else []
    ranking = ds.engine.naive()(mom, k=(1, 5), rules=rules, top=1)
    p = sum(sizes)
    if one_per_base:
        expected = {
            k: sum(math.prod(c) for c in itertools.combinations(sizes, k)) for k in range(1, 6)
        }
    else:
        expected = {k: math.comb(p, k) for k in range(1, 6)}
    assert dict(ranking.counts) == expected


def test_a_custom_enumeration_has_no_count():
    mom = ds.moments(space_of_groups([2, 2]), frame(1, ["y", "s0", "s1"], n=20))
    ranking = ds.engine.naive(enumerate_step=lambda ctx: iter([np.array([[0]])]))(mom, k=1, top=1)
    assert dict(ranking.counts) == {1: None}


# --- base-first enumeration --------------------------------------------------------------


@given(
    sizes=st.lists(st.integers(1, 4), min_size=1, max_size=5),
    k=st.integers(1, 4),
    one_per_base=st.booleans(),
    batch=st.sampled_from([1, 2, 3, 7, 50, 500_000]),
)
def test_combinations_enumerates_every_subset_once(sizes, k, one_per_base, batch):
    names = [f"s{i}" for i in range(len(sizes))]
    mom = ds.moments(space_of_groups(sizes), frame(1, ["y", *names], n=max(sizes) + 12))
    series = [t.series for t in mom.terms]
    rows, ranking, lengths = enumerated(mom, k, one_per_base, batch)
    expected = {
        c
        for c in itertools.combinations(range(mom.p), k)
        if not one_per_base or len({series[j] for j in c}) == k
    }
    got = [tuple(r) for r in rows.tolist()]
    assert len(got) == len(set(got)), "a subset enumerated twice"
    assert set(got) == expected
    assert ranking.counts[k] == len(expected)
    assert all(n == batch for n in lengths[:-1]) and all(0 < n <= batch for n in lengths)
    assert all(list(r) == sorted(r) for r in got)


def test_combinations_goes_family_by_family():
    # Base first (design §6.4, D18): the subsets of one set of series are contiguous.
    sizes = [2, 3, 2]
    mom = ds.moments(space_of_groups(sizes), frame(1, ["y", "s0", "s1", "s2"], n=20))
    rows, _, _ = enumerated(mom, 2, True, 500_000)
    base = np.array([int(t.series[1:]) for t in mom.terms])
    families = [tuple(base[r]) for r in rows]
    runs = [f for f, _ in itertools.groupby(families)]
    assert runs == [(0, 1), (0, 2), (1, 2)]


# --- the refusal -------------------------------------------------------------------------


def groups_for(total):
    """Series sizes whose two-term subsets under one_per_base number `total`, near 1e9.

    C(p, 2) minus each series' C(v, 2) pairs: p = 44,722 terms give C(p, 2) =
    1,000,006,281, so the series inside one per base must take 6,281 + (1e9 - total)
    pairs away.
    """
    p = 44_722
    excess = math.comb(p, 2) - total
    sizes = []
    while excess:
        v = max(v for v in range(2, 200) if math.comb(v, 2) <= excess)
        sizes.append(v)
        excess -= math.comb(v, 2)
    return sizes + [1] * (p - sum(sizes))


@pytest.mark.parametrize(
    ("total", "refused"), [(LIMIT - 1, False), (LIMIT, False), (LIMIT + 1, True)]
)
def test_the_refusal_straddles_1e9_subsets_counted_never_enumerated(total, refused):
    sizes = groups_for(total)
    count = _steps.count_subsets(sizes, 2, one_per_base=True)
    assert count == total
    assert _engine.LIMIT == LIMIT
    if refused:
        with pytest.raises(ValueError, match=f"{total:,} subsets.*allow_large=True"):
            _engine.check_size({2: count}, allow_large=False)
    else:
        _engine.check_size({2: count}, allow_large=False)
    _engine.check_size({2: count}, allow_large=True)


@pytest.mark.parametrize(("limit", "refused"), [(55, True), (56, False), (57, False)])
def test_the_engine_refuses_a_space_above_the_limit_before_enumerating(monkeypatch, limit, refused):
    # Six terms and k = (1, 4): C(6,1) + C(6,2) + C(6,3) + C(6,4) = 56 subsets, with
    # the limit set to 56 - 1, 56 and 56 + 1.
    mom = ds.moments(space_of_groups([2, 2, 1, 1]), frame(1, ["y", "s0", "s1", "s2", "s3"], n=20))
    assert sum(math.comb(6, k) for k in (1, 2, 3, 4)) == 56
    monkeypatch.setattr(_engine, "LIMIT", limit)
    calls = []

    class Spy(ds.steps.Combinations):
        def __call__(self, ctx):
            calls.append(ctx.k)
            yield from super().__call__(ctx)

    engine = ds.engine.naive(enumerate_step=Spy())
    if refused:
        with pytest.raises(ValueError, match=r"56 subsets.*limit of 55.*allow_large=True"):
            engine(mom, k=(1, 4), top=1)
        assert calls == []
        ranking = engine(mom, k=(1, 4), top=1, allow_large=True)
    else:
        ranking = engine(mom, k=(1, 4), top=1)
    assert calls == [1, 2, 3, 4]
    assert dict(ranking.counts) == {1: 6, 2: 15, 3: 20, 4: 15}


@pytest.mark.parametrize(("limit", "refused"), [(23, True), (24, False), (25, False)])
def test_the_refusal_counts_the_subsets_the_structural_rules_admit(monkeypatch, limit, refused):
    # Series of 2, 2, 1 and 1 terms under one_per_base with s0 required: one of the
    # 2 terms of s0 and k - 1 of the other series, 2 + 2 x 4 + 2 x 5 + 2 x 2 = 24
    # subsets for k = 1 to 4, against the 56 of the unrestricted space; the limit is
    # set to 24 - 1, 24 and 24 + 1.
    mom = ds.moments(space_of_groups([2, 2, 1, 1]), frame(1, ["y", "s0", "s1", "s2", "s3"], n=20))
    rules = [ds.one_per_base(), ds.require("s0")]
    by_size = {
        k: sum(
            1
            for c in itertools.combinations(range(mom.p), k)
            if len({mom.terms[j].series for j in c}) == k and any(j in (0, 1) for j in c)
        )
        for k in (1, 2, 3, 4)
    }
    assert by_size == {1: 2, 2: 8, 3: 10, 4: 4}
    monkeypatch.setattr(_engine, "LIMIT", limit)
    engine = ds.engine.naive()
    if refused:
        with pytest.raises(ValueError, match=r"24 subsets.*limit of 23"):
            engine(mom, k=(1, 4), rules=rules, top=1)
        ranking = engine(mom, k=(1, 4), rules=rules, top=1, allow_large=True)
    else:
        ranking = engine(mom, k=(1, 4), rules=rules, top=1)
    assert dict(ranking.counts) == by_size
