"""Families (design §8.1): the shortlist holds alternatives, not lags of one model.

Oracle: every model the structural rules admit (`rulebrute.models`), less the
collinear ones (`brute.fit`'s rank), scored by statsmodels' BIC + 2 gamma log τ_k with τ_k
counted by brute force, ranked by score with ties within a relative 1e-10 of the
best of their group going by size and then lexicographic index (design §6), then
grouped by hand: a model's family is the set of series of its terms, the families
are ranked by their best member, the best `top` families are kept, and of each its
best `variants` members. The engine's list must be that list, in that order, with
those family labels, whatever the batch size and the order of the enumeration.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import rulebrute
from hypothesis import example, given
from hypothesis import strategies as st
from test_criteria import statsmodels_fit, tau
from test_rules import SERIES, TERMS, frame_space

import dazsubset as ds

TIE = 1e-10
ALL = 10_000


def ranked(entries):
    """Entries (score, k, model) in rank order: by score, ties anchored at the best."""
    entries = sorted(entries)
    out = []
    i = 0
    while i < len(entries):
        a = entries[i][0]
        j = i + 1
        while j < len(entries) and entries[j][0] - a <= TIE * abs(a):
            j += 1
        out += sorted(entries[i:j], key=lambda e: (e[1], e[2]))
        i = j
    return out


def brute_families(mom, rules, sizes, top, variants, gamma=0.5):
    """The shortlist by brute force: (model, family label) in rank order."""
    space = rulebrute.Space.of(mom)
    data = [r.to_dict() for r in rules]
    entries = []
    for k in sizes:
        log_tau = math.log(tau(space, data, k)) if tau(space, data, k) else 0.0
        for m in rulebrute.models(space, data, k):
            if rulebrute.collinear(space, m):
                continue
            entries.append((statsmodels_fit(space, m).bic + 2 * gamma * log_tau, k, m))
    families: dict[frozenset, int] = {}
    members: dict[frozenset, int] = {}
    out = []
    for _, _, m in ranked(entries):
        key = frozenset(space.series[j] for j in m)
        if key not in families:
            families[key] = len(families) + 1
        members[key] = members.get(key, 0) + 1
        if families[key] <= top and members[key] <= variants:
            out.append((m, families[key]))
    return out


def assert_is(ranking, expected):
    assert ranking.idx == tuple(m for m, _ in expected)
    assert ranking.family.tolist() == [f for _, f in expected]


@given(
    seed=st.integers(0, 2**32 - 1),
    one_per_base=st.booleans(),
    require=st.sampled_from([None, *SERIES, *TERMS]),
    fixed=st.booleans(),
    top=st.integers(1, 8),
    variants=st.integers(1, 4),
    batch=st.sampled_from([1, 7, 500_000]),
)
# Found by the full profile: three models of b[t] and two of c's terms span the same
# columns and tie but for rounding, wider than a margin of 2 (test_engine.py's
# test_a_tie_group_wider_than_the_margin_keeps_its_first_subset).
@example(seed=39030761, one_per_base=False, require="b", fixed=False, top=1, variants=1, batch=1)
def test_the_kept_families_and_variants_equal_a_brute_force_grouping(
    seed, one_per_base, require, fixed, top, variants, batch
):
    mom = frame_space(seed, fixed=fixed)
    rules = ([ds.one_per_base()] if one_per_base else []) + (
        [ds.require(require)] if require else []
    )
    try:
        ranking = ds.engine.numpy(batch=batch)(
            mom, k=(1, 3), rules=rules, top=top, variants=variants
        )
    except ds.RuleError:
        return
    assert_is(ranking, brute_families(mom, rules, (1, 2, 3), top, variants))


def test_a_family_is_a_set_of_series_whatever_the_size():
    # Without one_per_base the family {a} holds models of one, two and three terms of a.
    mom = frame_space(5)
    ranking = ds.engine.numpy()(mom, k=(1, 3), top=ALL, variants=ALL)
    series = [t.series for t in mom.terms]
    label = {}
    for m, f in zip(ranking.idx, ranking.family.tolist(), strict=True):
        label.setdefault(frozenset(series[j] for j in m), set()).add(f)
    assert all(len(f) == 1 for f in label.values())
    assert len({f for (f,) in label.values()}) == len(label) == 7  # the non-empty subsets of 3
    assert {len(m) for m in ranking.idx if {series[j] for j in m} == {"a"}} == {1, 2, 3}
    # Families are numbered by their best member's rank.
    firsts = [ranking.family.tolist().index(f) for f in range(1, 8)]
    assert firsts == sorted(firsts)


class Shuffled(ds.steps.Combinations):
    """The default enumeration's subsets in a shuffled order, five at a time."""

    def __call__(self, ctx):
        rows = np.concatenate(list(super().__call__(ctx)))
        rows = rows[ctx.rng.permutation(len(rows))][:, ::-1]
        for a in range(0, len(rows), 5):
            yield rows[a : a + 5]


@pytest.mark.parametrize("one_per_base", [False, True])
def test_families_do_not_depend_on_the_order_of_the_enumeration_or_the_batch(one_per_base):
    mom = frame_space(13, fixed=True)
    rules = [ds.one_per_base()] if one_per_base else []
    reference = ds.engine.numpy()(mom, k=(1, 3), rules=rules, top=4, variants=2)
    for engine in (ds.engine.numpy(enumerate_step=Shuffled()), ds.engine.numpy(batch=1)):
        # Shuffled has no count(ctx), so it needs allow_large (#52).
        ranking = engine(mom, k=(1, 3), rules=rules, top=4, variants=2, allow_large=True)
        assert ranking.idx == reference.idx
        np.testing.assert_array_equal(ranking.family, reference.family)
        np.testing.assert_array_equal(ranking.score, reference.score)
    assert_is(reference, brute_families(mom, rules, (1, 2, 3), 4, 2))


def test_top_counts_families_overall_and_by_size_gives_one_size():
    mom = frame_space(7)
    ranking = ds.engine.numpy()(mom, k=(1, 3), rules=[ds.one_per_base()], top=5, variants=2)
    assert sorted(set(ranking.family.tolist())) == [1, 2, 3, 4, 5]
    assert len(ranking.leaders()) == 5
    leaders = ranking.leaders()
    assert leaders.family.tolist() == [1, 2, 3, 4, 5]
    assert all(
        ranking.idx.index(m) < ranking.idx.index(o)
        for m, f in zip(leaders.idx, leaders.family.tolist(), strict=True)
        for o, g in zip(ranking.idx, ranking.family.tolist(), strict=True)
        if g == f and o != m
    )
    for k in (1, 2, 3):
        mine = ranking.by_size(k)
        assert set(mine.k.tolist()) <= {k}
        assert ranking.attrition[k].kept == len(mine)


def test_the_families_step_takes_top_and_variants_or_reads_the_search():
    mom = frame_space(9)
    rules = [ds.one_per_base()]
    by_call = ds.engine.numpy()(mom, k=(1, 2), rules=rules, top=3, variants=1)
    by_step = ds.engine.numpy(keep_step=ds.steps.Families(top=3, variants=1))(
        mom, k=(1, 2), rules=rules, top=50, variants=3
    )
    assert by_step.idx == by_call.idx and len(by_call) == 3
    assert ds.engine.numpy().steps["keep"].to_dict() == {"top": None, "variants": None}
    record = ds.engine.numpy(keep_step=ds.steps.Families(top=3, variants=1)).to_dict()["steps"][4]
    assert record == {"step": "keep", "name": "Families", "params": {"top": 3, "variants": 1}}


class Holding(ds.steps.Families):
    """Families, recording how much it hands back for rescoring."""

    handed: ClassVar[list] = []

    def kept(self):
        out = super().kept()
        Holding.handed.append(out)
        return out


@pytest.mark.parametrize("batch", [1, 500_000])
def test_the_families_step_hands_back_its_top_and_a_margin(batch):
    # At most 2 * top families, 2 * variants members of each, for rescoring: the
    # same ones whether a batch holds one subset or all of them.
    mom = frame_space(10)
    Holding.handed = []
    ds.engine.numpy(keep_step=Holding(), batch=batch)(mom, k=(1, 3), top=2, variants=1)
    (handed,) = Holding.handed
    series = [t.series for t in mom.terms]
    rows = sorted(tuple(r) for arr in handed for r in arr.tolist())
    fams = {}
    for r in rows:
        fams.setdefault(frozenset(series[j] for j in r), []).append(r)
    assert len(fams) == 4
    assert all(len(v) == 2 for v in fams.values())
    # By brute force: each family's best two, and the families of the best four.
    expected = brute_families(mom, [], (1, 2, 3), top=4, variants=2)
    assert rows == sorted(m for m, _ in expected)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"top": 0}, "top"),
        ({"variants": 0}, "variants"),
        ({"variants": True}, "variants"),
        ({"top": 1.5}, "top"),
    ],
)
def test_the_families_step_checks_its_parameters(kwargs, match):
    with pytest.raises((TypeError, ValueError), match=match):
        ds.steps.Families(**kwargs)


@pytest.mark.parametrize("variants", [0, -1, True, 2.0])
def test_the_engine_checks_variants(variants):
    mom = frame_space(1)
    with pytest.raises((TypeError, ValueError), match="variants"):
        ds.engine.numpy()(mom, k=1, variants=variants)


def test_the_context_carries_top_and_variants():
    seen = []

    def spy(batch, ctx):
        seen.append((ctx.top, ctx.variants))
        return np.ones(len(batch.idx), dtype=bool)

    ds.engine.numpy(filter_step=spy)(frame_space(2), k=1, top=7, variants=2)
    assert set(seen) == {(7, 2)}


def test_a_ranking_from_a_keep_step_without_families_has_none():
    mom = frame_space(3)
    ranking = ds.engine.numpy(keep_step=ds.steps.TopN())(mom, k=(1, 2), top=3)
    assert ranking.family is None
    with pytest.raises(ValueError, match="famil"):
        ranking.leaders()


@pytest.mark.parametrize("p", [63, 64, 65])
def test_families_of_up_to_and_over_64_series_equal_a_brute_force_grouping(p):
    # A family's key is the set of its series as bits, one 64-bit word per 64 series:
    # 63 and 64 series fit one word, the 65th is the first of a second (Stage 9,
    # coverage). Each series has one term, so every family has one member; keys that
    # merged two families would drop the worse of the two, with variants = 1.
    rng = np.random.default_rng(p)
    n = 40
    X = rng.standard_normal((n, p))
    y = X[:, 3] - 0.5 * X[:, p - 1] + rng.standard_normal(n)
    index = pd.period_range("2000Q1", periods=n, freq="Q")
    data = {"y": y} | {f"x{j:02d}": X[:, j] for j in range(p)}
    space = ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]})
    mom = ds.moments(space, pd.DataFrame(data, index=index))
    assert len({t.series for t in mom.terms}) == p
    ranking = ds.engine.numpy()(mom, k=(1, 2), top=ALL, variants=1)
    expected = brute_families(mom, [], (1, 2), ALL, 1)
    assert len(expected) == p + p * (p - 1) // 2
    assert_is(ranking, expected)


@pytest.mark.parametrize("m", [1, 63, 64, 65, 128, 129])
def test_two_family_keys_are_equal_exactly_when_their_sets_of_series_are(m):
    # The bit keys of `Families`, one 64-bit word per 64 series, straddled at the word
    # boundaries (Stage 9, coverage). Oracle: Python's frozenset of the series.
    from dazsubset._steps import _family_keys

    rng = np.random.default_rng(m)
    base = np.repeat(np.arange(m), 2)  # two terms of each series
    idx = rng.integers(0, len(base), size=(400, 3))
    idx[:20] = len(base) - 1  # the last series alone, three times
    keys = _family_keys(base, idx)
    assert keys.shape == (400, max(1, (m + 63) // 64))
    sets = [frozenset(base[row].tolist()) for row in idx]
    for i in range(len(idx)):
        same = (keys == keys[i]).all(axis=1)
        assert same.tolist() == [s == sets[i] for s in sets]


@pytest.mark.parametrize("m", [1, 64, 65, 129])
def test_issue_58_no_row_gives_no_family_key(m):
    # An empty batch has keys of shape (0, words), one word per 64 series, as a
    # non-empty one does; the multi-word case had a branch of its own.
    from dazsubset._steps import _family_keys

    base = np.repeat(np.arange(m), 2)
    keys = _family_keys(base, np.empty((0, 3), dtype=np.intp))
    assert keys.shape == (0, max(1, (m + 63) // 64)) and keys.dtype == np.uint64
