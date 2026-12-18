"""`ds.search` and its result (design §12, D33).

Oracles:

- the pieces `ds.search` is built from, each tested against brute force or
  statsmodels in its own stage: `ds.moments`, the NumPy engine
  (`ds.engine.numpy(...)(mom, k, ...)`) and `ds.finalists`; the search is those
  pieces called in a row, with `rank` mapped to the score step by hand;
- statsmodels' `params` and `bse` of each finalist's refit for `compare`;
- the counts made before the search (`ranking.counts`) for `progress`, and the
  attrition of a search over the batches that ran for an interrupted one;
- `signal.getsignal` before and after, for the Ctrl-C handler;
- `ds.moments` on the frame with the column dropped, for the sample `exclude`
  keeps (D32).
"""

from __future__ import annotations

import signal
import threading

import numpy as np
import pandas as pd
import pytest
from frames import frame

import dazsubset as ds
from dazsubset import _search

SERIES = ["a", "b", "c"]


def declaration(*, fixed=False, signs=None, holdout=4):
    """Series a, b, c through '' and diff(lag=1) at lags 0 and 1: twelve terms."""
    return ds.Candidates(
        "y",
        chains={"*": ["", "diff(lag=1)"]},
        lags={"*": range(2)},
        tags={"rates": ["a", "b"], "housing": ["b", "c"]},
        signs=signs or {},
        fixed=["d"] if fixed else [],
        holdout=holdout,
    )


def data(seed=1, *, fixed=False, n=40, **kw):
    return frame(seed, ["y", *SERIES, *(["d"] if fixed else [])], n=n, **kw)


def run(frame_seed=1, k=(1, 2), *, rules=None, fixed=False, signs=None, **kw):
    """`ds.search` of `declaration` on `data(frame_seed)`; one_per_base by default."""
    space = declaration(fixed=fixed, signs=signs)
    df = data(frame_seed, fixed=fixed)
    rules = [ds.one_per_base()] if rules is None else rules
    return space, df, ds.search(space, df, k, rules=rules, **kw)


def same_ranking(a, b):
    assert a.idx == b.idx
    assert a.terms == b.terms
    np.testing.assert_array_equal(a.score, b.score)
    np.testing.assert_array_equal(a.rss, b.rss)
    assert (a.family is None) == (b.family is None)
    if a.family is not None:
        assert a.family.tolist() == b.family.tolist()
    assert {k: v.to_dict() for k, v in a.attrition.items()} == {
        k: v.to_dict() for k, v in b.attrition.items()
    }


# --- the pieces it is built from ----------------------------------------------------------


@pytest.mark.parametrize("fixed", [False, True])
def test_search_is_the_moments_the_engine_and_the_refits_in_a_row(fixed):
    rules = [ds.one_per_base(), ds.require("b"), ds.max_vif(30)]
    space, df, res = run(3, (1, 3), rules=rules, fixed=fixed, top=4, variants=2, seed=5)
    mom = ds.moments(space, df)
    ranking = ds.engine.numpy()(mom, (1, 3), rules=rules, top=4, variants=2, seed=5)
    same_ranking(res.ranking, ranking)
    assert res.complete
    expected = ds.finalists(mom, df, ranking.leaders(), rules=rules)
    assert len(res) == len(expected) == 4
    for got, want in zip(res, expected, strict=True):
        assert (got.rank, got.idx, got.terms, got.family) == (
            want.rank,
            want.idx,
            want.terms,
            want.family,
        )
        assert got.rss == want.rss
        pd.testing.assert_series_equal(got.to_statsmodels().params, want.to_statsmodels().params)
    assert res.sample == mom.sample
    assert res.moments.terms == mom.terms


@pytest.mark.parametrize(
    ("rank", "step"),
    [
        (None, ds.ebic()),
        ("ebic", ds.ebic()),
        ("bic", ds.bic()),
        (ds.ebic(gamma=1.0), ds.ebic(gamma=1.0)),
        (ds.bic(), ds.bic()),
    ],
)
def test_rank_is_the_score_step_of_the_ranking(rank, step):
    space, df, res = run(2, (1, 2), rank=rank, top=3)
    mom = ds.moments(space, df)
    ranking = ds.engine.numpy(score_step=step)(mom, (1, 2), rules=[ds.one_per_base()], top=3)
    same_ranking(res.ranking, ranking)
    (record,) = [s for s in res.inputs["steps"] if s["step"] == "score"]
    assert record == {"step": "score", "name": type(step).__name__, "params": step.to_dict()}


def test_rank_keeps_the_engines_other_steps():
    def halved(batch, ctx):
        fitted = ds.steps.OLS()(batch, ctx)
        return ds.Fitted(beta=fitted.beta, rss=fitted.rss / 2, ginv=fitted.ginv)

    space, df, res = run(2, 1, engine=ds.engine.numpy(fit_step=halved, batch=7), rank="bic", top=2)
    mom = ds.moments(space, df)
    ranking = ds.engine.numpy(fit_step=halved, score_step=ds.bic())(
        mom, 1, rules=[ds.one_per_base()], top=2
    )
    same_ranking(res.ranking, ranking)
    assert res.run["batch"] == 7
    assert not res.replayable


@pytest.mark.parametrize(
    ("kw", "error", "match"),
    [
        ({"rank": "aic"}, ValueError, "rank is 'ebic', 'bic'"),
        ({"rank": "EBIC"}, ValueError, "rank is 'ebic', 'bic'"),
        ({"rank": lambda batch, ctx: batch.rss}, TypeError, "the engine's"),
        ({"rank": ds.steps.RSS()}, TypeError, "ds.engine.numpy"),
        (
            {"rank": "bic", "engine": ds.engine.numpy(score_step=ds.bic())},
            ValueError,
            "given twice",
        ),
    ],
)
def test_rank_is_refused_when_it_is_not_a_criterion_or_is_given_twice(kw, error, match):
    with pytest.raises(error, match=match):
        run(**kw)


def test_the_engines_own_score_step_ranks_without_rank():
    space, df, res = run(2, (1, 2), engine=ds.engine.numpy(score_step=ds.steps.RSS()), top=3)
    mom = ds.moments(space, df)
    ranking = ds.engine.numpy(score_step=ds.steps.RSS())(
        mom, (1, 2), rules=[ds.one_per_base()], top=3
    )
    same_ranking(res.ranking, ranking)


@pytest.mark.parametrize(("top", "variants"), [(1, 1), (2, 3), (5, 2)])
def test_top_and_variants_reach_the_keep_step_and_the_record(top, variants):
    _, _, res = run(4, (1, 2), top=top, variants=variants)
    families = res.ranking.family.tolist()
    assert sorted(set(families)) == list(range(1, top + 1))
    assert max(families.count(f) for f in set(families)) <= variants
    assert len(res) == top
    assert [f.rank for f in res] == list(range(1, top + 1))
    assert res.inputs["ranking"] == {"top": top, "variants": variants}


def test_a_keep_step_without_families_refits_the_first_top():
    _, _, res = run(4, (1, 2), engine=ds.engine.numpy(keep_step=ds.steps.TopN()), top=3)
    assert res.ranking.family is None
    assert [f.idx for f in res] == list(res.ranking.idx[:3])
    assert [f.rank for f in res] == [1, 2, 3]
    assert all(f.family is None for f in res)


def test_issue_63_the_compiled_engine_is_refused_and_names_a_custom_rule():
    with pytest.raises(NotImplementedError, match=r"planned for 0\.3"):
        run(engine="compiled")

    def house(batch, ctx):
        return np.ones(len(batch.idx), dtype=bool)

    with pytest.raises(ValueError, match=r"test_search:.*house.*NumPy engine only"):
        run(engine="compiled", rules=[ds.one_per_base(), ds.custom(house)])


# --- Ctrl-C ------------------------------------------------------------------------------


class Interrupting(ds.steps.Combinations):
    """The default enumeration, raising KeyboardInterrupt instead of its `at`-th batch."""

    def __init__(self, at):
        self.at = at
        self.seen = []

    def __call__(self, ctx):
        for idx in super().__call__(ctx):
            if len(self.seen) + 1 == self.at:
                raise KeyboardInterrupt
            self.seen.append((ctx.k, idx.copy()))
            yield idx


def test_a_keyboard_interrupt_leaves_an_incomplete_result_that_refuses_to_save(tmp_path):
    # Under one_per_base, 12 models of one term and 48 of two (66 less the 18 pairs
    # of one series), in batches of 5: the interrupt comes instead of the fifth.
    step = Interrupting(at=5)
    _, _, res = run(5, (1, 2), engine=ds.engine.numpy(enumerate_step=step, batch=5), top=3)
    assert not res.complete
    # What it kept is what a search of the batches that ran keeps: their counts.
    ran = {k: sum(len(idx) for kk, idx in step.seen if kk == k) for k in (1, 2)}
    assert {k: a.admitted for k, a in res.ranking.attrition.items()} == ran
    assert ran[1] == 12 and 0 < ran[2] < 48
    assert res.run["evaluated"] == sum(ran.values())
    assert len(res) > 0  # the finalists so far are refitted, to look at
    done = sum(ran.values())
    with pytest.raises(RuntimeError, match=rf"interrupted.*{done} of 60 subsets.*not saved"):
        res.save(tmp_path / "search.json")
    with pytest.raises(RuntimeError, match=r"interrupted.*not written"):
        res.to_modelset()
    assert list(tmp_path.iterdir()) == []
    assert "incomplete" in repr(res)


def test_without_an_interrupt_the_same_search_is_complete(tmp_path):
    _, _, res = run(5, (1, 2), engine=ds.engine.numpy(batch=5), top=3)
    assert res.complete
    res.save(tmp_path / "search.json")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "search.json",
        f"search.json.results.{res.search['results']['format']}",
    ]


def main_thread():
    return threading.current_thread() is threading.main_thread()


@pytest.mark.skipif(not main_thread(), reason="a signal handler is set in the main thread only")
def test_ctrl_c_stops_the_search_at_the_next_batch_and_restores_the_handler():
    before = signal.getsignal(signal.SIGINT)
    calls = []

    def progress(done, total):
        calls.append((done, total))
        if len(calls) == 2:
            signal.raise_signal(signal.SIGINT)

    _, _, res = run(5, (1, 2), engine=ds.engine.numpy(batch=5), top=3, progress=progress)
    assert not res.complete
    assert calls == [(5, 60), (10, 60)]
    assert sum(a.admitted for a in res.ranking.attrition.values()) == 10
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.skipif(not main_thread(), reason="a signal handler is set in the main thread only")
def test_a_second_ctrl_c_ends_the_call_and_restores_the_handler():
    before = signal.getsignal(signal.SIGINT)

    def progress(done, total):
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        run(5, (1, 2), engine=ds.engine.numpy(batch=5), progress=progress)
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.skipif(not main_thread(), reason="a signal handler is set in the main thread only")
def test_issue_53_a_handler_not_installed_from_python_is_restored_as_the_default(monkeypatch):
    # signal.signal returns None for a handler not installed from Python (an embedding
    # interpreter's); restoring None was a TypeError that left the search's handler in
    # place. The default handler is restored instead.
    from dazsubset import _search

    real = signal.signal
    installed = []

    def embedded(signum, handler):
        previous = real(signum, handler)
        installed.append(handler)
        return None if len(installed) == 1 else previous

    monkeypatch.setattr(_search.signal, "signal", embedded)
    try:
        _, _, res = run(5, (1, 2), engine=ds.engine.numpy(batch=5), top=3)
        assert res.complete
        assert installed[-1] is signal.default_int_handler
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        real(signal.SIGINT, signal.default_int_handler)


def test_a_keyboard_interrupt_outside_the_main_thread_also_stops_the_search():
    out = {}

    def target():
        step = Interrupting(at=2)
        out["res"] = run(5, (1, 2), engine=ds.engine.numpy(enumerate_step=step, batch=5), top=2)[2]

    t = threading.Thread(target=target)
    t.start()
    t.join()
    assert not out["res"].complete


# --- progress ----------------------------------------------------------------------------


def test_progress_is_called_after_each_batch_with_the_count():
    calls = []
    _, _, res = run(
        6,
        (1, 2),
        rules=[],
        engine=ds.engine.numpy(batch=7),
        progress=lambda d, t: calls.append((d, t)),
    )
    total = sum(res.ranking.counts.values())
    assert total == 78  # 12 subsets of one term, and 66 of two
    # Each size is enumerated in batches of at most 7: 12 = 7 + 5, 66 = 9 * 7 + 3.
    sizes = [7, 5, *([7] * 9), 3]
    assert calls == [(int(np.cumsum(sizes)[i]), total) for i in range(len(sizes))]
    assert res.run["evaluated"] == total


def test_progress_without_a_count_reports_none():
    class Uncounted(ds.steps.Combinations):
        count = None

    calls = []
    run(
        6,
        1,
        engine=ds.engine.numpy(enumerate_step=Uncounted()),
        progress=lambda d, t: calls.append(t),
        allow_large=True,  # not counted, so allowed (#52)
    )
    assert calls == [None]


def test_progress_true_draws_one_line_on_stderr(capsys):
    run(6, (1, 2), rules=[], engine=ds.engine.numpy(batch=40), progress=True)
    err = capsys.readouterr().err
    assert err.endswith("\n")
    assert err.count("\n") == 1
    # 12 subsets of one term in one batch, then 66 of two in batches of 40.
    assert err == (
        "\rdazsubset: 12 of 78 subsets (15%)"
        "\rdazsubset: 52 of 78 subsets (66%)"
        "\rdazsubset: 78 of 78 subsets (100%)\n"
    )


def test_progress_true_without_a_count_draws_the_subsets_done(capsys):
    # Stage 9, coverage: no total to divide by. 12 subsets of one term in one batch.
    class Uncounted(ds.steps.Combinations):
        count = None

    engine = ds.engine.numpy(enumerate_step=Uncounted())
    run(6, 1, rules=[], engine=engine, progress=True, allow_large=True)  # not counted (#52)
    assert capsys.readouterr().err == "\rdazsubset: 12 subsets\n"


def test_progress_true_draws_nothing_when_no_batch_is_scored(capsys):
    # Stage 9, coverage: an enumeration that yields nothing, so no batch reaches the
    # progress line and closing it writes no newline either. (A search the rules leave
    # empty is refused before it runs, #52.)
    class Nothing(ds.steps.Combinations):
        def __call__(self, ctx):
            return iter(())

    _, _, res = run(6, 1, rules=[], engine=ds.engine.numpy(enumerate_step=Nothing()), progress=True)
    assert res.ranking.counts == {1: 12} and res.run["evaluated"] == 0
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("progress", [False, None])
def test_no_progress_writes_nothing(capsys, progress):
    run(6, 1, progress=progress)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("progress", [1, "bar", [print]])
def test_progress_is_true_or_a_callable(progress):
    with pytest.raises(TypeError, match="progress is True"):
        run(progress=progress)


# --- the result --------------------------------------------------------------------------


def test_the_result_is_a_read_only_sequence_of_finalists():
    _, _, res = run(7, (1, 2), top=4)
    assert len(res) == 4
    assert res[0].rank == 1
    assert res[-1].rank == 4
    assert res[np.int64(1)].rank == 2
    assert res[1:3] == tuple(res.finalists[1:3])
    assert [f.rank for f in res] == [1, 2, 3, 4]
    assert list(res) == list(res.finalists)
    with pytest.raises(IndexError):
        res[4]
    with pytest.raises(TypeError, match="an integer"):
        res["1"]
    with pytest.raises(TypeError, match="an integer"):
        res[True]
    with pytest.raises(AttributeError, match="read-only"):
        res.complete = False
    with pytest.raises(AttributeError, match="read-only"):
        res.anything = 1
    with pytest.raises(AttributeError, match="read-only"):
        del res._finalists
    with pytest.raises(TypeError):
        res.inputs["seed"] = 1
    assert repr(res).startswith(f"<SearchResult {res.id[:15]}… of y[t]: 4 finalists")


def test_table_without_families_has_no_family_and_no_other_member():
    # Stage 9, coverage: with a keep step that forms no families (TopN), every finalist
    # row has no family and an empty `also`, though other entries are kept.
    _, _, res = run(8, (1, 2), engine=ds.engine.numpy(keep_step=ds.steps.TopN()), top=3)
    t = res.table()
    fin = t[t["kind"] == "finalist"]
    assert len(res.ranking) > len(res) == len(fin)
    assert fin["entry"].tolist() == [res.ranking.idx.index(f.idx) + 1 for f in res]
    assert fin["terms"].tolist() == [f.terms for f in res]
    assert fin["also"].tolist() == [()] * len(res)
    assert fin["family"].isna().all()


def test_table_lists_the_finalists_then_the_reference_rows():
    rules = [ds.one_per_base(), ds.require("c[t]")]
    _, _, res = run(8, (1, 2), rules=rules, fixed=True, top=3, variants=2)
    t = res.table()
    assert list(t.columns) == [
        "rank",
        "entry",
        "kind",
        "family",
        "k",
        "terms",
        "score",
        "aic",
        "bic",
        "rss",
        "also",
    ]
    fin = t[t["kind"] == "finalist"]
    assert fin["rank"].tolist() == [1, 2, 3]
    r = res.ranking
    for row, f in zip(fin.itertuples(), res, strict=True):
        i = row.entry - 1
        assert r.idx[i] == f.idx
        assert row.terms == f.terms
        assert row.score == f.score == r.score[i]
        assert (row.aic, row.bic, row.rss) == (r.aic[i], r.bic[i], r.rss[i])
        others = [r.terms[j] for j in range(len(r)) if r.family[j] == f.family and j != i]
        assert list(row.also) == others
    ref = t[t["kind"] != "finalist"]
    assert ref["kind"].tolist() == [x.kind for x in r.reference] == ["fixed", "required"]
    for row, x in zip(ref.itertuples(), r.reference, strict=True):
        assert row.terms == x.terms
        assert (row.aic, row.bic, row.rss) == (x.aic, x.bic, x.rss)
        assert row.score == x.bic  # τ_0 = 1: the criterion of a model of no searched term
        assert row.k == 0
        assert pd.isna(row.rank) and pd.isna(row.entry) and pd.isna(row.family)
    assert str(t["rank"].dtype) == "Int64"


def test_the_reference_rows_have_no_score_under_a_score_of_another_kind():
    _, _, res = run(8, 1, engine=ds.engine.numpy(score_step=ds.steps.RSS()), top=2)
    ref = res.table().query("kind == 'fixed'")
    assert ref["score"].isna().all()
    assert ref["rss"].notna().all()


def test_by_size_is_the_kept_list_of_one_size():
    _, _, res = run(9, (1, 3), top=5, variants=3)
    for k in (1, 2, 3):
        t = res.by_size(k)
        positions = [i for i in range(len(res.ranking)) if res.ranking.k[i] == k]
        assert t["entry"].tolist() == [i + 1 for i in positions]
        assert (t["k"] == k).all()
        ranks = {f.idx: f.rank for f in res}
        for row in t.itertuples():
            idx = res.ranking.idx[row.entry - 1]
            assert row.kind == ("finalist" if idx in ranks else "variant")
            assert (row.rank if row.kind == "finalist" else None) == ranks.get(idx)
    with pytest.raises(ValueError, match="k = 4 was not searched; the sizes are \\[1, 2, 3\\]"):
        res.by_size(4)
    with pytest.raises(TypeError, match="an integer"):
        res.by_size(1.0)


def test_attrition_is_the_counts_of_the_ranking():
    rules = [ds.one_per_base(), ds.max_abs_corr(0.8), ds.max_vif(5)]
    _, _, res = run(10, (1, 2), rules=rules, signs={"a": 1}, top=3)
    t = res.attrition()
    assert t.index.name == "k"
    assert t.index.tolist() == [1, 2]
    assert list(t.columns) == [
        "admitted",
        "max_abs_corr",
        "max_vif",
        "signs",
        "collinear",
        "scored",
        "kept",
    ]
    for k, a in res.ranking.attrition.items():
        assert t.loc[k].to_dict() == {
            "admitted": a.admitted,
            **a.rejected,
            "collinear": a.collinear,
            "scored": a.scored,
            "kept": a.kept,
        }
        assert t.loc[k, "admitted"] == t.loc[k, ["max_abs_corr", "max_vif", "signs"]].sum() + (
            t.loc[k, "collinear"] + t.loc[k, "scored"]
        )


def test_compare_puts_the_refits_side_by_side():
    _, _, res = run(11, (1, 2), fixed=True, top=3)
    t = res.compare(res[0], res[2])
    assert list(t.columns) == [
        ("y-1", "estimate"),
        ("y-1", "se"),
        ("y-3", "estimate"),
        ("y-3", "se"),
    ]
    fits = [res[0].to_statsmodels(), res[2].to_statsmodels()]
    names = []
    for f in fits:
        names += [c for c in f.params.index if c not in names]
    assert t.index.tolist() == [*names, "n", "rss", "r2", "aic", "bic", "score"]
    assert names[:2] == ["const", "d[t]"]
    for name, f, m in zip(["y-1", "y-3"], fits, [res[0], res[2]], strict=True):
        est = t[(name, "estimate")]
        se = t[(name, "se")]
        for c in names:
            if c in f.params.index:
                assert est[c] == f.params[c]
                assert se[c] == f.bse[c]
            else:
                assert np.isnan(est[c]) and np.isnan(se[c])
        assert (est["n"], est["rss"], est["r2"]) == (f.nobs, f.ssr, f.rsquared)
        assert (est["aic"], est["bic"], est["score"]) == (f.aic, f.bic, m.score)
        assert se[["n", "rss", "r2", "aic", "bic", "score"]].isna().all()


def test_compare_takes_finalists_each_once():
    _, _, res = run(11, 1, top=2)
    with pytest.raises(ValueError, match="one finalist or more"):
        res.compare()
    with pytest.raises(ValueError, match="each finalist once"):
        res.compare(res[0], res[0])
    with pytest.raises(TypeError, match="takes finalists"):
        res.compare(res[0], res.ranking)


def test_exclude_keeps_the_sample_the_frame_gives():
    # D32: exclude keeps a series out of every model, not out of the sample.
    space = declaration()
    df = data(12, n=40, lead={"c": 9})
    kept = ds.search(space, df, 1, rules=[ds.one_per_base(), ds.exclude("c")], top=2)
    full = ds.search(space, df, 1, rules=[ds.one_per_base()], top=2)
    assert kept.sample == full.sample
    assert all(t.series != "c" for f in kept for t in kept.moments.terms if t.name in f.terms)
    dropped = ds.moments(
        ds.Candidates("y", chains={"*": ["", "diff(lag=1)"]}, lags={"*": range(2)}, holdout=4),
        df.drop(columns="c"),
    )
    assert dropped.sample.n > kept.sample.n
    assert kept.inputs["data"] == full.inputs["data"]


def test_a_search_no_model_passes_has_no_finalist_and_no_file(tmp_path):
    # Admitted, then every one rejected by a data rule; a search the structural rules
    # leave empty is refused before it runs (#52).
    rules = [ds.one_per_base(), ds.custom(lambda b, c: np.zeros(len(b.idx), dtype=bool))]
    _, _, res = run(13, (1, 2), rules=rules)
    assert len(res) == 0
    assert len(res.ranking) == 0
    assert res.ranking.attrition[1].admitted == 12
    assert res.table()["kind"].tolist() == ["fixed"]
    with pytest.raises(ValueError, match="no finalist"):
        res.save(tmp_path / "search.json")
    with pytest.raises(ValueError, match="no finalist"):
        res.to_modelset()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("args", "kw", "error", "match"),
    [
        (("not a declaration",), {}, TypeError, "ds.Candidates"),
        ((None, {"y": [1.0]}), {}, TypeError, "pandas DataFrame"),
        ((None, None, 0), {}, ValueError, "k"),
        ((None, None, (2, 1)), {}, ValueError, "k"),
        ((), {"top": 0}, ValueError, "top is"),
        ((), {"variants": 0}, ValueError, "variants is"),
        ((), {"seed": -1}, ValueError, "seed is"),
        ((), {"seed": 1.5}, TypeError, "seed is"),
        ((), {"allow_large": 1}, TypeError, "allow_large"),
        ((), {"maxlags": -1}, ValueError, "maxlags"),
        ((), {"maxlags": 2.0}, TypeError, "maxlags"),
        ((), {"rules": "one_per_base"}, ds.RuleError, "list of rules"),
        ((), {"engine": "fast"}, ValueError, "engine is"),
        ((), {"engine": ds.engine}, TypeError, "engine is"),
    ],
)
def test_the_arguments_are_checked(args, kw, error, match):
    space, df = declaration(), data(1)
    full = list(args) + [None] * (3 - len(args))
    full = [
        space if full[0] is None else full[0],
        df if full[1] is None else full[1],
        (1, 2) if full[2] is None else full[2],
    ]
    with pytest.raises(error, match=match):
        ds.search(*full, **kw)


def test_the_hac_lags_are_the_callers_or_the_newey_west_rule():
    _, _, default = run(14, 1, top=1)
    assert default.inputs["maxlags"] == default[0].maxlags == _search._maxlags(None, 36)
    _, _, given = run(14, 1, top=1, maxlags=0)
    assert given.inputs["maxlags"] == given[0].maxlags == 0


def test_issue_58_a_wrong_allow_large_is_refused_before_the_frame_is_bound():
    # search checks its own arguments before bind, so a frame it cannot bind does not
    # hide them; the engine's check alone would come after the bind.
    space = declaration()
    df = data(1).drop(columns="a")  # a series of the declaration is missing
    with pytest.raises(ds.CandidatesError):
        ds.search(space, df, 1)
    with pytest.raises(TypeError, match="allow_large is True or False"):
        ds.search(space, df, 1, allow_large=1)


# --- the method (#61, D46) ---------------------------------------------------------------


def test_issue_61_the_method_is_exhaustive_by_default_and_in_set_search():
    # Oracle: the user's decision of 2026-12-18 (D46): the method names what is searched,
    # every subset the rules admit; it is recorded in set.search and its inputs.
    _, _, default = run(14, (1, 2), top=2)
    _, _, given = run(14, (1, 2), top=2, method="exhaustive")
    assert default.inputs["method"] == given.inputs["method"] == "exhaustive"
    assert default.id == given.id
    same_ranking(default.ranking, given.ranking)
    search = default.to_modelset().set["search"]
    assert search["method"] == "exhaustive"
    assert search["inputs"]["method"] == "exhaustive"


@pytest.mark.parametrize("method", ["forward", "Exhaustive", "", None, 1])
def test_issue_61_a_method_other_than_exhaustive_is_refused(method):
    with pytest.raises(ValueError, match=r"method is 'exhaustive'.*not"):
        run(14, 1, top=1, method=method)


def test_issue_61_the_method_is_keyword_only_and_checked_before_the_frame_is_bound():
    space = declaration()
    df = data(1).drop(columns="a")  # a series of the declaration is missing
    with pytest.raises(ValueError, match="method is 'exhaustive'"):
        ds.search(space, df, 1, method="forward")
    with pytest.raises(TypeError):
        ds.search(space, data(1), 1, None, None, 50, 3, "exhaustive")
