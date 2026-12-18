"""The audit trail (design §10.3, D34): the data fingerprint and the search id.

Oracles:

- `hashlib.sha256` of `dm.canonical` of the documents design §10.3 and D34
  describe, written out in the test: the frame's periods and columns by hand, and
  the search's inputs with the step records spelled as literals;
- golden values on a frame of exactly representable numbers, computed once, so
  that a platform, a dependency or a refactor that moves a hash is seen;
- another Python process, started with another hash seed, for the same id;
- the same search run with other batch sizes, whose `set.run` differs while the
  search id and the set id do not;
- each input changed in turn, for an id that moves with each.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import dazmodel as dm
import numpy as np
import pandas as pd
import pytest
from test_search import data, declaration, run

import dazsubset as ds

TESTS = Path(__file__).parent

# On `golden_frame()`, with `golden_space()`, k = 1 to 2 and top = 2 (D34).
GOLDEN_FINGERPRINT = (
    "dazsubset.frame/1:da33bc9edda6aecf9c607a1f09f225bc0c3edfe2070a8d10dea07425a2604e9d"
)
# Moved on 2026-12-18 by `"method": "exhaustive"` in the inputs (#61, D46).
GOLDEN_ID = "sha256:6f118fcb450538c2afab2eb6f82f37fb33ce7c4c93e6439c9306f667ebecd9e6"

STEPS = [
    {"step": "enumerate", "name": "Combinations", "params": {}},
    {"step": "filter", "name": "Rules", "params": {}},
    {"step": "fit", "name": "OLS", "params": {}},
    {"step": "score", "name": "EBIC", "params": {"gamma": 0.5}},
    {"step": "keep", "name": "Families", "params": {"top": None, "variants": None}},
]


def golden_frame():
    """Three series of 24 quarters, each value k/1024 from a small congruential generator."""
    index = pd.period_range("2001Q1", periods=24, freq="Q")
    x = 7
    columns = {}
    for name in ("y", "a", "b"):
        values = []
        for _ in range(24):
            x = (x * 75 + 74) % 65537
            values.append((x % 960 + 32) / 1024)
        columns[name] = values
    return pd.DataFrame(columns, index=index)


def golden_space():
    return ds.Candidates("y", chains={"*": [""]}, lags={"*": range(2)}, holdout=2)


def sha256(obj):
    return hashlib.sha256(dm.canonical(obj)).hexdigest()


def by_hand(df, names):
    """The fingerprint of design §10.3, from the frame's periods and columns."""
    columns = {
        name: [None if math.isnan(v) else float(v) for v in df[name].astype(float)]
        for name in names
    }
    doc = {
        "format": "dazsubset.frame/1",
        "periods": [str(p) for p in df.index],
        "columns": columns,
    }
    return "dazsubset.frame/1:" + sha256(doc)


# --- the fingerprint ---------------------------------------------------------------------


def test_the_fingerprint_is_the_hash_of_the_periods_and_the_columns_read():
    space, df = declaration(fixed=True), data(31, fixed=True, lead={"a": 3}, trail={"c": 2})
    res = ds.search(space, df, 1, rules=[ds.one_per_base()], top=1)
    assert res.fingerprint == by_hand(df, ["a", "b", "c", "d", "y"])
    assert res.inputs["data"] == res.fingerprint


def test_the_fingerprint_does_not_depend_on_the_column_order_or_the_dtype():
    df = golden_frame()
    space = golden_space()
    a = ds.search(space, df, 1, top=1)
    b = ds.search(space, df[["b", "y", "a"]].astype("float32").astype("float64"), 1, top=1)
    assert a.fingerprint == b.fingerprint == GOLDEN_FINGERPRINT
    ints = df.copy()
    ints["a"] = (ints["a"] * 1024).round()
    ints["a"] = ints["a"].astype("int64")
    c = ds.search(space, ints, 1, top=1)
    assert c.fingerprint == by_hand(ints, ["a", "b", "y"]) != a.fingerprint


@pytest.mark.parametrize(
    "change",
    [
        "one value",
        "one value missing",
        "the periods",
    ],
)
def test_the_fingerprint_moves_with_a_value_or_the_periods(change):
    df = golden_frame()
    other = df.copy()
    if change == "one value":
        other.iloc[5, 1] = np.nextafter(other.iloc[5, 1], 1.0)
    elif change == "one value missing":
        other.iloc[0, 1] = np.nan
    else:
        other.index = pd.period_range("1991Q1", periods=24, freq="Q")
    a = ds.search(golden_space(), df, 1, top=1)
    b = ds.search(golden_space(), other, 1, top=1)
    assert b.fingerprint == by_hand(other, ["a", "b", "y"])
    assert a.fingerprint != b.fingerprint


def test_issue_45_an_infinite_level_outside_the_sample_is_fingerprinted():
    # Design §5.2 refuses an infinity only where a chain reads it; the fingerprint
    # refused one anywhere. It is now the text "inf" or "-inf", which no float is, so
    # NaN (null), +inf, -inf and every finite value stay distinct, and a finite frame's
    # fingerprint is the golden one. Oracle: the document written by hand.
    df = golden_frame()
    df["b"] = df["b"].astype(float)
    df.iloc[:4, df.columns.get_loc("b")] = np.nan  # b starts at 2002Q1
    prints = {}
    for value in (np.inf, -np.inf, np.nan, 0.5):
        other = df.copy()
        other.iloc[0, other.columns.get_loc("a")] = value  # 2001Q1: before the sample
        res = ds.search(golden_space(), other, 1, top=1)
        assert res.sample.start == "2002Q2"  # b[t-1] from 2002Q2
        columns = {
            name: [
                None if math.isnan(v) else ("inf" if v > 0 else "-inf") if math.isinf(v) else v
                for v in other[name].astype(float)
            ]
            for name in ("a", "b", "y")
        }
        doc = {
            "format": "dazsubset.frame/1",
            "periods": [str(p) for p in other.index],
            "columns": columns,
        }
        assert res.fingerprint == "dazsubset.frame/1:" + sha256(doc)
        prints[value if not math.isnan(value) else "nan"] = res.fingerprint
    assert len(set(prints.values())) == 4
    assert ds.search(golden_space(), golden_frame(), 1, top=1).fingerprint == GOLDEN_FINGERPRINT
    # Read by a chain, an infinity is still refused at bind, naming the series and period.
    other = df.copy()
    other.iloc[10, other.columns.get_loc("a")] = np.inf
    with pytest.raises(ds.CandidatesError) as err:
        ds.search(golden_space(), other, 1, top=1)
    assert err.value.series == "a"


# --- the search id -----------------------------------------------------------------------


def test_the_search_id_is_the_hash_of_the_inputs_the_file_holds(tmp_path):
    rules = [ds.one_per_base(), ds.require("b"), ds.max_vif(40.0)]
    space, df = declaration(fixed=True, signs={"a": -1}), data(32, fixed=True)
    res = ds.search(space, df, (1, 3), rules=rules, top=4, variants=2, seed=9, maxlags=2)
    doc = {
        "format": "dazsubset.search/1",
        "method": "exhaustive",
        "data": by_hand(df, ["a", "b", "c", "d", "y"]),
        "candidates": space.to_dict(),
        "rules": [r.to_dict() for r in rules],
        "steps": STEPS,
        "k": [1, 3],
        "ranking": {"top": 4, "variants": 2},
        "sample": res.sample.to_dict(),
        "tol": 1e-8,
        "seed": 9,
        "maxlags": 2,
        "null": None,
    }
    assert dict(res.inputs) == json.loads(json.dumps(doc))
    assert res.id == "sha256:" + sha256(doc)
    res.save(tmp_path / "search.json")
    search = json.loads((tmp_path / "search.json").read_text(encoding="utf-8"))["set"]["search"]
    assert search["id"] == res.id == "sha256:" + sha256(search["inputs"])


def test_the_search_id_and_the_fingerprint_are_the_golden_values():
    res = ds.search(golden_space(), golden_frame(), (1, 2), top=2)
    assert res.fingerprint == GOLDEN_FINGERPRINT
    assert res.inputs["sample"] == {
        "frequency": "Q",
        "start": "2001Q2",
        "end": "2006Q2",
        "n": 21,
        "holdout": 2,
        "holdout_start": "2006Q3",
        "holdout_end": "2006Q4",
    }
    assert res.id == GOLDEN_ID


SCRIPT = """
import sys
sys.path.insert(0, {tests!r})
from test_audit import golden_frame, golden_space
import dazsubset as ds
res = ds.search(golden_space(), golden_frame(), (1, 2), top=2)
print(res.id)
print(res.fingerprint)
"""


def test_the_search_id_is_the_same_in_another_process():
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(tests=str(TESTS))],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=120,
    )
    assert out.stdout.split() == [GOLDEN_ID, GOLDEN_FINGERPRINT]
    here = ds.search(golden_space(), golden_frame(), (1, 2), top=2)
    assert [here.id, here.fingerprint] == [GOLDEN_ID, GOLDEN_FINGERPRINT]


@pytest.mark.parametrize("batch", [1, 7])
def test_the_batch_size_reaches_set_run_but_neither_id(batch):
    _, _, a = run(33, (1, 2), top=3)
    _, _, b = run(33, (1, 2), top=3, engine=ds.engine.numpy(batch=batch))
    assert a.id == b.id
    assert a.run["batch"] == 500_000 and b.run["batch"] == batch
    ma, mb = a.to_modelset(), b.to_modelset()
    assert dict(ma.set["run"]) != dict(mb.set["run"])
    assert ma.id == mb.id  # set.run is not hashed (design §10.2)
    assert [m.id for m in ma] == [m.id for m in mb]


def test_a_package_that_is_not_installed_has_no_version_in_set_run(monkeypatch):
    # Stage 9, coverage: pyarrow is optional (design §10.3). Oracle: importlib.metadata
    # for the others; set.run is not hashed, so the search id does not move.
    from importlib import metadata

    from dazsubset import _search

    _, _, before = run(33, 1, top=1)
    real = metadata.version

    def version(name):
        if name == "pyarrow":
            raise metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(_search.metadata, "version", version)
    _, _, res = run(33, 1, top=1)
    versions = res.run["versions"]
    assert versions["pyarrow"] is None
    for name in ("dazsubset", "dazmodel", "numpy", "pandas", "statsmodels"):
        assert versions[name] == real(name)
    assert res.id == before.id


def test_set_run_holds_the_versions_the_engine_and_the_timing():
    _, _, res = run(33, 1, top=1)
    r = res.run
    assert set(r) == {
        "versions",
        "engine",
        "batch",
        "threads",
        "started",
        "seconds",
        "evaluated",
        "platform",
    }
    assert set(r["versions"]) == {
        "dazsubset",
        "dazmodel",
        "numpy",
        "pandas",
        "statsmodels",
        "pyarrow",
        "python",
    }
    assert r["versions"]["dazsubset"] == ds.__version__
    assert r["versions"]["dazmodel"] == dm.__version__
    assert r["versions"]["numpy"] == np.__version__
    assert r["engine"] == "numpy"
    assert r["threads"] == 1
    assert r["evaluated"] == sum(res.ranking.counts.values())
    assert r["seconds"] >= 0
    assert r["started"].endswith("+00:00")


def _vary(change):
    kw = {"k": (1, 2), "rules": [ds.one_per_base()], "top": 3, "variants": 2, "seed": 0}
    space = declaration()
    df = data(34)
    if change == "data":
        df = df.copy()
        df.iloc[3, 0] += 1e-3
    elif change == "declaration":
        space = declaration(holdout=5)
    elif change == "rules":
        kw["rules"] = [ds.one_per_base(), ds.max_vif(50)]
    elif change == "steps":
        kw["rank"] = ds.ebic(gamma=1.0)
    elif change == "k":
        kw["k"] = (1, 3)
    elif change == "top":
        kw["top"] = 4
    elif change == "variants":
        kw["variants"] = 3
    elif change == "seed":
        kw["seed"] = 1
    elif change == "maxlags":
        kw["maxlags"] = 0
    k = kw.pop("k")
    return ds.search(space, df, k, **kw).id


def test_each_input_moves_the_search_id():
    changes = ["data", "declaration", "rules", "steps", "k", "top", "variants", "seed", "maxlags"]
    ids = [_vary(None), *(_vary(c) for c in changes)]
    assert len(set(ids)) == len(ids)


def test_what_does_not_change_the_inputs_does_not_move_the_id():
    space, df = declaration(), data(34)
    rules = [ds.one_per_base()]
    ids = {
        ds.search(space, df, (1, 2), rules=rules, top=3).id,
        ds.search(space, df, (1, 2), rules=rules, top=3, rank="ebic").id,
        ds.search(space, df, (1, 2), rules=rules, top=3, engine=ds.engine.numpy()).id,
        ds.search(space, df, (1, 2), rules=rules, top=3, progress=lambda d, t: None).id,
        ds.search(
            space,
            df,
            (1, 2),
            rules=rules,
            top=3,
            maxlags=ds.search(space, df, 1, rules=rules)[0].maxlags,
        ).id,
    }
    assert len(ids) == 1


# --- replayable --------------------------------------------------------------------------


def house(batch, ctx):
    return np.ones(len(batch.idx), dtype=bool)


def halved(batch, ctx):
    fitted = ds.steps.OLS()(batch, ctx)
    return ds.Fitted(beta=fitted.beta, rss=fitted.rss / 2, ginv=fitted.ginv)


@pytest.mark.parametrize(
    ("kw", "replayable"),
    [
        ({}, True),
        ({"engine": ds.engine.numpy(score_step=ds.bic(), batch=3)}, True),
        ({"engine": ds.engine.numpy(fit_step=halved)}, False),
        ({"rules": [ds.one_per_base(), ds.custom(house)]}, False),
    ],
)
def test_a_custom_step_or_rule_marks_the_search_not_replayable(tmp_path, kw, replayable):
    _, _, res = run(35, 1, top=1, **kw)
    assert res.replayable is replayable
    res.save(tmp_path / "s.json")
    assert dm.load(tmp_path / "s.json").set["search"]["replayable"] is replayable


def test_a_custom_step_is_recorded_by_name_and_source_in_the_inputs():
    _, _, res = run(35, 1, top=1, engine=ds.engine.numpy(fit_step=halved))
    (fit,) = [s for s in res.inputs["steps"] if s["step"] == "fit"]
    assert fit["custom"] == "test_audit:halved"
    assert len(fit["sha256"]) == 64


class Weighted(ds.steps.Score):
    """A custom score whose record is not JSON data."""

    def __call__(self, batch, ctx):
        return np.asarray(batch.rss)

    def to_dict(self):
        return {"weight": float("nan")}


def test_a_record_that_is_not_json_data_is_refused_before_the_search():
    with pytest.raises(ValueError, match=r"not JSON data.*to_dict"):
        run(35, 1, engine=ds.engine.numpy(score_step=Weighted()))


# --- custom steps and rules bound to values (#47) ----------------------------------------


def thresholded(batch, ctx, t=True):
    """A filter step whose behaviour a keyword decides."""
    keep = np.ones(len(batch.idx), dtype=bool)
    return keep if t else keep & (np.arange(len(batch.idx)) % 2 == 0)


def make_filter(every):
    def kept(batch, ctx):
        return np.arange(len(batch.idx)) % every == 0

    return kept


def make_rule(lag):
    def at_most_one(batch, ctx):
        return (ctx.lag[batch.idx] == lag).sum(axis=1) <= 1

    return at_most_one


class Holder:
    """Not JSON data."""


def test_issue_47_steps_and_rules_bound_to_other_values_get_other_ids():
    # functools.partial and closures of one factory recorded one name and one source
    # hash whatever they held, so different filters gave one search id (against D17).
    # Their bound values are now hashed into the record's "state". Oracle: the same
    # callables built twice with equal values, which must give the same id.
    import functools

    def search_id(**kw):
        return run(35, 1, top=1, **kw)[2].id

    partial = functools.partial
    a = search_id(engine=ds.engine.numpy(filter_step=partial(thresholded, t=True)))
    b = search_id(engine=ds.engine.numpy(filter_step=partial(thresholded, t=False)))
    assert a != b
    assert a == search_id(engine=ds.engine.numpy(filter_step=partial(thresholded, t=True)))
    c = search_id(engine=ds.engine.numpy(filter_step=make_filter(2)))
    d = search_id(engine=ds.engine.numpy(filter_step=make_filter(3)))
    assert c != d and c == search_id(engine=ds.engine.numpy(filter_step=make_filter(2)))
    e = search_id(rules=[ds.custom(make_rule(0))])
    f = search_id(rules=[ds.custom(make_rule(1))])
    assert e != f and e == search_id(rules=[ds.custom(make_rule(0))])
    g = search_id(rules=[ds.custom(partial(thresholded, t=True))])
    h = search_id(rules=[ds.custom(partial(thresholded, t=False))])
    assert g != h
    # A partial is named and hashed after its function, its arguments in its state.
    (step,) = [
        s
        for s in ds.engine.numpy(filter_step=partial(thresholded, t=1)).to_dict()["steps"]
        if s["step"] == "filter"
    ]
    assert step["custom"] == "test_audit:thresholded"
    assert (
        step["sha256"]
        == hashlib.sha256(__import__("inspect").getsource(thresholded).encode()).hexdigest()
    )
    assert len(step["state"]) == 64
    # A plain function keeps the record it had: no state.
    (step,) = [s for s in ds.engine.numpy(fit_step=halved).to_dict()["steps"] if s["step"] == "fit"]
    assert set(step) == {"step", "custom", "sha256"}
    # A rule bound to values is not rebuilt from the file alone.
    with pytest.raises(ds.RuleError, match="bound to values"):
        ds.rule_from_dict(ds.custom(partial(thresholded, t=False)).to_dict())
    with pytest.raises(ds.RuleError, match="not importable"):
        ds.rule_from_dict(ds.custom(make_rule(0)).to_dict())


def test_issue_47_a_step_bound_to_a_value_that_is_not_data_is_refused():
    holder = Holder()

    def odd(batch, ctx):
        return np.full(len(batch.idx), holder is not None)

    with pytest.raises(ValueError, match=r"captures holder, a .*Holder.*not JSON data"):
        run(35, 1, top=1, engine=ds.engine.numpy(filter_step=odd))
    with pytest.raises(ds.RuleError, match=r"captures holder"):
        ds.custom(odd).to_dict()


def test_issue_47_the_state_covers_what_a_callable_is_bound_to():
    # Each kind of bound value: equal values give one state, others another, and a
    # callable bound to none has none. Oracle: pairs built to differ in that value only.
    import functools

    from dazsubset._records import Unrepresentable, state

    def closure_over(value):
        def f(batch, ctx):
            return value

        return f

    def keyword_default(*, w=1):
        return w

    class Step:
        def __init__(self, w):
            self.w = w

        def method(self, batch, ctx):
            return self.w

        def to_dict(self):
            return {"w": self.w}

    def recursive():
        def again(n):
            return again(n - 1) if n else 0

        return again

    values = [
        3,
        2.5,
        "text",
        None,
        np.float64(1.5),
        np.int64(4),
        np.arange(3),
        [1, (2, 3)],
        {"a": 1},
        np,
        thresholded,
        functools.partial(thresholded, t=False),
        Step(2),
    ]
    states = [state(closure_over(v)) for v in values]
    assert len(set(states)) == len(states)
    assert states == [state(closure_over(v)) for v in values]
    assert state(closure_over(np.arange(3))) != state(closure_over(np.arange(3.0)))
    assert state(closure_over(Step(2))) != state(closure_over(Step(3)))
    assert state(halved) is None and state(Step(1).method) is None
    assert state(keyword_default) is not None
    assert state(recursive()) == state(recursive())
    assert state(functools.partial(functools.partial(thresholded, t=False), 1)) is not None
    for bad in (Holder(), {1: "a"}, float("nan")):
        with pytest.raises(Unrepresentable):
            state(closure_over(bad))

    def late():
        def f():
            return later  # noqa: F821 - a cell deleted before f is called

        later = None
        del later
        return f

    assert state(late()) is not None


def test_issue_61_the_method_is_in_the_search_id():
    # Oracle: design §10.3 and D34, D46: everything that defines the search is hashed.
    res = ds.search(golden_space(), golden_frame(), (1, 2), top=2)
    assert res.inputs["method"] == "exhaustive"
    assert res.id == "sha256:" + sha256(dict(res.inputs))
    without = {k: v for k, v in res.inputs.items() if k != "method"}
    assert res.id != "sha256:" + sha256(without)
