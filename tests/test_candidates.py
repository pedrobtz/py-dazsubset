"""Candidates: the declaration, its columns and its term names (design §7.1).

Oracles: the same columns built by hand with pandas (`frames.HAND`); the spelling
of each term in `Model.equation()` of a `dazmodel` model exported with that term
through `dm.from_statsmodels`, whose parity check also rebuilds every column from
the raw frame to 1e-10; and the round trip `from_dict(to_dict())`.
"""

from __future__ import annotations

import json
import re

import dazmodel as dm
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from frames import HAND, TARGET_CHAINS, frame, hand, trend
from hypothesis import given
from hypothesis import strategies as st

import dazsubset as ds

CHAINS = list(HAND)
SERIES = ["a", "b", "c"]


def _space(target_chain: str, chains: dict, lags: dict, **kw) -> ds.Candidates:
    return ds.Candidates(
        "y",
        target_chain=target_chain,
        chains=chains,
        lags=lags,
        fixed=["dummy", ds.trend(start="2001Q3")],
        **kw,
    )


def _frame(seed: int) -> pd.DataFrame:
    df = frame(seed, ["y", *SERIES, "dummy"], n=40)
    df["dummy"] = (np.arange(len(df)) % 7 == 3).astype(float)
    return df


# --- columns ------------------------------------------------------------------------------


@given(
    seed=st.integers(0, 2**16),
    target_chain=st.sampled_from(TARGET_CHAINS),
    chains=st.fixed_dictionaries(
        {s: st.lists(st.sampled_from(CHAINS), min_size=1, max_size=3, unique=True) for s in SERIES}
    ),
    lags=st.fixed_dictionaries(
        {s: st.lists(st.integers(0, 4), min_size=1, max_size=3, unique=True) for s in SERIES}
    ),
)
def test_columns_equal_the_terms_built_by_hand(seed, target_chain, chains, lags):
    df = _frame(seed)
    bound = _space(target_chain, chains, lags).bind(df)
    periods = bound.sample.periods

    assert list(bound.X.columns) == [t.name for t in bound.terms]
    assert len(bound.terms) == sum(len(chains[s]) * len(lags[s]) for s in SERIES)
    for term in bound.terms:
        expected = hand(df, term.series, str(term.chain), term.lag)[periods]
        np.testing.assert_allclose(bound.X[term.name], expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(bound.y, HAND[target_chain](df["y"])[periods], rtol=1e-12)
    np.testing.assert_allclose(bound.F["dummy[t]"], df["dummy"][periods])
    np.testing.assert_array_equal(bound.F["trend(start=2001Q3)[t]"], trend(periods, "2001Q3"))


def test_every_chain_of_design_6_is_built_as_pandas_builds_it():
    df = _frame(7)
    bound = _space("", {"*": CHAINS}, {"*": [0, 2]}).bind(df)
    built = {(t.series, str(t.chain), t.lag) for t in bound.terms}
    assert built == {(s, c, lag) for s in SERIES for c in CHAINS for lag in (0, 2)}
    for term in bound.terms:
        expected = hand(df, term.series, str(term.chain), term.lag)[bound.sample.periods]
        np.testing.assert_allclose(bound.X[term.name], expected, rtol=1e-12, atol=1e-15)


def test_columns_are_ordered_by_series_then_declared_chain_then_lag():
    df = _frame(1)[["y", "dummy", "c", "a", "b"]]  # the frame's column order is not the order
    space = ds.Candidates(
        "y",
        chains={"b": ["log", ""], "*": ["diff(lag=1)"]},
        lags={"b": [2, 0], "*": [1]},
        fixed=["dummy"],
    )
    names = [t.name for t in space.bind(df).terms]
    assert names == [
        "diff(a, lag=1)[t-1]",
        "log(b)[t]",
        "log(b)[t-2]",
        "b[t]",
        "b[t-2]",
        "diff(c, lag=1)[t-1]",
    ]


def test_chains_and_lags_resolve_by_series_then_tag_then_star():
    df = frame(3, ["y", "a", "b", "c", "d"])
    space = ds.Candidates(
        "y",
        chains={"a": ["log"], "rates": ["diff(lag=1)"], "*": [""]},
        lags={"rates": [1], "*": [0]},
        tags={"rates": ["a", "b"], "other": ["d"]},
    )
    terms = {t.series: t for t in space.bind(df).terms}
    assert [str(terms[s].chain) for s in "abcd"] == ["log", "diff(lag=1)", "", ""]
    assert [terms[s].lag for s in "abcd"] == [1, 1, 0, 0]
    assert [terms[s].tags for s in "abcd"] == [("rates",), ("rates",), (), ("other",)]


def test_chains_given_as_text_objects_or_dazmodel_chains_are_the_same():
    as_text = ds.Candidates("y", target_chain="logit, diff", chains={"*": ["", "growth"]})
    as_objects = ds.Candidates(
        "y",
        target_chain=[{"op": "logit"}, {"op": "diff", "lag": 1}],
        chains={"*": [[], [{"op": "growth", "lag": 1}]]},
    )
    as_chains = ds.Candidates(
        "y",
        target_chain=dm.parse_chain("logit, diff(lag=1)"),
        chains={"*": [dm.Chain(), dm.parse_chain("growth(lag=1)")]},
    )
    assert as_text == as_objects == as_chains
    assert as_text.target_chain == dm.parse_chain("logit, diff(lag=1)")


def test_defaults_are_no_chain_and_lags_0_to_4():
    df = frame(4, ["y", "a"])
    names = [t.name for t in ds.Candidates("y").bind(df).terms]
    assert names == ["a[t]", "a[t-1]", "a[t-2]", "a[t-3]", "a[t-4]"]


def test_terms_carry_their_sign_and_metadata():
    df = frame(5, ["y", "a", "b"])
    bound = ds.Candidates("y", signs={"a": -1}, lags={"*": [0]}).bind(df)
    a, b = bound.terms
    assert (a.sign, b.sign) == (-1, 0)
    assert a.to_dazmodel() == {"series": "a", "chain": [], "lag": 0}


# --- names --------------------------------------------------------------------------------


def _right_hand_terms(equation: str) -> list[str]:
    """The term spellings of an equation's right-hand side, the constant left out."""
    right = equation.split(" = ", 1)[1]
    pieces = re.split(r" [+-] ", right)
    return [piece.split("*", 1)[1] for piece in pieces if "*" in piece]


@pytest.mark.parametrize("target_chain", ["logit, diff(lag=1)", "", "log", "growth(lag=4)"])
def test_names_are_the_spelling_of_dazmodel_equation(target_chain):
    df = _frame(11)
    bound = _space(target_chain, {"*": CHAINS}, {"*": [0, 2]}).bind(df)
    target = {"series": "y", "chain": bound.target.chain}
    fixed = bound.fixed
    for term in bound.terms:
        columns = [*fixed, term]
        exog = sm.add_constant(pd.concat([bound.F, bound.X[term.name]], axis=1))
        res = sm.OLS(bound.y, exog).fit()
        model = dm.from_statsmodels(
            res,
            name="m",
            data=df,
            target=target,
            terms={"const": {"type": "const"}} | {t.name: t.to_dazmodel() for t in columns},
        )
        equation = model.equation()
        assert equation.split(" = ", 1)[0] == bound.target.name
        assert _right_hand_terms(equation) == [t.name for t in columns]


def test_names_of_the_design_example():
    df = frame(12, ["default_rate", "hpi", "unemployment", "covid_2020q2"], start="1999Q1", n=90)
    space = ds.Candidates(
        target="default_rate",
        target_chain="logit, diff(lag=1)",
        chains={"hpi": ["growth(lag=4)"], "*": ["", "diff(lag=1)"]},
        lags={"hpi": [2], "*": [0]},
        fixed=["covid_2020q2", ds.trend(start="2005Q1")],
    )
    bound = space.bind(df)
    assert bound.target.name == "diff(logit(default_rate), lag=1)[t]"
    assert [t.name for t in bound.terms] == [
        "growth(hpi, lag=4)[t-2]",
        "unemployment[t]",
        "diff(unemployment, lag=1)[t]",
    ]
    assert [t.name for t in bound.fixed] == ["covid_2020q2[t]", "trend(start=2005Q1)[t]"]


# --- the declaration as data --------------------------------------------------------------

_SERIES = st.sampled_from(["gdp", "hpi", "rates", "unemp", "cpi", "x1"])
_TAGS = st.sampled_from(["housing", "monetary", "labour"])
_CHAIN = st.sampled_from(CHAINS).flatmap(
    lambda text: st.sampled_from(
        [text, dm.parse_chain(text), [dict(o) for o in dm.parse_chain(text)]]
    )
)
_LAGS = st.lists(st.integers(0, 6), min_size=1, max_size=4, unique=True).flatmap(
    lambda lags: st.sampled_from([lags, sorted(lags), *([range(lags[0], lags[0] + 1)])])
)


@st.composite
def declarations(draw):
    keys = st.one_of(_SERIES, _TAGS, st.just("*"))
    chains = draw(st.dictionaries(keys, st.lists(_CHAIN, min_size=1, max_size=3), max_size=4))
    chains = {
        k: v for k, v in chains.items() if len({str(dm.Chain(_as_chain(c))) for c in v}) == len(v)
    }
    fixed = draw(st.lists(st.sampled_from(["covid", "gfc_2008", "break_2015"]), unique=True))
    if draw(st.booleans()):
        fixed.append(ds.trend(start=draw(st.sampled_from(["2005Q1", "1999Q4"]))))
    return {
        "target": "y",
        "target_chain": draw(st.sampled_from(TARGET_CHAINS)),
        "chains": chains,
        "lags": draw(st.dictionaries(keys, _LAGS, max_size=4)),
        "tags": draw(
            st.dictionaries(_TAGS, st.lists(_SERIES, min_size=1, max_size=3, unique=True))
        ),
        "signs": draw(st.dictionaries(_SERIES, st.sampled_from([-1, 0, 1]))),
        "fixed": fixed,
        "holdout": draw(st.one_of(st.integers(0, 12), st.sampled_from(["2019Q1", "2020Q4"]))),
    }


def _as_chain(c):
    return dm.parse_chain(c) if isinstance(c, str) else c


@given(declarations())
def test_from_dict_of_to_dict_gives_an_equal_declaration(kwargs):
    space = ds.Candidates(**kwargs)
    d = space.to_dict()
    again = ds.Candidates.from_dict(d)
    assert again == space
    assert hash(again) == hash(space)
    assert again.to_dict() == d
    assert ds.Candidates.from_dict(json.loads(json.dumps(d))) == space
    # Field by field, not through to_dict, so a field it dropped would show.
    for field in ("target", "target_chain", "fixed", "holdout"):
        assert getattr(again, field) == getattr(space, field)
    for field in ("chains", "lags", "tags", "signs"):
        assert dict(getattr(again, field)) == dict(getattr(space, field))
    assert again.holdout == (kwargs["holdout"] or 0)
    assert dict(again.signs) == kwargs["signs"]
    assert again.fixed == tuple(kwargs["fixed"])


def test_to_dict_writes_chains_as_dazmodel_objects():
    space = ds.Candidates(
        "y",
        target_chain="logit, diff(lag=1)",
        chains={"hpi": ["growth(lag=4)"]},
        lags={"hpi": range(0, 3)},
        tags={"housing": ["mortgage_rate", "hpi"]},
        signs={"hpi": -1},
        fixed=["covid", ds.trend(start="2005Q1")],
        holdout=8,
    )
    assert space.to_dict() == {
        "target": "y",
        "target_chain": [{"op": "logit"}, {"op": "diff", "lag": 1}],
        "chains": {"*": [[]], "hpi": [[{"op": "growth", "lag": 4}]]},
        "lags": {"*": [0, 1, 2, 3, 4], "hpi": [0, 1, 2]},
        "tags": {"housing": ["hpi", "mortgage_rate"]},
        "signs": {"hpi": -1},
        "fixed": ["covid", {"type": "trend", "start": "2005Q1"}],
        "holdout": 8,
    }


def test_declarations_that_differ_are_not_equal():
    base = ds.Candidates("y", lags={"*": [0, 1]})
    assert base != ds.Candidates("y", lags={"*": [0, 2]})
    assert base != ds.Candidates("y", lags={"*": [0, 1]}, holdout=4)
    assert base != ds.Candidates("y", lags={"*": [0, 1]}, chains={"*": ["", "log"]})


def test_a_declaration_is_frozen():
    space = ds.Candidates("y")
    with pytest.raises(AttributeError):
        space.target = "z"
    with pytest.raises(TypeError):
        space.chains["*"] = ()


def test_from_dict_refuses_an_unknown_key():
    with pytest.raises(ValueError, match="'series'"):
        ds.Candidates.from_dict({"target": "y", "series": ["a"]})


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"lags": {"*": [-1]}}, "lag"),
        ({"lags": {"*": []}}, "lag"),
        ({"lags": {"*": [True]}}, "lag"),
        ({"chains": {"*": []}}, "chain"),
        ({"chains": {"*": ["log", "log"]}}, "twice"),
        ({"chains": {"*": ["nope"]}}, "nope"),
        ({"signs": {"a": 2}}, "sign"),
        ({"signs": {"a": True}}, "sign"),
        ({"signs": {"*": 1}}, r"\*"),
        ({"tags": {"*": ["a"]}}, r"\*"),
        ({"tags": {"t": []}}, "'t'"),
        ({"fixed": ["d", "d"]}, "twice"),
        ({"fixed": ["d"], "chains": {"d": ["log"]}}, "'d'"),
        ({"fixed": ["d"], "tags": {"t": ["d"]}}, "'d'"),
        ({"holdout": -1}, "holdout"),
        ({"holdout": 1.5}, "holdout"),
    ],
)
def test_invalid_declarations_are_refused(kwargs, message):
    with pytest.raises(ds.CandidatesError, match=message):
        ds.Candidates("y", **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"lags": {"*": [1, 1]}}, "twice"),
        ({"tags": {"t": ["a", "a"]}}, "twice"),
        ({"chains": ["log"]}, "mapping"),
        ({"chains": {"": ["log"]}}, "name"),
        ({"fixed": [ds.trend(start="2005Q1"), ds.trend(start="2005Q1")]}, "twice"),
        ({"target_chain": 3}, "chain"),
    ],
)
def test_more_invalid_declarations_are_refused(kwargs, message):
    with pytest.raises(ds.CandidatesError, match=message):
        ds.Candidates("y", **kwargs)


def test_a_target_that_is_not_a_name_is_refused():
    with pytest.raises(ds.CandidatesError, match="target"):
        ds.Candidates("")


@pytest.mark.parametrize("start", ["", 2005])
def test_a_trend_start_that_is_not_period_text_is_refused(start):
    with pytest.raises(ds.CandidatesError, match="start"):
        ds.trend(start)


def test_periods_are_taken_as_their_text():
    q = pd.Period("2005Q1", freq="Q")
    space = ds.Candidates("y", fixed=[ds.trend(q)], holdout=q)
    assert space.fixed == (ds.Trend("2005Q1"),)
    assert space.holdout == "2005Q1"
    assert ds.Candidates("y", holdout=None).holdout == 0


@pytest.mark.parametrize(
    ("d", "message"),
    [
        (["y"], "mapping"),
        ({"chains": {}}, "target"),
        ({"target": "y", "fixed": [{"type": "trend"}]}, "fixed term"),
        ({"target": "y", "fixed": [{"type": "dummy", "start": "2005Q1"}]}, "fixed term"),
    ],
)
def test_from_dict_refuses_what_to_dict_never_writes(d, message):
    with pytest.raises(ds.CandidatesError, match=message):
        ds.Candidates.from_dict(d)


def test_a_declaration_is_not_equal_to_its_dict_and_cannot_lose_an_attribute():
    space = ds.Candidates("y")
    assert space != space.to_dict()
    with pytest.raises(AttributeError):
        del space.target


def test_repr_shows_the_declaration_as_written():
    space = ds.Candidates(
        "y",
        target_chain="logit, diff",
        lags={"*": [0, 1]},
        tags={"t": ["a"]},
        signs={"a": 1},
        fixed=["d", ds.trend(start="2005Q1")],
        holdout=4,
    )
    assert repr(space) == (
        "Candidates('y', target_chain='logit, diff(lag=1)', chains={'*': ['']}, "
        "lags={'*': [0, 1]}, tags={'t': ['a']}, signs={'a': 1}, "
        "fixed=['d', trend('2005Q1')], holdout=4)"
    )
    assert repr(ds.Candidates("y")) == (
        "Candidates('y', target_chain='', chains={'*': ['']}, lags={'*': [0, 1, 2, 3, 4]})"
    )


def test_a_bound_space_reports_its_size_and_sample():
    df = frame(13, ["y", "a"], n=20)
    bound = ds.Candidates("y", lags={"*": [0, 1]}, holdout=2).bind(df)
    assert bound.p == 2
    assert (
        repr(bound)
        == "<BoundCandidates y[t]: 2 terms, 0 fixed, sample 2000Q2 to 2004Q2 (n=17), holdout 2>"
    )
    assert bound.sample.to_dict() == {
        "frequency": "Q",
        "start": "2000Q2",
        "end": "2004Q2",
        "n": 17,
        "holdout": 2,
        "holdout_start": "2004Q3",
        "holdout_end": "2004Q4",
    }
    X = bound.X
    X.iloc[0, 0] = 99.0  # a copy: the bound space keeps its columns
    assert bound.X.iloc[0, 0] != 99.0


def test_issue_44_two_terms_with_one_name_are_refused_naming_both_series():
    # A series literally named "diff(x, lag=1)" as it stands and series x through
    # diff(lag=1) are both diff(x, lag=1)[t]: one column would overwrite the other,
    # and two equations would share a model id. Oracle: the names written by hand.
    df = frame(4, ["y", "x", "diff(x, lag=1)"], n=20)
    space = ds.Candidates("y", chains={"x": ["diff(lag=1)"], "*": [""]}, lags={"*": [0]})
    with pytest.raises(ds.CandidatesError) as err:
        space.bind(df)
    message = str(err.value)
    assert "diff(x, lag=1)[t]" in message
    assert "'x'" in message and "'diff(x, lag=1)'" in message
    assert err.value.series in {"x", "diff(x, lag=1)"}
    with pytest.raises(ds.CandidatesError, match=r"diff\(x, lag=1\)\[t\]"):
        ds.moments(space, df)
    # The same collision with the target, and with a fixed series.
    df2 = frame(5, ["x", "diff(x, lag=1)", "z"], n=20)
    with pytest.raises(ds.CandidatesError, match=r"diff\(x, lag=1\)\[t\]"):
        ds.Candidates(
            "diff(x, lag=1)", target_chain="", chains={"*": ["diff(lag=1)"]}, lags={"*": [0]}
        ).bind(df2)
    fixed = ds.Candidates(
        "z", chains={"*": ["diff(lag=1)"]}, lags={"*": [0]}, fixed=["diff(x, lag=1)"]
    )
    with pytest.raises(ds.CandidatesError, match=r"diff\(x, lag=1\)\[t\]"):
        fixed.bind(df2)
    # Distinct names still bind: x as it stands is x[t].
    plain = ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]})
    assert [t.name for t in plain.bind(df).terms] == ["diff(x, lag=1)[t]", "x[t]"]
