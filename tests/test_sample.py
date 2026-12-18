"""The common sample, its cost per series and the refusals (design §5.2, §7.1, §4.2).

Oracles: `dropna` on the frame of every column the search reads, built by hand with
pandas, minus the holdout; for `sample_cost()`, the sample of the same space bound
without that series (equivalent inputs); for each refusal, the series and the period
the test put the fault at.
"""

from __future__ import annotations

import dazmodel as dm
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from frames import HAND, frame, hand, trend
from hypothesis import given
from hypothesis import strategies as st

import dazsubset as ds

SERIES = ["a", "b", "c", "d"]
CHAINS = ["", "diff(lag=1)", "diff(lag=4)", "growth(lag=4)", "log", "logit, diff(lag=1)"]
TARGET_CHAINS = ["", "diff(lag=1)", "logit, diff(lag=1)", "log, diff(lag=1)"]


@st.composite
def bindings(draw):
    """A frame with late starts and early ends, and a space over it."""
    seed = draw(st.integers(0, 2**16))
    names = ["y", *SERIES, "dummy"]
    lead = {s: draw(st.integers(0, 10)) for s in names}
    trail = {s: draw(st.integers(0, 4)) for s in names}
    df = frame(seed, names, n=48, lead=lead, trail=trail)
    chains = {
        s: draw(st.lists(st.sampled_from(CHAINS), min_size=1, max_size=2, unique=True))
        for s in SERIES
    }
    lags = {
        s: draw(st.lists(st.integers(0, 4), min_size=1, max_size=2, unique=True)) for s in SERIES
    }
    holdout = draw(st.one_of(st.integers(0, 6), st.sampled_from(["2009Q1", "2010Q2", "2011Q3"])))
    declaration = {
        "target": "y",
        "target_chain": draw(st.sampled_from(TARGET_CHAINS)),
        "chains": chains,
        "lags": lags,
        "fixed": ["dummy", ds.trend(start="2003Q1")],
        "holdout": holdout,
    }
    return df, declaration


def _read_by_hand(df: pd.DataFrame, d: dict) -> pd.DataFrame:
    """Every column the search reads, built by hand with pandas, over the frame's index."""
    columns = {"target": HAND[d["target_chain"]](df[d["target"]])}
    for f in d["fixed"]:
        if isinstance(f, str):
            columns[f] = df[f]
        else:
            columns["trend"] = trend(df.index, f.start)
    for s, chains in d["chains"].items():
        for chain in chains:
            for lag in d["lags"][s]:
                columns[(s, chain, lag)] = hand(df, s, chain, lag)
    return pd.DataFrame(columns)


def _expected_sample(df: pd.DataFrame, d: dict) -> pd.PeriodIndex | None:
    """The sample by hand, or None where the binding must be refused.

    A holdout given as a first period must be one of the periods every column is
    present on, after the first; a count must leave at least one period.
    """
    present = _read_by_hand(df, d).dropna().index
    holdout = d["holdout"]
    if isinstance(holdout, str):
        first = pd.Period(holdout, freq=df.index.freq)
        if len(present) == 0 or not present[0] < first <= present[-1]:
            return None
        return present[present < first]
    sample = present[: len(present) - holdout]
    return sample if len(sample) else None


@given(bindings())
def test_the_common_sample_is_dropna_on_every_column_read_minus_the_holdout(case):
    df, d = case
    expected = _expected_sample(df, d)
    space = ds.Candidates(**d)
    if expected is None:
        with pytest.raises(ds.CandidatesError):
            space.bind(df)
        return
    bound = space.bind(df)
    present = _read_by_hand(df, d).dropna().index
    assert np.array_equal(np.diff(present.asi8), np.ones(len(present) - 1))  # consecutive
    assert bound.sample.periods.equals(expected)
    assert bound.X.index.equals(expected)
    assert bound.y.index.equals(expected)
    assert bound.F.index.equals(expected)
    assert (bound.sample.start, bound.sample.end) == (str(expected[0]), str(expected[-1]))
    assert bound.sample.n == len(expected)
    holdout = present[len(expected) :]
    assert bound.sample.holdout == len(holdout)
    assert bound.sample.holdout_periods.equals(holdout)
    assert bound.frame.index.equals(present)


@given(bindings())
def test_each_period_sample_cost_reports_is_gained_by_dropping_that_series(case):
    df, d = case
    if _expected_sample(df, d) is None:
        return
    bound = ds.Candidates(**d).bind(df)
    cost = bound.sample_cost()
    assert sorted(cost.index) == sorted([*SERIES, "dummy"])
    before = set(bound.sample.periods)
    for series, row in cost.iterrows():
        without = _without(d, series)
        after = set(ds.Candidates(**without).bind(df.drop(columns=series)).sample.periods)
        assert before <= after
        gained = sorted(str(p) for p in after - before)
        assert list(row["periods"]) == gained
        assert row["lost"] == len(gained)
        observed = df[series].dropna().index
        assert (row["first"], row["last"]) == (str(observed[0]), str(observed[-1]))
    assert list(cost["lost"]) == sorted(cost["lost"], reverse=True)


def _without(d: dict, series: str) -> dict:
    out = dict(d)
    out["chains"] = {k: v for k, v in d["chains"].items() if k != series}
    out["lags"] = {k: v for k, v in d["lags"].items() if k != series}
    out["fixed"] = [f for f in d["fixed"] if f != series]
    return out


def test_sample_cost_names_the_late_start_and_the_longest_lag():
    df = frame(1, ["y", "a", "b"], n=40, lead={"a": 6})
    bound = ds.Candidates("y", chains={"b": ["diff(lag=4)"]}, lags={"a": [0], "b": [0, 3]}).bind(df)
    cost = bound.sample_cost()
    assert bound.sample.start == "2001Q4"  # b's diff(lag=4) at lag 3 reads 7 levels before
    assert cost.loc["b", "reads"] == 7
    assert list(cost.loc["b", "periods"]) == ["2001Q3"]  # a starts there
    assert (cost.loc["a", "first"], cost.loc["a", "lost"]) == ("2001Q3", 0)
    assert list(cost.index) == ["b", "a"]  # the costliest first


def test_a_holdout_count_and_a_first_period_give_the_same_sample():
    df = frame(2, ["y", "a"], n=40)
    by_count = ds.Candidates("y", lags={"*": [0]}, holdout=8).bind(df)
    by_period = ds.Candidates("y", lags={"*": [0]}, holdout="2008Q1").bind(df)
    assert by_count.sample == by_period.sample
    assert by_count.sample.end == "2007Q4"
    assert by_count.sample.holdout_periods[0] == pd.Period("2008Q1", freq="Q")


@pytest.mark.parametrize("freq,start", [("M", "2000-01"), ("Y", "1960")])
def test_monthly_and_yearly_frames_bind(freq, start):
    df = frame(3, ["y", "a"], n=30, freq=freq, start=start)
    bound = ds.Candidates("y", lags={"*": [0, 1]}, fixed=[ds.trend(start=start)]).bind(df)
    assert bound.sample.frequency == freq
    assert bound.sample.start == str(df.index[1])


# --- the holdout at the edge of the sample -------------------------------------------------


@pytest.mark.parametrize("extra,ok", [(-1, True), (0, False), (1, False)])
def test_a_holdout_that_leaves_no_period_is_refused(extra, ok):
    df = frame(4, ["y", "a"], n=20)
    available = 20 - 1  # a[t-1] reads one period before
    space = ds.Candidates("y", lags={"*": [1]}, holdout=available + extra)
    if ok:
        assert space.bind(df).sample.n == 1
    else:
        with pytest.raises(ds.CandidatesError, match="holdout") as err:
            space.bind(df)
        assert "2000Q2" in str(err.value) and "2004Q4" in str(err.value)


@pytest.mark.parametrize("first", ["2000Q2", "2005Q1", "1999Q4"])
def test_a_holdout_period_outside_the_available_periods_is_refused(first):
    df = frame(5, ["y", "a"], n=20)  # 2000Q1 to 2004Q4; a[t-1] from 2000Q2
    with pytest.raises(ds.CandidatesError) as err:
        ds.Candidates("y", lags={"*": [1]}, holdout=first).bind(df)
    assert err.value.period == first
    assert first in str(err.value)


def test_a_holdout_period_of_another_frequency_is_refused():
    df = frame(5, ["y", "a"], n=20)
    with pytest.raises(ds.CandidatesError) as err:
        ds.Candidates("y", holdout="2003-01").bind(df)
    assert err.value.period == "2003-01"


# --- refusals -----------------------------------------------------------------------------


def _fault(err, series, period):
    assert err.value.series == series
    assert err.value.period == period
    if series is not None:
        assert repr(series) in str(err.value)
    if period is not None:
        assert period in str(err.value)


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(20),
        pd.date_range("2000-01-01", periods=20, freq="QE"),
        pd.Index([f"{2000 + i // 4}Q{i % 4 + 1}" for i in range(20)]),
    ],
)
def test_a_frame_without_a_period_index_is_refused(index):
    df = frame(6, ["y", "a"], n=20)
    df.index = index
    with pytest.raises(ds.CandidatesError, match="PeriodIndex") as err:
        ds.Candidates("y").bind(df)
    _fault(err, None, None)


@pytest.mark.parametrize("freq", ["W", "D", "Q-MAR"])
def test_a_period_index_of_another_frequency_is_refused(freq):
    df = frame(6, ["y", "a"], n=20)
    df.index = pd.period_range("2000-01-01", periods=20, freq=freq)
    with pytest.raises(ds.CandidatesError, match="M, Q or Y") as err:
        ds.Candidates("y").bind(df)
    assert err.value.period == str(df.index[0])


def test_a_period_missing_from_the_index_is_refused():
    df = frame(6, ["y", "a"], n=20).drop(pd.Period("2002Q3", freq="Q"))
    with pytest.raises(ds.CandidatesError, match="consecutive") as err:
        ds.Candidates("y").bind(df)
    _fault(err, None, "2002Q3")


def test_a_repeated_or_unsorted_period_is_refused():
    df = frame(6, ["y", "a"], n=20)
    repeated = pd.concat([df.iloc[:5], df.iloc[4:]])
    with pytest.raises(ds.CandidatesError) as err:
        ds.Candidates("y").bind(repeated)
    _fault(err, None, "2001Q1")
    with pytest.raises(ds.CandidatesError) as err:
        ds.Candidates("y").bind(df.iloc[::-1])
    _fault(err, None, "2004Q3")


@pytest.mark.parametrize("series", ["a", "y", "dummy"])
def test_an_interior_gap_is_refused_naming_the_series_and_the_period(series):
    df = frame(7, ["y", "a", "b", "dummy"], n=30)
    df.loc[pd.Period("2003Q3", freq="Q"), series] = np.nan
    with pytest.raises(ds.CandidatesError, match="gap") as err:
        ds.Candidates("y", fixed=["dummy"]).bind(df)
    _fault(err, series, "2003Q3")


def test_a_gap_after_an_isolated_first_value_is_refused():
    df = frame(7, ["y", "a"], n=30, lead={"a": 3})
    df.iloc[0, df.columns.get_loc("a")] = 0.5  # 2000Q1 present, 2000Q2 and Q3 missing
    with pytest.raises(ds.CandidatesError, match="gap") as err:
        ds.Candidates("y").bind(df)
    _fault(err, "a", "2000Q2")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chains": {"y": ["log"]}},
        {"lags": {"y": [1]}},
        {"signs": {"y": 1}},
        {"tags": {"own": ["a", "y"]}},
        {"fixed": ["y"]},
    ],
)
def test_the_target_among_the_candidates_is_refused(kwargs):
    with pytest.raises(ds.CandidatesError, match="target") as err:
        ds.Candidates("y", **kwargs)
    _fault(err, "y", None)


@pytest.mark.parametrize(
    ("chain", "value", "period"),
    [
        ("log", -0.2, "2004Q2"),
        ("logit", 1.2, "2004Q2"),
        ("logdiff(lag=1)", 0.0, "2004Q2"),
        ("growth(lag=4)", 0.0, "2004Q2"),
        ("boxcox(lmbda=0.5)", -1.0, "2004Q2"),
    ],
)
def test_a_chain_outside_its_domain_on_the_sample_is_refused(chain, value, period):
    df = frame(8, ["y", "a", "b"], n=40)
    df.loc[pd.Period(period, freq="Q"), "a"] = value
    with pytest.raises(ds.CandidatesError, match="not defined") as err:
        ds.Candidates("y", chains={"a": [chain], "*": [""]}, lags={"*": [0, 1]}).bind(df)
    _fault(err, "a", period)
    with pytest.raises(dm.InputError):  # dazmodel refuses the same level
        dm.parse_chain(chain).forward(df["a"].to_numpy())


def test_a_value_outside_the_domain_that_the_sample_does_not_read_is_not_refused():
    df = frame(8, ["y", "a"], n=40, lead={"y": 12})
    df.loc[pd.Period("2001Q1", freq="Q"), "a"] = -0.2  # before the target's first value
    bound = ds.Candidates("y", chains={"a": ["log"]}, lags={"*": [0, 1]}).bind(df)
    assert bound.sample.start == "2003Q1"


def test_a_target_chain_outside_its_domain_is_refused():
    df = frame(8, ["y", "a"], n=40)
    df.loc[pd.Period("2006Q1", freq="Q"), "y"] = 1.5
    with pytest.raises(ds.CandidatesError, match="not defined") as err:
        ds.Candidates("y", target_chain="logit, diff(lag=1)").bind(df)
    _fault(err, "y", "2006Q1")


REFUSED_TARGET_CHAINS = ["log, log", "log, boxcox(lmbda=0.5)", "boxcox(lmbda=1.0), log"]
ACCEPTED_TARGET_CHAINS = [
    "",
    "log",
    "diff(lag=1)",
    "log, diff(lag=1)",
    "logdiff(lag=4)",
    "boxcox(lmbda=0.5)",
    "growth(lag=1)",
    "seasonal_diff(period=4)",
]


def _dazmodel_exports(chain: str) -> bool:
    """Whether `dm.from_statsmodels` exports a model with this target chain (dazmodel §8.4)."""
    df = frame(9, ["y", "x"], n=40) + 1.5  # in (1.55, 2.45): every chain above is defined
    ch = dm.parse_chain(chain)
    y = pd.Series(ch.forward(df["y"].to_numpy()), index=df.index[ch.consumed :])
    res = sm.OLS(y, sm.add_constant(df["x"][y.index])).fit()
    try:
        dm.from_statsmodels(res, name="m", data=df, target={"series": "y", "chain": ch})
    except dm.ValidationError as err:
        assert [p for p, _ in err.problems] == ["/spec/target/chain"]
        return False
    return True


@pytest.mark.parametrize("chain", REFUSED_TARGET_CHAINS + ACCEPTED_TARGET_CHAINS)
def test_a_target_chain_is_refused_exactly_when_dazmodel_has_no_correction(chain):
    exported = _dazmodel_exports(chain)
    assert exported == (chain in ACCEPTED_TARGET_CHAINS)
    if exported:
        ds.Candidates("y", target_chain=chain)
        return
    with pytest.raises(ds.CandidatesError, match="correction") as err:
        ds.Candidates("y", target_chain=chain)
    _fault(err, "y", None)
    assert str(dm.parse_chain(chain)) in str(err.value)


@pytest.mark.parametrize(
    ("kwargs", "series"),
    [
        ({"chains": {"zz": ["log"]}}, "zz"),
        ({"lags": {"zz": [0]}}, "zz"),
        ({"signs": {"zz": 1}}, "zz"),
        ({"tags": {"t": ["a", "zz"]}}, "zz"),
        ({"fixed": ["zz"]}, "zz"),
        ({"target": "zz"}, "zz"),
    ],
)
def test_a_series_the_declaration_names_and_the_frame_lacks_is_refused(kwargs, series):
    df = frame(10, ["y", "a"], n=20)
    with pytest.raises(ds.CandidatesError, match="not in the frame") as err:
        ds.Candidates(**({"target": "y"} | kwargs)).bind(df)
    _fault(err, series, None)


def test_a_key_that_is_both_a_tag_and_a_series_is_refused():
    df = frame(10, ["y", "a", "b"], n=20)
    with pytest.raises(ds.CandidatesError, match="tag") as err:
        ds.Candidates("y", tags={"a": ["b"]}, chains={"a": ["log"]}).bind(df)
    _fault(err, "a", None)


def test_a_series_in_two_tags_with_different_chains_is_refused():
    df = frame(10, ["y", "a", "b"], n=20)
    space = ds.Candidates(
        "y", tags={"t1": ["a"], "t2": ["a", "b"]}, chains={"t1": ["log"], "t2": [""]}
    )
    with pytest.raises(ds.CandidatesError, match=r"'t1'.*'t2'") as err:
        space.bind(df)
    _fault(err, "a", None)


def test_a_series_in_two_tags_with_the_same_chains_is_accepted():
    df = frame(10, ["y", "a", "b"], n=20)
    space = ds.Candidates(
        "y", tags={"t1": ["a"], "t2": ["a", "b"]}, chains={"t1": ["log"], "t2": ["log"]}
    )
    assert [str(t.chain) for t in space.bind(df).terms][:1] == ["log"]


def test_a_column_that_is_not_numbers_is_refused():
    df = frame(10, ["y", "a"], n=20)
    df["label"] = "x"
    with pytest.raises(ds.CandidatesError, match="numbers") as err:
        ds.Candidates("y").bind(df)
    _fault(err, "label", None)


def test_a_series_without_values_is_refused():
    df = frame(10, ["y", "a"], n=20)
    df["a"] = np.nan
    with pytest.raises(ds.CandidatesError, match="no value") as err:
        ds.Candidates("y").bind(df)
    _fault(err, "a", None)


def test_a_frame_with_no_candidate_is_refused():
    df = frame(10, ["y", "dummy"], n=20)
    with pytest.raises(ds.CandidatesError, match="no candidate"):
        ds.Candidates("y", fixed=["dummy"]).bind(df)


def test_a_trend_start_of_another_frequency_is_refused():
    df = frame(10, ["y", "a"], n=20)
    with pytest.raises(ds.CandidatesError, match="trend") as err:
        ds.Candidates("y", fixed=[ds.trend(start="2003")]).bind(df)
    _fault(err, None, "2003")


def test_series_that_do_not_overlap_give_no_sample():
    df = frame(11, ["y", "a"], n=20, lead={"a": 12}, trail={"y": 10})
    with pytest.raises(ds.CandidatesError, match="sample") as err:
        ds.Candidates("y", lags={"*": [0]}).bind(df)
    assert "'a'" in str(err.value) and "'y'" in str(err.value)


def test_bind_takes_a_data_frame():
    with pytest.raises(TypeError, match="DataFrame"):
        ds.Candidates("y").bind({"y": [1.0]})


def test_a_frame_without_rows_is_refused():
    df = frame(12, ["y", "a"], n=20).iloc[:0]
    with pytest.raises(ds.CandidatesError, match="no rows"):
        ds.Candidates("y").bind(df)


def test_columns_that_are_not_names_or_repeat_are_refused():
    df = frame(12, ["y", "a"], n=20)
    df[3] = 1.0
    with pytest.raises(ds.CandidatesError, match="strings"):
        ds.Candidates("y").bind(df)
    df = frame(12, ["y", "a", "a"], n=20)
    with pytest.raises(ds.CandidatesError, match="two columns") as err:
        ds.Candidates("y").bind(df)
    _fault(err, "a", None)


def test_a_trend_start_that_is_not_a_period_is_refused():
    df = frame(12, ["y", "a"], n=20)
    with pytest.raises(ds.CandidatesError, match="trend") as err:
        ds.Candidates("y", fixed=[ds.trend(start="soon")]).bind(df)
    _fault(err, None, "soon")


@pytest.mark.parametrize("case", ["constant", "rounding", "chain"])
def test_issue_43_a_target_constant_on_the_sample_is_refused_at_bind(case):
    # A constant target was searched and refitted, and the export then failed on a
    # score of -inf. It is refused at bind, with the tolerance of the candidates (#41).
    # Oracle: the target's values on the sample, written by hand.
    df = frame(3, ["y", "a", "b"], n=30)
    target_chain = ""
    if case == "constant":
        df["y"] = 7.0
    elif case == "rounding":
        df["y"] = 7.0 + 1e-14 * np.arange(30)  # 16 eps of 7 a step
    else:  # a trend, whose difference is 0.1 up to the rounding of the levels
        df["y"] = 5.0 + 0.1 * np.arange(30)
        target_chain = "diff(lag=1)"
    space = ds.Candidates("y", target_chain=target_chain, chains={"*": [""]}, lags={"*": [0]})
    with pytest.raises(ds.CandidatesError, match=r"the target .* is constant on the sample") as err:
        space.bind(df)
    assert err.value.series == "y"
    with pytest.raises(ds.CandidatesError, match="constant on the sample"):
        ds.search(space, df, k=1)


def test_issue_43_a_target_that_moves_once_or_only_in_the_holdout():
    df = frame(3, ["y", "a", "b"], n=30)
    df["y"] = 7.0
    df.iloc[5, 0] = 7.5
    space = ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]})
    assert space.bind(df).sample.n == 30  # one move is not constant
    df.iloc[5, 0] = 7.0
    df.iloc[-1, 0] = 7.5  # the only move is in the holdout
    held = ds.Candidates("y", chains={"*": [""]}, lags={"*": [0]}, holdout=1)
    with pytest.raises(ds.CandidatesError, match="constant on the sample, 2000Q1 to 2007Q1"):
        held.bind(df)


def test_issue_54_a_bound_declaration_is_read_only():
    # Moments.bound is what every later fit and refit reads: assigning to it corrupted
    # them. Its columns were copies already; its attributes are now read-only too.
    df = frame(1, ["y", "a", "b"], n=20)
    mom = ds.moments(ds.Candidates("y", chains={"*": [""]}, lags={"*": [0, 1]}), df)
    bound = mom.bound
    for name, value in [("terms", ()), ("sample", None), ("fixed", ()), ("candidates", None)]:
        with pytest.raises(AttributeError, match="read-only"):
            setattr(bound, name, value)
        with pytest.raises(AttributeError, match="read-only"):
            delattr(bound, name)
    with pytest.raises(AttributeError, match="read-only"):
        bound.other = 1
    assert len(bound.terms) == 4 and bound.p == 4
    X = bound.X
    X.iloc[0, 0] = 1e9  # a copy each time
    assert bound.X.iloc[0, 0] != 1e9
