"""A declaration bound to a frame (design §5.2, §7.1): its terms, columns and common sample.

Binding reads the frame once. It finds, for every column the search reads (the
target through its chain, each fixed term, each candidate term through its chain
and lag), the periods on which it has a value: a series present from its first to
its last level, without a gap, gives a term with chain consumption c and lag l the
periods from c + l after its first level to l after its last. The common sample is
the periods every column has, minus the holdout. Only then are the columns
computed, by `dazmodel`'s chains on exactly the levels they read, so a value
outside a chain's domain is refused only where the search would read it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import dazmodel as dm
import numpy as np
import pandas as pd

from dazsubset import _dazmodel
from dazsubset._candidates import STAR, Trend
from dazsubset._errors import CandidatesError

if TYPE_CHECKING:
    from dazsubset._candidates import Candidates

__all__ = ["CONSTANT", "BoundCandidates", "Sample", "Term", "bind", "constant"]

CONSTANT = 2.0**16 * float(np.finfo(np.float64).eps)
"""A column is constant on the sample when its spread is at most this share of its size.

``std <= CONSTANT * max|x|`` (divisor n), about 1.5e-11: a spread of at most 2^16 units in
the last place of its values, which is rounding, such as the differences of
``5 + 0.1 t`` or of a level near 1e4 (design §5.1, D37, #41). Standardising such a
column would give rounding unit variance.
"""

# A PeriodIndex's frequency, as pandas prints it, and the frequency dazmodel writes.
_FREQUENCIES = {"M": "M", "Q-DEC": "Q", "Y-DEC": "Y", "A-DEC": "Y"}
_EXAMPLES = {"M": "2025-03", "Q": "2025Q4", "Y": "2025"}


@dataclass(frozen=True)
class Term:
    """One column the search reads: a series through a chain and a lag, or a trend.

    Attributes
    ----------
    name : str
        The term in `dazmodel`'s equation form (design §7.1):
        ``growth(hpi, lag=4)[t-2]``, ``covid_2020q2[t]``,
        ``trend(start=2005Q1)[t]``.
    type : str
        ``"series"`` or ``"trend"``.
    series : str or None
        The series it reads; None for a trend.
    chain : dazmodel.Chain
        The series' chain (empty for none, and for a trend).
    lag : int
        The term's lag: its value at t is the chain's at t - lag.
    start : str or None
        A trend's first period, where it is 1; None for a series.
    tags : tuple of str
        The tags whose series include this term's, sorted.
    sign : int
        The series' expected sign, -1, 0 (none) or 1.
    """

    name: str
    type: str
    series: str | None = None
    chain: dm.Chain = field(default_factory=dm.Chain)
    lag: int = 0
    start: str | None = None
    tags: tuple[str, ...] = ()
    sign: int = 0

    @property
    def reads(self) -> int:
        """How many levels before a period its value reads: the chain's consumption plus the lag."""
        return self.chain.consumed + self.lag

    def to_dazmodel(self) -> dict[str, Any]:
        """The term as `dm.from_statsmodels(terms=...)` maps a column (dazmodel §10.1)."""
        if self.type == "trend":
            return {"type": "trend", "start": self.start}
        return {"series": self.series, "chain": [dict(o) for o in self.chain], "lag": self.lag}


@dataclass(frozen=True)
class Sample:
    """The common sample of a bound declaration, and the holdout after it (design §5.2).

    Attributes
    ----------
    frequency : str
        ``"M"``, ``"Q"`` or ``"Y"``.
    start, end : str
        The sample's first and last periods, as text (``"2005Q1"``).
    n : int
        Its number of periods.
    holdout : int
        The number of periods after it, kept out of the search.
    holdout_start, holdout_end : str or None
        The holdout's first and last periods; None without a holdout.
    """

    frequency: str
    start: str
    end: str
    n: int
    holdout: int
    holdout_start: str | None
    holdout_end: str | None

    @property
    def periods(self) -> pd.PeriodIndex:
        """The sample's periods."""
        return pd.period_range(self.start, periods=self.n, freq=self.frequency)

    @property
    def holdout_periods(self) -> pd.PeriodIndex:
        """The holdout's periods (empty without one)."""
        first = pd.Period(self.end, freq=self.frequency) + 1
        return pd.period_range(first, periods=self.holdout, freq=self.frequency)

    def to_dict(self) -> dict[str, Any]:
        """The sample as JSON data."""
        return {
            "frequency": self.frequency,
            "start": self.start,
            "end": self.end,
            "n": self.n,
            "holdout": self.holdout,
            "holdout_start": self.holdout_start,
            "holdout_end": self.holdout_end,
        }


@dataclass(frozen=True)
class _Column:
    """A term with the frame positions it has a value on, and the series it belongs to."""

    term: Term
    lo: int
    hi: int


class BoundCandidates:
    """A `Candidates` declaration read on a frame: terms, columns and one sample.

    Built by `Candidates.bind`; holds the frame's columns, not the frame.

    Attributes
    ----------
    candidates : Candidates
        The declaration.
    sample : Sample
        The common sample and the holdout.
    target : Term
        The target through its chain: the left-hand side.
    fixed : tuple of Term
        The fixed terms, in the declaration's order; the constant is implicit.
    terms : tuple of Term
        The candidate terms, in column order: by series name, then each chain
        in the order declared, then by lag.

    Notes
    -----
    `X`, `y` and `F` hold the sample's rows, holdout excluded; `frame` holds
    every column on the sample and the holdout. Each returns a new frame. The
    object is read-only: its attributes cannot be set or deleted (#54), since the
    moments and every refit read them.

    Parameters
    ----------
    candidates, sample, target, fixed, terms
        As the attributes.
    frame : pandas.DataFrame
        Every column the search reads, on the sample then the holdout.
    cost : pandas.DataFrame
        What `sample_cost` returns.
    """

    def __init__(
        self,
        candidates: Candidates,
        sample: Sample,
        target: Term,
        fixed: tuple[Term, ...],
        terms: tuple[Term, ...],
        frame: pd.DataFrame,
        cost: pd.DataFrame,
    ) -> None:
        fields = {
            "candidates": candidates,
            "sample": sample,
            "target": target,
            "fixed": tuple(fixed),
            "terms": tuple(terms),
            "_frame": frame,
            "_cost": cost,
        }
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    __slots__ = ("_cost", "_frame", "candidates", "fixed", "sample", "target", "terms")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a BoundCandidates is read-only: {name} cannot be set (#54)")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"a BoundCandidates is read-only: {name} cannot be deleted (#54)")

    @property
    def p(self) -> int:
        """The number of candidate terms."""
        return len(self.terms)

    @property
    def frame(self) -> pd.DataFrame:
        """Every column the search reads, on the sample then the holdout: target, fixed, candidates."""
        return self._frame.copy()

    @property
    def X(self) -> pd.DataFrame:
        """The candidate columns on the sample, one per term, in `terms` order."""
        return self._frame.iloc[: self.sample.n, 1 + len(self.fixed) :].copy()

    @property
    def y(self) -> pd.Series:
        """The target through its chain on the sample, named as `target`."""
        return self._frame.iloc[: self.sample.n, 0].copy()

    @property
    def F(self) -> pd.DataFrame:
        """The fixed terms' columns on the sample (none for the constant), in `fixed` order."""
        return self._frame.iloc[: self.sample.n, 1 : 1 + len(self.fixed)].copy()

    def sample_cost(self) -> pd.DataFrame:
        """The periods the common sample loses to each series (design §5.2).

        Returns
        -------
        pandas.DataFrame
            One row per candidate and fixed series, the costliest first,
            indexed by series: ``first`` and ``last``, its first and last
            observed levels; ``reads``, how many levels before a period its
            longest chain and lag read; ``lost``, the number of periods the
            sample gains when the series is dropped; ``periods``, those
            periods, as text. A series that shares its late start or early
            end with another costs nothing alone.
        """
        return self._cost.copy()

    def __repr__(self) -> str:
        s = self.sample
        holdout = f", holdout {s.holdout}" if s.holdout else ""
        return (
            f"<BoundCandidates {self.target.name}: {self.p} terms, {len(self.fixed)} fixed, "
            f"sample {s.start} to {s.end} (n={s.n}){holdout}>"
        )


# --- binding -------------------------------------------------------------------------------


def _frequency(index: Any) -> str:
    if not isinstance(index, pd.PeriodIndex):
        raise CandidatesError(
            f"the frame is indexed by {type(index).__name__}, not by period: index it by a "
            "pandas PeriodIndex of frequency M, Q or Y (DataFrame.to_period, or "
            "pd.PeriodIndex(labels, freq='Q'))"
        )
    if len(index) == 0:
        raise CandidatesError("the frame has no rows")
    frequency = _FREQUENCIES.get(index.freqstr)
    if frequency is None:
        raise CandidatesError(
            f"the frame's periods are of frequency {index.freqstr!r}; a search's are monthly, "
            "quarterly or yearly (M, Q or Y), with years ending in December",
            period=str(index[0]),
        )
    return frequency


def _consecutive(index: pd.PeriodIndex) -> None:
    steps = np.diff(index.asi8)
    bad = np.flatnonzero(steps != 1)
    if bad.size == 0:
        return
    i = int(bad[0])
    before, after = str(index[i]), str(index[i + 1])
    if steps[i] > 1:
        missing = str(index[i] + 1)
        raise CandidatesError(
            f"the frame's index has no row for {missing}, between {before} and {after}: a "
            "search's periods are consecutive",
            period=missing,
        )
    raise CandidatesError(
        f"the frame's index has {after} after {before}: a search's periods are consecutive, "
        "each once, oldest first",
        period=after,
    )


def _period(text: str, index: pd.PeriodIndex, frequency: str, what: str) -> int:
    """The position of the period `text` relative to the frame's first period."""
    try:
        period = pd.Period(text, freq=index.freq)
    except (ValueError, TypeError):
        period = None
    if period is None or str(period) != text:
        raise CandidatesError(
            f"{what} {text!r} is not a period of the frame's frequency {frequency!r} "
            f"(such as {_EXAMPLES[frequency]})",
            period=text,
        )
    return int(period.ordinal - index[0].ordinal)


def _levels(df: pd.DataFrame, name: str, labels: list[str]) -> tuple[np.ndarray, int, int]:
    """A series' levels as floats, with its first and last observed positions."""
    column = df[name]
    if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        raise CandidatesError(
            f"series {name!r} is not numbers (its dtype is {column.dtype})", series=name
        )
    values = column.to_numpy(dtype="float64", na_value=np.nan)
    present = ~np.isnan(values)
    if not present.any():
        raise CandidatesError(f"series {name!r} has no value", series=name)
    observed = np.flatnonzero(present)
    first, last = int(observed[0]), int(observed[-1])
    gaps = np.flatnonzero(~present[first : last + 1])
    if gaps.size:
        at = labels[first + int(gaps[0])]
        raise CandidatesError(
            f"series {name!r} has no value at {at}, between its first value at {labels[first]} "
            f"and its last at {labels[last]}: a gap, and a search's sample is consecutive periods",
            series=name,
            period=at,
        )
    return values, first, last


def _check_names(c: Candidates, df: pd.DataFrame) -> list[str]:
    """The candidate series, after every name the declaration uses is found in the frame."""
    columns = list(df.columns)
    for col in columns:
        if not isinstance(col, str):
            raise CandidatesError(f"the frame's columns are series names, strings, not {col!r}")
    repeated = [col for col in columns if columns.count(col) > 1]
    if repeated:
        raise CandidatesError(f"the frame has two columns {repeated[0]!r}", series=repeated[0])
    present = set(columns)
    if c.target not in present:
        raise CandidatesError(f"the target {c.target!r} is not in the frame", series=c.target)
    fixed = [f for f in c.fixed if isinstance(f, str)]
    for f in fixed:
        if f not in present:
            raise CandidatesError(f"the fixed series {f!r} is not in the frame", series=f)
    candidates = sorted(col for col in columns if col != c.target and col not in fixed)
    for tag, members in c.tags.items():
        if tag in present:
            raise CandidatesError(
                f"{tag!r} is both a tag and a series of the frame: rename the tag", series=tag
            )
        for m in members:
            if m not in present:
                raise CandidatesError(
                    f"series {m!r}, of tag {tag!r}, is not in the frame", series=m
                )
    for what, mapping in (("chains", c.chains), ("lags", c.lags), ("signs", c.signs)):
        for key in mapping:
            if key != STAR and key not in present and (what == "signs" or key not in c.tags):
                tail = "" if what == "signs" else " and is not a tag"
                raise CandidatesError(
                    f"{key!r}, a key of {what}, is not in the frame{tail}", series=key
                )
    if not candidates:
        raise CandidatesError(
            "the frame has no candidate series: each column is the target or a fixed term"
        )
    return candidates


def _resolve(mapping: Any, series: str, tags: tuple[str, ...], what: str) -> Any:
    """A series' chains or lags: its own key, else its tags' (which must agree), else ``"*"``."""
    if series in mapping:
        return mapping[series]
    by_tag = {t: mapping[t] for t in tags if t in mapping}
    if len(set(by_tag.values())) > 1:
        named = sorted(by_tag)
        raise CandidatesError(
            f"series {series!r} is in the tags {', '.join(map(repr, named[:-1]))} and "
            f"{named[-1]!r}, whose {what} differ: give {series!r} its own {what}",
            series=series,
        )
    if by_tag:
        return next(iter(by_tag.values()))
    return mapping[STAR]


def bind(c: Candidates, df: pd.DataFrame) -> BoundCandidates:
    """`Candidates.bind`: see there."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"bind takes a pandas DataFrame indexed by period, not {type(df).__name__}")
    index = df.index
    frequency = _frequency(index)
    _consecutive(index)
    labels = [str(p) for p in index]
    N = len(index)

    def label(pos: int) -> str:
        return str(index[0] + pos)

    names = _check_names(c, df)
    fixed_series = [f for f in c.fixed if isinstance(f, str)]
    levels: dict[str, np.ndarray] = {}
    observed: dict[str, tuple[int, int]] = {}
    for name in [c.target, *fixed_series, *names]:
        values, first, last = _levels(df, name, labels)
        levels[name] = values
        observed[name] = (first, last)

    def series_column(term: Term) -> _Column:
        first, last = observed[term.series]
        return _Column(term, first + term.reads, min(last + term.lag, N - 1))

    target = Term(
        _dazmodel.series_name(c.target, c.target_chain, 0), "series", c.target, c.target_chain
    )
    columns = [series_column(target)]
    fixed: list[Term] = []
    for f in c.fixed:
        if isinstance(f, Trend):
            _period(f.start, index, frequency, "the trend's start")
            term = Term(f.name, "trend", start=f.start)
            columns.append(_Column(term, 0, N - 1))
        else:
            term = Term(_dazmodel.series_name(f, (), 0), "series", f)
            columns.append(series_column(term))
        fixed.append(term)
    terms: list[Term] = []
    for series in names:
        tags = tuple(sorted(t for t, members in c.tags.items() if series in members))
        sign = c.signs.get(series, 0)
        for chain in _resolve(c.chains, series, tags, "chains"):
            for lag in _resolve(c.lags, series, tags, "lags"):
                name = _dazmodel.series_name(series, chain, lag)
                term = Term(name, "series", series, chain, lag, tags=tags, sign=sign)
                terms.append(term)
                columns.append(series_column(term))
    _distinct_names(target, fixed, terms)

    lo, hi, end = _sample(columns, c.holdout, index, frequency, label)
    sample = Sample(
        frequency=frequency,
        start=label(lo),
        end=label(end),
        n=end - lo + 1,
        holdout=hi - end,
        holdout_start=label(end + 1) if hi > end else None,
        holdout_end=label(hi) if hi > end else None,
    )

    data: dict[str, np.ndarray] = {}
    for col in columns:
        term = col.term
        if term.type == "trend":
            start = _period(term.start, index, frequency, "the trend's start")
            data[term.name] = np.arange(lo, hi + 1, dtype=np.float64) - start + 1
            continue
        a, b = lo - term.reads, hi - term.lag
        try:
            data[term.name] = term.chain.forward(
                levels[term.series][a : b + 1], series=term.series, periods=labels[a : b + 1]
            )
        except dm.InputError as err:
            raise CandidatesError(
                f"{term.name}: {err}", series=err.series, period=err.period
            ) from err
    frame = pd.DataFrame(data, index=index[lo : hi + 1])
    # A sample of one period has no spread to judge; the criteria refuse it (K < n).
    y = frame[target.name].to_numpy(dtype=np.float64)[: end - lo + 1]
    if len(y) > 1 and constant(y.reshape(-1, 1))[0]:
        raise CandidatesError(
            f"the target {target.name} is constant on the sample, {label(lo)} to {label(end)}: "
            f"its standard deviation, {float(y.std()):.3g}, is at most {CONSTANT:.3g} of its "
            "largest absolute value, so no model can explain it (#43)",
            series=c.target,
        )

    cost = _cost(columns, [*fixed_series, *names], observed, c.holdout, index, frequency, label)
    cost = cost.loc[sorted(cost.index, key=lambda s: (-cost.loc[s, "lost"], s))]
    return BoundCandidates(c, sample, target, tuple(fixed), tuple(terms), frame, cost)


def constant(columns: np.ndarray) -> np.ndarray:
    """Which columns of an (n, m) array are constant up to rounding (`CONSTANT`, #41)."""
    columns = np.asarray(columns, dtype=np.float64)
    spread = columns.std(axis=0)
    size = np.max(np.abs(columns), axis=0)
    return (spread <= CONSTANT * size) | (np.ptp(columns, axis=0) == 0.0)


def _distinct_names(target: Term, fixed: list[Term], terms: list[Term]) -> None:
    """Refuse two terms with one name: the target, the fixed terms and the candidates (#44).

    Columns, positions, rules and model ids are keyed by a term's name (design §7.1),
    so a second term of one name would overwrite the first, and two equations would
    share an id.
    """
    roles = [(target, "the target")]
    roles += [(t, "the fixed term") for t in fixed]
    roles += [(t, "the candidate") for t in terms]
    seen: dict[str, tuple[Term, str]] = {}
    for term, role in roles:
        if term.name not in seen:
            seen[term.name] = (term, role)
            continue
        first, first_role = seen[term.name]

        def of(t: Term, r: str) -> str:
            return r if t.series is None else f"{r} of series {t.series!r}"

        raise CandidatesError(
            f"two terms are named {term.name}: {of(first, first_role)} and "
            f"{of(term, role)}; rename a series, since columns, rules and model ids go "
            "by a term's name (design §7.1)",
            series=term.series,
        )


def _sample(
    columns: list[_Column], holdout: int | str, index: pd.PeriodIndex, frequency: str, label: Any
) -> tuple[int, int, int]:
    """The first and last positions every column has, and the sample's last position."""
    first = max(columns, key=lambda col: col.lo)
    last = min(columns, key=lambda col: col.hi)
    lo, hi = first.lo, last.hi
    if lo > hi:

        def which(col: _Column) -> str:
            term = col.term
            return f"{term.name} (series {term.series!r})" if term.series else term.name

        raise CandidatesError(
            f"no period has every column the search reads, so there is no sample: "
            f"{which(first)} starts at {label(first.lo)} and {which(last)} ends at "
            f"{label(last.hi)}"
        )
    return lo, hi, _end(lo, hi, holdout, index, frequency, label)


def _end(lo: int, hi: int, holdout: int | str, index: Any, frequency: str, label: Any) -> int:
    """The sample's last position, given the periods every column has and the holdout."""
    if isinstance(holdout, int):
        end = hi - holdout
        if end < lo:
            raise CandidatesError(
                f"a holdout of {holdout} periods leaves no period in the sample: every column the "
                f"search reads is present from {label(lo)} to {label(hi)}, {hi - lo + 1} periods"
            )
        return end
    first = _period(holdout, index, frequency, "the holdout's first period")
    if first <= lo:
        raise CandidatesError(
            f"a holdout from {holdout} leaves no period in the sample, which starts at {label(lo)}",
            period=holdout,
        )
    if first > hi:
        raise CandidatesError(
            f"a holdout from {holdout} has no period: every column the search reads ends at "
            f"{label(hi)}",
            period=holdout,
        )
    return first - 1


def _cost(
    columns: list[_Column],
    series: list[str],
    observed: dict[str, tuple[int, int]],
    holdout: int | str,
    index: Any,
    frequency: str,
    label: Any,
) -> pd.DataFrame:
    """`BoundCandidates.sample_cost`, computed once at binding."""
    lo = max(col.lo for col in columns)
    hi = min(col.hi for col in columns)
    end = _end(lo, hi, holdout, index, frequency, label)
    rows = {}
    for s in series:
        others = [col for col in columns if col.term.series != s]
        lo_s = max(col.lo for col in others)
        end_s = _end(lo_s, min(col.hi for col in others), holdout, index, frequency, label)
        gained = [*range(lo_s, lo), *range(end + 1, end_s + 1)]
        first, last = observed[s]
        rows[s] = {
            "first": label(first),
            "last": label(last),
            "reads": max(col.term.reads for col in columns if col.term.series == s),
            "lost": len(gained),
            "periods": tuple(label(p) for p in gained),
        }
    cost = pd.DataFrame.from_dict(rows, orient="index")
    cost.index.name = "series"
    return cost
