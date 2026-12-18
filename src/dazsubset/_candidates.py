"""The declaration of a search's candidates (design §7.1): `Candidates`, `Trend` and `trend`.

A declaration holds no data (D16). It names the target and its chain, the chains
and lags each series may enter with, the tags, the expected signs, the fixed terms
and the holdout; `Candidates.bind` reads a frame with it (`dazsubset._space`).

Mappings are keyed by a series, a tag or ``"*"`` (every other series). Chains are
`dazmodel`'s (dazmodel §6): a text form (``"growth(lag=4)"``, ``""`` for none), a
`dm.Chain`, or the list of operation objects a file stores. Everything is
normalised when the declaration is built, so two declarations that say the same
thing are equal, hash alike and give the same `to_dict()`.
"""

from __future__ import annotations

import itertools
import numbers
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import dazmodel as dm

from dazsubset import _dazmodel
from dazsubset._errors import CandidatesError

if TYPE_CHECKING:
    import pandas as pd

    from dazsubset._space import BoundCandidates

__all__ = ["DEFAULT_LAGS", "STAR", "Candidates", "Trend", "trend"]

STAR = "*"
DEFAULT_LAGS = (0, 1, 2, 3, 4)
_KEYS = ("target", "target_chain", "chains", "lags", "tags", "signs", "fixed", "holdout")


@dataclass(frozen=True)
class Trend:
    """A linear trend as a fixed term: 1 at `start`, counting periods from there.

    Build one with `trend`. Its values are `dazmodel`'s trend term's
    (dazmodel §5.3), so the term is written to the file as it is.

    Attributes
    ----------
    start : str
        A period of the frame's frequency, as text (``"2005Q1"``).
    """

    start: str

    @property
    def name(self) -> str:
        """The term's name in `dazmodel`'s equation form: ``trend(start=2005Q1)[t]``."""
        return _dazmodel.trend_name(self.start)

    def to_dict(self) -> dict[str, str]:
        """``{"type": "trend", "start": ...}``, as `dazmodel`'s trend term holds it."""
        return {"type": "trend", "start": self.start}


def trend(start: str | pd.Period) -> Trend:
    """A linear trend from `start`, for `Candidates(fixed=...)`.

    Parameters
    ----------
    start
        The period where the trend is 1: text such as ``"2005Q1"``,
        ``"2005-01"`` or ``"2005"``, or a pandas ``Period``. It must be a
        period of the frame's frequency, which `Candidates.bind` checks.

    Returns
    -------
    Trend
        The fixed term, which `to_dict` writes as ``{"type": "trend", "start": ...}``.

    Raises
    ------
    CandidatesError
        A start that is neither a non-empty text nor a pandas ``Period``.
    """
    if type(start).__name__ == "Period":
        start = str(start)
    if not isinstance(start, str) or not start:
        raise CandidatesError(
            f"a trend's start is a period as text, such as '2005Q1', not {start!r}"
        )
    return Trend(start)


# --- normalising the arguments -------------------------------------------------------------


def _name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise CandidatesError(f"{what} is a name, a non-empty string, not {value!r}")
    return value


def _chain(value: Any, where: str) -> dm.Chain:
    """One chain: a text form, a `dm.Chain` or a list of operation objects."""
    try:
        if isinstance(value, str):
            return dm.parse_chain(value)
        return dm.Chain(value)
    except (dm.ValidationError, TypeError) as err:
        raise CandidatesError(f"{where}: {value!r} is not a chain: {err}") from None


def _chains(value: Any, where: str) -> tuple[dm.Chain, ...]:
    """A list of chains; one text form or `dm.Chain` alone is a list of one."""
    items = [value] if isinstance(value, str | dm.Chain) else list(value)
    chains = tuple(_chain(item, where) for item in items)
    if not chains:
        raise CandidatesError(f"{where} lists no chain: give at least one ('' for none)")
    seen: set[dm.Chain] = set()
    for c in chains:
        if c in seen:
            raise CandidatesError(f"{where} lists the chain {str(c)!r} twice")
        seen.add(c)
    return chains


def _integer(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _lags(value: Any, where: str) -> tuple[int, ...]:
    """Lags as a sorted tuple: an integer, a range or any iterable of integers ≥ 0."""
    items = [value] if _integer(value) else list(value)
    for lag in items:
        if not _integer(lag) or lag < 0:
            raise CandidatesError(f"{where}: a lag is an integer of 0 or more, not {lag!r}")
    lags = sorted(int(lag) for lag in items)
    if not lags:
        raise CandidatesError(f"{where} lists no lag: give at least one (0 for none)")
    for a, b in itertools.pairwise(lags):
        if a == b:
            raise CandidatesError(f"{where} lists the lag {a} twice")
    return tuple(lags)


def _mapping(value: Any, what: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise CandidatesError(f"{what} is a mapping from a series, a tag or '*', not {value!r}")
    for key in value:
        _name(key, f"a key of {what}")
    return value


def _frozen(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({k: d[k] for k in sorted(d)})


def _holdout(value: Any) -> int | str:
    if value is None:
        return 0
    if type(value).__name__ == "Period":
        return str(value)
    if _integer(value) and value >= 0:
        return int(value)
    if isinstance(value, str) and value:
        return value
    raise CandidatesError(
        f"the holdout is a number of periods (0 or more) or its first period as text, not {value!r}"
    )


# --- the declaration -----------------------------------------------------------------------


class Candidates:
    """The candidate terms of a search, declared without data (design §7.1).

    Parameters
    ----------
    target
        The series the models explain. It is never a candidate.
    target_chain
        The target's chain, one per search (D7), in `dazmodel`'s text form
        (``"logit, diff(lag=1)"``), as a `dm.Chain` or as operation objects.
        It must be one for which dazmodel §8.4 has a correction back to the
        target's levels. Default: none.
    chains
        A mapping from a series, a tag or ``"*"`` to the chains the series
        may enter with (``""`` for the series as it is). Default: none.
    lags
        A mapping from a series, a tag or ``"*"`` to the lags each chain may
        enter at: an integer, a ``range`` or a list. Default: 0 to 4.
    tags
        A mapping from a tag to the series it groups, for the rules of §7.2
        and for `chains` and `lags` by tag.
    signs
        A mapping from a series to its expected sign, -1, 0 or 1 (§7.1). A
        series not listed has 0, no expectation.
    fixed
        Terms always in the model and never searched, besides the constant:
        dummy series by name, and `trend` terms.
    holdout
        The periods kept out of every statistic of the search (§5.2): a
        number of periods at the end of the common sample, or its first
        period as text (``"2023Q1"``). Default: none.

    Raises
    ------
    CandidatesError
        A value that is not valid; the target among the candidates (a key of
        `chains`, `lags` or `signs`, a member of a tag, or a fixed term); a
        target chain with no correction in `dazmodel`; a fixed series given
        chains, lags, tags or a sign.

    Notes
    -----
    A series key wins over a tag key, and a tag key over ``"*"``; a series
    in two tags whose chains or lags differ is refused at `bind`. Every
    column of the frame other than the target and the fixed series is a
    candidate.

    The declaration is frozen and compares by what it says: chains as
    `dazmodel` resolves them, lags sorted, a tag's series sorted. `to_dict`
    gives it as JSON data and `from_dict` reads that back.
    """

    __slots__ = (
        "_chains",
        "_fixed",
        "_holdout",
        "_lags",
        "_signs",
        "_tags",
        "_target",
        "_target_chain",
    )

    def __init__(
        self,
        target: str,
        *,
        target_chain: str | dm.Chain | Iterable[Any] = "",
        chains: Mapping[str, str | dm.Chain | Iterable[Any]] | None = None,
        lags: Mapping[str, int | Iterable[int]] | None = None,
        tags: Mapping[str, Iterable[str]] | None = None,
        signs: Mapping[str, int] | None = None,
        fixed: Iterable[str | Trend] = (),
        holdout: int | str | None = 0,
    ) -> None:
        target = _name(target, "the target")
        target_chain = _chain(target_chain, f"the target {target!r}'s chain")
        if not _dazmodel.has_correction(target_chain):
            raise CandidatesError(
                f"the target {target!r} has the chain {str(target_chain)!r}, for which dazmodel "
                "has no correction back to the target's levels (dazmodel §8.4): a target chain "
                "is at most one of log, logit and boxcox followed by differences, or a chain "
                "with a growth",
                series=target,
            )

        chains = {k: _chains(v, f"chains[{k!r}]") for k, v in _mapping(chains, "chains").items()}
        chains.setdefault(STAR, (dm.Chain(),))
        lags = {k: _lags(v, f"lags[{k!r}]") for k, v in _mapping(lags, "lags").items()}
        lags.setdefault(STAR, DEFAULT_LAGS)

        tag_map: dict[str, tuple[str, ...]] = {}
        for tag, members in _mapping(tags, "tags").items():
            if tag == STAR:
                raise CandidatesError("'*' is not a tag: it stands for every other series")
            items = [members] if isinstance(members, str) else list(members)
            names = [_name(m, f"a series of tag {tag!r}") for m in items]
            if not names:
                raise CandidatesError(f"tag {tag!r} lists no series")
            if len(set(names)) < len(names):
                twice = next(m for m in names if names.count(m) > 1)
                raise CandidatesError(f"tag {tag!r} lists {twice!r} twice", series=twice)
            tag_map[tag] = tuple(sorted(names))

        sign_map: dict[str, int] = {}
        for series, sign in _mapping(signs, "signs").items():
            if series == STAR:
                raise CandidatesError("signs are per series: '*' is not one")
            if not _integer(sign) or sign not in (-1, 0, 1):
                raise CandidatesError(
                    f"the sign of {series!r} is -1, 0 or 1, not {sign!r}", series=series
                )
            sign_map[series] = int(sign)

        fixed_terms: list[str | Trend] = []
        for f in [fixed] if isinstance(fixed, str | Trend) else list(fixed):
            term = f if isinstance(f, Trend) else _name(f, "a fixed term")
            if term in fixed_terms:
                shown = term.name if isinstance(term, Trend) else repr(term)
                raise CandidatesError(f"the fixed term {shown} is given twice")
            fixed_terms.append(term)
        fixed_series = [f for f in fixed_terms if isinstance(f, str)]

        def named_in() -> Iterable[tuple[str, str]]:
            yield from ((k, "a key of chains") for k in chains)
            yield from ((k, "a key of lags") for k in lags)
            yield from ((k, "a key of signs") for k in sign_map)
            for tag, members in tag_map.items():
                yield from ((m, f"in tag {tag!r}") for m in members)

        for series, where in [*named_in(), *((f, "a fixed term") for f in fixed_series)]:
            if series == target:
                raise CandidatesError(
                    f"the target {target!r} is among the candidates ({where}): a model does not "
                    "explain the target by its own past (design §4.2)",
                    series=target,
                )
        for series, where in named_in():
            if series in fixed_series:
                raise CandidatesError(
                    f"{series!r} is a fixed term, always in the model and never searched, so it "
                    f"cannot be {where}",
                    series=series,
                )

        set_ = object.__setattr__
        set_(self, "_target", target)
        set_(self, "_target_chain", target_chain)
        set_(self, "_chains", _frozen(chains))
        set_(self, "_lags", _frozen(lags))
        set_(self, "_tags", _frozen(tag_map))
        set_(self, "_signs", _frozen(sign_map))
        set_(self, "_fixed", tuple(fixed_terms))
        set_(self, "_holdout", _holdout(holdout))

    # --- read-only attributes

    @property
    def target(self) -> str:
        """The target series."""
        return self._target

    @property
    def target_chain(self) -> dm.Chain:
        """The target's chain."""
        return self._target_chain

    @property
    def chains(self) -> Mapping[str, tuple[dm.Chain, ...]]:
        """The chains by series, tag and ``"*"``, read-only; ``"*"`` is always there."""
        return self._chains

    @property
    def lags(self) -> Mapping[str, tuple[int, ...]]:
        """The lags by series, tag and ``"*"``, sorted, read-only; ``"*"`` is always there."""
        return self._lags

    @property
    def tags(self) -> Mapping[str, tuple[str, ...]]:
        """The series of each tag, sorted, read-only."""
        return self._tags

    @property
    def signs(self) -> Mapping[str, int]:
        """The expected sign of each series that has one, read-only."""
        return self._signs

    @property
    def fixed(self) -> tuple[str | Trend, ...]:
        """The fixed terms, in the order given: dummy series by name and trends."""
        return self._fixed

    @property
    def holdout(self) -> int | str:
        """The holdout: a number of periods, or its first period as text."""
        return self._holdout

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a declaration is frozen; {name!r} cannot be set")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"a declaration is frozen; {name!r} cannot be deleted")

    # --- as data

    def to_dict(self) -> dict[str, Any]:
        """The declaration as JSON data, which `from_dict` reads back.

        Chains are lists of `dazmodel` operation objects, as a file stores
        them (dazmodel §6); defaults are written out (``"*"`` in `chains`
        and `lags`).

        Returns
        -------
        dict
            ``target``, ``target_chain``, ``chains``, ``lags``, ``tags``,
            ``signs``, ``fixed`` and ``holdout``.
        """

        def objects(chain: dm.Chain) -> list[dict[str, Any]]:
            return [dict(o) for o in chain]

        return {
            "target": self._target,
            "target_chain": objects(self._target_chain),
            "chains": {k: [objects(c) for c in v] for k, v in self._chains.items()},
            "lags": {k: list(v) for k, v in self._lags.items()},
            "tags": {k: list(v) for k, v in self._tags.items()},
            "signs": dict(self._signs),
            "fixed": [f.to_dict() if isinstance(f, Trend) else f for f in self._fixed],
            "holdout": self._holdout,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Candidates:
        """The declaration `to_dict` gave (or JSON parsed from it).

        Parameters
        ----------
        d
            A mapping with ``target`` and any of the other keys of
            `to_dict`; a trend among ``fixed`` is ``{"type": "trend",
            "start": ...}``.

        Raises
        ------
        CandidatesError
            An unknown key, or what `Candidates` refuses.
        """
        if not isinstance(d, Mapping):
            raise CandidatesError(f"a declaration is a mapping, not {type(d).__name__}")
        unknown = [k for k in d if k not in _KEYS]
        if unknown:
            raise CandidatesError(
                f"{unknown[0]!r} is not a key of a declaration; its keys are {', '.join(_KEYS)}"
            )
        kwargs = dict(d)
        if "target" not in kwargs:
            raise CandidatesError("a declaration needs its 'target'")
        fixed = []
        for f in kwargs.pop("fixed", ()) or ():
            if isinstance(f, Mapping):
                if dict(f).keys() != {"type", "start"} or f["type"] != "trend":
                    raise CandidatesError(
                        f"a fixed term is a series name or {{'type': 'trend', 'start': ...}}, not {f!r}"
                    )
                f = trend(f["start"])
            fixed.append(f)
        return cls(kwargs.pop("target"), fixed=fixed, **kwargs)

    def _key(self) -> bytes:
        return dm.canonical(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Candidates):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        def text(mapping: Mapping[str, tuple[dm.Chain, ...]]) -> dict[str, list[str]]:
            return {k: [str(c) for c in v] for k, v in mapping.items()}

        parts = [
            f"{self._target!r}",
            f"target_chain={str(self._target_chain)!r}",
            f"chains={text(self._chains)!r}",
            f"lags={ {k: list(v) for k, v in self._lags.items()}!r}",
        ]
        if self._tags:
            parts.append(f"tags={ {k: list(v) for k, v in self._tags.items()}!r}")
        if self._signs:
            parts.append(f"signs={dict(self._signs)!r}")
        if self._fixed:
            shown = [repr(f) if isinstance(f, str) else f"trend({f.start!r})" for f in self._fixed]
            parts.append(f"fixed=[{', '.join(shown)}]")
        if self._holdout:
            parts.append(f"holdout={self._holdout!r}")
        return f"Candidates({', '.join(parts)})"

    # --- binding

    def bind(self, df: pd.DataFrame) -> BoundCandidates:
        """The declaration read on a frame: its columns and one common sample (design §5.2).

        Parameters
        ----------
        df
            A pandas DataFrame indexed by consecutive periods of frequency
            M, Q or Y (a ``PeriodIndex``), one column per series, in levels.

        Returns
        -------
        BoundCandidates
            The terms, their columns on the frame and the one common sample.

        Raises
        ------
        TypeError
            `df` is not a DataFrame.
        CandidatesError
            A frame without a period index, a period missing from it, a gap
            inside a series, a series the declaration names and the frame
            lacks, a chain outside its domain on the periods the search
            reads, a holdout that leaves no period, no period on which every
            column is present, two terms of one name (#44), or a target
            constant on the sample (#43); each names the series and the period.
        """
        from dazsubset._space import bind

        return bind(self, df)
