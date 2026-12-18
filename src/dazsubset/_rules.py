"""The rules of design §7.2: data saying which subsets a search may score.

Each rule is a small frozen object with `to_dict()`, and `rule_from_dict` reads one
back, so a search's rules are stored in ``set.search`` and rerun from the file.
Rules name series, terms and tags, not positions: they are bound to the moments of
a search by `ruleset`, which gives the `RuleSet` the engine and its steps read as
``ctx.rules``.

Two kinds:

- **Structural** rules read no data: `Require`, `Exclude`, `OnePerBase`, `AtLeast`
  and `AtMost`. The subsets they admit are the class the search covers; the default
  enumeration yields exactly those, and `RuleSet.count` counts them without
  enumerating (design §6.4, §8.1).
- **Data** rules read the moments: `MaxAbsCorr` (the partial correlation of two
  terms given the constant and the fixed terms), `MaxVIF` and the expected signs
  (the declaration's, with `Sign` overriding a series or one form of it), and
  `Custom`, a function of the batch. They reject subsets, in a fixed order that the
  attrition counts follow: `max_abs_corr`, the `custom` rules in the order given,
  the pivot test (collinear), `max_vif`, then the signs.

Signs reject; they never constrain the estimation (design §7.2).
"""

from __future__ import annotations

import importlib
import math
import numbers
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

import dazmodel as dm
import numpy as np

from dazsubset._errors import RuleError
from dazsubset._fit import ols, readonly
from dazsubset._records import Unrepresentable, qualified, source_hash, state

if TYPE_CHECKING:
    from dazsubset._moments import Moments
    from dazsubset._steps import Batch, Context

__all__ = [
    "COLLINEAR",
    "NOT_ADMITTED",
    "AtLeast",
    "AtMost",
    "Custom",
    "Exclude",
    "MaxAbsCorr",
    "MaxVIF",
    "OnePerBase",
    "Require",
    "Rule",
    "RuleSet",
    "Sign",
    "at_least",
    "at_most",
    "custom",
    "exclude",
    "max_abs_corr",
    "max_vif",
    "one_per_base",
    "require",
    "rule_from_dict",
    "ruleset",
    "sign",
]

NOT_ADMITTED = -1
"""`RuleSet.verdict`'s code for a subset the structural rules do not admit."""

COLLINEAR = -2
"""`RuleSet.verdict`'s code for a subset the pivot test refuses (design §5.3)."""


# --- checking values -----------------------------------------------------------------------


def _name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise RuleError(f"{what} is a name, a non-empty string, not {value!r}")
    return value


def _count(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise RuleError(f"{what} is a number of terms, an integer of 0 or more, not {value!r}")
    return int(value)


def _real(value: Any, what: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise RuleError(f"{what} is a number from {low:g} to {high:g}, not {value!r}")
    v = float(value)
    if not (math.isfinite(v) and low <= v <= high):
        raise RuleError(f"{what} is a number from {low:g} to {high:g}, not {value!r}")
    return v


def _chain(value: Any, what: str) -> dm.Chain | None:
    if value is None:
        return None
    try:
        if isinstance(value, str):
            return dm.parse_chain(value)
        return dm.Chain(value)
    except (dm.ValidationError, TypeError) as err:
        raise RuleError(f"{what}: {value!r} is not a chain: {err}") from None


# --- the rules -----------------------------------------------------------------------------


class Rule:
    """The base of the rules of design §7.2: data, with `to_dict()`.

    Attributes
    ----------
    rule : str
        The rule's name, as ``to_dict()["rule"]``.
    structural : bool
        True for a rule that reads no data (design §8.1): it shapes the class of
        subsets searched rather than rejecting some of them.
    """

    rule: ClassVar[str] = ""
    structural: ClassVar[bool] = False

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back."""
        raise NotImplementedError


@dataclass(frozen=True)
class Require(Rule):
    """Every model holds this series (some term of it) or this term (design §7.2).

    A required term is not chosen, so it is not counted in the size k: every model
    of size k holds it and k searched terms besides. A required series is satisfied
    by any term of it, a searched one or a required one; under `one_per_base`
    exactly one term of it enters.

    Parameters
    ----------
    name : str
        A candidate series, or a term in `dazmodel`'s equation form.

    Raises
    ------
    RuleError
        A name that is not a non-empty string.
    """

    name: str
    rule: ClassVar[str] = "require"
    structural: ClassVar[bool] = True

    def __post_init__(self) -> None:
        _name(self.name, "require's series or term")

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back."""
        return {"rule": "require", "name": self.name}


@dataclass(frozen=True)
class Exclude(Rule):
    """No model holds this series (any term of it) or this term (design §7.2).

    Parameters
    ----------
    name : str
        A candidate series, or a term in `dazmodel`'s equation form.

    Raises
    ------
    RuleError
        A name that is not a non-empty string.
    """

    name: str
    rule: ClassVar[str] = "exclude"
    structural: ClassVar[bool] = True

    def __post_init__(self) -> None:
        _name(self.name, "exclude's series or term")

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back."""
        return {"rule": "exclude", "name": self.name}


@dataclass(frozen=True)
class OnePerBase(Rule):
    """At most one term of each series in a model (design §6.4, §7.2)."""

    rule: ClassVar[str] = "one_per_base"
    structural: ClassVar[bool] = True

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back."""
        return {"rule": "one_per_base"}


@dataclass(frozen=True)
class _Quota(Rule):
    """At least or at most `value` terms of the series of a tag, or of a list of series."""

    value: int
    tag: str | None = None
    of: tuple[str, ...] | None = None
    structural: ClassVar[bool] = True

    def __post_init__(self) -> None:
        what = f"{self.rule}'s"
        object.__setattr__(self, "value", _count(self.value, f"{what} value"))
        if (self.tag is None) == (self.of is None):
            raise RuleError(
                f"{self.rule} counts the terms of a tag= or of of=[series], one of them"
            )
        if self.tag is not None:
            _name(self.tag, f"{what} tag")
        else:
            if isinstance(self.of, str) or not isinstance(self.of, Iterable):
                raise RuleError(f"{what} of= is a list of series, not {self.of!r}")
            names = [_name(s, f"a series in {what} of=") for s in self.of]
            if not names:
                raise RuleError(f"{what} of= lists no series")
            if len(set(names)) != len(names):
                raise RuleError(f"{what} of= lists a series twice: {names!r}")
            object.__setattr__(self, "of", tuple(sorted(names)))

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back."""
        out: dict[str, Any] = {"rule": self.rule, "value": self.value}
        if self.tag is not None:
            out["tag"] = self.tag
        else:
            out["of"] = list(self.of or ())
        return out


@dataclass(frozen=True)
class AtLeast(_Quota):
    """At least `value` terms of the tag's series, or of the series listed (design §7.2).

    Parameters
    ----------
    value : int
        A number of terms, 0 or more. Required terms count.
    tag, of : str or tuple of str
        One of them: a tag of the declaration, or the series counted, sorted.

    Raises
    ------
    RuleError
        A value that is not an integer of 0 or more; both or neither of `tag` and
        `of`; an `of` that is not a list of series, lists none or lists one twice.
    """

    rule: ClassVar[str] = "at_least"


@dataclass(frozen=True)
class AtMost(_Quota):
    """At most `value` terms of the tag's series, or of the series listed (design §7.2).

    Parameters
    ----------
    value : int
        A number of terms, 0 or more. Required terms count.
    tag, of : str or tuple of str
        One of them: a tag of the declaration, or the series counted, sorted.

    Raises
    ------
    RuleError
        A value that is not an integer of 0 or more; both or neither of `tag` and
        `of`; an `of` that is not a list of series, lists none or lists one twice.
    """

    rule: ClassVar[str] = "at_most"


@dataclass(frozen=True)
class MaxAbsCorr(Rule):
    """No two terms of a model whose partial correlation exceeds `value` in absolute value.

    The correlation of two candidates given the constant and the fixed terms,
    ``G_ij / √(G_ii G_jj)`` on the search sample (design §5.3), recorded as
    ``"given": "fixed"``. A correlation equal to `value` passes.

    Parameters
    ----------
    value : float
        From 0 to 1.

    Raises
    ------
    RuleError
        A value that is not a number from 0 to 1.
    """

    value: float
    rule: ClassVar[str] = "max_abs_corr"

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _real(self.value, "max_abs_corr's value", 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back."""
        return {"rule": "max_abs_corr", "value": self.value, "given": "fixed"}


@dataclass(frozen=True)
class MaxVIF(Rule):
    """No term of a model whose variance inflation factor exceeds `value` (design §5.3).

    A term's VIF is ``1 / (1 - R²)`` of it on the constant, the fixed terms and the
    model's other terms, ``n (G_SS⁻¹)_jj``; a VIF equal to `value` passes. The VIF of
    a model's only term, with no fixed terms, is exactly 1 (D43), so ``max_vif(1)``
    admits every one-term model the pivot test does.

    Parameters
    ----------
    value : float
        1 or more, finite.

    Raises
    ------
    RuleError
        A value that is not a finite number of 1 or more.
    """

    value: float
    rule: ClassVar[str] = "max_vif"

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _real(self.value, "max_vif's value", 1.0, math.inf))

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back."""
        return {"rule": "max_vif", "value": self.value}


@dataclass(frozen=True)
class Sign(Rule):
    """The expected sign of a series, or of one form of it (design §7.1).

    It overrides the declaration's sign: for every term of the series when `chain`
    is None, for the terms through that chain otherwise (an error-correction term
    may expect the opposite sign). A chain's override wins over the series'.

    Parameters
    ----------
    series : str
        A candidate series.
    sign : int
        -1, 0 (no expectation) or 1.
    chain : dazmodel.Chain or None
        None for every form of the series, or the chain whose terms it holds for.

    Raises
    ------
    RuleError
        A series that is not a name, a sign other than -1, 0 or 1, or a chain
        `dazmodel` does not read.
    """

    series: str
    sign: int
    chain: dm.Chain | None = None
    rule: ClassVar[str] = "sign"

    def __post_init__(self) -> None:
        _name(self.series, "sign's series")
        s = self.sign
        if isinstance(s, bool) or not isinstance(s, numbers.Integral) or s not in (-1, 0, 1):
            raise RuleError(
                f"the sign of {self.series!r} is -1, 0 or 1, not {s!r}", series=self.series
            )
        object.__setattr__(self, "sign", int(s))
        object.__setattr__(self, "chain", _chain(self.chain, f"sign's chain for {self.series!r}"))

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back."""
        chain = None if self.chain is None else [dict(o) for o in self.chain]
        return {"rule": "sign", "series": self.series, "sign": self.sign, "chain": chain}


@dataclass(frozen=True)
class Custom(Rule):
    """A rule as a function: ``fn(batch, ctx)`` returns a boolean mask, True to keep.

    It runs in the NumPy engine only (design §6.3), and the search it is in is not
    replayable from the file alone: the record holds the function's
    ``module:qualname`` and the SHA-256 of its source.

    Parameters
    ----------
    fn : callable
        ``fn(batch, ctx)``, given a `ds.steps.Batch` and its `ds.steps.Context`.

    Raises
    ------
    RuleError
        A `fn` that is not callable.
    """

    fn: Any
    rule: ClassVar[str] = "custom"

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise RuleError(f"ds.custom takes a function of (batch, ctx), not {self.fn!r}")

    @property
    def name(self) -> str:
        """``module:qualname`` of the function."""
        return qualified(self.fn)[0]

    def to_dict(self) -> dict[str, Any]:
        """The rule as JSON data, which `rule_from_dict` reads back.

        Raises
        ------
        RuleError
            A function bound to a value that is not JSON data (D38).
        """
        name, target = qualified(self.fn)
        out = {"rule": "custom", "custom": name, "sha256": source_hash(target)}
        try:
            bound = state(self.fn)
        except Unrepresentable as err:
            raise RuleError(f"the custom rule's record is not JSON data: {err}") from None
        if bound is not None:
            out["state"] = bound  # what it is bound to (#47)
        return out


# --- constructors --------------------------------------------------------------------------


def require(name: str) -> Require:
    """Every model holds this series or this term (design §7.2).

    Parameters
    ----------
    name
        A series (some term of it enters every model; exactly one under
        `one_per_base`) or a term in `dazmodel`'s equation form
        (``diff(unemployment, lag=1)[t]``), which enters every model and is not
        counted in k.

    Raises
    ------
    RuleError
        A name that is not a non-empty string.
    """
    return Require(name)


def exclude(name: str) -> Exclude:
    """No model holds this series (any term of it) or this term (design §7.2).

    Parameters
    ----------
    name
        A candidate series, or a term in `dazmodel`'s equation form
        (``growth(hpi, lag=4)[t-2]``).

    Raises
    ------
    RuleError
        A name that is not a non-empty string.
    """
    return Exclude(name)


def one_per_base() -> OnePerBase:
    """At most one term of each series in a model (design §6.4, §7.2)."""
    return OnePerBase()


def at_least(value: int, *, tag: str | None = None, of: Iterable[str] | None = None) -> AtLeast:
    """At least `value` terms of the series of a tag, or of the series listed (design §7.2).

    Parameters
    ----------
    value
        A number of terms, 0 or more. Required terms count.
    tag, of
        One of them: a tag of the declaration, or a list of series.

    Raises
    ------
    RuleError
        A value that is not an integer of 0 or more; both or neither of `tag` and
        `of`; an `of` that is not a list of series, lists none or lists one twice.
    """
    return AtLeast(value, tag=tag, of=None if of is None else _listed(of))


def at_most(value: int, *, tag: str | None = None, of: Iterable[str] | None = None) -> AtMost:
    """At most `value` terms of the series of a tag, or of the series listed (design §7.2).

    ``at_most(1, of=["gdp", "gdi"])`` excludes the pair. Required terms count.

    Parameters
    ----------
    value
        A number of terms, 0 or more. Required terms count.
    tag, of
        One of them: a tag of the declaration, or a list of series.

    Raises
    ------
    RuleError
        A value that is not an integer of 0 or more; both or neither of `tag` and
        `of`; an `of` that is not a list of series, lists none or lists one twice.
    """
    return AtMost(value, tag=tag, of=None if of is None else _listed(of))


def _listed(of: Any) -> Any:
    if isinstance(of, str) or not isinstance(of, Iterable):
        return of  # refused by the rule, with its name
    return tuple(of)


def max_abs_corr(value: float) -> MaxAbsCorr:
    """No two terms whose absolute partial correlation, given the fixed terms, exceeds `value`.

    Parameters
    ----------
    value
        From 0 to 1; a correlation of exactly `value` passes (design §5.3, §7.2).

    Raises
    ------
    RuleError
        A value that is not a number from 0 to 1.
    """
    return MaxAbsCorr(value)


def max_vif(value: float) -> MaxVIF:
    """No term whose variance inflation factor exceeds `value` (design §5.3, §7.2).

    Parameters
    ----------
    value
        1 or more, finite; a VIF of exactly `value` passes.

    Raises
    ------
    RuleError
        A value that is not a finite number of 1 or more.
    """
    return MaxVIF(value)


def sign(series: str, value: int, *, chain: str | dm.Chain | Iterable[Any] | None = None) -> Sign:
    """The expected sign of a series' coefficients, or of one form of it (design §7.1).

    Parameters
    ----------
    series
        A candidate series.
    value
        -1, 0 (no expectation) or 1: the rule's ``sign``. A model is rejected when
        a term with a sign has ``estimate * sign <= 0``.
    chain
        None for every form of the series; otherwise a chain (text form,
        `dm.Chain` or operation objects), and the sign holds for the terms
        through it, overriding the series' sign.

    Raises
    ------
    RuleError
        A series that is not a name, a sign other than -1, 0 or 1, or a chain
        `dazmodel` does not read.
    """
    return Sign(series, value, chain=chain)


def custom(fn: Callable[[Batch, Context], np.ndarray]) -> Custom:
    """A rule as a function ``fn(batch, ctx)`` giving a boolean mask (design §6.3, §7.2).

    Parameters
    ----------
    fn
        A function of a `ds.steps.Batch` and its `ds.steps.Context` returning one
        boolean per row of ``batch.idx``, True to keep it. The search it is in runs
        in the NumPy engine only and is not replayable from the file alone.

    Raises
    ------
    RuleError
        A `fn` that is not callable.
    """
    return Custom(fn)


# --- reading rules back --------------------------------------------------------------------

_KEYS: dict[str, tuple[set[str], set[str]]] = {
    # rule: (required keys, optional keys)
    "require": ({"name"}, set()),
    "exclude": ({"name"}, set()),
    "one_per_base": (set(), set()),
    "at_least": ({"value"}, {"tag", "of"}),
    "at_most": ({"value"}, {"tag", "of"}),
    "max_abs_corr": ({"value", "given"}, set()),
    "max_vif": ({"value"}, set()),
    "sign": ({"series", "sign"}, {"chain"}),
    "custom": ({"custom", "sha256"}, {"state"}),
}


def rule_from_dict(d: Mapping[str, Any]) -> Rule:
    """The rule `to_dict` gave, or JSON parsed from it (design §7.2).

    A ``custom`` rule is rebuilt by importing its ``module:qualname``; the SHA-256
    of the source found must equal the one recorded. Reading a file's rules can
    therefore import a module the file names, as the planned ``ds.replay`` (0.2,
    design §4.1, §10.3) will when it reruns a search from its file.

    Parameters
    ----------
    d
        A rule's `to_dict()`, or the JSON parsed from it.

    Returns
    -------
    Rule
        The rule of that record: ``rule_from_dict(r.to_dict()) == r`` for a rule
        that is not custom; a custom rule's function is the one imported.

    Raises
    ------
    RuleError
        A mapping that is not a rule's, an unknown or missing key, a value the
        rule refuses, or a custom rule whose function does not import or whose
        source changed.
    """
    if not isinstance(d, Mapping) or not isinstance(d.get("rule"), str):
        raise RuleError(f"a rule is a mapping with a 'rule' name, not {d!r}")
    kind = d["rule"]
    if kind not in _KEYS:
        raise RuleError(f"{kind!r} is not a rule; the rules are {sorted(_KEYS)}")
    need, may = _KEYS[kind]
    keys = set(d) - {"rule"}
    if need - keys:
        raise RuleError(f"the {kind} rule lacks {sorted(need - keys)}: {dict(d)!r}")
    if keys - need - may:
        raise RuleError(f"the {kind} rule has unknown keys {sorted(keys - need - may)}")
    if kind == "require":
        return Require(d["name"])
    if kind == "exclude":
        return Exclude(d["name"])
    if kind == "one_per_base":
        return OnePerBase()
    if kind in ("at_least", "at_most"):
        cls = AtLeast if kind == "at_least" else AtMost
        return cls(d["value"], tag=d.get("tag"), of=_listed(d["of"]) if "of" in d else None)
    if kind == "max_abs_corr":
        if d["given"] != "fixed":
            raise RuleError(
                f"max_abs_corr reads the correlation given the fixed terms ('given': 'fixed'), "
                f"not {d['given']!r}"
            )
        return MaxAbsCorr(d["value"])
    if kind == "max_vif":
        return MaxVIF(d["value"])
    if kind == "sign":
        return Sign(d["series"], d["sign"], chain=d.get("chain"))
    return Custom(_imported(d["custom"], d["sha256"], d.get("state")))


def _imported(name: Any, sha256: Any, bound: Any = None) -> Any:
    """The function a custom rule's record names, if it imports with the same source."""
    if not isinstance(name, str) or name.count(":") != 1:
        raise RuleError(f"a custom rule names its function as 'module:qualname', not {name!r}")
    module, qualname = name.split(":")
    if "<" in qualname:
        raise RuleError(
            f"the custom rule {name} is not importable (a lambda or a local function), so it "
            "cannot be rebuilt from the file alone"
        )
    try:
        obj: Any = importlib.import_module(module)
        for part in qualname.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as err:
        raise RuleError(f"the custom rule {name} does not import here: {err}") from None
    if sha256 is not None and source_hash(qualified(obj)[1]) != sha256:
        raise RuleError(
            f"the custom rule {name} imports, but its source is not the one recorded "
            "(its SHA-256 differs)"
        )
    if bound is not None and state(obj) != bound:
        raise RuleError(
            f"the custom rule {name} was bound to values (functools.partial arguments, "
            "captured variables or defaults) that the function it imports does not hold, so "
            "it cannot be rebuilt from the file alone"
        )
    return obj


# --- rules bound to a search ---------------------------------------------------------------


@dataclass(frozen=True)
class _Bound:
    """One quota bound to the terms: who counts, how many required terms do, its bounds."""

    rule: _Quota
    member: np.ndarray  # (p,) bool: the terms it counts
    base: np.ndarray  # (series,) bool: the series it counts
    required: int  # required terms it counts
    lo: int
    hi: float


class RuleSet:
    """Rules bound to the moments of a search: what the engine and its steps read as ``ctx.rules``.

    Built by `ruleset`; read-only.

    Parameters
    ----------
    **fields
        The bound rules, as `ruleset` computes them.

    Attributes
    ----------
    rules : tuple of Rule
        The rules as given.
    required : tuple of int
        The positions of the required terms, ascending: in every model, not in k.
    excluded : numpy.ndarray of bool
        Shape (p,): the terms no model holds.
    searchable : numpy.ndarray of bool
        Shape (p,): the terms the enumeration chooses from: neither excluded nor
        required, nor, under `one_per_base`, of a series with a required term.
    one_per_base : bool
    sign : numpy.ndarray of int
        Shape (p,): each term's expected sign, the declaration's with `Sign` rules
        applied; 0 for none and for an excluded term. ``ctx.sign`` is this array.
    labels : tuple of str
        The data rules, in the order they reject: the keys of the attrition counts.
    """

    def __init__(self, **fields: Any):
        for k, v in fields.items():
            object.__setattr__(self, k, v)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a RuleSet is read-only")

    rules: tuple[Rule, ...]
    required: tuple[int, ...]
    excluded: np.ndarray
    searchable: np.ndarray
    one_per_base: bool
    sign: np.ndarray
    labels: tuple[str, ...]

    def __repr__(self) -> str:
        return f"<RuleSet of {len(self.rules)} rules, required {list(self.required)}>"

    @property
    def custom(self) -> tuple[Custom, ...]:
        """The `Custom` rules, in the order given."""
        return self._custom

    @property
    def replayable(self) -> bool:
        """False when a rule is custom: a rerun needs its code (design §7.2)."""
        return not self._custom

    def to_dict(self) -> list[dict[str, Any]]:
        """The rules as ``set.search`` records them, in the order given."""
        return [r.to_dict() for r in self.rules]

    # --- structural ----------------------------------------------------------------------

    def admits(self, idx: np.ndarray) -> np.ndarray:
        """Whether the structural rules admit each row of `idx` (models, required terms in).

        Parameters
        ----------
        idx : numpy.ndarray of int
            Shape (B, k): term positions, one model a row, required terms included.

        Returns
        -------
        numpy.ndarray of bool
            Shape (B,).
        """
        idx = np.asarray(idx)
        ok = np.ones(len(idx), dtype=bool)
        if not len(idx):
            return ok
        if self.excluded.any():
            ok &= ~self.excluded[idx].any(axis=1)
        for j in self.required:
            ok &= (idx == j).any(axis=1)
        base = self._base[idx]
        if self.one_per_base and idx.shape[1] > 1:
            b = np.sort(base, axis=1)
            ok &= ~(b[:, 1:] == b[:, :-1]).any(axis=1)
        for s in self._series_required:
            ok &= (base == s).any(axis=1)
        for q in self._quotas:
            n = q.member[idx].sum(axis=1)
            ok &= (n >= q.lo) & (n <= q.hi)
        return ok

    def count(self, k: int) -> int:
        """The number of models of k searched terms the structural rules admit, exactly.

        From the series' sizes alone, never enumerating: a count over series of how
        many terms each contributes, tracking the size, each quota's count (capped
        where it no longer matters) and which required series are met. It is τ_k of
        EBIC (design §8.1), so it is counted once per size and remembered.

        Parameters
        ----------
        k : int
            The searched terms, required ones not counted.
        """
        memo = self.__dict__.setdefault("_counted", {})
        if k not in memo:
            memo[k] = self._count(k)
        return memo[k]

    def _count(self, k: int) -> int:
        quotas = self._quotas
        caps = [q.lo if math.isinf(q.hi) else int(q.hi) + 1 for q in quotas]
        sizes = np.bincount(self._base[self.searchable], minlength=self._m).tolist()
        need = [s for s in self._series_required if not self._met[s]]
        start = (0, tuple(min(q.required, c) for q, c in zip(quotas, caps, strict=True)), 0)
        ways: dict[tuple[int, tuple[int, ...], int], int] = {start: 1}
        most = 1 if self.one_per_base else k
        for b, v in enumerate(sizes):
            if not v:
                continue
            inq = [bool(q.base[b]) for q in quotas]
            bit = 1 << need.index(b) if b in need else 0
            nxt: dict[tuple[int, tuple[int, ...], int], int] = {}
            for (t, counts, met), w in ways.items():
                for c in range(min(v, k - t, most) + 1):
                    cnt = tuple(
                        min(n + c, cap) if member else n
                        for n, cap, member in zip(counts, caps, inq, strict=True)
                    )
                    key = (t + c, cnt, met | bit if c else met)
                    nxt[key] = nxt.get(key, 0) + w * math.comb(v, c)
            ways = nxt
        full = (1 << len(need)) - 1
        total = 0
        for (t, counts, met), w in ways.items():
            if t != k or met != full:
                continue
            if all(q.lo <= n <= q.hi for q, n in zip(quotas, counts, strict=True)):
                total += w
        return total

    def families(self, bases: np.ndarray, families: np.ndarray, comp: Sequence[int]) -> np.ndarray:
        """Which families the structural rules admit: `families` (F, r) index `bases`.

        A family is a set of series, each giving the number of terms `comp` says; the
        quotas and required series depend on nothing else (design §6.4).

        Parameters
        ----------
        bases : numpy.ndarray of int
            The series' positions the families choose from.
        families : numpy.ndarray of int
            Shape (F, r): each family's series, as positions in `bases`.
        comp : sequence of int
            The number of terms each of a family's r series gives.
        """
        ok = np.ones(len(families), dtype=bool)
        series = bases[families]
        for q in self._quotas:
            n = q.required + (np.asarray(comp) * q.base[series]).sum(axis=1)
            ok &= (n >= q.lo) & (n <= q.hi)
        for s in self._series_required:
            if not self._met[s]:
                ok &= (series == s).any(axis=1)
        return ok

    # --- the verdict ---------------------------------------------------------------------

    def verdict(self, batch: Batch, ctx: Context) -> np.ndarray:
        """The first rule each row fails: 0 for none, else a code (design §10.3).

        `NOT_ADMITTED` for a row the structural rules do not admit; ``i + 1`` for one
        the i-th of `labels` rejects; `COLLINEAR` for one the pivot test refuses,
        found here when a rule that reads the fit (``max_vif``, the signs) needs it,
        and otherwise left to the fit step.

        Parameters
        ----------
        batch : ds.steps.Batch
            The rows to judge, required terms included.
        ctx : ds.steps.Context
            The size's context, which a custom rule is also given.

        Raises
        ------
        TypeError
            A custom rule that gives anything but a boolean mask of one value per row.
        """
        idx = batch.idx
        codes = np.zeros(len(idx), dtype=np.int64)
        if not len(idx):
            return codes
        codes[~self.admits(idx)] = NOT_ADMITTED
        live = np.flatnonzero(codes == 0)
        if self._corr is not None and idx.shape[1] > 1 and len(live):
            rows = idx[live]
            worst = np.zeros(len(rows))
            for a in range(rows.shape[1]):
                for b in range(a + 1, rows.shape[1]):
                    worst = np.maximum(worst, self._corr[rows[:, a], rows[:, b]])
            bad = worst > self._max_abs_corr
            codes[live[bad]] = self.labels.index("max_abs_corr") + 1
            live = live[~bad]
        for i, rule in enumerate(self._custom):
            if not len(live):
                break
            sub = replace(batch, idx=readonly(idx[live]), mask=None)
            mask = np.asarray(rule.fn(sub, ctx))
            if mask.shape != (len(live),) or mask.dtype != bool:
                raise TypeError(
                    f"the custom rule {rule.name} gives a boolean mask of shape "
                    f"{(len(live),)}, not {mask.dtype} of shape {mask.shape}"
                )
            codes[live[~mask]] = self._custom_codes[i]
            live = live[mask]
        if self._fit and len(live):
            mom = self._moments
            rows = idx[live]
            std = ols(mom.G, mom.c, mom.s, mom.n, rows, mom.tol, ginv=self._max_vif is not None)
            codes[live[~std.ok]] = COLLINEAR
            keep = std.ok.copy()
            if self._max_vif is not None:
                vif = mom.n * np.diagonal(std.ginv, axis1=1, axis2=2)
                if rows.shape[1] == 1 and mom.f == 0:
                    # One term on the constant alone: 1 exactly, which n / G_jj gives
                    # only to rounding (#55, D43).
                    vif = np.ones_like(vif)
                bad = keep & ~(vif <= self._max_vif).all(axis=1)
                codes[live[bad]] = self.labels.index("max_vif") + 1
                keep &= ~bad
            if "signs" in self.labels:
                s = self.sign[rows]
                wrong = ((s != 0) & ~(std.beta * s > 0)).any(axis=1)
                bad = keep & wrong
                codes[live[bad]] = self.labels.index("signs") + 1
        return codes


_STRUCTURAL_ORDER = (Exclude, Require, OnePerBase, AtLeast, AtMost)


def first_structural(rules: RuleSet, row: Sequence[int]) -> tuple[Rule, str] | None:
    """The first structural rule that rejects a model, and why; None when they admit it.

    `row` holds the model's terms, required ones included, as positions. The rules
    are tried in a fixed order, not the order given, as the data rules are (design
    §7.2, D29): `exclude`, `require`, `one_per_base`, `at_least`, `at_most`, each
    kind in the order given. `res.explain` names the rule (design §10.3).
    """
    terms = rules._moments.terms
    held = sorted({int(j) for j in row})
    series = [terms[j].series for j in held]
    for cls in _STRUCTURAL_ORDER:
        for r in rules.rules:
            if type(r) is not cls:
                continue
            if isinstance(r, Exclude):
                hit = [terms[j].name for j in held if r.name in (terms[j].series, terms[j].name)]
                if hit:
                    return (
                        r,
                        f"it holds {hit[0]}, which exclude({r.name!r}) keeps out of every model",
                    )
            elif isinstance(r, Require):
                if not any(r.name in (terms[j].series, terms[j].name) for j in held):
                    what = "a term of" if r.name in {t.series for t in terms} else "the term"
                    return r, f"it lacks {what} {r.name}, which require({r.name!r}) asks for"
            elif isinstance(r, OnePerBase):
                twice = next((s for s in series if series.count(s) > 1), None)
                if twice is not None:
                    return r, f"it holds two terms of {twice!r}, and one_per_base() allows one"
            else:
                bound = next(q for q in rules._quotas if q.rule is r)
                n = int(bound.member[held].sum()) if held else 0
                over = isinstance(r, AtMost)
                if (n > r.value) if over else (n < r.value):
                    what = f"tag={r.tag!r}" if r.tag is not None else f"of={list(r.of or ())!r}"
                    side = "more" if over else "fewer"
                    return r, (
                        f"it holds {n} terms {r.rule}({r.value}, {what}) counts, {side} than "
                        f"{r.value}"
                    )
    return None


def _rules(rules: Any) -> tuple[Rule, ...]:
    if rules is None:
        return ()
    if isinstance(rules, Rule):
        return (rules,)
    if isinstance(rules, str | Mapping) or not isinstance(rules, Iterable):
        raise RuleError(f"rules is a list of rules (ds.require(...), ...), not {rules!r}")
    out = tuple(rules)
    for r in out:
        if not isinstance(r, Rule):
            raise RuleError(
                f"{r!r} is not a rule: build one with ds.require, ds.exclude, ds.one_per_base, "
                "ds.at_least, ds.at_most, ds.max_abs_corr, ds.max_vif, ds.sign or ds.custom, "
                "or read one with ds.rule_from_dict"
            )
    seen: set[Rule] = set()
    for r in out:
        if r in seen:
            raise RuleError(f"the rule {r.to_dict()} is given twice")
        seen.add(r)
    for cls in (MaxAbsCorr, MaxVIF):
        same = [r for r in out if isinstance(r, cls)]
        if len(same) > 1:
            raise RuleError(f"{cls.rule} is declared once, not {len(same)} times")
    return out


def ruleset(rules: Sequence[Rule] | None, mom: Moments, sizes: Sequence[int] = ()) -> RuleSet:
    """Bind rules to the moments of a search, for sizes `sizes` (design §7.2).

    Names are resolved here: a rule's name is a candidate series or a term's name,
    a quota's tag is a tag of the declaration and its series are candidates. The
    declaration's signs are applied with the `Sign` rules over them.

    Parameters
    ----------
    rules : list of Rule or None
        The rules, as `ds.search` takes them.
    mom : Moments
        The search's moments, whose terms the names resolve to.
    sizes : sequence of int, optional
        The sizes searched: a signed series is refused when it may enter a model
        of the largest of them twice. Empty for any size up to p.

    Returns
    -------
    RuleSet
        The rules bound to the terms of `mom`, as a search's steps read them
        (``ctx.rules``).

    Raises
    ------
    RuleError
        A name, tag or chain the candidates lack, a name that is both a series and a
        term, rules that contradict each other (a required term excluded, two
        required terms of one series under `one_per_base`), or a sign on a series
        that may enter a model more than once (design §7.2): one with two or more
        terms in the search where neither `one_per_base` nor an ``at_most`` of 1
        holds it to one.
    """
    given = _rules(rules)
    terms = mom.terms
    p = len(terms)
    series = [t.series for t in terms]
    names = sorted(set(series))
    base = np.array([names.index(s) for s in series], dtype=np.intp).reshape(p)
    by_name = {t.name: j for j, t in enumerate(terms)}
    of_series = {s: [j for j in range(p) if series[j] == s] for s in names}
    declared = mom.bound.candidates

    def lookup(name: str, rule: Rule) -> tuple[str, Any]:
        is_series, is_term = name in of_series, name in by_name
        if is_series and is_term:
            raise RuleError(
                f"{rule.rule}: {name!r} is both a series and a term's name", series=name
            )
        if is_series:
            return "series", name
        if is_term:
            return "term", by_name[name]
        raise RuleError(
            f"{rule.rule}: {name!r} is neither a candidate series nor a candidate term "
            f"(series: {names})",
            series=name,
        )

    one = any(isinstance(r, OnePerBase) for r in given)
    excluded = np.zeros(p, dtype=bool)
    for r in given:
        if isinstance(r, Exclude):
            kind, what = lookup(r.name, r)
            excluded[of_series[what] if kind == "series" else [what]] = True

    required: list[int] = []
    series_required: list[int] = []
    for r in given:
        if not isinstance(r, Require):
            continue
        kind, what = lookup(r.name, r)
        if kind == "term":
            if excluded[what]:
                raise RuleError(f"the term {r.name!r} is both required and excluded", series=r.name)
            required.append(what)
        else:
            if excluded[of_series[what]].all():
                raise RuleError(
                    f"the series {what!r} is required, but every term of it is excluded",
                    series=what,
                )
            series_required.append(names.index(what))
    required.sort()
    if one:
        held = [series[j] for j in required]
        for s in held:
            if held.count(s) > 1:
                raise RuleError(
                    f"two required terms of {s!r} cannot both enter under one_per_base", series=s
                )
    has_required = np.zeros(len(names), dtype=bool)
    has_required[base[required]] = True
    searchable = ~excluded
    searchable[required] = False
    if one:
        searchable &= ~has_required[base]

    quotas: list[_Bound] = []
    for r in given:
        if not isinstance(r, _Quota):
            continue
        if r.tag is not None:
            if r.tag not in declared.tags:
                raise RuleError(
                    f"{r.rule}: {r.tag!r} is not a tag of the declaration "
                    f"(tags: {sorted(declared.tags)})",
                    series=r.tag,
                )
            members = set(declared.tags[r.tag])
        else:
            for s in r.of or ():
                if s not in of_series:
                    raise RuleError(
                        f"{r.rule}: {s!r} in of= is not a candidate series (series: {names})",
                        series=s,
                    )
            members = set(r.of or ())
        member_base = np.array([s in members for s in names], dtype=bool).reshape(len(names))
        member = member_base[base] if p else np.zeros(0, dtype=bool)
        lo, hi = (r.value, math.inf) if isinstance(r, AtLeast) else (0, r.value)
        quotas.append(
            _Bound(r, readonly(member), readonly(member_base), int(member[required].sum()), lo, hi)
        )

    sign = np.array([t.sign for t in terms], dtype=np.int8).reshape(p)
    overrides: dict[tuple[str, dm.Chain | None], Sign] = {}
    for r in given:
        if not isinstance(r, Sign):
            continue
        if r.series not in of_series:
            raise RuleError(
                f"sign: {r.series!r} is not a candidate series (series: {names})", series=r.series
            )
        if r.chain is not None and not any(terms[j].chain == r.chain for j in of_series[r.series]):
            raise RuleError(
                f"sign: no term of {r.series!r} is through the chain {str(r.chain)!r}",
                series=r.series,
            )
        key = (r.series, r.chain)
        if key in overrides:
            raise RuleError(
                f"sign: the sign of {r.series!r}"
                + ("" if r.chain is None else f" through {str(r.chain)!r}")
                + " is given twice",
                series=r.series,
            )
        overrides[key] = r
    for (s, chain), r in sorted(overrides.items(), key=lambda kv: kv[0][1] is not None):
        for j in of_series[s]:
            if chain is None or terms[j].chain == chain:
                sign[j] = r.sign
    sign[excluded] = 0

    top = max(sizes) if len(sizes) else p
    for s in names:
        js = of_series[s]
        if not any(sign[j] for j in js):
            continue
        n_req = sum(1 for j in required if series[j] == s)
        n_search = int(searchable[js].sum())
        most = n_req + min(n_search, top)
        if one:
            most = min(most, 1)
        for q in quotas:
            if isinstance(q.rule, AtMost) and q.base[names.index(s)]:
                most = min(most, q.rule.value)
        if most >= 2:
            raise RuleError(
                f"the series {s!r} has an expected sign but may enter a model more than once "
                f"({n_req + n_search} terms); the coefficients of its terms then routinely "
                "alternate, and theory constrains their sum (design §7.2): declare "
                "ds.one_per_base(), or exclude its other terms",
                series=s,
            )

    corr = None
    max_corr = None
    custom_rules = tuple(r for r in given if isinstance(r, Custom))
    labels: list[str] = []
    for r in given:
        if isinstance(r, MaxAbsCorr):
            max_corr = r.value
            labels.append("max_abs_corr")
            corr = _partial_corr(mom)
    custom_codes = []
    seen_names: dict[str, int] = {}
    for r in custom_rules:
        key = f"custom:{r.name}"
        seen_names[key] = seen_names.get(key, 0) + 1
        if seen_names[key] > 1:
            key = f"{key}#{seen_names[key]}"
        labels.append(key)
        custom_codes.append(len(labels))
    vif = next((r.value for r in given if isinstance(r, MaxVIF)), None)
    if vif is not None:
        labels.append("max_vif")
    reachable = ~excluded
    if (sign[reachable] != 0).any():
        labels.append("signs")

    return RuleSet(
        rules=given,
        required=tuple(int(j) for j in required),
        excluded=readonly(excluded),
        searchable=readonly(searchable),
        one_per_base=one,
        sign=readonly(sign),
        labels=tuple(labels),
        _moments=mom,
        _base=readonly(base),
        _m=len(names),
        _met=readonly(has_required),
        _series_required=tuple(sorted(set(series_required))),
        _quotas=tuple(quotas),
        _corr=None if corr is None else readonly(corr),
        _max_abs_corr=max_corr,
        _max_vif=vif,
        _custom=custom_rules,
        _custom_codes=tuple(custom_codes),
        _fit=vif is not None or "signs" in labels,
    )


def _partial_corr(moments: Moments) -> np.ndarray:
    """|G_ij| / √(G_ii G_jj): the absolute correlations given the constant and fixed terms.

    A term whose own pivot ``G_ii / n`` is below the tolerance has no entry (0): the
    pivot test refuses every model that holds it (design §5.3).
    """
    G = np.asarray(moments.G, dtype=float)
    d = np.diagonal(G).copy()
    has = d / moments.n >= moments.tol
    root = np.sqrt(np.where(has, d, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.abs(G) / np.outer(root, root)
    R = np.minimum(R, 1.0)  # a correlation is at most 1; rounding may say otherwise
    R[~has, :] = 0.0
    R[:, ~has] = 0.0
    np.fill_diagonal(R, 0.0)
    return R
