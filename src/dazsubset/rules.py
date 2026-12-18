"""The rules of design §7.2 as classes, and the rules bound to a search.

The constructors are at the top level: `ds.require`, `ds.exclude`,
`ds.one_per_base`, `ds.at_least`, `ds.at_most`, `ds.max_abs_corr`, `ds.max_vif`,
`ds.sign` and `ds.custom`; `ds.rule_from_dict` reads one back from its
`to_dict()`. Each builds one of the classes here, all subclasses of `Rule`.

`RuleSet` is what a search's steps read as ``ctx.rules``: the rules bound to its
terms by `ruleset`, with `admits` (the structural rules), `count` (the subsets they
admit, without enumerating) and `verdict` (the first rule each subset fails).
"""

from __future__ import annotations

from dazsubset._rules import (
    COLLINEAR,
    NOT_ADMITTED,
    AtLeast,
    AtMost,
    Custom,
    Exclude,
    MaxAbsCorr,
    MaxVIF,
    OnePerBase,
    Require,
    Rule,
    RuleSet,
    Sign,
    ruleset,
)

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
    "ruleset",
]
