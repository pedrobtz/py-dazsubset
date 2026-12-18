"""dazsubset: constrained subset regression search for time series."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from dazsubset import engine, rules, steps
from dazsubset._candidates import Candidates, Trend, trend
from dazsubset._errors import CandidatesError, RefitError, RuleError
from dazsubset._fit import BatchFit, SubsetFit
from dazsubset._moments import Moments, moments
from dazsubset._refit import Finalist, finalists
from dazsubset._rules import (
    at_least,
    at_most,
    custom,
    exclude,
    max_abs_corr,
    max_vif,
    one_per_base,
    require,
    rule_from_dict,
    sign,
)
from dazsubset._search import Explanation, SearchResult, search
from dazsubset._space import BoundCandidates, Sample, Term
from dazsubset._steps import Fitted, bic, ebic

try:  # one source: the version in pyproject.toml, read from the installed metadata
    __version__ = version("dazsubset")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0+unknown"

__all__ = [
    "BatchFit",
    "BoundCandidates",
    "Candidates",
    "CandidatesError",
    "Explanation",
    "Finalist",
    "Fitted",
    "Moments",
    "RefitError",
    "RuleError",
    "Sample",
    "SearchResult",
    "SubsetFit",
    "Term",
    "Trend",
    "__version__",
    "at_least",
    "at_most",
    "bic",
    "custom",
    "ebic",
    "engine",
    "exclude",
    "finalists",
    "max_abs_corr",
    "max_vif",
    "moments",
    "one_per_base",
    "require",
    "rule_from_dict",
    "rules",
    "search",
    "sign",
    "steps",
    "trend",
]
