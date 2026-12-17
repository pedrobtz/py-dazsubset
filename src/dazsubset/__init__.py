"""dazsubset: constrained subset regression search for time series."""

from importlib.metadata import PackageNotFoundError, version

from dazsubset._candidates import Candidates, Trend, trend
from dazsubset._errors import CandidatesError
from dazsubset._space import BoundCandidates, Sample, Term

try:  # one source: the version in pyproject.toml, read from the installed metadata
    __version__ = version("dazsubset")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0+unknown"

__all__ = [
    "BoundCandidates",
    "Candidates",
    "CandidatesError",
    "Sample",
    "Term",
    "Trend",
    "__version__",
    "trend",
]
