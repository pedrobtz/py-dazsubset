"""The parts of `dazmodel` that `dazsubset` reads and `dazmodel` does not export yet.

Two answers must be `dazmodel`'s own, so that a producer and the reader never
disagree (design §7.1, Q17):

- how a term is spelled in `Model.equation()`, which `dazsubset` uses as the
  term's name, and which is hashed into model ids;
- whether dazmodel §8.4 has a correction for a target chain, which the reader
  checks at load.

Both are private functions of the pinned `dazmodel` commit
(`[tool.uv.sources]`), called only from here. When `dazmodel` publishes them
(Q17 proposes `dm.term_name`), this module is the one to change. The tests hold
both against `dazmodel`'s public behaviour: `Model.equation()` of an exported
model for the names, and `dm.from_statsmodels`' refusal for the chains.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from dazmodel._corrections import assigned as _assigned
from dazmodel._equation import _term

__all__ = ["has_correction", "series_name", "trend_name"]


def series_name(series: str, chain: Iterable[Mapping[str, Any]], lag: int) -> str:
    """``growth(hpi, lag=4)[t-2]``: a series term as a time-series model's equation reads it."""
    term = {"type": "series", "series": series, "chain": list(chain), "lag": lag}
    return _term(term, True, False)


def trend_name(start: str) -> str:
    """``trend(start=2005Q1)[t]``: a trend term as a time-series model's equation reads it."""
    return _term({"type": "trend", "start": start}, True, False)


def has_correction(chain: Iterable[Mapping[str, Any]]) -> bool:
    """Whether dazmodel §8.4 assigns a correction to `chain` as a target chain."""
    return _assigned(chain) is not None
