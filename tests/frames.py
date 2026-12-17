"""Frames for the candidate and sample tests, and the chains of design §6 built by hand.

- `frame(seed, names, ...)` makes a seeded frame indexed by period, every value in
  (0.05, 0.95), so each chain of `HAND` is inside its domain (`logit` needs (0, 1),
  `log` and `boxcox` positive values, `growth` a non-zero earlier value). Leading
  and trailing missing values give a series a late start or an early end.
- `HAND` maps a chain's text form, as `dazmodel` prints it, to the same chain written
  with pandas (`diff`, `shift`, `pct_change`, `log`, logit), independently of
  `dazmodel`; `hand(df, series, chain, lag)` is a term's column built from it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd


def _logit(s: pd.Series) -> pd.Series:
    return np.log(s / (1.0 - s))


HAND: dict[str, Callable[[pd.Series], pd.Series]] = {
    "": lambda s: s,
    "diff(lag=1)": lambda s: s.diff(1),
    "diff(lag=4)": lambda s: s.diff(4),
    "seasonal_diff(period=4)": lambda s: s - s.shift(4),
    "log": np.log,
    "logdiff(lag=1)": lambda s: np.log(s).diff(1),
    "growth(lag=4)": lambda s: s.pct_change(4, fill_method=None),
    "logit": _logit,
    "boxcox(lmbda=0.5)": lambda s: (s**0.5 - 1.0) / 0.5,
    "log, diff(lag=1)": lambda s: np.log(s).diff(1),
    "logit, diff(lag=1)": lambda s: _logit(s).diff(1),
    "diff(lag=1), diff(lag=4)": lambda s: s.diff(1).diff(4),
}

# The target chains `HAND` holds that dazmodel has a correction for (dazmodel §8.4).
TARGET_CHAINS = [
    "",
    "diff(lag=1)",
    "log",
    "logdiff(lag=1)",
    "growth(lag=4)",
    "logit",
    "boxcox(lmbda=0.5)",
    "log, diff(lag=1)",
    "logit, diff(lag=1)",
    "diff(lag=1), diff(lag=4)",
]


def frame(
    seed: int,
    names: list[str],
    *,
    n: int = 48,
    freq: str = "Q",
    start: str = "2000Q1",
    lead: Mapping[str, int] | None = None,
    trail: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Bounded random walks in (0.05, 0.95), one per name, indexed by `n` periods."""
    rng = np.random.default_rng(seed)
    index = pd.period_range(start, periods=n, freq=freq)
    walks = np.cumsum(rng.normal(size=(n, len(names))), axis=0) / 4.0
    values = 0.5 + 0.45 * np.tanh(walks + rng.normal(size=len(names)))
    df = pd.DataFrame(values, index=index, columns=names)
    for name, k in (lead or {}).items():
        df.iloc[:k, df.columns.get_loc(name)] = np.nan
    for name, k in (trail or {}).items():
        if k:
            df.iloc[-k:, df.columns.get_loc(name)] = np.nan
    return df


def hand(df: pd.DataFrame, series: str, chain: str, lag: int) -> pd.Series:
    """The term `chain(series)[t-lag]` built by hand with pandas, over the frame's index."""
    return HAND[chain](df[series]).shift(lag)


def trend(index: pd.PeriodIndex, start: str) -> pd.Series:
    """A trend counting periods from `start`, 1 there, as dazmodel's trend term does."""
    first = pd.Period(start, freq=index.freq)
    return pd.Series([float((p - first).n + 1) for p in index], index=index)
