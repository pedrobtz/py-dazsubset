"""Write examples/: synthetic quarterly series with a known model, and a search on them.

`examples/macro.csv` holds 124 quarters, 1995Q1 to 2025Q4, of eight series
drawn from the seeded model below; nothing in it is observed data. The drivers
are persistent, as macro series are, so neighbouring lags of one series fit
almost alike and the search has families to tell apart (design §8.1):

- ``gdp``, an index from 100: its quarterly log growth is AR(1) about 0.006,
  coefficient 0.6, shocks of sd 0.006;
- ``unemployment``, in %: AR(1) about 5.5, coefficient 0.92, pushed down by GDP
  growth above its mean (Okun's law, 20 points per unit of log growth), shocks
  of sd 0.15;
- ``hpi``, a house price index from 100: log growth AR(1) about 0.01,
  coefficient 0.85, sd 0.008;
- ``cpi``, a price index from 100: log growth AR(1) about 0.006, coefficient
  0.7, sd 0.003;
- ``policy_rate``, in %: AR(1) about 3, coefficient 0.95, sd 0.3, floored at
  0.1; ``swap_10y`` is the policy rate plus an AR(1) term spread about 1.2
  (coefficient 0.9, sd 0.2), and ``mortgage_rate`` the swap rate plus an AR(1)
  spread about 1.8 (coefficient 0.8, sd 0.1).

The drivers are rounded as they are written (indices to 0.1, rates to 0.01),
and the target is drawn from the rounded values, so the generating model holds
on the file's own numbers. `TRUE` is that model, in the search's term names::

    diff(logit(default_rate), lag=1)[t] = 0.048
        + 0.30 * diff(unemployment, lag=1)[t]
        - 1.2  * growth(hpi, lag=4)[t-2]
        + 0.08 * diff(policy_rate, lag=1)[t-2]  + e,   e ~ N(0, 0.05²)

with the logit of the default rate starting at -3.9 in 1995Q1 (about 2%), and
the change being the noise alone in the first six quarters, before
``growth(hpi, lag=4)[t-2]`` is defined. The default rate is written to six
decimals.

`examples/default_rate_search.json` is the search the Get started page
(docs/user_guide/get-started.qmd) saves: `SPACE` and `RULES` on macro.csv as
read back from the file, k = 1 to 4, seed 1, the first five finalists. Its
sidecar is JSON Lines (`pyarrow` is hidden while it is written), so that it
reads in a diff and its SHA-256, and the set id, do not depend on pyarrow's
version.

Run from the repository root, with the dev group installed:

    uv run python tools/make_examples.py [DIRECTORY]

The draws are seeded, so a rerun writes the same macro.csv byte for byte and the
same search to rounding; tests/test_examples.py checks both.
"""

from __future__ import annotations

import contextlib
import csv
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

import dazsubset as ds

ROOT = Path(__file__).resolve().parent.parent
SEED = 2026
START, END = "1995Q1", "2025Q4"
NOISE = 0.05
LOGIT_START = -3.9

# The generating model: each term in the search's names, and its coefficient.
TRUE = {
    "const": 0.048,
    "diff(unemployment, lag=1)[t]": 0.30,
    "growth(hpi, lag=4)[t-2]": -1.2,
    "diff(policy_rate, lag=1)[t-2]": 0.08,
}
TRUE_FAMILY = frozenset({"unemployment", "hpi", "policy_rate"})

# The columns of macro.csv, with their decimals.
DECIMALS = {
    "default_rate": 6,
    "unemployment": 2,
    "gdp": 1,
    "hpi": 1,
    "cpi": 1,
    "policy_rate": 2,
    "swap_10y": 2,
    "mortgage_rate": 2,
}

# The declaration and the rules of the Get started page.
SPACE = ds.Candidates(
    target="default_rate",
    target_chain="logit, diff(lag=1)",
    chains={"rates": ["diff(lag=1)"], "*": ["diff(lag=1)", "growth(lag=4)"]},
    lags={"*": range(0, 5)},
    tags={"rates": ["policy_rate", "swap_10y"]},
    signs={"unemployment": 1, "hpi": -1},
)
RULES = [
    ds.require("unemployment"),
    ds.one_per_base(),
    ds.at_least(1, tag="rates"),
    ds.max_abs_corr(0.8),
]
K = (1, 4)
SEARCH_SEED = 1
MODELS = 5


def _ar(rng: np.random.Generator, n: int, mean: float, phi: float, sd: float) -> np.ndarray:
    """An AR(1) path about `mean`, starting at it."""
    shocks = rng.normal(0.0, sd, n)
    x = np.empty(n)
    x[0] = mean
    for t in range(1, n):
        x[t] = mean + phi * (x[t - 1] - mean) + shocks[t]
    return x


def generate(seed: int = SEED) -> pd.DataFrame:
    """The series of macro.csv, drawn from the generating model, rounded as written."""
    rng = np.random.default_rng(seed)
    periods = pd.period_range(START, END, freq="Q")
    n = len(periods)

    g = _ar(rng, n, 0.006, 0.6, 0.006)
    okun = rng.normal(0.0, 0.15, n)
    unemployment = np.empty(n)
    unemployment[0] = 5.5
    for t in range(1, n):
        unemployment[t] = 5.5 + 0.92 * (unemployment[t - 1] - 5.5) - 20.0 * (g[t] - 0.006)
        unemployment[t] += okun[t]
    hpi = 100.0 * np.exp(np.cumsum(_ar(rng, n, 0.01, 0.85, 0.008)))
    cpi = 100.0 * np.exp(np.cumsum(_ar(rng, n, 0.006, 0.7, 0.003)))
    policy = np.maximum(_ar(rng, n, 3.0, 0.95, 0.3), 0.1)
    swap = policy + _ar(rng, n, 1.2, 0.9, 0.2)
    mortgage = swap + _ar(rng, n, 1.8, 0.8, 0.1)

    df = pd.DataFrame(
        {
            "unemployment": unemployment,
            "gdp": 100.0 * np.exp(np.cumsum(g)),
            "hpi": hpi,
            "cpi": cpi,
            "policy_rate": policy,
            "swap_10y": swap,
            "mortgage_rate": mortgage,
        },
        index=periods,
    )
    for name in df.columns:
        df[name] = df[name].round(DECIMALS[name])

    # The target, from the rounded drivers: the generating model on the file's numbers.
    terms = pd.DataFrame(
        {
            "diff(unemployment, lag=1)[t]": df["unemployment"].diff(),
            "growth(hpi, lag=4)[t-2]": (df["hpi"] / df["hpi"].shift(4) - 1.0).shift(2),
            "diff(policy_rate, lag=1)[t-2]": df["policy_rate"].diff().shift(2),
        }
    )
    mean = TRUE["const"] + sum(TRUE[name] * terms[name] for name in terms.columns)
    change = mean.fillna(0.0).to_numpy() + rng.normal(0.0, NOISE, n)
    change[0] = 0.0
    logit = LOGIT_START + np.cumsum(change)
    df.insert(0, "default_rate", (1.0 / (1.0 + np.exp(-logit))).round(DECIMALS["default_rate"]))
    df.index.name = "period"
    return df


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """macro.csv: a ``period`` column, then each series to its decimals; LF line endings."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["period", *df.columns])
        for period, row in df.iterrows():
            out.writerow([str(period), *(f"{row[c]:.{DECIMALS[c]}f}" for c in df.columns)])


def read(path: Path) -> pd.DataFrame:
    """macro.csv as the Get started page reads it: indexed by quarter."""
    df = pd.read_csv(path, index_col="period")
    df.index = pd.PeriodIndex(df.index, freq="Q")
    return df


def search(df: pd.DataFrame) -> ds.SearchResult:
    """The Get started page's search: `SPACE` under `RULES`, k = 1 to 4, seed 1."""
    return ds.search(SPACE, df, k=K, rules=RULES, seed=SEARCH_SEED)


@contextlib.contextmanager
def _without_pyarrow() -> Iterator[None]:
    """pyarrow hidden from the import, so `save` writes JSON Lines; nothing else touched."""
    names = ("pyarrow", "pyarrow.parquet")
    saved = {name: sys.modules[name] for name in names if name in sys.modules}
    sys.modules.update(dict.fromkeys(names, None))
    try:
        yield
    finally:
        for name in names:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                del sys.modules[name]


def write(directory: Path) -> None:
    """Write macro.csv and the example search, with its JSON Lines sidecar, to `directory`."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(generate(), directory / "macro.csv")
    res = search(read(directory / "macro.csv"))
    # The sidecar is JSON Lines whatever is installed: hide pyarrow from the import.
    with _without_pyarrow():
        res.save(directory / "default_rate_search.json", n=MODELS)


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "examples")
