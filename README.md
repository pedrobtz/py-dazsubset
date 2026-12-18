# dazsubset

[![PyPI](https://img.shields.io/pypi/v/dazsubset)](https://pypi.org/project/dazsubset/)
[![CI](https://github.com/pedrobtz/py-dazsubset/actions/workflows/ci.yml/badge.svg)](https://github.com/pedrobtz/py-dazsubset/actions/workflows/ci.yml)
[![Docs](https://github.com/pedrobtz/py-dazsubset/actions/workflows/docs.yml/badge.svg)](https://pedrobtz.github.io/py-dazsubset/)

`dazsubset` finds small, interpretable linear regressions for time
series: two to five terms out of tens to a few hundred candidates,
searched under rules you declare. It scores every subset from moments on
one common sample, keeps the best families of models, refits the
finalists with statsmodels and writes them as one
[`dazmodel`](https://github.com/pedrobtz/py-dazmodel) file for review.
Documentation: <https://pedrobtz.github.io/py-dazsubset/>.

- **Rules are data.** Required series, one form per series, tag quotas,
  correlation and VIF limits, expected signs: each is recorded in the
  file and hashed into the search id.
- **Every subset, once.** Moments are computed once on one common
  sample, so the data is read once however many subsets there are.
- **Families, not lags of one model.** Models are ranked by EBIC and
  kept by the set of series they use, so the shortlist holds
  alternatives.
- **Evidence for review.** `attrition` counts what each rule rejected,
  and `explain` says why any model is, or is not, in the list.
- **One file for production.** The finalists are statsmodels refits
  exported through `dazmodel`, whose checks reproduce their fitted
  values; a reviewer selects one and extracts it unchanged.

It gives a shortlist with evidence, not a final model, and handles no
cross-sections, GLMs, panel models, interactions or lagged targets.

## Installation

From PyPI, with Python 3.12 or later:

```sh
pip install dazsubset
```

It brings NumPy, pandas, statsmodels and `dazmodel`. With pyarrow
installed too, the sidecar of a saved search is Parquet rather than
JSON Lines. The development version installs from GitHub:

```sh
pip install "dazsubset @ git+https://github.com/pedrobtz/py-dazsubset"
```

## A first look

With
[`examples/macro.csv`](https://github.com/pedrobtz/py-dazsubset/blob/main/examples/macro.csv),
synthetic quarterly series drawn from a known model, in the working
directory:

```python
import pandas as pd
import dazsubset as ds

df = pd.read_csv("macro.csv", index_col="period")
df.index = pd.PeriodIndex(df.index, freq="Q")

space = ds.Candidates(
    target="default_rate",
    target_chain="logit, diff(lag=1)",
    chains={"rates": ["diff(lag=1)"], "*": ["diff(lag=1)", "growth(lag=4)"]},
    tags={"rates": ["policy_rate", "swap_10y"]},
    signs={"unemployment": 1, "hpi": -1},
)
res = ds.search(space, df, k=(1, 4), rules=[ds.one_per_base(), ds.max_abs_corr(0.8)])
res.save("default_rate_search.json", n=5)  # the finalists, for review
res[0].terms
```

```
('growth(hpi, lag=4)[t-2]', 'diff(policy_rate, lag=1)[t-2]', 'diff(unemployment, lag=1)[t]')
```

The search finds the model the series were drawn from.
[Get started](https://pedrobtz.github.io/py-dazsubset/user-guide/get-started.html)
walks through the rules, the families and the file.

## License

MIT
