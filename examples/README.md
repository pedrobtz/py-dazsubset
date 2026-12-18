# Examples

Written by [`tools/make_examples.py`](../tools/make_examples.py), whose
docstring gives every parameter; rerun it from the repository root with
`uv run python tools/make_examples.py`. `tests/test_examples.py` checks
that a rerun writes these files again.

- `macro.csv`: 124 quarters, 1995Q1 to 2025Q4, of eight **synthetic**
  series drawn with NumPy's `default_rng(2026)`; nothing in it is
  observed data. The drivers (`unemployment`, `gdp`, `hpi`, `cpi`,
  `policy_rate`, `swap_10y`, `mortgage_rate`) are persistent AR(1)
  processes, in levels or in log growth. The target is drawn from them:

  ```
  diff(logit(default_rate), lag=1)[t] = 0.048
      + 0.30 * diff(unemployment, lag=1)[t]
      - 1.2  * growth(hpi, lag=4)[t-2]
      + 0.08 * diff(policy_rate, lag=1)[t-2]  + e,   e ~ N(0, 0.05²)
  ```

- `default_rate_search.json`: the search the
  [Get started](https://pedrobtz.github.io/py-dazsubset/user-guide/get-started.html)
  page runs and saves, its first five finalists as one `dazmodel` file;
  the first is the model above. `default_rate_search.json.results.jsonl` is
  its sidecar, the full kept list, whose SHA-256 the file records.
