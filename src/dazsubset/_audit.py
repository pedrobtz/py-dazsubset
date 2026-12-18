"""The audit trail of a search (design §10.3, D34): fingerprint, search id and sidecar.

- The data fingerprint is ``dazsubset.frame/1:`` and the SHA-256 of
  `dm.canonical` of ``{"format": "dazsubset.frame/1", "periods": [...],
  "columns": {name: [value or null, ...]}}``: the frame's periods as text and, for
  every series the search reads (the target, the fixed series and the candidate
  series), its values as floats, a missing one as null. `dm.canonical` sorts the
  keys and writes every number as the hex of its binary64 value, so neither the
  frame's column order nor its dtypes reach it.
- The search id is ``sha256:`` and the SHA-256 of `dm.canonical` of the search's
  inputs (`inputs`), which ``set.search.inputs`` holds as they were hashed: anyone
  can recompute it from the file.
- The sidecar is the full kept list, one row per entry (`rows`), as JSON Lines, or
  as Parquet when pyarrow is installed; its SHA-256 goes to ``set.search``.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import dazmodel as dm
import numpy as np
import pandas as pd

__all__ = [
    "COLUMNS",
    "FRAME",
    "SEARCH",
    "count",
    "fingerprint",
    "inputs",
    "number",
    "read_series",
    "rows",
    "search_id",
    "sha256",
    "sidecar",
]

FRAME = "dazsubset.frame/1"
"""The data fingerprint's form (design §10.3)."""

SEARCH = "dazsubset.search/1"
"""The form of the inputs the search id hashes (D34)."""

# `dm.canonical` refuses an integer of 2^53 or more, which binary64 cannot hold.
_EXACT = 2**53


def _hash(obj: Any) -> str:
    return hashlib.sha256(dm.canonical(obj)).hexdigest()


def number(x: Any) -> float | None:
    """A float for JSON: None for NaN and the infinities, which JSON does not hold."""
    out = float(x)
    return out if math.isfinite(out) else None


def count(x: int) -> int | float:
    """An exact count for JSON: an integer below 2^53, a float from there (design §10.3).

    τ_k is the one count it is given, always known (#58).
    """
    return int(x) if abs(int(x)) < _EXACT else float(x)


def read_series(bound: Any) -> list[str]:
    """The series a search reads: the target, the fixed series and the candidate series."""
    names = {bound.target.series}
    names |= {t.series for t in bound.fixed if t.series is not None}
    names |= {t.series for t in bound.terms}
    return sorted(names)


def _value(v: float) -> float | str | None:
    if math.isnan(v):
        return None
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float(v)


def fingerprint(df: pd.DataFrame, series: Sequence[str]) -> str:
    """``dazsubset.frame/1:<sha256>`` of the frame's periods and these series (design §10.3).

    A missing value is null, and an infinity the text ``"inf"`` or ``"-inf"`` (#45):
    the binding refuses one only where a chain reads it (design §5.2), and JSON holds
    no infinity. A finite frame's document is unchanged.
    """
    columns = {}
    for name in series:
        values = df[name].to_numpy(dtype="float64", na_value=np.nan)
        columns[name] = [_value(v) for v in values.tolist()]
    doc = {"format": FRAME, "periods": [str(p) for p in df.index], "columns": columns}
    return f"{FRAME}:{_hash(doc)}"


def inputs(
    *,
    method: str,
    data: str,
    candidates: Mapping[str, Any],
    rules: Sequence[Mapping[str, Any]],
    steps: Sequence[Mapping[str, Any]],
    sizes: Sequence[int],
    top: int,
    variants: int,
    sample: Mapping[str, Any],
    tol: float,
    seed: int,
    maxlags: int,
) -> dict[str, Any]:
    """The search's inputs, as the search id hashes them and ``set.search.inputs`` holds them.

    Everything that decides the ranked subsets and the models refitted from them,
    the method among them (D46), and nothing that depends on the machine or the timing (design §10.2, §10.3):
    the batch size, the engine's name and the versions go to ``set.run``.
    """
    return {
        "format": SEARCH,
        "method": method,
        "data": data,
        "candidates": dict(candidates),
        "rules": [dict(r) for r in rules],
        "steps": [dict(s) for s in steps],
        "k": [int(min(sizes)), int(max(sizes))],
        "ranking": {"top": int(top), "variants": int(variants)},
        "sample": dict(sample),
        "tol": float(tol),
        "seed": int(seed),
        "maxlags": int(maxlags),
        "null": None,
    }


def search_id(doc: Mapping[str, Any]) -> str:
    """``sha256:<hex>`` of `dm.canonical` of the search's inputs (design §10.3).

    Raises
    ------
    ValueError
        When the inputs are not JSON data, which a custom step's or rule's record can
        make them (design §6.3): its `to_dict()` gives values JSON does not hold.
    """
    try:
        return f"sha256:{_hash(doc)}"
    except dm.ValidationError as err:
        raise ValueError(
            "the search's record is not JSON data, so it cannot be hashed into the search id "
            f"(design §10.3); a custom step's or rule's to_dict() gives values JSON does not "
            f"hold: {err}"
        ) from err


# --- the sidecar ---------------------------------------------------------------------------

COLUMNS = ("entry", "rank", "family", "k", "terms", "score", "aic", "bic", "rss")
"""The sidecar's columns, in order (D34)."""


def rows(ranking: Any, ranks: Mapping[tuple[int, ...], int]) -> list[dict[str, Any]]:
    """One row per entry of the full kept list, in rank order (design §10.3).

    ``entry`` is its 1-based position in the list, ``rank`` its finalist rank (None
    for a variant), ``family`` its family (None without families), ``k`` its
    searched terms, ``terms`` its terms' names, required ones included, and
    ``score``, ``aic``, ``bic`` and ``rss`` its stage-1 numbers (None where not a
    finite number).
    """
    out = []
    family = None if ranking.family is None else ranking.family.tolist()
    for i, idx in enumerate(ranking.idx):
        out.append(
            {
                "entry": i + 1,
                "rank": ranks.get(tuple(idx)),
                "family": None if family is None else int(family[i]),
                "k": int(ranking.k[i]),
                "terms": list(ranking.terms[i]),
                "score": number(ranking.score[i]),
                "aic": number(ranking.aic[i]),
                "bic": number(ranking.bic[i]),
                "rss": number(ranking.rss[i]),
            }
        )
    return out


def _parquet() -> Any:
    """`pyarrow` and `pyarrow.parquet`, or None when pyarrow is not installed."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return None
    return pa, pq


def sidecar(table: Sequence[Mapping[str, Any]]) -> tuple[str, bytes]:
    """The sidecar's format and bytes: Parquet with pyarrow, else JSON Lines (design §10.3).

    JSON Lines is one JSON object a line, the keys in `COLUMNS` order, numbers in
    shortest round-trip form, UTF-8, each line ending with ``\\n``, so the bytes
    depend on the values alone. Parquet holds the same columns, with nulls where
    JSON Lines has them.
    """
    arrow = _parquet()
    if arrow is None:
        text = "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            for row in table
        )
        return "jsonl", text.encode("utf-8")
    pa, pq = arrow
    schema = pa.schema(
        [
            ("entry", pa.int64()),
            ("rank", pa.int64()),
            ("family", pa.int64()),
            ("k", pa.int64()),
            ("terms", pa.list_(pa.string())),
            ("score", pa.float64()),
            ("aic", pa.float64()),
            ("bic", pa.float64()),
            ("rss", pa.float64()),
        ]
    )
    columns = {name: [row[name] for row in table] for name in COLUMNS}
    buf = io.BytesIO()
    pq.write_table(pa.table(columns, schema=schema), buf)
    return "parquet", buf.getvalue()


def sha256(data: bytes) -> str:
    """The hex SHA-256 of bytes, as ``set.search.results.sha256`` holds it."""
    return hashlib.sha256(data).hexdigest()
