"""examples/: synthetic series with a known model, and the search the Get started page saves.

`tools/make_examples.py` draws `examples/macro.csv` from a documented, seeded
generating model (`TRUE`) and writes `examples/default_rate_search.json`, with
its JSON Lines sidecar, from a real search. The oracles:

- the generator's known model: the documented equation leaves, on the file's own
  numbers, residuals of the documented noise, and the search finds its family
  first, on the committed file and on other draws of the same generator;
- the script itself: rerunning it writes macro.csv byte for byte and the same
  search, the same search id, models and full list to a relative 1e-8;
- `dazmodel`: the committed file loads, so its schema, ids and checks hold, and
  the sidecar's SHA-256 is the one the file records.
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import dazmodel as dm
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
MACRO = EXAMPLES / "macro.csv"
SEARCH = EXAMPLES / "default_rate_search.json"
SIDECAR = EXAMPLES / "default_rate_search.json.results.jsonl"
SCRIPT = ROOT / "tools" / "make_examples.py"


def _script():
    spec = importlib.util.spec_from_file_location("make_examples", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make = _script()


def _series(term: str) -> str:
    """The series a term of the search reads: ``growth(hpi, lag=4)[t-2]`` reads hpi."""
    inner = term.split("(", 1)[1] if "(" in term else term
    return inner.split(",")[0].split(")")[0].split("[")[0]


def test_the_generating_model_holds_on_the_files_numbers():
    df = make.read(MACRO)
    d = df["default_rate"]
    change = np.log(d / (1 - d)).diff()
    terms = {
        "diff(unemployment, lag=1)[t]": df["unemployment"].diff(),
        "growth(hpi, lag=4)[t-2]": (df["hpi"] / df["hpi"].shift(4) - 1).shift(2),
        "diff(policy_rate, lag=1)[t-2]": df["policy_rate"].diff().shift(2),
    }
    assert set(terms) | {"const"} == set(make.TRUE)
    e = change - make.TRUE["const"] - sum(make.TRUE[t] * x for t, x in terms.items())
    e = e.dropna()

    assert len(e) == len(df) - 6  # growth(hpi, lag=4) at lag 2 reads six quarters back
    assert abs(e.mean()) < 3 * make.NOISE / math.sqrt(len(e))
    assert 0.85 * make.NOISE < e.std() < 1.15 * make.NOISE
    assert list(df.columns) == list(make.DECIMALS)
    assert str(df.index[0]) == make.START and str(df.index[-1]) == make.END


def test_the_example_search_ranks_the_generating_model_first():
    ms = dm.load(SEARCH)
    first = ms["default_rate-1"]
    terms = [t["name"] for t in first.spec["terms"]]

    assert sorted(terms) == sorted(make.TRUE)
    assert {_series(t) for t in terms if t != "const"} == make.TRUE_FAMILY
    for name, value in make.TRUE.items():
        se = math.sqrt(
            first.spec["uncertainty"]["covariance"]["matrix"][terms.index(name)][terms.index(name)]
        )
        assert abs(first.coefficients[name] - value) < 2 * se, name  # as the guide says


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_other_draws_of_the_generator_find_its_family_among_the_top_families(seed):
    res = make.search(make.generate(seed))
    families = [frozenset(_series(t) for t in f.terms) for f in res]

    assert make.TRUE_FAMILY in families[:3], families[:3]


def test_the_committed_search_loads_and_its_sidecar_is_the_one_it_records():
    ms = dm.load(SEARCH)  # schema, ids and stored checks verified
    search = ms.set["search"]

    assert ms.names == tuple(f"default_rate-{i}" for i in range(1, make.MODELS + 1))
    assert ms.set["kind"] == "search"
    assert ms.set["full_results"] == SIDECAR.name
    assert search["results"]["format"] == "jsonl"
    data = SIDECAR.read_bytes()
    assert search["results"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert search["results"]["rows"] == len(data.splitlines())
    inputs = json.loads(SEARCH.read_text(encoding="utf-8"))["set"]["search"]["inputs"]
    assert inputs["rules"] == [r.to_dict() for r in make.RULES]
    assert inputs["candidates"] == json.loads(json.dumps(make.SPACE.to_dict()))


def _close(ours, theirs, where="") -> list[str]:
    """Where two JSON values differ: in structure or text exactly, in a number past 1e-8."""
    if isinstance(ours, dict) and isinstance(theirs, dict):
        if sorted(ours) != sorted(theirs):
            return [f"{where}: keys {sorted(ours)} != {sorted(theirs)}"]
        return [p for k in ours for p in _close(ours[k], theirs[k], f"{where}/{k}")]
    if isinstance(ours, list) and isinstance(theirs, list):
        if len(ours) != len(theirs):
            return [f"{where}: {len(ours)} items != {len(theirs)}"]
        return [
            p
            for i, (a, b) in enumerate(zip(ours, theirs, strict=True))
            for p in _close(a, b, f"{where}/{i}")
        ]
    if (
        isinstance(ours, int | float)
        and isinstance(theirs, int | float)
        and not isinstance(ours, bool)
        and not isinstance(theirs, bool)
    ):
        ok = math.isclose(ours, theirs, rel_tol=1e-8, abs_tol=1e-12)
        return [] if ok else [f"{where}: {ours!r} != {theirs!r}"]
    return [] if ours == theirs else [f"{where}: {ours!r} != {theirs!r}"]


def comparable(doc: dict) -> dict:
    """A search file less what depends on the machine or on rounding: ids, run, versions.

    The set id hashes the models, and a model id its estimates, so both move with the
    last bits of a fit; the search id hashes the inputs alone and is kept. ``set.run``
    and the producer's version are the machine's (design §10.2).
    """
    doc = json.loads(json.dumps(doc))
    for m in doc["models"]:
        del m["id"]
        m["fit"].pop("library", None)
        m["provenance"].pop("producer")
    s = doc["set"]
    s.pop("id", None)
    s.pop("run")
    s["entries"] = sorted(s["entries"].values(), key=lambda e: e["rank"])
    s["search"]["results"].pop("sha256")
    return doc


def test_comparable_keeps_the_search_id_and_drops_only_the_machines_fields():
    doc = json.loads(SEARCH.read_text(encoding="utf-8"))
    out = comparable(doc)

    assert out["set"]["search"]["id"] == doc["set"]["search"]["id"]
    assert "run" not in out["set"] and "id" not in out["models"][0]
    assert _close(out, comparable(doc)) == []
    moved = json.loads(json.dumps(doc))
    moved["models"][0]["spec"]["terms"][1]["estimate"] *= 1 + 1e-6
    assert _close(comparable(moved), out) != []


def test_rerunning_the_script_writes_the_committed_examples(tmp_path):
    make.write(tmp_path)

    assert (tmp_path / "macro.csv").read_bytes() == MACRO.read_bytes()
    ours = comparable(json.loads((tmp_path / SEARCH.name).read_text(encoding="utf-8")))
    committed = comparable(json.loads(SEARCH.read_text(encoding="utf-8")))
    assert _close(ours, committed) == []
    rows = [
        json.loads(line)
        for line in (tmp_path / SIDECAR.name).read_text(encoding="utf-8").splitlines()
    ]
    want = [json.loads(line) for line in SIDECAR.read_text(encoding="utf-8").splitlines()]
    assert _close(rows, want) == []
