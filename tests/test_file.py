"""The file `res.save` writes and its sidecar (design §10.2, §10.3, D34).

Oracles:

- `dm.load` of the file, and dazmodel's JSON Schema (`dazmodel-1.json`, read from
  the installed package) through `jsonschema`'s Draft 2020-12 validator;
- `hashlib.sha256` of the sidecar's bytes as read back from disk, and its rows
  read by `json.loads` line by line or by `pyarrow.parquet`, against the result's
  kept list;
- dazmodel's limits: ``models.maxItems`` of the schema for `n`, and
  `dazmodel._container.MAX_BYTES` set on either side of the file's size.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import io
import json
import math

import dazmodel as dm
import jsonschema
import pyarrow.parquet as pq
import pytest
from test_search import run

import dazsubset as ds
from dazsubset import _audit, _rules, _search


def plain(x):
    """Mappings and sequences as dicts and lists: a set's block as JSON reads it back."""
    if hasattr(x, "items"):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [plain(v) for v in x]
    return x


def schema():
    path = importlib.resources.files("dazmodel") / "schema" / "dazmodel-1.json"
    return json.loads(path.read_text(encoding="utf-8"))


def saved(directory, *, n=3, **kw):
    """A search of four finalists, the first `n` saved in `directory`."""
    _, _, res = run(21, (1, 2), fixed=True, top=4, variants=2, **kw)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "default_rate_search.json"
    res.save(path, n=n)
    return res, path


@pytest.fixture(params=["parquet", "jsonl"])
def fmt(request, monkeypatch):
    """The sidecar's format: pyarrow installed, or hidden from the import."""
    if request.param == "jsonl":
        # The package's one seam for "is pyarrow installed". Hiding the module in
        # sys.modules would also break pandas, which has loaded pyarrow already (#32).
        monkeypatch.setattr(_audit, "_parquet", lambda: None)
    return request.param


def test_the_file_loads_and_is_valid_under_dazmodels_schema(tmp_path, fmt):
    res, path = saved(tmp_path, signs={"a": 1})
    doc = json.loads(path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema()).validate(doc)
    ms = dm.load(path)
    assert list(ms.names) == ["y-1", "y-2", "y-3"]
    assert ms.set["kind"] == "search"
    assert ms.set["full_results"] == f"default_rate_search.json.results.{fmt}"
    assert ms.set["search"]["results"]["format"] == fmt
    assert len(res) == 4  # 3 of them written
    for m, f in zip(ms, res[:3], strict=True):
        assert ms.set["entries"][m.id] == {"rank": f.rank, "tie_group": f.rank}
        assert m.provenance["search"] == res.id
        assert m.provenance["data"] == res.fingerprint
        assert m.provenance["inference"] == "post_selection_naive"
        assert m.provenance["producer"].startswith("dazsubset ")
        assert m.id == f.to_dazmodel().id  # provenance is not in the model id
    assert ms.set["search"]["id"] == res.id
    assert plain(ms.set["search"]["inputs"]) == plain(res.inputs)
    assert ms.set["search"]["replayable"] is True
    assert plain(ms.set["run"]) == plain(res.run)


def test_set_search_holds_n_tau_and_the_counts(tmp_path):
    res, path = saved(tmp_path, rules=[ds.one_per_base(), ds.max_vif(10)])
    search = dm.load(path).set["search"]
    r = res.ranking
    assert search["n"] == r.n == res.sample.n
    assert search["tau"] == {str(k): v for k, v in r.tau.items()}
    assert search["counts"] == {
        str(k): {
            "admitted": a.admitted,
            "rejected": dict(a.rejected),
            "collinear": a.collinear,
            "scored": a.scored,
            "kept": a.kept,
        }
        for k, a in r.attrition.items()
    }
    assert search["finalists"] == len(res)


@pytest.mark.parametrize(("tau", "kind"), [(2**53 - 1, int), (2**53, float), (2**53 + 1, float)])
def test_tau_is_an_exact_integer_below_2_53_and_a_float_from_there(
    tmp_path, monkeypatch, tau, kind
):
    # dazmodel's canonical form refuses an integer of 2^53 or more, which binary64
    # cannot hold (dazmodel §7.1), so set.search writes such a τ_k as a float
    # (design §10.3; Stage 9, coverage). τ_k is counted, never enumerated: set here.
    with pytest.raises(dm.ValidationError, match="2\\^53"):
        dm.canonical({"tau": 2**53})
    monkeypatch.setattr(_rules.RuleSet, "count", lambda self, k: tau)
    _, path = saved(tmp_path, allow_large=True)
    written = dm.load(path).set["search"]["tau"]
    assert set(written) == {"1", "2"}
    for value in written.values():
        assert type(value) is kind
        assert value == float(tau)
        if kind is int:
            assert value == tau


def rows_on_disk(side, fmt):
    data = side.read_bytes()
    if fmt == "jsonl":
        text = data.decode("utf-8")
        assert text.endswith("\n")
        return data, [json.loads(line) for line in text.splitlines()]
    return data, pq.read_table(io.BytesIO(data)).to_pylist()


def test_the_sidecar_holds_the_kept_list_and_its_hash_is_in_the_file(tmp_path, fmt):
    res, path = saved(tmp_path, n=2)
    results = dm.load(path).set["search"]["results"]
    side = tmp_path / f"default_rate_search.json.results.{fmt}"
    data, rows = rows_on_disk(side, fmt)
    assert results["sha256"] == hashlib.sha256(data).hexdigest()
    assert results["rows"] == len(rows) == len(res.ranking) == 8
    ranks = {f.idx: f.rank for f in res}  # every finalist, not only the 2 written
    r = res.ranking
    for i, row in enumerate(rows):
        assert list(row) == ["entry", "rank", "family", "k", "terms", "score", "aic", "bic", "rss"]
        assert row["entry"] == i + 1
        assert row["rank"] == ranks.get(r.idx[i])
        assert row["family"] == r.family[i]
        assert row["k"] == r.k[i]
        assert row["terms"] == list(r.terms[i])
        for name in ("score", "aic", "bic", "rss"):
            assert row[name] == getattr(r, name)[i]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([path.name, side.name])


def test_the_sidecar_bytes_depend_on_the_values_alone(tmp_path, fmt):
    a, _ = saved(tmp_path / "a")
    b, _ = saved(tmp_path / "b")
    sides = [
        (tmp_path / d / f"default_rate_search.json.results.{fmt}").read_bytes() for d in ("a", "b")
    ]
    assert sides[0] == sides[1]
    assert a.search["results"] == b.search["results"]


def test_a_missing_number_is_null_in_the_sidecar(fmt):
    # A non-finite stage-1 number (a custom score of -inf, say) has no JSON form.
    rows = [
        {
            "entry": 1,
            "rank": None,
            "family": None,
            "k": 1,
            "terms": ["a[t]"],
            "score": None,
            "aic": 1.5,
            "bic": None,
            "rss": 0.25,
        }
    ]
    from dazsubset import _audit

    assert _audit.number(math.inf) is None and _audit.number(math.nan) is None
    kind, data = _audit.sidecar(rows)
    assert kind == fmt
    if fmt == "jsonl":
        assert data == (
            b'{"entry":1,"rank":null,"family":null,"k":1,"terms":["a[t]"],'
            b'"score":null,"aic":1.5,"bic":null,"rss":0.25}\n'
        )
    else:
        assert pq.read_table(io.BytesIO(data)).to_pylist() == rows


def test_to_modelset_is_the_set_save_writes_without_the_sidecars_name(tmp_path):
    res, path = saved(tmp_path, n=3)
    ms = res.to_modelset(n=3)
    loaded = dm.load(path)
    assert ms.id == loaded.id
    assert [m.id for m in ms] == [m.id for m in loaded]
    assert "full_results" not in ms.set
    assert {k: v for k, v in plain(loaded.set).items() if k != "full_results"} == plain(ms.set)


def test_n_writes_the_first_finalists_and_all_when_there_are_fewer(tmp_path):
    _, _, res = run(21, (1, 2), top=6)
    assert len(res) == 6
    res.save(tmp_path / "one.json", n=1)
    assert list(dm.load(tmp_path / "one.json").names) == ["y-1"]
    res.save(tmp_path / "all.json", n=_search.MAX_MODELS)
    assert list(dm.load(tmp_path / "all.json").names) == [f"y-{r}" for r in range(1, 7)]
    res.save(tmp_path / "five.json")
    assert list(dm.load(tmp_path / "five.json").names) == [f"y-{r}" for r in range(1, 6)]
    assert list(res.to_modelset().names) == [f"y-{r}" for r in range(1, 6)]  # n=5 by default


def test_n_is_one_to_dazmodels_limit_of_models_a_file(tmp_path):
    assert _search.MAX_MODELS == schema()["properties"]["models"]["maxItems"] == 1000
    _, _, res = run(21, 1, top=2)
    for n in (0, _search.MAX_MODELS + 1):
        with pytest.raises(ValueError, match="1 to 1,000"):
            res.save(tmp_path / "search.json", n=n)
        with pytest.raises(ValueError, match="1 to 1,000"):
            res.to_modelset(n=n)
    for n in (True, 2.0, "2"):
        with pytest.raises(TypeError, match="an integer"):
            res.save(tmp_path / "search.json", n=n)
    assert list(tmp_path.iterdir()) == []


def test_a_file_above_dazmodels_size_limit_is_refused_before_anything_is_written(
    tmp_path, monkeypatch
):
    res, path = saved(tmp_path / "measure")
    size = path.stat().st_size
    from dazmodel import _container

    target = tmp_path / "out"
    target.mkdir()
    monkeypatch.setattr(_container, "MAX_BYTES", size - 1)
    with pytest.raises(dm.ValidationError, match="larger than"):
        res.save(target / "default_rate_search.json", n=3)
    assert list(target.iterdir()) == []
    for limit in (size, size + 1):  # at the limit, and below it
        monkeypatch.setattr(_container, "MAX_BYTES", limit)
        res.save(target / "default_rate_search.json", n=3)
        assert (target / "default_rate_search.json").stat().st_size == size


def test_save_takes_a_path_and_returns_nothing(tmp_path):
    _, _, res = run(21, 1, top=1)
    with pytest.raises(TypeError, match="takes a path"):
        res.save(io.BytesIO())
    assert res.save(str(tmp_path / "s.json")) is None
    assert (tmp_path / "s.json").exists()


def test_issue_40_the_sidecar_is_named_after_the_files_full_name(tmp_path):
    _, _, res = run(21, 1, top=1)
    res.save(tmp_path / "review.2026.json")
    fmt = res.search["results"]["format"]
    assert (tmp_path / f"review.2026.json.results.{fmt}").exists()
    assert (
        dm.load(tmp_path / "review.2026.json").set["full_results"]
        == f"review.2026.json.results.{fmt}"
    )


def consistent(path):
    """The file's search id, and whether its sidecar's SHA-256 is the one it records."""
    ms = dm.load(path)
    side = path.with_name(ms.set["full_results"])
    data = side.read_bytes()
    return ms.set["search"]["id"], hashlib.sha256(data).hexdigest() == (
        ms.set["search"]["results"]["sha256"]
    )


def test_issue_40_two_files_of_one_stem_keep_their_own_sidecars(tmp_path):
    # x.json and x.dazmodel both wrote x.results.<fmt>, so the second save replaced
    # the first file's results without a word. Oracle: hashlib of each sidecar against
    # the hash its own file records.
    _, _, a = run(21, 1, top=1)
    _, _, b = run(21, (1, 2), top=2)
    a.save(tmp_path / "x.json")
    b.save(tmp_path / "x.dazmodel")
    assert consistent(tmp_path / "x.json") == (a.id, True)
    assert consistent(tmp_path / "x.dazmodel") == (b.id, True)
    assert a.id != b.id


def test_issue_39_a_save_that_fails_leaves_the_earlier_file_and_sidecar_as_they_were(
    tmp_path, monkeypatch
):
    # The sidecar and the file were each written straight to their paths, so a save
    # failing at the file left B's sidecar beside A's file. Both are now written to
    # temporaries and moved into place together, the sidecar put back if the file
    # cannot be. Oracle: the bytes of the earlier pair, read before the failed save.
    _, _, a = run(21, 1, top=1)
    _, _, b = run(21, (1, 2), top=2)
    path = tmp_path / "r.json"
    a.save(path)
    fmt = a.search["results"]["format"]
    side = tmp_path / f"r.json.results.{fmt}"
    before = {p.name: p.read_bytes() for p in (path, side)}
    real = _search.os.replace

    def fail_at(stage):
        failed = []

        def replace(src, dst):  # the first move to the file, or to the sidecar, fails
            if not failed and str(dst).endswith(".json" if stage == "file" else f".{fmt}"):
                failed.append(dst)
                raise PermissionError(f"cannot replace {dst}")
            return real(src, dst)

        return replace

    for stage in ("file", "sidecar"):
        monkeypatch.setattr(_search.os, "replace", fail_at(stage))
        with pytest.raises(PermissionError):
            b.save(path)
        monkeypatch.setattr(_search.os, "replace", real)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
        assert consistent(path) == (a.id, True)
    # A failure while writing the file's bytes, before anything is moved.
    original = _search._temporary
    calls = []

    def second_fails(final, data):
        calls.append(final)
        if len(calls) == 2:
            raise OSError("disk full")
        return original(final, data)

    monkeypatch.setattr(_search, "_temporary", second_fails)
    with pytest.raises(OSError, match="disk full"):
        b.save(path)
    monkeypatch.setattr(_search, "_temporary", original)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    # A temporary that cannot be written is removed.
    with pytest.raises(TypeError):
        _search._temporary(tmp_path / "t.json", "not bytes")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(before)
    # And with nothing before: no file and no sidecar are left.
    monkeypatch.setattr(_search.os, "replace", fail_at("file"))
    with pytest.raises(PermissionError):
        b.save(tmp_path / "new.json")
    monkeypatch.setattr(_search.os, "replace", real)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(before)
    # A save that succeeds replaces both, consistently.
    b.save(path)
    assert consistent(path) == (b.id, True)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(before)


def test_issue_39_a_path_that_is_a_directory_is_refused_before_anything_is_written(tmp_path):
    _, _, res = run(21, 1, top=1)
    (tmp_path / "d.json").mkdir()
    with pytest.raises(IsADirectoryError, match=r"d\.json"):
        res.save(tmp_path / "d.json")
    assert [p.name for p in tmp_path.iterdir()] == ["d.json"]
    assert list((tmp_path / "d.json").iterdir()) == []
    with pytest.raises(FileNotFoundError):
        res.save(tmp_path / "no" / "such" / "s.json")
    assert [p.name for p in tmp_path.iterdir()] == ["d.json"]
