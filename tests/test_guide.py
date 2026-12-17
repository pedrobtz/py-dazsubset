"""The guide's code runs, and prints what the page says it prints.

Every Python block of `docs/user_guide/get-started.qmd`, in page order, runs in
one namespace in a folder holding a copy of `examples/macro.csv`, as a reader's
working directory would. A block followed directly by an output block (a fence
with no language) must print it: what it prints, then the value of its last line
when that is an expression, as the interactive interpreter shows it. Numbers
agree to a relative 1e-9 (the output was pasted from a run on one machine), the
text between them exactly, up to runs of spaces. The README's Python block runs
the same way.

The page's claims are checked as well, so a block that silently does less
fails: the search finds the generating model of `tools/make_examples.py`, and
the file the page saves is the committed `examples/default_rate_search.json`.
"""

import ast
import contextlib
import io
import json
import re
import shutil
from pathlib import Path

import dazmodel as dm
import pytest
from test_examples import _close, comparable, make

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "user_guide" / "get-started.qmd"
README = ROOT / "README.md"
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.DOTALL | re.MULTILINE)
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def blocks(path: Path) -> list[tuple[str, str]]:
    """The fenced blocks of a page as ``(language, code)``, in page order."""
    return [(m[1], m[2]) for m in FENCE.finditer(path.read_text(encoding="utf-8"))]


def run_python(source: str, name: str, namespace: dict) -> str:
    """Run `source` and return what it prints, then its last expression's repr."""
    tree = ast.parse(source, name)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(tree, name, "exec"), namespace)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), name, "eval"), namespace)
            if value is not None:
                print(repr(value))
    return out.getvalue()


def same(got: str, expected: str) -> bool:
    """`got` reads as `expected`: the same text and numbers to a relative 1e-9."""
    text = [re.sub(r"\s+", " ", t).strip() for t in NUMBER.split(got.strip())]
    want = [re.sub(r"\s+", " ", t).strip() for t in NUMBER.split(expected.strip())]
    if text != want:
        return False
    numbers = NUMBER.findall(got)
    wanted = NUMBER.findall(expected)
    # The same digits agree even where they overflow a float, as in an id's 660e190629.
    return len(numbers) == len(wanted) and all(
        a == b or abs(float(a) - float(b)) <= 1e-9 * max(abs(float(b)), 1e-300)
        for a, b in zip(numbers, wanted, strict=True)
    )


def run_page(path: Path) -> tuple[dict, int]:
    """Run a page's Python blocks, compare each with the output block after it."""
    found = blocks(path)
    namespace: dict = {}
    compared = 0
    for i, (lang, code) in enumerate(found):
        if lang != "python":
            continue
        got = run_python(code, f"{path.name}, block {i + 1}", namespace)
        following = found[i + 1] if i + 1 < len(found) else None
        if following is not None and following[0] == "":
            assert same(got, following[1]), f"block {i + 1} prints\n{got}\nnot\n{following[1]}"
            compared += 1
    return namespace, compared


@pytest.fixture
def examples(tmp_path, monkeypatch):
    """A working directory holding a copy of examples/macro.csv."""
    shutil.copy(ROOT / "examples" / "macro.csv", tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_blocks_reads_every_fence_in_order():
    found = blocks(GUIDE)
    assert [lang for lang, _ in found][:2] == ["python", ""]
    assert found[0][1].startswith("import pandas as pd\nimport dazsubset as ds\n")
    assert sum(lang == "python" for lang, _ in found) >= 8


def test_same_compares_text_exactly_and_numbers_closely():
    assert same("(0.0218, 'a')\n", "(0.0218,  'a')")
    assert same("x = 1.0000000001", "x = 1.0")
    assert not same("x = 1.00001", "x = 1.0")
    assert not same("(0.0218, 'b')", "(0.0218, 'a')")
    assert not same("1 2", "1")
    assert same("sha256:660e190629", "sha256:660e190629")  # digits that overflow a float
    assert not same("sha256:660e190629", "sha256:660e190628")


def test_the_page_is_run_for_real():
    text = GUIDE.read_text(encoding="utf-8")
    assert "Not run" not in text
    found = blocks(GUIDE)
    python = [i for i, (lang, _) in enumerate(found) if lang == "python"]
    # Every Python block prints, and its output follows it.
    assert python and all(i + 1 < len(found) and found[i + 1][0] == "" for i in python)


def test_get_started_runs_on_the_example_and_prints_its_output(examples):
    namespace, compared = run_page(GUIDE)
    assert compared >= 9

    # The page's claims, checked here so a block that silently does less fails.
    res = namespace["res"]
    assert sorted(res[0].terms) == sorted(t for t in make.TRUE if t != "const")
    ms = namespace["ms"]
    assert ms.default.name == "default_rate-1"  # the selection the page records
    assert dm.load(examples / "default_rate_v1.json")[0].id == ms["default_rate-1"].id

    # The file the page saves is the committed example, but for its sidecar's format.
    ours = json.loads((examples / "default_rate_search.json").read_text(encoding="utf-8"))
    committed = json.loads(
        (ROOT / "examples" / "default_rate_search.json").read_text(encoding="utf-8")
    )
    for doc in (ours, committed):
        doc["set"].pop("selected", None)
        doc["set"].pop("full_results")
        doc["set"]["search"]["results"].pop("format")
    ours = comparable(json.loads(json.dumps(ours)))
    assert _close(ours, comparable(committed)) == []


def test_readme_python_runs_on_the_example_and_prints_its_output(examples):
    namespace, compared = run_page(README)
    assert compared == 1
    assert sorted(namespace["res"][0].terms) == sorted(t for t in make.TRUE if t != "const")
