"""The site's API reference (docs/great-docs.yml) lists every public name, and only real ones.

The oracle is each public module's ``__all__``: `dazsubset`, `dazsubset.engine`,
`dazsubset.steps` and `dazsubset.rules`. A name is covered when the reference
lists the same object, under any name. Every public function, class, method and
property has a docstring, and every parameter of a public function or class is
in its numpy ``Parameters`` (or, for a dataclass, ``Attributes``) section, which
is what great-docs' numpy parser reads.
"""

import importlib
import importlib.metadata
import inspect
import re
import types
from pathlib import Path

import pytest
import yaml

import dazsubset
import dazsubset as ds

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "docs" / "great-docs.yml"
PUBLIC = ["dazsubset", "dazsubset.engine", "dazsubset.steps", "dazsubset.rules"]
SECTION = re.compile(r"^(\w[\w ]*)\n-{3,}\n", re.MULTILINE)


def reference() -> list[str]:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return [name for group in config["reference"] for name in group["contents"]]


def resolve(name: str):
    """The object a reference entry names, relative to the package (as great-docs reads it)."""
    obj = dazsubset
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def public_names() -> list[tuple[str, str, object]]:
    found = []
    for modname in PUBLIC:
        mod = importlib.import_module(modname)
        for name in mod.__all__:
            obj = getattr(mod, name)
            if not isinstance(obj, types.ModuleType) and name != "__version__":
                found.append((modname, name, obj))
    return found


def documented() -> list[tuple[str, object]]:
    """Every public function and class, and their public methods and properties."""
    seen, out = set(), []
    for modname, name, obj in public_names():
        if not (inspect.isfunction(obj) or inspect.isclass(obj)) or id(obj) in seen:
            continue
        seen.add(id(obj))
        out.append((f"{modname}.{name}", obj))
        if inspect.isclass(obj):
            for attr, member in vars(obj).items():
                if attr.startswith("_"):
                    continue
                if isinstance(member, staticmethod | classmethod):
                    member = member.__func__
                if inspect.isfunction(member) or isinstance(member, property):
                    out.append((f"{modname}.{name}.{attr}", member))
    return out


def sections(doc: str) -> dict[str, str]:
    """A numpy docstring's sections, by heading, each with its body."""
    parts = SECTION.split(doc)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def listed(body: str) -> set[str]:
    """The names a Parameters or Attributes section describes: ``a, b : type`` gives a and b."""
    return {
        n.strip().lstrip("*")
        for line in body.splitlines()
        if line and not line[0].isspace()
        for n in line.split(" : ", 1)[0].split(",")
    }


def test_every_reference_entry_is_listed_once_and_resolves():
    names = reference()
    assert len(names) == len(set(names)), "a name is listed twice"
    for name in names:
        resolve(name)  # AttributeError names the stale entry


@pytest.mark.parametrize("modname", PUBLIC)
def test_every_public_name_is_in_a_reference_group(modname):
    entries = [resolve(name) for name in reference()]
    missing = [
        f"{m}.{n}"
        for m, n, obj in public_names()
        if m == modname and not any(o is obj for o in entries)
    ]
    assert not missing, f"not in docs/great-docs.yml: {', '.join(missing)}"


def test_every_reference_group_has_a_title_a_description_and_entries():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    for group in config["reference"]:
        assert group["title"] and group["desc"] and group["contents"], group


def test_the_public_modules_export_what_they_define():
    # A public function or class missing from its module's __all__ would be missing
    # from the reference without the tests above noticing.
    for modname in PUBLIC:
        mod = importlib.import_module(modname)
        defined = [
            n
            for n, o in vars(mod).items()
            if not n.startswith("_")
            and (inspect.isfunction(o) or inspect.isclass(o))
            and o.__module__.startswith("dazsubset")
        ]
        assert sorted(set(defined) - set(mod.__all__)) == [], modname


def test_every_public_name_has_a_docstring_with_each_parameter():
    undocumented, unlisted = [], []
    for qualname, obj in documented():
        target = obj.fget if isinstance(obj, property) else obj
        doc = inspect.getdoc(target) if target.__doc__ else ""
        if not doc or not doc.strip():
            # A property may be described in its class's Attributes section instead.
            owner = resolve(qualname.split(".", 1)[1].rsplit(".", 1)[0])
            attrs = listed(sections(inspect.getdoc(owner) or "").get("Attributes", ""))
            if not (isinstance(obj, property) and qualname.rsplit(".", 1)[1] in attrs):
                undocumented.append(qualname)
            continue
        if inspect.isfunction(obj) or inspect.isclass(obj):
            try:
                signature = inspect.signature(obj)
            except (TypeError, ValueError):  # pragma: no cover - builtins only
                continue
            params = [
                p
                for p in signature.parameters
                if p not in ("self", "cls") and not p.startswith("_")
            ]
            found = sections(doc)
            names = listed(found.get("Parameters", "") + found.get("Attributes", ""))
            unlisted += [f"{qualname}({p})" for p in params if p not in names]
    assert not undocumented, f"no docstring: {', '.join(undocumented)}"
    assert not unlisted, f"parameter not in a Parameters section: {', '.join(unlisted)}"


def test_listed_reads_numpy_parameter_lines():
    body = "a, b : int\n    Two.\n*models : Finalist\n    Any.\nc\n    Untyped.\n"
    assert listed(body) == {"a", "b", "models", "c"}


def test_the_documentation_url_is_the_site_and_the_readme_links_it():
    site = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["site_url"]
    urls = dict(
        u.split(", ", 1) for u in importlib.metadata.metadata("dazsubset").get_all("Project-URL")
    )
    assert urls["Documentation"] == site == "https://pedrobtz.github.io/py-dazsubset/"
    assert f"<{site}>" in (ROOT / "README.md").read_text(encoding="utf-8")


TYPED = [
    "search",
    "moments",
    "finalists",
    "engine.naive",
    "engine.NaiveEngine.__call__",
    "custom",
    "sign",
    "trend",
    "Candidates.__init__",
    "rules.ruleset",
]


@pytest.mark.parametrize("name", TYPED)
def test_issue_62_the_main_signatures_are_typed_as_documented(name):
    # Editors and type checkers read the signature: no parameter of these is Any.
    fn = resolve(name)
    loose = [
        p.name
        for p in inspect.signature(fn).parameters.values()
        if p.name not in ("self", "cls") and (p.annotation is p.empty or p.annotation == "Any")
    ]
    assert not loose, f"{name}: {loose}"


def test_issue_62_every_module_postpones_its_annotations():
    for path in sorted((ROOT / "src" / "dazsubset").glob("*.py")):
        assert "from __future__ import annotations\n" in path.read_text(encoding="utf-8"), path.name


# --- Raises and Returns (#59) ------------------------------------------------------------


def _raises_directly(fn) -> bool:
    """Whether a function's own body raises, an abstract stub's bare NotImplementedError aside."""
    import ast
    import textwrap

    try:
        source = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):  # a dataclass's generated __init__
        return False
    tree = ast.parse(source).body[0]
    body = [
        s for s in tree.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    if len(body) == 1 and isinstance(body[0], ast.Raise):
        exc = body[0].exc
        if exc is not None and ast.unparse(exc) == "NotImplementedError":
            return False
    return any(isinstance(n, ast.Raise) and n.exc is not None for n in ast.walk(tree))


def _constructors(cls):
    """A class's own and inherited __init__ and __post_init__ defined in the package."""
    out = []
    for attr in ("__init__", "__post_init__"):
        fn = getattr(cls, attr, None)
        if inspect.isfunction(fn) and fn.__module__.startswith("dazsubset"):
            out.append(fn)
    return out


# Public callables that raise through a helper or a class they build, not in their own
# body: each documents what reaches its caller.
INDIRECT = [
    "dazsubset.search",
    "dazsubset.moments",
    "dazsubset.require",
    "dazsubset.exclude",
    "dazsubset.at_least",
    "dazsubset.at_most",
    "dazsubset.max_abs_corr",
    "dazsubset.max_vif",
    "dazsubset.sign",
    "dazsubset.custom",
    "dazsubset.ebic",
    "dazsubset.engine.naive",
    "dazsubset.engine.NaiveEngine.__call__",
    "dazsubset.rules.Require",
    "dazsubset.rules.Exclude",
    "dazsubset.rules.MaxAbsCorr",
    "dazsubset.rules.MaxVIF",
]


def raisers() -> list[tuple[str, object]]:
    out = []
    for qualname, obj in documented():
        target = obj.fget if isinstance(obj, property) else obj
        if inspect.isclass(target):
            if qualname in INDIRECT or any(_raises_directly(fn) for fn in _constructors(target)):
                out.append((qualname, target))
        elif _raises_directly(target) or qualname in INDIRECT:
            out.append((qualname, target))
    call = ds.engine.NaiveEngine.__call__
    out.append(("dazsubset.engine.NaiveEngine.__call__", call))
    return out


def test_issue_59_every_public_callable_that_raises_documents_it():
    missing = [q for q, obj in raisers() if "Raises" not in sections(inspect.getdoc(obj) or "")]
    assert not missing, f"raises, but has no Raises section: {', '.join(missing)}"


def test_issue_59_the_indirect_list_is_of_public_callables_that_raise():
    # Each entry is a public name, and calling it wrongly raises (an oracle for the list).
    names = {q for q, _ in documented()} | {"dazsubset.engine.NaiveEngine.__call__"}
    assert set(INDIRECT) <= names
    with pytest.raises(ds.RuleError):
        ds.require("")
    with pytest.raises(TypeError):
        ds.engine.naive(fit_step=3)
    with pytest.raises(ds.RuleError):
        ds.rules.MaxVIF(0.5)


def test_issue_59_every_returns_entry_has_a_description():
    bare = []
    for qualname, obj in documented():
        target = obj.fget if isinstance(obj, property) else obj
        body = sections(inspect.getdoc(target) or "").get("Returns", "")
        lines = [line for line in body.splitlines() if line.strip()]
        for i, line in enumerate(lines):
            if not line[0].isspace() and (i + 1 == len(lines) or not lines[i + 1][0].isspace()):
                bare.append(f"{qualname}: {line.strip()}")
    assert not bare, f"a Returns entry without a description: {'; '.join(bare)}"
