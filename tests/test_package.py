"""The package imports and reports the version it was installed with."""

import importlib
import importlib.metadata
import importlib.resources
import json
import tomllib
from pathlib import Path

import pytest
import yaml


def test_package_imports():
    module = importlib.import_module("dazsubset")

    assert module.__name__ == "dazsubset"


def test_version_is_the_installed_metadata_version():
    import dazsubset

    assert dazsubset.__version__ == importlib.metadata.version("dazsubset")


def test_the_package_is_marked_typed():
    # PEP 561: the public signatures are typed (#62), so the wheel ships py.typed.
    import dazsubset

    assert importlib.resources.files(dazsubset).joinpath("py.typed").is_file()


def test_the_classifiers_name_the_pythons_ci_tests():
    # The packaging review (#17): the Python versions PyPI lists are the full
    # profile's matrix, and the oldest is requires-python's lower bound.
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    workflow = root / ".github" / "workflows" / "ci.yml"
    if not workflow.is_file():  # the sdist leaves .github/ out
        pytest.skip("no .github/workflows/ci.yml beside the tests")
    ci = yaml.safe_load(workflow.read_text())
    # `test` calls the shared workflow of py-actions, whose lists are JSON.
    matrix = json.loads(ci["jobs"]["test"]["with"]["linux"])
    assert json.loads(ci["jobs"]["test"]["with"]["windows"]) == matrix
    prefix = "Programming Language :: Python :: 3."
    listed = sorted(
        c.removeprefix("Programming Language :: Python :: ")
        for c in project["classifiers"]
        if c.startswith(prefix)
    )
    assert listed == sorted(matrix)
    assert (
        project["requires-python"]
        == f">={min(matrix, key=lambda v: tuple(map(int, v.split('.'))))}"
    )
