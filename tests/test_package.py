"""The package imports and reports the version it was installed with."""

import importlib
import importlib.metadata


def test_package_imports():
    module = importlib.import_module("dazsubset")

    assert module.__name__ == "dazsubset"


def test_version_is_the_installed_metadata_version():
    import dazsubset

    assert dazsubset.__version__ == importlib.metadata.version("dazsubset")
