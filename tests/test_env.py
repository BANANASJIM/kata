import importlib

import pytest


@pytest.mark.parametrize("name", ["igl", "numpy", "scipy", "trimesh"])
def test_spike_dependency_imports(name: str) -> None:
    assert importlib.import_module(name)
