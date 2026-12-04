"""The modules the other tests build on import with requirements-test.txt alone."""
import importlib

import pytest


@pytest.mark.parametrize("module", [
    "data_provider.data_factory",
    "exp.exp_classification",
    "layers.Embed",
    "models.DLinear",
])
def test_imports(module):
    importlib.import_module(module)
