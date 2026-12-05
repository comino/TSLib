"""The modules the other tests build on import with requirements-test.txt alone."""
import importlib

import pytest


@pytest.mark.parametrize("module", [
    "tslib.data_provider.data_factory",
    "tslib.exp.exp_classification",
    "tslib.layers.Embed",
    "tslib.models.DLinear",
])
def test_imports(module):
    importlib.import_module(module)
