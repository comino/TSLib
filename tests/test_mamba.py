"""Mamba and MambaSingleLayer against a stand-in for mamba_ssm, which installs with CUDA only.

The stand-in keeps the package's interface and the one check of its CUDA kernel (selective_scan.cpp, v2.2.6 and main):
"selective_scan only supports state dimension <= 256". It does not scan.
"""
import importlib
import sys
from types import ModuleType

import pytest
import torch
from torch import nn

from tslib import build_model, default_args, forecast


def scan(x, delta, A, B, C, D=None, **_):
    if A.shape[1] > 256:
        raise RuntimeError("selective_scan only supports state dimension <= 256")
    return x


class StandIn(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.A_log = nn.Parameter(torch.zeros(d_model * expand, d_state))

    def forward(self, x):
        return scan(x, None, self.A_log, None, None)


@pytest.fixture(autouse=True)
def mamba_ssm(monkeypatch):
    package, ops, interface = (ModuleType(name) for name in (
        "mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.selective_scan_interface"))
    package.Mamba, interface.selective_scan_fn = StandIn, scan
    for module in (package, ops, interface):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    ours = ["tslib.layers.MambaBlock", "tslib.models.Mamba", "tslib.models.MambaSingleLayer"]
    for name in ours:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield
    for name in ours:  # the next test file must not see a model built on the stand-in
        sys.modules.pop(name, None)


CLASSES = {"Mamba": {}, "MambaSingleLayer": dict(num_class=4)}


def run(model):
    x = torch.randn(2, 96, 7)
    if model.args.task_name == "classification":
        return model(x, torch.ones(2, 96), None, None)
    return forecast(model, x, torch.zeros(2, 96, 4), torch.zeros(2, 144, 4))


def state(model):
    return next(p for name, p in model.named_parameters() if name.endswith("A_log")).shape[1]


@pytest.mark.parametrize("name, shape", [("Mamba", (2, 96, 7)), ("MambaSingleLayer", (2, 4))])
def test_the_model_of_build_model_runs_without_a_state_size_given(name, shape):
    model = build_model(name, **CLASSES[name])  # --d_ff is the size of the state; run.py's default is 2048
    assert run(model).shape == shape
    assert state(model) == 16  # mamba_ssm's own default, and what the forecasting scripts pass


@pytest.mark.parametrize("size", [1, 16, 256])
@pytest.mark.parametrize("name", CLASSES)
def test_a_state_size_the_kernel_takes_is_kept(name, size):
    model = build_model(name, d_ff=size, **CLASSES[name])
    assert state(model) == size
    run(model)


@pytest.mark.parametrize("name", CLASSES)
def test_a_state_size_the_kernel_refuses_is_refused_when_the_model_is_built(name):
    # run.py --model Mamba without --d_ff: the experiments take the command line's 2048 as given
    model_class = importlib.import_module(f"tslib.models.{name}").Model
    task = "classification" if name == "MambaSingleLayer" else "long_term_forecast"
    for size in (257, default_args().d_ff):
        with pytest.raises(ValueError, match=r"--d_ff.*256"):
            model_class(default_args(model=name, task_name=task, d_ff=size, **CLASSES[name]))


def test_a_model_that_only_classifies_asks_for_the_number_of_classes():
    # build_model("MambaSingleLayer") picks classification by itself, and the classes come from the data
    with pytest.raises(ValueError, match="num_class"):
        build_model("MambaSingleLayer")
