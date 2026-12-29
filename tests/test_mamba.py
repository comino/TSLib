"""Mamba and MambaSingleLayer against a stand-in for mamba_ssm, which installs with CUDA only.

The stand-in keeps the package's interface and the one check of its CUDA kernel (selective_scan.cpp, v2.2.6 and main):
"selective_scan only supports state dimension <= 256". It does not scan.
"""
import importlib
import sys
from contextlib import contextmanager
from types import ModuleType

import pytest
import torch
from torch import nn

from tests.test_model_edges import classifier
from tslib import build_model, forecast
from tslib.cli import build_parser
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast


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
def mamba_ssm():
    with stand_in():
        yield


CHILDREN = [("tslib.layers", "MambaBlock"), ("tslib.models", "Mamba"), ("tslib.models", "MambaSingleLayer")]


def forget():
    for parent, child in CHILDREN:
        sys.modules.pop(f"{parent}.{child}", None)
        vars(importlib.import_module(parent)).pop(child, None)


def trace():
    return [place.get(key) for parent, child in CHILDREN
            for place, key in ((sys.modules, f"{parent}.{child}"), (vars(importlib.import_module(parent)), child))]


@contextmanager
def stand_in():
    """mamba_ssm is the stand-in, the CUDA convolution is absent, and our modules on top of them are new; undone afterwards."""
    package, ops, interface = (ModuleType(name) for name in (
        "mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.selective_scan_interface"))
    package.Mamba, interface.selective_scan_fn = StandIn, scan
    before = trace()
    with pytest.MonkeyPatch.context() as patch:
        for module in (package, ops, interface):
            patch.setitem(sys.modules, module.__name__, module)
        patch.setitem(sys.modules, "causal_conv1d", None)  # an import of it fails
        forget()
        try:
            yield
        finally:
            forget()
            for (parent, child), module, attribute in zip(CHILDREN, before[::2], before[1::2]):
                if module is not None:
                    sys.modules[f"{parent}.{child}"] = module
                if attribute is not None:
                    setattr(importlib.import_module(parent), child, attribute)


@pytest.mark.parametrize("imported_before", [False, True])
def test_the_stand_in_leaves_no_trace(imported_before):
    if imported_before:
        build_model("Mamba")
    before = trace()
    assert any(module is not None for module in before) == imported_before
    with stand_in():
        build_model("MambaSingleLayer", num_class=4)
        build_model("Mamba")
        assert all(new is not None and new is not old for new, old in zip(trace(), before))
    assert all(now is old for now, old in zip(trace(), before))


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
    for size in (257, 2048):
        with pytest.raises(ValueError, match=r"--d_ff.*256"):
            build_model(name, d_ff=size, **CLASSES[name])


@pytest.mark.parametrize("classes", [2, 7])
def test_mambasinglelayer_scores_each_class(classes):
    assert run(build_model("MambaSingleLayer", num_class=classes)).shape == (2, classes)


def experiment(name, flags, tmp_path):
    """The experiment of a run.py command that names the model and no size of its state."""
    words = ["--is_training", "1", "--model_id", "Tiny", "--model", name, "--d_model", "16", *flags]
    if name == "MambaSingleLayer":
        return classifier(tmp_path, "Tiny", ["--task_name", "classification", "--data", "UEA", *words], channels=3)
    args = build_parser().parse_args(["--task_name", "long_term_forecast", "--data", "ETTh1", "--no_use_gpu", *words])
    return Exp_Long_Term_Forecast(args)


@pytest.mark.parametrize("flags, size", [([], 16), (["--d_ff", "256"], 256), (["--d_ff", "1"], 1)])
@pytest.mark.parametrize("name", CLASSES)
def test_a_command_runs_without_a_state_size_and_keeps_a_given_one(name, flags, size, tmp_path):
    exp = experiment(name, flags, tmp_path)
    assert state(exp.model) == exp.args.d_ff == size  # args name the run's folder and go into its config.json
    x = torch.randn(2, 48 if name == "MambaSingleLayer" else 96, exp.args.enc_in)
    if name == "MambaSingleLayer":
        assert exp.model(x, torch.ones(2, 48), None, None).shape == (2, 2)
    else:
        assert exp.model(x, torch.zeros(2, 96, 4), None, None).shape == (2, 96, 7)


@pytest.mark.parametrize("name", CLASSES)
def test_a_command_with_a_state_the_kernel_refuses_is_refused(name, tmp_path):
    with pytest.raises(ValueError, match=r"--d_ff.*256"):
        experiment(name, ["--d_ff", "257"], tmp_path)


def test_a_command_of_another_model_keeps_its_width():
    assert experiment("DLinear", [], None).args.d_ff == 2048


def test_a_model_that_only_classifies_asks_for_the_number_of_classes():
    # build_model("MambaSingleLayer") picks classification by itself, and the classes come from the data
    with pytest.raises(ValueError, match="num_class"):
        build_model("MambaSingleLayer")
