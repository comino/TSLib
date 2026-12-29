"""A model lives where its caller puts it: it does not ask for a GPU itself."""
import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tslib import build_model, forecast
from tslib.models import Times2D

TSLIB = Path(__file__).resolve().parent.parent / "tslib"
# known and open: four pretrained models (need a GPU and weights to prove)
ASKS = {"Chronos", "Chronos2", "Moirai", "TimesFM"}


def test_no_other_model_or_layer_chooses_a_device():
    code = {path.stem: re.sub(r"#.*|torch\.cuda\.amp\.autocast", "", path.read_text())  # mixed precision chooses no device
            for folder in ("models", "layers")
            for path in (TSLIB / folder).glob("*.py")}
    assert {name for name, text in code.items() if re.search(r"cuda|[\'\"]mps|is_available|torch\.accelerator", text)} == ASKS


@pytest.mark.parametrize("name", ["FiLM", "LMSAutoTSF", "MICN", "MSGNet", "Times2D"])
def test_a_model_built_for_the_cpu_stays_there_on_a_machine_with_a_gpu(name, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    importlib.reload(importlib.import_module(f"tslib.models.{name}"))  # FiLM chose its device at import
    model = build_model(name, seq_len=96, pred_len=24, enc_in=7, d_model=16, d_ff=32).eval()
    assert {tensor.device.type for tensor in [*model.parameters(), *model.buffers()]} == {"cpu"}
    with torch.no_grad():
        assert forecast(model, torch.randn(2, 96, 7)).shape == (2, 24, 7)


@pytest.mark.parametrize("name", ["FiLM", "LMSAutoTSF", "MICN", "Times2D"])
def test_the_tensors_a_forward_makes_follow_its_input(name):  # on the meta device a tensor left on the CPU raises
    model = build_model(name, seq_len=96, pred_len=24, enc_in=7, d_model=16, d_ff=32).eval().to("meta")
    assert forecast(model, torch.empty(2, 96, 7, device="meta")).device.type == "meta"


def times2d():
    torch.manual_seed(0)
    return build_model("Times2D", seq_len=96, pred_len=24, enc_in=3, d_model=16, d_ff=16, n_heads=2, e_layers=1)


def test_the_heatmap_weights_of_times2d_are_trained_and_saved_on_a_gpu(monkeypatch):
    # a GPU is mocked: the model's module sees one, and what it puts there lands on the meta device
    class Torch:
        cuda = SimpleNamespace(is_available=lambda: True)
        __getattr__ = staticmethod(lambda name: getattr(torch, name))
        device = staticmethod(lambda name: torch.device("meta" if name == "cuda" else name))

    monkeypatch.setattr(Times2D, "torch", Torch())
    model = times2d()
    assert "model.weights" in model.state_dict() and "model.weights" in dict(model.named_parameters())
    forecast(model, torch.randn(2, 96, 3)).pow(2).mean().backward()
    assert model.model.weights.grad.abs().min() > 0


def test_a_times2d_checkpoint_without_the_heatmap_weights_says_why():
    # what a run on a GPU used to write: the weights were drawn at random and in no checkpoint
    model, saved = times2d(), times2d().state_dict()
    model.load_state_dict(saved)
    del saved["model.weights"]
    with pytest.raises(RuntimeError, match="model.weights, .*GPU.*Train the model again"):
        model.load_state_dict(saved)
    assert model.load_state_dict(saved, strict=False).missing_keys == ["model.weights"]
    del saved["model.linear.weight"]
    saved["model.weights"] = torch.zeros(1, 2)
    with pytest.raises(RuntimeError) as other:
        model.load_state_dict(saved)
    assert "GPU" not in str(other.value)


@pytest.mark.parametrize("assign", [True, False])
def test_times2d_loads_weights_as_any_module_does(assign):
    # torch.nn.Module.load_state_dict(state_dict, strict=True, assign=False)
    saved, x = times2d().state_dict(), torch.randn(2, 96, 3)
    for load in (lambda model: model.load_state_dict(saved, True, assign), lambda model: model.load_state_dict(saved, assign=assign),
                 lambda model: model.load_state_dict(state_dict=saved, strict=True, assign=assign)):
        model = times2d().eval()
        torch.nn.init.zeros_(model.model.weights)
        assert not load(model).missing_keys
        assert torch.equal(model.model.weights, saved["model.weights"])
        assert (model.model.weights.data_ptr() == saved["model.weights"].data_ptr()) == assign
        with torch.no_grad():
            assert torch.equal(forecast(model, x), forecast(times2d().eval(), x))


def test_times2d_builds_from_arguments_without_a_task():
    # built by hand, as from the authors' code: it only forecasts, and nothing else asked for the task
    expected, args = times2d().eval(), times2d().args
    del args.task_name
    torch.manual_seed(0)
    model, x = Times2D.Model(args).eval(), torch.randn(2, 96, 3)
    with torch.no_grad():
        assert torch.equal(model(x), expected(x)) and torch.equal(model(x, None, None, None, torch.zeros_like(x)), expected(x))
