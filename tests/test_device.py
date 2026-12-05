"""A model lives where its caller puts it: it does not ask for a GPU itself."""
import importlib
import re
from pathlib import Path

import pytest
import torch

from tslib import build_model, forecast

TSLIB = Path(__file__).resolve().parent.parent / "tslib"
# known and open: Times2D (its fix changes results on a GPU) and four pretrained models (need a GPU and weights to
# prove); the wavelet layer follows the device of the arguments
ASKS = {"Times2D", "Chronos", "Chronos2", "Moirai", "TimesFM", "DWT_Decomposition"}


def test_no_other_model_or_layer_chooses_a_device():
    code = {path.stem: re.sub(r"#.*", "", path.read_text()) for folder in ("models", "layers")
            for path in (TSLIB / folder).glob("*.py")}
    assert {name for name, text in code.items() if re.search(r"cuda|[\'\"]mps|is_available|torch\.accelerator", text)} == ASKS


@pytest.mark.parametrize("name", ["FiLM", "LMSAutoTSF", "MICN", "MSGNet"])
def test_a_model_built_for_the_cpu_stays_there_on_a_machine_with_a_gpu(name, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    importlib.reload(importlib.import_module(f"tslib.models.{name}"))  # FiLM chose its device at import
    model = build_model(name, seq_len=96, pred_len=24, enc_in=7, d_model=16, d_ff=32).eval()
    assert {tensor.device.type for tensor in [*model.parameters(), *model.buffers()]} == {"cpu"}
    with torch.no_grad():
        assert forecast(model, torch.randn(2, 96, 7)).shape == (2, 24, 7)


@pytest.mark.parametrize("name", ["FiLM", "LMSAutoTSF", "MICN"])
def test_the_tensors_a_forward_makes_follow_its_input(name):  # on the meta device a tensor left on the CPU raises
    model = build_model(name, seq_len=96, pred_len=24, enc_in=7, d_model=16, d_ff=32).eval().to("meta")
    assert forecast(model, torch.empty(2, 96, 7, device="meta")).device.type == "meta"
