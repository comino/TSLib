"""load_model gives the scaling as exactly as the run used it, so the steps of the page "Save and load" repeat the run."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import tslib
from tslib import default_args
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

ROWS, SEQ, PRED = 400, 48, 12


def trained(folder, monkeypatch, frame, **given):
    """The model of a run on this frame as load_model reads it, and what the run forecast for its first test window."""
    monkeypatch.chdir(folder)
    frame.assign(date=pd.date_range("2024-01-01", periods=len(frame), freq="h")).to_csv("data.csv", index=False)
    count = frame.shape[1]
    args = default_args(model="DLinear", data="custom", root_path="./", data_path="data.csv", target=frame.columns[-1], seq_len=SEQ,
                        label_len=24, pred_len=PRED, enc_in=count, dec_in=count, c_out=count, train_epochs=1, **given)
    torch.manual_seed(0)
    run = Exp_Long_Term_Forecast(args)
    run.train("run")
    run.test("run")
    return tslib.load_model("checkpoints/run"), np.load("results/run/pred.npy")[0]


@pytest.mark.parametrize("level, spread", [(1e8 + 4, 4.0), (1e6, 1.0), (0.0, 1.0)])
def test_the_documented_scaling_repeats_that_of_the_run_at_any_level(tmp_path, monkeypatch, level, spread):
    # the values swing by one deviation around the level: scaled they are -1 and 1, by hand
    signs = np.tile([-1.0, 1.0], ROWS // 2)
    frame = pd.DataFrame({"a": level + spread * signs, "b": level - spread * signs})
    model, forecast_of_the_run = trained(tmp_path, monkeypatch, frame)
    mean, std = model.scaling["mean"], model.scaling["std"]
    first = ROWS - int(ROWS * 0.2)  # the first step the run's test forecast
    window = torch.tensor(frame.to_numpy()[first - SEQ:first], dtype=torch.float32)  # exact: 1e8 and 1e8 + 8
    scaled = (window - mean) / std
    np.testing.assert_allclose(scaled, np.stack([signs, -signs], 1)[first - SEQ:first], atol=1e-6)
    with torch.no_grad():
        future = tslib.forecast(model, scaled[None])[0]
    np.testing.assert_allclose(future, forecast_of_the_run, atol=1e-5)
    np.testing.assert_allclose(future * std + mean, forecast_of_the_run.astype(float) * spread + level, rtol=0, atol=1e-4 * spread)


def test_the_scaling_is_every_digit_of_the_runs(tmp_path, monkeypatch):
    # one high step in three around a high level: neither the mean nor the deviation is a round number in binary
    values = 1e8 + np.resize([1.0, -1.0, -1.0], ROWS)
    model, forecast_of_the_run = trained(tmp_path, monkeypatch, pd.DataFrame({"a": values}))
    stored = json.loads((tmp_path / "checkpoints" / "run" / "config.json").read_text())["scaling"]
    for name in ("mean", "std"):
        assert model.scaling[name].dtype == torch.float64 and model.scaling[name].tolist() == stored[name]
    train, first = values[:int(ROWS * 0.7)], ROWS - int(ROWS * 0.2)
    window = torch.tensor(values[first - SEQ:first])[:, None]  # double precision, as the page builds it
    scaled = (window - model.scaling["mean"]) / model.scaling["std"]
    np.testing.assert_allclose(scaled[:, 0], (values[first - SEQ:first] - train.mean()) / train.std(), rtol=0, atol=1e-7)
    with torch.no_grad():
        future = tslib.forecast(model, scaled[None])[0]
    np.testing.assert_allclose(future, forecast_of_the_run, rtol=0, atol=1e-5)
    np.testing.assert_allclose(future * model.scaling["std"] + model.scaling["mean"],
                               forecast_of_the_run.astype(float) * train.std() + train.mean(), rtol=0, atol=1e-5)


class Centred(torch.nn.Module):
    """A half-precision model that takes the mean off its window first, as many of the models do."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float16))
        self.args = default_args(seq_len=8, label_len=4, pred_len=4)

    def forward(self, x, *_):
        mean = x.mean(1, keepdim=True)
        return ((x - mean).to(self.weight.dtype) * self.weight).to(x.dtype) + mean


@pytest.mark.parametrize("given, seen", [(torch.float32, torch.float32), (torch.float64, torch.float32), (torch.bfloat16, torch.bfloat16)])
def test_only_a_window_in_double_precision_is_rounded_and_only_to_single(given, seen):  # 65504 is the largest half-precision number
    future = tslib.forecast(Centred(), torch.full((1, 8, 1), 70144, dtype=given))
    assert future.dtype == seen and future.flatten().tolist() == [70144] * 4


def test_the_scaling_goes_to_a_device_without_double_precision(tmp_path, monkeypatch):
    # mocked: there is no Apple GPU here. PyTorch refuses float64 tensors on "mps"; everything else stays on the CPU
    make, refused, asked = torch.tensor, "Cannot convert a MPS Tensor to float64", []

    def tensor(value, dtype=None, device=None):
        if str(device) == "mps":
            asked.append((value, dtype))
            if dtype == torch.float64:
                raise TypeError(refused)
        return make(value, dtype=dtype)

    trained(tmp_path, monkeypatch, pd.DataFrame({"a": np.arange(400.0)}))
    stored = json.loads((tmp_path / "checkpoints" / "run" / "config.json").read_text())["scaling"]
    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *given: self)
    assert tslib.load_model("checkpoints/run", device="mps").scaling["mean"].tolist() == [139.5]  # of the first 280 rows
    assert asked == [(stored["mean"], torch.float32), (stored["std"], torch.float32)]  # both on the GPU, both single
