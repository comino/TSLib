"""The wrappers of pretrained models and zero-shot evaluation, against stand-ins: nothing is downloaded.

A stand-in keeps the interface its library has at the pinned version, as far as the wrapper or the claim needs it, and
"forecasts" by a rule with a known answer: it continues the line through the last two values it is given.
"""
import dataclasses
import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tslib import build_model, cli


def line(x, steps):  # [B, L] -> [B, steps]
    return x[:, -1:] + (x[:, -1:] - x[:, -2:-1]) * torch.arange(1, steps + 1)


def windows(slopes=(0.5, -2.0), length=96):  # two windows of two series each: [2, length, 2]
    t = torch.arange(length, dtype=torch.float32)
    return torch.stack([torch.stack([10 + slope * t, 3 - slope * t], -1) for slope in slopes])


def after(x, steps):  # what follows the lines of windows()
    return x[:, -1:] + (x[:, -1:] - x[:, -2:-1]) * torch.arange(1, steps + 1)[:, None]


def install(monkeypatch, package, model, **names):
    module = ModuleType(package)
    vars(module).update(names)
    monkeypatch.setitem(sys.modules, package, module)
    monkeypatch.delitem(sys.modules, f"tslib.models.{model}", raising=False)  # imported again, with the stand-in


# --- TimeMoE and Sundial: their code comes with the weights and was written for transformers 4.40 -------------------

class HubCode(nn.Module):
    """The parts both models share, on transformers 4.57: generate() keeps a cache, which has lost `seen_tokens`."""
    def __init__(self):
        super().__init__()
        self.weight, self.calls = nn.Parameter(torch.ones(1)), []

    @classmethod
    def from_pretrained(cls, name, trust_remote_code=False):
        assert trust_remote_code
        return cls()

    def generate(self, inputs, max_new_tokens=None, num_samples=1):
        raise AttributeError("'DynamicCache' object has no attribute 'seen_tokens'")

    def passes(self, x, use_cache, most, heads):
        if use_cache is not False:  # config.use_cache is true
            self.generate(x)
        steps = max(head for head in heads if head <= most) if heads[0] <= most else heads[0]
        self.calls.append((x.shape[1], min(steps, most)))
        return line(x, min(steps, most)) * self.weight


class TimeMoE(HubCode):  # Maple728/TimeMoE-50M, modeling_time_moe.py: a forecast from every position, heads of 1, 8, 32, 64 steps
    def forward(self, input_ids, use_cache=None, max_horizon_length=None):
        if input_ids.dim() == 2:
            input_ids.unsqueeze_(-1)
        last = self.passes(input_ids[..., 0], use_cache, max_horizon_length or 1, [1, 8, 32, 64])
        earlier = torch.full((len(last), input_ids.shape[1] - 1, last.shape[1]), float("nan"))
        return SimpleNamespace(logits=torch.cat([earlier, last[:, None]], dim=1))


class Sundial(HubCode):  # thuml/sundial-base-128m, modeling_sundial.py: samples of one head of 720 steps
    def forward(self, input_ids, use_cache=None, num_samples=1, max_output_length=None):
        path = self.passes(input_ids, use_cache, max_output_length or 720, [720])
        shift = (torch.arange(num_samples) % 4 == 0).float()  # every fourth sample lies 1 higher: median 0, mean 1/4
        return SimpleNamespace(logits=path[:, None] + shift[:, None])


def hub_model(monkeypatch, model, pred_len, version="4.57.3"):
    code = {"TimeMoE": TimeMoE, "Sundial": Sundial}[model]
    install(monkeypatch, "transformers", model, AutoModelForCausalLM=code, __version__=version)
    return build_model(model, seq_len=96, pred_len=pred_len).eval()


@pytest.mark.parametrize("pred_len, passes", [
    (96, [(96, 64), (160, 32)]), (1, [(96, 1)]), (7, [(96 + i, 1) for i in range(7)]), (72, [(96, 64), (160, 8)])])
def test_timemoe_forecasts_on_the_pinned_transformers(monkeypatch, pred_len, passes):
    # Time-MoE (arXiv 2409.16040), algorithm 1: the longest head that does not exceed what is left of the horizon
    model, x = hub_model(monkeypatch, "TimeMoE", pred_len), windows()
    y = model(x, None, None, None)
    torch.testing.assert_close(y, after(x, pred_len), rtol=1e-3, atol=1e-2)
    assert model.model.calls == passes * 2 and not y.requires_grad  # one series after the other, each on its whole past


@pytest.mark.parametrize("pred_len, passes", [
    (96, [(96, 96)]), (1, [(96, 1)]), (720, [(96, 720)]), (1000, [(96, 720), (816, 280)])])
def test_sundial_forecasts_on_the_pinned_transformers(monkeypatch, pred_len, passes):
    # ts_generation_mixin.py of the authors: normalised by the window's mean and std + 1e-5, goes on from the median sample
    model, x = hub_model(monkeypatch, "Sundial", pred_len), windows()
    y = model(x, None, None, None)
    mean_of_samples = 0.25 * (x.std(1, keepdim=True, unbiased=False) + 1e-5)
    torch.testing.assert_close(y, after(x, pred_len) + mean_of_samples, rtol=1e-3, atol=1e-2)
    assert model.model.calls == passes * 2 and not y.requires_grad


@pytest.mark.parametrize("model", ["TimeMoE", "Sundial"])
def test_transformers_5_is_refused_with_the_way_out(monkeypatch, model):
    # with the real weights, version 5.27.1 loaded both without an error and every forecast was NaN
    with pytest.raises(ImportError, match="needs transformers 4, not 5.27.1: pip install \"transformers<5\""):
        hub_model(monkeypatch, model, 96, version="5.27.1")


# --- TimesFM --------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ForecastConfig:  # timesfm 3.0.2, configs.py
    max_context: int = 0
    max_horizon: int = 0
    normalize_inputs: bool = False
    window_size: int = 0
    per_core_batch_size: int = 1
    use_continuous_quantile_head: bool = False
    force_flip_invariance: bool = True
    infer_is_positive: bool = True
    fix_quantile_crossing: bool = False


class TimesFM:
    @classmethod
    def from_pretrained(cls, name, **_):
        return cls()

    def compile(self, config):
        self.config = config

    def forecast(self, horizon, inputs):
        x = torch.tensor(inputs)
        y = line(x, horizon)
        if self.config.infer_is_positive:  # timesfm_2p5_torch.py: a series without a negative value gets no negative forecast
            y = torch.where((x >= 0).all(-1, keepdim=True), y.clamp(min=0), y)
        return y.numpy(), None


def test_a_timesfm_forecast_falls_below_the_training_mean(monkeypatch):
    # 0 is the training mean of the scaled data; api_reference.md of timesfm: infer_is_positive=False for series that can be negative
    install(monkeypatch, "timesfm", "TimesFM", TimesFM_2p5_200M_torch=TimesFM, ForecastConfig=ForecastConfig)
    model = build_model("TimesFM", seq_len=96, pred_len=24)
    t = torch.arange(96.0)
    x = torch.stack([1 - t / 100, t / 100, -t / 100], -1)[None]  # falls towards the mean from above, rises, lies below it
    y = model(x, None, None, None)
    assert x[..., 0].min() > 0 and after(x, 24)[..., 0].min() < 0, "precondition: the mean is crossed after the window"
    torch.testing.assert_close(y, after(x, 24), rtol=1e-4, atol=1e-4)


# --- TiRex, and the experiment that runs all of them ----------------------------------------------------------------

class TiRex:
    def __init__(self):
        self.windows = []

    def forecast(self, context, prediction_length):  # tirex-ts 1.3.0, models/tirex.py: the horizon's axis goes too when it is 1
        self.windows.append(context.clone())
        quantiles = line(context, prediction_length)[..., None].expand(-1, -1, 9)
        return quantiles, quantiles[:, :, 4].squeeze(-1)


@pytest.fixture
def tirex(monkeypatch):
    stand_in = TiRex()
    install(monkeypatch, "tirex", "TiRex", load_model=lambda name: stand_in, ForecastModel=object)
    return stand_in


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("pred_len", [1, 2, 40])
def test_tirex_keeps_the_horizon(tirex, batch, pred_len):
    x = windows()[:batch]
    torch.testing.assert_close(build_model("TiRex", seq_len=96, pred_len=pred_len)(x, None, None, None), after(x, pred_len))


def zero_shot(monkeypatch, tmp_path, options):
    """run.py's zero-shot evaluation with TiRex; returns what it saved: the forecasts, the truth and the errors."""
    monkeypatch.chdir(tmp_path)
    command = f"run.py --task_name zero_shot_forecast --is_training 0 --model_id t --model TiRex --root_path . --no_use_gpu --num_workers 0 {options}"
    monkeypatch.setattr(sys, "argv", command.split())
    cli.main()
    folder, = (tmp_path / "results").iterdir()
    return [np.load(folder / f"{name}.npy") for name in ("pred", "true", "metrics")]


@pytest.mark.parametrize("pred_len", [1, 3])
def test_a_zero_shot_run_on_a_csv_scores_every_window_of_the_test_split(tirex, monkeypatch, tmp_path, pred_len):
    t = np.arange(100.0)
    pd.DataFrame({"date": pd.date_range("2024-01-01", periods=100, freq="h"), "a": t, "b": -t}).to_csv(tmp_path / "data.csv", index=False)
    pred, true, metrics = zero_shot(monkeypatch, tmp_path, f"--data custom --data_path data.csv --target b --seq_len 8 --label_len 4 --pred_len {pred_len} --batch_size 4 --inverse")
    ahead = np.arange(80, 100 - pred_len + 1)[:, None] + np.arange(pred_len)  # 70% train, 10% validation, 20% test
    np.testing.assert_allclose(true, np.stack([ahead, -ahead], -1), atol=1e-3)
    np.testing.assert_allclose(pred, true, atol=1e-3)  # lines, forecast by a line
    assert {len(x) for x in tirex.windows[:4]} == {4} and metrics[0] < 1e-3


@pytest.mark.parametrize("seq_len, horizon", [(12, "--pred_len 6"), (96, "")])  # one series is shorter than the window; all are
def test_a_zero_shot_run_on_m4_forecasts_the_held_out_steps_from_the_history(tirex, monkeypatch, tmp_path, seq_len, horizon):
    # as the authors evaluate: the horizon the competition holds out (6 years), from what precedes it
    lengths = [13, 9, 30, 20, 20]
    history = [100.0 * i + np.arange(length) for i, length in enumerate(lengths, 1)]
    held_out = [row[-1] + 2 * np.arange(1, 7) for row in history]  # grows by 2 a year, the forecast by 1
    pd.DataFrame({"M4id": [f"Y{i}" for i in range(6)], "SP": ["Yearly"] * 5 + ["Monthly"], "Frequency": 1, "Horizon": 6}).to_csv(tmp_path / "M4-info.csv")
    for name, rows in (("training.npz", history), ("test.npz", held_out)):
        table = np.full((6, max(map(len, rows))), np.nan)  # the files' format: one row per series, NaN after its end
        for row, values in zip(table, [*rows, np.full(6, 7.0)]):
            row[:len(values)] = values
        with open(tmp_path / name, "wb") as file:
            np.save(file, table)
    model, decoder = importlib.import_module("tslib.models.TiRex").Model, []
    forward = model.forward
    monkeypatch.setattr(model, "forward", lambda self, x, x_mark, dec, y_mark: decoder.append(dec) or forward(self, x, x_mark, dec, y_mark))
    pred, true, metrics = zero_shot(monkeypatch, tmp_path, f"--data m4 --seasonal_patterns Yearly --seq_len {seq_len} {horizon}")
    np.testing.assert_allclose(true[..., 0], held_out)
    np.testing.assert_allclose(pred[..., 0], [row[-1] + np.arange(1, 7) for row in history])
    assert [x.tolist() for window in tirex.windows for x in window] == [row[-seq_len:].tolist() for row in history]  # nothing filled in
    assert [dec.flatten().tolist() for dec in decoder] == [row[-6:].tolist() + [0.0] * 6 for row in history]  # for a model that reads it
    assert metrics[0] == pytest.approx(3.5) and metrics[1] == pytest.approx(91 / 6)  # errors of 1 to 6
