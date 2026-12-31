"""The wrappers of pretrained models and zero-shot evaluation, against stand-ins: nothing is downloaded.

A stand-in keeps the interface its library has at the pinned version, as far as the wrapper or the claim needs it, and
"forecasts" by a rule with a known answer: it continues the line through the last two values it is given.
"""
import dataclasses
import importlib
import re
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tslib import build_model, cli, models
from tslib.data_provider.m4 import M4Meta


def line(x, steps):  # [B, L] -> [B, steps]
    return x[:, -1:] + (x[:, -1:] - x[:, -2:-1]) * torch.arange(1, steps + 1)


def windows(slopes=(0.5, -2.0), length=96):  # two windows of two series each: [2, length, 2]
    t = torch.arange(length, dtype=torch.float32)
    return torch.stack([torch.stack([10 + slope * t, 3 - slope * t], -1) for slope in slopes])


def after(x, steps):  # what follows the lines of windows()
    return x[:, -1:] + (x[:, -1:] - x[:, -2:-1]) * torch.arange(1, steps + 1)[:, None]


def install(monkeypatch, package, model, **names):
    module, wrapper = ModuleType(package), f"tslib.models.{model}"
    vars(module).update(names)
    monkeypatch.setitem(sys.modules, package, module)
    monkeypatch.setitem(sys.modules, wrapper, None)  # so that the wrapper imported next goes when the test ends
    monkeypatch.setattr(models, model, None, raising=False)
    del sys.modules[wrapper]


def test_a_stand_in_leaves_no_wrapper_behind(monkeypatch):
    monkeypatch.setitem(sys.modules, "tslib.models.TimesFM", None)
    del sys.modules["tslib.models.TimesFM"]  # as in a run that has not imported it
    monkeypatch.delattr(models, "TimesFM", raising=False)
    with pytest.MonkeyPatch.context() as patch:
        install(patch, "timesfm", "TimesFM", TimesFM_2p5_200M_torch=TimesFM, ForecastConfig=ForecastConfig)
        assert isinstance(build_model("TimesFM", seq_len=96, pred_len=24).model, TimesFM)
    assert "tslib.models.TimesFM" not in sys.modules and not hasattr(models, "TimesFM")


# --- TimeMoE and Sundial: their code comes with the weights and was written for transformers 4.40 -------------------

class HubCode(nn.Module):
    """The parts both models share, on transformers 4.57: generate() keeps a cache, which has lost `seen_tokens`."""
    def __init__(self):
        super().__init__()
        self.weight, self.calls = nn.Parameter(torch.ones(1)), []

    @classmethod
    def from_pretrained(cls, name, trust_remote_code=False, revision="main"):
        assert trust_remote_code
        model = cls()
        model.source = name, revision
        return model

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
        rank = torch.arange(num_samples) * 7 % 20 + 1  # of 20 samples, in no order; the median (the lower one) is the tenth
        shift = (rank / 10) ** 2 - 1  # median 0, mean 0.435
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
    mean_of_samples = 0.435 * (x.std(1, keepdim=True, unbiased=False) + 1e-5)
    torch.testing.assert_close(y, after(x, pred_len) + mean_of_samples, rtol=1e-3, atol=1e-2)
    assert model.model.calls == passes * 2 and not y.requires_grad


@pytest.mark.parametrize("window, spread", [([10.0, 12.0], 2 ** 0.5), ([3.0, 3.0], 1e-5), ([7.0], 1e-5), ([1e-3, 3e-3], 2e-3 / 2 ** 0.5)])
def test_timemoe_is_given_the_window_as_the_authors_normalise_it(monkeypatch, window, spread):
    # their README: mean and seqs.std(dim=-1), the deviation of a sample; a model that answers 1 then forecasts mean + std
    monkeypatch.setattr(TimeMoE, "forward", lambda self, x, use_cache=None, max_horizon_length=None: SimpleNamespace(logits=1 + 0 * x))
    x = torch.tensor(window)[None, :, None]
    y = hub_model(monkeypatch, "TimeMoE", 1)(x, None, None, None)
    torch.testing.assert_close(y, x.mean(1, keepdim=True) + spread, rtol=0, atol=5e-6)  # a constant window or a single value gets a small floor, no NaN


@pytest.mark.parametrize("model, source", [  # the commits whose forecasts were compared with the authors' own generate()
    ("TimeMoE", ("Maple728/TimeMoE-50M", "446753ee48ff3726d0606a81d0092d54acee995e")),
    ("Sundial", ("thuml/sundial-base-128m", "3212e42564493f520593e5414af4367fc4b49226"))])
def test_the_code_that_comes_with_weights_is_pinned(monkeypatch, model, source):
    assert hub_model(monkeypatch, model, 96).model.source == source


@pytest.mark.parametrize("model", ["TimeMoE", "Sundial"])
@pytest.mark.parametrize("version", ["3.5.1", "4.9.0", "4.39.3", "5.0.0rc1", "5.27.1"])
def test_a_transformers_that_cannot_run_their_code_is_refused_with_the_way_out(monkeypatch, model, version):
    # with the real weights, 4.39.3 failed on an import, and 5.27.1 loaded both without an error and forecast NaN
    with pytest.raises(ImportError, match=f'on transformers {re.escape(version)}: pip install "transformers>=4.40,<5"'):
        hub_model(monkeypatch, model, 96, version=version)


@pytest.mark.parametrize("version", ["4.40.0", "4.57.3"])
def test_a_transformers_that_runs_their_code_is_taken(monkeypatch, version):
    assert hub_model(monkeypatch, "TimeMoE", 96, version=version)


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

    def compile(self, config):  # timesfm_2p5_torch.py: rounded up to its output patches of 128 steps
        if config.use_continuous_quantile_head and -(-config.max_horizon // 128) * 128 > 1024:
            raise ValueError("Continuous quantile head is not supported for horizons > 1024.")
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


@pytest.mark.parametrize("pred_len", [1024, 1025])
def test_timesfm_forecasts_more_steps_than_its_quantile_head(monkeypatch, pred_len):
    install(monkeypatch, "timesfm", "TimesFM", TimesFM_2p5_200M_torch=TimesFM, ForecastConfig=ForecastConfig)
    x = torch.arange(96.0)[None, :, None] / 96
    torch.testing.assert_close(build_model("TimesFM", seq_len=96, pred_len=pred_len)(x, None, None, None), after(x, pred_len), rtol=1e-3, atol=1e-3)


# --- TiRex, and the experiment that runs all of them ----------------------------------------------------------------

class TiRex:
    def __init__(self):
        self.windows = []

    def forecast(self, context, prediction_length):  # tirex-ts 1.3.0, models/tirex.py: the horizon's axis goes too when it is 1
        self.windows.append(context.clone())
        quantiles = line(context, prediction_length)[..., None] + torch.arange(1, 10) / 10 - 0.5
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


@pytest.mark.parametrize("option, start", [("--label_len 4", 4), ("", 8), ("--label_len 9", 8)])  # the default is 48, the window has 8 steps
@pytest.mark.parametrize("pred_len", [1, 3])
def test_a_zero_shot_run_on_a_csv_scores_every_window_of_the_test_split(tirex, decoder, monkeypatch, tmp_path, pred_len, option, start):
    t = np.arange(100.0)
    pd.DataFrame({"date": pd.date_range("2024-01-01", periods=100, freq="h"), "a": t, "b": -t}).to_csv(tmp_path / "data.csv", index=False)
    pred, true, metrics = zero_shot(monkeypatch, tmp_path, f"--data custom --data_path data.csv --target b --seq_len 8 {option} --pred_len {pred_len} --batch_size 4 --inverse")
    ahead = np.arange(80, 100 - pred_len + 1)[:, None] + np.arange(pred_len)  # 70% train, 10% validation, 20% test
    np.testing.assert_allclose(true, np.stack([ahead, -ahead], -1), atol=1e-3)
    np.testing.assert_allclose(pred, true, atol=1e-3)  # lines, forecast by a line
    assert {len(x) for x in tirex.windows[:4]} == {4} and metrics[0] < 1e-3
    assert len(decoder[0][0]) == 4 * (start + pred_len) * 2  # windows, steps, series


def write_m4(folder, history, held_out, pattern="Yearly"):  # the files' format: one row per series, NaN after its end
    pd.DataFrame({"M4id": [f"S{i}" for i in range(len(history) + 1)], "SP": [pattern] * len(history) + ["Other"], "Frequency": 1, "Horizon": 6}).to_csv(folder / "M4-info.csv")
    for name, rows in (("training.npz", [*history, [7.0]]), ("test.npz", [*held_out, [7.0]])):  # the last row is another pattern's
        table = np.full((len(rows), max(map(len, rows))), np.nan)
        for row, values in zip(table, rows):
            row[:len(values)] = values
        with open(folder / name, "wb") as file:
            np.save(file, table)


@pytest.fixture
def decoder(tirex, monkeypatch):
    """What the wrapper, or a model that reads it, gets as decoder input and its marks: one pair of lists per batch."""
    model, seen = importlib.import_module("tslib.models.TiRex").Model, []
    forward = model.forward
    monkeypatch.setattr(model, "forward", lambda self, x, x_mark, dec, y_mark: seen.append((dec.flatten().tolist(), y_mark.flatten().tolist())) or forward(self, x, x_mark, dec, y_mark))
    return seen


@pytest.mark.parametrize("seq_len, horizon", [(12, "--pred_len 6"), (96, "")])  # one series is shorter than the window; all are
def test_a_zero_shot_run_on_m4_forecasts_the_held_out_steps_from_the_history(tirex, decoder, monkeypatch, tmp_path, seq_len, horizon):
    # as the authors evaluate: the horizon the competition holds out (6 years), from what precedes it
    lengths = [13, 9, 30, 20, 20]
    history = [100.0 * i + np.arange(length) for i, length in enumerate(lengths, 1)]
    held_out = [row[-1] + 2 * np.arange(1, 7) for row in history]  # grows by 2 a year, the forecast by 1
    write_m4(tmp_path, history, held_out)
    pred, true, metrics = zero_shot(monkeypatch, tmp_path, f"--data m4 --seasonal_patterns Yearly --seq_len {seq_len} {horizon}")
    np.testing.assert_allclose(true[..., 0], held_out)
    np.testing.assert_allclose(pred[..., 0], [row[-1] + np.arange(1, 7) for row in history])
    assert [x.tolist() for window in tirex.windows for x in window] == [row[-seq_len:].tolist() for row in history]  # nothing filled in
    assert decoder == [(row[-6:].tolist() + [0.0] * 6, [1.0] * 12) for row in history]
    assert metrics[0] == pytest.approx(3.5) and metrics[1] == pytest.approx(91 / 6)  # errors of 1 to 6


@pytest.mark.parametrize("pattern", M4Meta.seasonal_patterns)
def test_a_history_shorter_than_the_horizon_leaves_the_first_start_tokens_empty(decoder, monkeypatch, tmp_path, pattern):
    # as Dataset_M4 fills them; the held-out steps, all above 1000, never reach the model
    steps = M4Meta.horizons_map[pattern]
    history, held_out = np.arange(1.0, steps), 1001.0 + np.arange(steps)
    write_m4(tmp_path, [history], [held_out], pattern)
    _, true, _ = zero_shot(monkeypatch, tmp_path, f"--data m4 --seasonal_patterns {pattern} --seq_len 96")
    assert true.flatten().tolist() == held_out.tolist()
    assert decoder == [([0.0, *history.tolist()] + [0.0] * steps, [0.0] + [1.0] * (2 * steps - 1))]


@pytest.mark.parametrize("steps", [5, 7])
def test_a_series_without_exactly_the_held_out_steps_is_refused_by_name(tirex, monkeypatch, tmp_path, steps):
    history = [np.arange(1.0, 10.0)] * 3
    write_m4(tmp_path, history, [np.arange(6.0), np.arange(float(steps)), np.arange(6.0)])
    with pytest.raises(ValueError, match="6 steps.*test.npz.*S1$"):
        zero_shot(monkeypatch, tmp_path, "--data m4 --seasonal_patterns Yearly --seq_len 96")
    assert not tirex.windows
