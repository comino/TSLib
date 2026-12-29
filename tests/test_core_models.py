"""Koopa, TimeMixer, TimeFilter, Autoformer's relatives and ETSformer: each test states a requirement from outside the code."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import tslib
from tslib import build_model, default_args, forecast
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.utils.tools import save_config

SMALL = dict(seq_len=96, label_len=48, pred_len=24, enc_in=3, dec_in=3, c_out=3, d_model=32, d_ff=32, n_heads=2)


def wave(frequency, steps):
    """[1, steps, 1]: a cosine with this many cycles in the window."""
    return torch.cos(2 * torch.pi * frequency * torch.arange(steps) / steps).reshape(1, steps, 1)


@pytest.fixture
def noise(tmp_path):
    """The arguments of a run on a short table of noise: no frequency stands out."""
    values = np.random.default_rng(0).normal(size=(120, 3))
    frame = pd.DataFrame(values, columns=list("abc"))
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=len(frame), freq="h"))
    frame.to_csv(tmp_path / "noise.csv", index=False)
    return dict(data="custom", root_path=str(tmp_path), data_path="noise.csv", target="c", num_workers=0, enc_in=3, dec_in=3, c_out=3)


# ---- Koopa ----

def koopa(noise, seq_len, pred_len, seed=0, **overrides):
    torch.manual_seed(seed)
    return build_model("Koopa", seq_len=seq_len, label_len=4, pred_len=pred_len, **{**noise, "batch_size": 8, **overrides}).eval()


def koopa_run(noise, tmp_path):
    return default_args(task_name="long_term_forecast", model="Koopa", seq_len=24, label_len=4, pred_len=12, batch_size=8,
                        train_epochs=1, checkpoints=str(tmp_path / "checkpoints"), **noise)


def filtered(model):
    """The frequencies the model's filter takes out of the time-variant part."""
    steps = model.input_len
    return {k for k in range(steps // 2 + 1) if model.disentanglement(wave(k, steps))[0].abs().max() < 1e-3}


def test_koopa_forecasts_after_a_reload_as_the_trained_model_did(noise, tmp_path, monkeypatch):
    # A checkpoint holds the trained model. Koopa ranks the frequencies on a shuffled loader, so each build may choose others.
    monkeypatch.chdir(tmp_path)
    assert len({frozenset(filtered(koopa(noise, 24, 12, seed))) for seed in range(8)}) > 1, "every build chooses alike: this shows nothing"
    torch.manual_seed(0)
    exp = Exp_Long_Term_Forecast(koopa_run(noise, tmp_path))
    trained = exp.train("run").eval()
    trained.args = exp.args
    exp.test("run")
    predictions = np.load("results/run/pred.npy")
    x = torch.randn(4, 24, 3)
    for seed in range(8):
        torch.manual_seed(seed)
        loaded = tslib.load_model(tmp_path / "checkpoints" / "run")
        torch.testing.assert_close(forecast(loaded, x), forecast(trained, x))
        torch.manual_seed(seed)
        Exp_Long_Term_Forecast(koopa_run(noise, tmp_path)).test("run", test=1)  # run.py --is_training 0
        np.testing.assert_allclose(np.load("results/run/pred.npy"), predictions, atol=1e-5)


def test_koopa_loads_a_checkpoint_from_before_the_mask_was_saved(noise, tmp_path):
    model = koopa(noise, 24, 12)
    weights = {name: value for name, value in model.state_dict().items() if "mask" not in name}
    torch.save(weights, tmp_path / "checkpoint.pth")
    save_config(tmp_path, model.args, data=None)
    torch.manual_seed(0)  # the same shuffle, so the same mask
    x = torch.randn(2, 24, 3)
    torch.manual_seed(0)
    torch.testing.assert_close(forecast(tslib.load_model(tmp_path), x), forecast(model, x))


@pytest.mark.parametrize("seq_len, pred_len", [(96, 96), (24, 48), (25, 25)])
def test_koopa_forecasts_as_far_as_its_window_or_further(noise, tmp_path, seq_len, pred_len):
    # run.py's default window and horizon are 96 and 96. Koopa's Koopman operator is fitted on pairs of segments.
    rows = np.random.default_rng(1).normal(size=(700, 3))
    pd.DataFrame(rows, columns=list("abc"), index=pd.date_range("2024-01-01", periods=700, freq="h")).to_csv(
        tmp_path / "noise.csv", index_label="date")
    model = koopa(noise, seq_len, pred_len)
    out = forecast(model, torch.randn(2, seq_len, 3))
    assert out.shape == (2, pred_len, 3) and out.isfinite().all()
    # the authors' scripts: seq_len = 2 * seg_len, so two segments
    assert (model.time_var_kps[0].freq, model.seg_len) == (2, (seq_len + 1) // 2)


@pytest.mark.parametrize("seq_len, pred_len", [(24, 12), (24, 5), (36, 24)])
def test_koopa_keeps_segments_as_long_as_the_horizon_where_they_worked(noise, seq_len, pred_len):
    assert koopa(noise, seq_len, pred_len).seg_len == pred_len  # as the authors' scripts, whose seg_len is the horizon


class Repeat(nn.Module):
    """Koopman dynamics that reconstruct every segment perfectly."""

    def forward(self, z, steps):
        return z, z[:, -1:].repeat(1, steps, 1)


@pytest.mark.parametrize("seq_len, pred_len", [(10, 4), (25, 12), (11, 10), (24, 12)])
def test_koopa_subtracts_the_reconstruction_step_by_step(noise, seq_len, pred_len):
    # Koopa paper, residual = input - reconstruction: a perfect reconstruction is the input itself, also if padded.
    predictor = koopa(noise, seq_len, pred_len).time_var_kps[0]
    predictor.encoder = predictor.decoder = nn.Identity()
    predictor.dynamics = Repeat()
    x = torch.arange(seq_len * 3.).reshape(1, seq_len, 3)
    reconstruction, prediction = predictor(x)
    assert torch.equal(reconstruction, x)
    assert torch.equal(prediction, x[:, -pred_len:])  # the last segment again


@pytest.mark.parametrize("seq_len", [24, 25])
def test_koopa_splits_windows_of_any_length_by_frequency(noise, seq_len):
    model = koopa(noise, seq_len, 12)
    masked = filtered(model)
    assert len(masked) == int((seq_len // 2 + 1) * 0.2)
    for k in range(seq_len // 2 + 1):  # a wave of one frequency goes to one side whole
        variant, invariant = model.disentanglement(wave(k, seq_len))
        torch.testing.assert_close(invariant if k in masked else variant, wave(k, seq_len), atol=1e-5, rtol=0)
    assert forecast(model, torch.randn(2, seq_len, 3)).shape == (2, 12, 3)


# ---- TimeMixer ----

def timemixer(**overrides):
    torch.manual_seed(0)
    return build_model("TimeMixer", **{**SMALL, **dict(down_sampling_layers=2, down_sampling_window=2, down_sampling_method="avg"),
                                       **overrides}).eval()


@pytest.mark.parametrize("channel_independence", [0, 1])
@pytest.mark.parametrize("task", ["imputation", "anomaly_detection"])
def test_timemixer_returns_steps_by_series(task, channel_independence):
    # Both tasks compare the output with the window [batch, seq_len, series], entry by entry.
    model = timemixer(task_name=task, channel_independence=channel_independence, pred_len=0, label_len=0)
    x = torch.randn(2, 96, 3) + torch.tensor([0., 100., 200.])  # each series around its own level
    seen = {}
    model.projection_layer.register_forward_hook(lambda _, inputs, output: seen.update(out=output))
    with torch.no_grad():
        out = model(x, None, None, None, torch.ones_like(x))
    # the projection gives [batch, step, series], or [batch * series, step, 1] if channel independent; undo the scaling
    projected = seen["out"].reshape(2, 3, 96).transpose(1, 2) if channel_independence else seen["out"]
    scale = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
    torch.testing.assert_close(out, projected * scale + x.mean(1, keepdim=True), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("seq_len", [72, 96, 100])  # scales of 72, 36, 18, 9; 96, ..., 12; 100, 50, 25, 12 steps
def test_timemixer_dft_decomp_forecasts_from_windows_with_odd_scales(seq_len):
    model = timemixer(decomp_method="dft_decomp", seq_len=seq_len, down_sampling_layers=3)
    assert forecast(model, torch.randn(2, seq_len, 3)).isfinite().all()


@pytest.mark.parametrize("steps", [24, 25])
def test_dft_decomposition_gives_a_wave_to_the_season_and_the_mean_to_the_trend(steps):
    from tslib.models.TimeMixer import DFT_series_decomp
    season, trend = DFT_series_decomp(top_k=2)(wave(3, steps) + 5)
    torch.testing.assert_close(season, wave(3, steps), atol=1e-4, rtol=0)
    torch.testing.assert_close(trend, torch.full((1, steps, 1), 5.), atol=1e-4, rtol=0)


# ---- Autoformer ----

@pytest.mark.parametrize("steps", [8, 9, 28, 29])
def test_autocorrelation_is_the_circular_correlation_at_every_lag(steps):
    # Autoformer paper: R(lag) = sum over t of q(t) k(t - lag), here summed directly; indices wrap around.
    from tslib.layers.AutoCorrelation import AutoCorrelation
    torch.manual_seed(0)
    q, k = torch.randn(2, 1, steps, 2, 3)
    _, found = AutoCorrelation(factor=1, attention_dropout=0., output_attention=True).eval()(q, k, k, None)
    by_hand = torch.stack([(q * k.roll(lag, dims=1)).sum(1) for lag in range(steps)], dim=1)
    torch.testing.assert_close(found, by_hand, atol=1e-4, rtol=0)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("steps", [28, 29])
def test_autocorrelation_aligns_a_shifted_series_at_every_lag(steps, training):
    # Time delay aggregation: the queries are the values, lag steps later; with one lag kept the output is the values rolled by it.
    from tslib.layers.AutoCorrelation import AutoCorrelation
    torch.manual_seed(0)
    layer = AutoCorrelation(factor=0.4, attention_dropout=0.).train(training)  # int(0.4 * log(steps)) = 1 lag
    values = torch.randn(1, steps, 1, 4)
    wrong = [lag for lag in range(steps) if not torch.allclose(
        layer(values.roll(lag, dims=1), values, values, None)[0], values.roll(-lag, dims=1), atol=1e-5)]
    assert not wrong


# ---- label_len 0 ----

@pytest.mark.parametrize("name", ["Autoformer", "FEDformer", "Nonstationary_Transformer"])
@pytest.mark.parametrize("label_len", [0, 1, 48])
@pytest.mark.parametrize("marks", [True, False])
def test_decoder_starts_from_label_len_steps(name, label_len, marks):
    # run.py --label_len: "start token length". The decoder reads those steps and then the pred_len it fills.
    torch.manual_seed(0)
    np.random.seed(0)
    model = build_model(name, **{**SMALL, "label_len": label_len}).eval()
    seen = {}
    model.dec_embedding.register_forward_pre_hook(lambda _, inputs: seen.update(values=inputs[0]))
    model.decoder.register_forward_pre_hook(lambda _, inputs, named: seen.update(named), with_kwargs=True)
    x, stamps = torch.randn(2, 96, 3), torch.rand(2, 96 + 24, 4)
    out = forecast(model, x, *((stamps[:, :96], stamps[:, 96 - label_len:]) if marks else ()))
    assert seen["values"].shape == (2, label_len + 24, 3) and out.shape == (2, 24, 3)
    assert not seen["values"][:, label_len:].any()  # nothing is known about the horizon
    if name == "Nonstationary_Transformer":
        scaled = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        torch.testing.assert_close(seen["values"][:, :label_len], scaled[:, 96 - label_len:])
    else:  # season + trend are the series; the trend goes on at the window's mean
        torch.testing.assert_close(seen["values"][:, :label_len] + seen["trend"][:, :label_len], x[:, 96 - label_len:])
        torch.testing.assert_close(seen["trend"][:, label_len:], x.mean(1, keepdim=True).repeat(1, 24, 1))


@pytest.mark.parametrize("name", ["Autoformer", "FEDformer", "Nonstationary_Transformer"])
def test_a_label_len_beyond_the_window_starts_from_the_whole_window(name):  # there are no earlier steps
    torch.manual_seed(0)
    np.random.seed(0)
    model, seen = build_model(name, **{**SMALL, "label_len": 120}).eval(), {}
    model.dec_embedding.register_forward_pre_hook(lambda _, inputs: seen.update(values=inputs[0]))
    assert model(torch.randn(2, 96, 3), None, torch.zeros(2, 144, 3), None).shape == (2, 24, 3)
    assert seen["values"].shape == (2, 96 + 24, 3)


# ---- ETSformer ----

class IndexesLikeCuda(TorchDispatchMode):
    """The "meta" device stands in for CUDA: it refuses to mix its tensors with the CPU's and computes no values. This adds
    the one refusal it lacks, in PyTorch's words."""

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if function is torch.ops.aten.index.Tensor:
            if any(index is not None and index.device.type != "cpu" and index.device != args[0].device for index in args[1]):
                raise RuntimeError(f"indices should be either on cpu or on the same device as the indexed tensor ({args[0].device})")
        return function(*args, **(kwargs or {}))


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("seq_len", [96, 97])
def test_etsformer_runs_on_a_gpu(seq_len, training):
    model = build_model("ETSformer", **{**SMALL, "seq_len": seq_len}).to("meta").train(training)
    with IndexesLikeCuda():
        out = forecast(model, torch.randn(2, seq_len, 3, device="meta"))
    assert out.device.type == "meta" and out.shape == (2, 24, 3)


@pytest.mark.parametrize("steps", [24, 25])
def test_etsformer_season_continues_a_wave(steps):
    # ETSformer paper, frequency attention: the strongest frequencies are extrapolated over window and horizon.
    from tslib.layers.ETSformer_EncDec import FourierLayer
    t = torch.arange(steps + 7.)
    x = torch.cos(2 * torch.pi * 3 * t / steps + 0.5).reshape(1, -1, 1)
    torch.testing.assert_close(FourierLayer(1, 7, k=1)(x[:, :steps]), x, atol=1e-4, rtol=0)
