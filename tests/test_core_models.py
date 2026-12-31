"""Koopa, TimeMixer, TimeFilter, Autoformer's relatives and ETSformer: each test states a requirement from outside the code."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import tslib
from tslib import build_model, default_args, forecast
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.layers.FourierCorrelation import FourierBlock
from tslib.models import FEDformer
from tslib.utils import recipe
from tslib.utils.tools import save_config

ROOT = Path(__file__).resolve().parent.parent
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


def ranks(monkeypatch, *frequencies):
    """Koopa's next builds rank these frequencies highest, as another order of the training windows may."""
    monkeypatch.setattr("tslib.models.Koopa.Model._get_mask_spectrum", lambda *_: torch.tensor(frequencies))


def test_koopa_forecasts_after_a_reload_as_the_trained_model_did(noise, tmp_path, monkeypatch):
    # A checkpoint holds the trained model. Koopa ranks the frequencies on a shuffled loader, so each build may choose others.
    monkeypatch.chdir(tmp_path)
    assert len({frozenset(filtered(koopa(noise, 24, 12, seed))) for seed in range(8)}) > 1, "every build chooses alike: this shows nothing"
    ranks(monkeypatch, 3, 5)
    exp = Exp_Long_Term_Forecast(koopa_run(noise, tmp_path))
    trained = exp.train("run").eval()
    trained.args = exp.args
    exp.test("run")
    written, x = tmp_path / "results/run/pred.npy", torch.randn(4, 24, 3)
    predictions = np.load(written)
    ranks(monkeypatch, 7, 9)
    loaded = tslib.load_model(tmp_path / "checkpoints" / "run")
    assert filtered(loaded) == {3, 5}
    torch.testing.assert_close(forecast(loaded, x), forecast(trained, x))
    written.unlink()
    again = Exp_Long_Term_Forecast(koopa_run(noise, tmp_path))
    again.test("run", test=1)  # run.py --is_training 0
    assert filtered(again.model) == {3, 5}
    np.testing.assert_allclose(np.load(written), predictions, atol=1e-5)


@pytest.mark.parametrize("door", ["load_model", "--is_training 0", "--init"])
@pytest.mark.parametrize("saved_mask", [True, False])
def test_koopa_says_that_the_mask_of_an_older_checkpoint_is_lost(noise, tmp_path, monkeypatch, caplog, door, saved_mask):
    # Older checkpoints hold no mask: they load, but nothing can tell which frequencies the trained model used.
    monkeypatch.chdir(tmp_path)
    ranks(monkeypatch, 3, 5)
    folder, model = tmp_path / "checkpoints" / "run", koopa(noise, 24, 12)
    folder.mkdir(parents=True)
    torch.save({name: value for name, value in model.state_dict().items() if saved_mask or "mask" not in name}, folder / "checkpoint.pth")
    save_config(folder, model.args, data=None)
    ranks(monkeypatch, 7, 9)
    if door == "load_model":
        loaded = tslib.load_model(folder)
    else:
        exp = Exp_Long_Term_Forecast(koopa_run(noise, tmp_path))
        exp.test("run", test=1) if door == "--is_training 0" else recipe.start(exp.model, folder / "checkpoint.pth")
        loaded = exp.model
    assert torch.equal(loaded.time_inv_encoder.layers[0].weight, model.time_inv_encoder.layers[0].weight)
    assert filtered(loaded) == ({3, 5} if saved_mask else {7, 9})
    assert ("cannot be recovered" in caplog.text and "may differ" in caplog.text) == (not saved_mask)


def test_run_py_says_that_the_mask_is_lost(noise, tmp_path):  # the experiments switch Python's warnings off
    folder = tmp_path / "checkpoints"
    command = [sys.executable, "-m", "tslib.cli", "--task_name", "long_term_forecast", "--model", "Koopa", "--model_id", "t", "--no_use_gpu",
               "--seq_len", "24", "--label_len", "4", "--pred_len", "12", "--batch_size", "8", "--train_epochs", "1"]
    command += [word for name, value in noise.items() for word in (f"--{name}", str(value))]

    def run(training):
        done = subprocess.run([*command, "--is_training", training], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stderr

    assert "cannot be recovered" not in run("1")
    checkpoint = next(folder.glob("*/checkpoint.pth"))
    torch.save({name: value for name, value in torch.load(checkpoint, weights_only=True).items() if "mask" not in name}, checkpoint)
    written = next(tmp_path.glob("results/*/pred.npy"))
    written.unlink()
    assert "cannot be recovered" in run("0") and written.exists()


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


class Numbered(nn.Module):
    """Koopman dynamics that reconstruct each value plus 10 and predict segments filled with their number: 1, 2, ..."""

    def forward(self, z, steps):
        return z + 10, torch.arange(1., steps + 1).reshape(1, steps, 1).expand(len(z), steps, z.shape[-1])


@pytest.mark.parametrize("seq_len, pred_len, expected", [
    (24, 48, [1] * 12 + [2] * 12 + [3] * 12 + [4] * 12), (24, 30, [1] * 12 + [2] * 12 + [3] * 6), (10, 4, [1] * 4)])
def test_koopa_passes_on_what_its_dynamics_give(noise, seq_len, pred_len, expected):
    # Koopa paper, equation 13: the segments in their order; the output is cut to the horizon.
    model = koopa(noise, seq_len, pred_len)
    predictor, seen = model.time_var_kps[0], []
    predictor.encoder = predictor.decoder = nn.Identity()
    predictor.dynamics = Numbered()
    x = torch.randn(2, seq_len, 3)
    reconstruction, prediction = predictor(x)
    torch.testing.assert_close(reconstruction, x + 10)
    assert torch.equal(prediction, torch.tensor(expected, dtype=torch.float).reshape(1, pred_len, 1).expand(2, pred_len, 3))
    model.disentanglement.register_forward_hook(lambda _, inputs, output: seen.append((inputs[0].clone(), *output)))
    forecast(model, x)
    (window, variant, _), (residual, _, _) = seen[:2]
    torch.testing.assert_close(residual, window - (variant + 10))  # the next block gets the input less the reconstruction


@pytest.mark.parametrize("steps", [24, 25])
def test_koopa_filter_parts_the_frequencies_of_its_mask_from_the_rest(steps):
    # Koopa paper, equation 6: the masked frequencies are the time-invariant part, all others the time-variant one.
    from tslib.models.Koopa import FourierFilter
    masked, others = wave(3, steps), wave(5, steps) + 2 * wave(12, steps)  # 12 is the highest of both lengths
    variant, invariant = FourierFilter(torch.tensor([3]))(masked + others)
    torch.testing.assert_close(variant, others, atol=1e-5, rtol=0)
    torch.testing.assert_close(invariant, masked, atol=1e-5, rtol=0)


@pytest.mark.parametrize("seq_len", [24, 25])
def test_koopa_splits_windows_of_any_length_by_frequency(noise, seq_len):
    model = koopa(noise, seq_len, 12)
    masked = filtered(model)
    assert len(masked) == int((seq_len // 2 + 1) * 0.2)
    for k in range(seq_len // 2 + 1):  # a wave of one frequency goes to one side whole
        variant, invariant = model.disentanglement(wave(k, seq_len))
        torch.testing.assert_close(invariant if k in masked else variant, wave(k, seq_len), atol=1e-5, rtol=0)
    assert forecast(model, torch.randn(2, seq_len, 3)).shape == (2, 12, 3)


def test_koopa_dynamics_go_on_after_the_last_segment():
    # Koopa paper, equation 12: the operator that takes each segment to the next one is applied to the last one, again and again
    from tslib.models.Koopa import KPLayer
    z = torch.tensor([1., 2., 4.], dtype=torch.float64).reshape(1, 3, 1)  # each is twice the one before
    reconstruction, prediction = KPLayer()(z, 2)
    torch.testing.assert_close(reconstruction, z)
    torch.testing.assert_close(prediction.flatten(), z.new_tensor([8., 16.]))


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


@pytest.mark.parametrize("channel_independence", [0, 1])
def test_timemixer_fills_missing_values_in_place(channel_independence):
    # exp_imputation scores the missing entries only: they are 0 in the input, and mean and deviation come from the others.
    model = timemixer(task_name="imputation", channel_independence=channel_independence, pred_len=0, label_len=0)
    x, seen = torch.randn(2, 96, 3) + torch.tensor([0., 100., 200.]), {}
    observed = torch.rand(2, 96, 3) > torch.tensor([0.1, 0.4, 0.7])
    model.projection_layer.register_forward_hook(lambda _, inputs, output: seen.update(out=output))
    with torch.no_grad():
        out = model(x.masked_fill(~observed, 0), None, None, None, observed.float())
    for window in range(2):
        for series in range(3):
            values, missing = x[window, observed[window, :, series], series], ~observed[window, :, series]
            assert 0 < missing.sum() < 96
            projected = seen["out"][window * 3 + series, :, 0] if channel_independence else seen["out"][window, :, series]
            expected = projected * torch.sqrt(values.var(unbiased=False) + 1e-5) + values.mean()
            torch.testing.assert_close(out[window, missing, series], expected[missing], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("channel_independence", [0, 1])
@pytest.mark.parametrize("method", ["avg", "max", "conv"])
@pytest.mark.parametrize("seq_len, scales", [(100, [100, 50, 25, 12]), (96, [96, 48, 24, 12]), (99, [99, 49, 24, 12])])
def test_timemixer_scales_values_and_time_features_alike(seq_len, scales, method, channel_independence):
    # A scale has half the steps of the one before, rounded down as its layers are sized; its step i begins at step i * 2 ** scale.
    model = timemixer(seq_len=seq_len, down_sampling_layers=3, down_sampling_method=method, channel_independence=channel_independence)
    seen, stamps = [], torch.rand(1, seq_len + 24, 4).expand(2, -1, -1)  # which window a series' features belong to is another matter
    model.enc_embedding.register_forward_pre_hook(lambda _, inputs: seen.append(inputs))
    out = forecast(model, torch.randn(2, seq_len, 3), stamps[:, :seq_len], stamps[:, seq_len - 48:])
    out.sum().backward()
    assert out.shape == (2, 24, 3) and out.isfinite().all()
    assert [values.shape[1] for values, _ in seen] == scales
    for scale, (_, marks) in enumerate(seen):
        assert torch.equal(marks, stamps[:1, :seq_len:2 ** scale][:, :scales[scale]].expand_as(marks))


def test_a_forecaster_fits_timemixer_on_dates_with_a_window_of_odd_scales():
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 1)), index=pd.date_range("2024-01-01", periods=200, freq="h"))
    model = tslib.Forecaster("TimeMixer", pred_len=4, seq_len=100, train_epochs=1, verbose=False, d_model=8, d_ff=8, e_layers=1,
                             down_sampling_layers=3, down_sampling_window=2, down_sampling_method="avg")
    assert np.isfinite(model.fit(frame).predict()).all().all()


@pytest.mark.parametrize("seq_len", [72, 96, 100])  # scales of 72, 36, 18, 9; 96, ..., 12; 100, 50, 25, 12 steps
def test_timemixer_dft_decomp_forecasts_from_windows_with_odd_scales(seq_len):
    model = timemixer(decomp_method="dft_decomp", seq_len=seq_len, down_sampling_layers=3)
    assert forecast(model, torch.randn(2, seq_len, 3)).isfinite().all()


@pytest.mark.parametrize("frequency", [3, 12])  # 12 is the highest of both lengths
@pytest.mark.parametrize("steps", [24, 25])
def test_dft_decomposition_gives_a_wave_to_the_season_and_the_mean_to_the_trend(steps, frequency):
    from tslib.models.TimeMixer import DFT_series_decomp
    season, trend = DFT_series_decomp(top_k=2)(wave(frequency, steps) + 5)
    torch.testing.assert_close(season, wave(frequency, steps), atol=1e-4, rtol=0)
    torch.testing.assert_close(trend, torch.full((1, steps, 1), 5.), atol=1e-4, rtol=0)


def test_timemixer_adds_the_forecasts_of_its_scales():
    # TimeMixer paper, equation 6: the output is the sum of the scales' forecasts, here 2 and 5
    model = timemixer(down_sampling_layers=1, channel_independence=1, use_norm=0)
    with torch.no_grad():
        for weights in model.parameters():
            weights.zero_()
        for layer, constant in zip(model.predict_layers, (2, 5)):
            layer.bias.fill_(constant)
        model.projection_layer.weight[0, 0] = 1
        torch.testing.assert_close(forecast(model, torch.zeros(1, 96, 3)), torch.full((1, 24, 3), 7.))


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


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("steps", [1, 2])
def test_autocorrelation_aggregates_a_series_of_one_or_two_steps(steps, training):
    # Autoformer paper: k = floor(c * log L) lags, with weights that sum to 1. Below e steps that is no lag; one is the least.
    from tslib.layers.AutoCorrelation import AutoCorrelation
    constant = torch.full((2, steps, 2, 3), 7.)  # any lag gives it back
    layer = AutoCorrelation(factor=1, attention_dropout=0.).train(training)
    torch.testing.assert_close(layer(constant, constant, constant, None)[0], constant)
    full = layer.time_delay_agg_full(constant.permute(0, 2, 3, 1), torch.randn(2, 2, 3, steps))
    torch.testing.assert_close(full, constant.permute(0, 2, 3, 1))


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("factor", [1, 3, 5])
@pytest.mark.parametrize("pred_len", range(1, 9))
def test_autoformer_forecasts_short_horizons_without_start_steps(pred_len, factor, training):
    # c * log L exceeds L where L is small (4 lags of 3 steps for c = 4); a series has no more lags than steps.
    from tslib.layers.AutoCorrelation import AutoCorrelation
    torch.manual_seed(0)
    model = build_model("Autoformer", **{**SMALL, "label_len": 0, "pred_len": pred_len, "factor": factor}).train(training)
    out = forecast(model, torch.randn(2, 96, 3))
    out.pow(2).sum().backward()
    assert out.shape == (2, pred_len, 3) and out.isfinite().all()
    constant = torch.full((2, pred_len, 2, 3), 7.)
    layer = AutoCorrelation(factor=factor, attention_dropout=0.).train(training)
    torch.testing.assert_close(layer(constant, constant, constant, None)[0], constant)
    full = layer.time_delay_agg_full(constant.permute(0, 2, 3, 1), torch.randn(2, 2, 3, pred_len))
    torch.testing.assert_close(full, constant.permute(0, 2, 3, 1))


# ---- label_len 0 ----

@pytest.mark.parametrize("name", ["Autoformer", "FEDformer", "Nonstationary_Transformer"])
@pytest.mark.parametrize("marks", [True, False])
@pytest.mark.parametrize("seq_len, pred_len", [(96, 1), (96, 2), (192, 2), (336, 4), (96, 24)])
def test_a_decoder_without_start_steps_reads_the_encoder(name, seq_len, pred_len, marks):
    # The decoder gets nothing of the window but its mean, so windows of the same mean differ through the encoder only.
    torch.manual_seed(0)
    np.random.seed(44)
    model = build_model(name, **{**SMALL, "seq_len": seq_len, "label_len": 0, "pred_len": pred_len, "dropout": 0.})
    x, stamps = torch.randn(2, seq_len, 3), torch.rand(1, seq_len + pred_len, 4).expand(2, -1, -1)
    x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True, unbiased=False)
    given = (stamps[:, :seq_len], stamps[:, seq_len:]) if marks else ()
    out = forecast(model.train(), x, *given)
    out.pow(2).sum().backward()
    assert out.shape == (2, pred_len, 3) and out.isfinite().all()
    assert all(weight.grad.isfinite().all() for weight in model.parameters() if weight.grad is not None)
    with torch.no_grad():
        out = forecast(model.eval(), x, *given)
    assert (out[0] - out[1]).abs().max() > 1e-6


@pytest.mark.parametrize("pred_len", [1, 2])
def test_the_wavelet_fedformer_reads_the_encoder_for_the_shortest_horizons(pred_len):
    from tslib.models.FEDformer import Model
    torch.manual_seed(0)
    args = default_args(model="FEDformer", **{**SMALL, "label_len": 0, "pred_len": pred_len, "dropout": 0.})
    x = torch.randn(2, 96, 3)
    x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True, unbiased=False)  # the decoder sees equal windows
    with torch.no_grad():
        out = Model(args, version="Wavelets").eval()(x, None, torch.zeros(2, pred_len, 3), None)
    assert out.shape == (2, pred_len, 3) and out.isfinite().all()
    assert (out[0] - out[1]).abs().max() > 1e-6


@pytest.mark.parametrize("steps", [1, 2, 3, 4])
def test_wavelet_cross_attention_trains_on_keys_of_the_shortest_series(steps):
    from tslib.layers.MultiWaveletCorrelation import MultiWaveletCross
    torch.manual_seed(0)
    layer = MultiWaveletCross(16, 16, steps, 96, modes=32, c=4, ich=16)
    queries, keys = torch.randn(2, steps, 2, 8), torch.randn(2, 96, 2, 8, requires_grad=True)
    out = layer(queries, keys, keys)[0]
    out.pow(2).sum().backward()
    assert out.shape == (2, steps, 16) and out.isfinite().all()
    assert keys.grad is not None and keys.grad.isfinite().all() and keys.grad[:, :steps].any()


@pytest.mark.parametrize("settings", [dict(label_len=12), dict(label_len=0), dict(label_len=0, pred_len=0, task_name="imputation")])
def test_fedformer_loads_the_frequencies_of_its_checkpoints(settings):
    np.random.seed(0)
    trained, fresh = (build_model("FEDformer", **{**SMALL, "seq_len": 192, "pred_len": 80, **settings}) for _ in range(2))
    drawn = [[module.index for module in model.modules() if isinstance(module, FourierBlock)] for model in (trained, fresh)]
    assert drawn[0] != drawn[1]
    fresh.load_state_dict(trained.state_dict())
    assert [module.index for module in fresh.modules() if isinstance(module, FourierBlock)] == drawn[0]


def fedformer(**settings):
    """With start steps the decoder's frequencies are drawn from half the window and the horizon."""
    np.random.seed(0)
    return build_model("FEDformer", **{**SMALL, "seq_len": 192, "label_len": 96, "pred_len": 64, **settings})


@pytest.mark.parametrize("lost", ["self_attention.inner_correlation.modes", "cross_attention.inner_correlation.modes_q"])
def test_fedformer_refuses_a_checkpoint_whose_frequencies_its_decoder_lacks(lost, tmp_path):
    # Without start steps the decoder has 64 steps, so frequencies 0 to 32; the checkpoint's go up to 79. Skipped, they would
    # leave a forecast that ignores part of what was trained.
    model, state = fedformer(label_len=0), fedformer().state_dict()
    names = [name for name in state if name.startswith("decoder.") and name.endswith((".modes", ".modes_q"))]
    assert len(names) == 2 and all(state[name].max() > 32 for name in names)
    for name in names:
        if lost not in name:
            state[name] = torch.arange(32)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    for strict in (True, False):  # --init loads without strict
        with pytest.raises(RuntimeError, match="label_len 0.*train"):
            model.load_state_dict(state, strict=strict)
        assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    torch.save(state, tmp_path / "checkpoint.pth")
    save_config(tmp_path, model.args)
    with pytest.raises(RuntimeError, match="label_len 0.*train"):
        tslib.load_model(tmp_path)


def fitting(state, queries):
    """The state with decoder frequencies that 64 steps have, 0 to 32."""
    for name in state:
        if name.startswith("decoder.") and name.endswith((".modes", ".modes_q")):
            state[name] = queries if name.endswith("_q") else torch.arange(1, 33)
    return state


def test_fedformer_loads_a_checkpoint_whose_frequencies_fit():
    queries = torch.tensor([0, *range(2, 33)])
    model = fedformer(label_len=0)
    model.load_state_dict(fitting(fedformer().state_dict(), queries))
    assert model.decoder.layers[0].self_attention.inner_correlation.index == list(range(1, 33))
    assert model.decoder.layers[0].cross_attention.inner_correlation.index_q == queries.tolist()


def test_fedformer_without_start_steps_refuses_queries_without_frequency_0(tmp_path):
    # Without start steps and time features the queries are constant: with these the forecast would know the window by its mean alone.
    model, state = fedformer(label_len=0), fitting(fedformer().state_dict(), torch.arange(1, 33))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    for strict in (True, False):
        with pytest.raises(RuntimeError, match="modes_q.*not read the window"):
            model.load_state_dict(state, strict=strict)
        assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    torch.save(state, tmp_path / "checkpoint.pth")
    save_config(tmp_path, model.args)
    with pytest.raises(RuntimeError, match="modes_q.*not read the window"):
        tslib.load_model(tmp_path)


def test_fedformer_with_few_decoder_steps_reads_the_window_or_is_refused():
    # Two decoder steps have the frequencies 0 and 1, but the authors draw from half the window and the horizon: 32 of 0 to 47.
    refused, x = [], torch.randn(2, 192, 3)
    for seed in range(60):
        np.random.seed(seed)
        torch.manual_seed(0)
        try:
            model = build_model("FEDformer", **{**SMALL, "seq_len": 192, "label_len": 1, "pred_len": 1, "dropout": 0.})
        except ValueError as error:
            assert "not read the window" in str(error) and "label_len" in str(error)
            assert int(str(error).split("lowest one drawn is ")[1].split(":")[0]) > 1  # 1 is the highest it has
            refused.append(seed)
            continue
        forecast(model, x).square().sum().backward()
        gradient = model.enc_embedding.value_embedding.tokenConv.weight.grad
        assert gradient is not None and gradient.any(), f"NumPy seed {seed}"
    assert 44 in refused and len(refused) < 20  # about one draw in ten has neither


def test_a_fedformer_without_frequencies_loads_its_own_checkpoint():
    models = [FEDformer.Model(default_args(**{**SMALL, "model": "FEDformer", "label_len": 0}), modes=0) for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())


@pytest.mark.parametrize("pred_len", [128, 336])
@pytest.mark.parametrize("d_layers", [1, 2])
def test_fedformer_reads_the_window_whatever_frequencies_it_draws(pred_len, d_layers):
    # Without start steps and time features the decoder's queries are the same at every step, so they have frequency 0 alone.
    x = torch.randn(1, 96, 3, generator=torch.Generator().manual_seed(0))
    x = torch.cat([x - x.mean(1, keepdim=True), x.mean(1, keepdim=True) - x])  # equal means, the decoder's only other input
    for seed in range(8):
        torch.manual_seed(0)
        np.random.seed(seed)
        model = build_model("FEDformer", **{**SMALL, "label_len": 0, "pred_len": pred_len, "d_layers": d_layers}).eval()
        with torch.no_grad():
            out = forecast(model, x)
        assert (out[0] - out[1]).abs().max() > 1e-5, f"NumPy seed {seed}"


@pytest.mark.parametrize("seq_len, pred_len", [(96, 1), (192, 2), (336, 4), (96, 24)])
def test_fedformer_without_start_steps_draws_frequencies_its_decoder_has(seq_len, pred_len):
    np.random.seed(44)
    decoder = build_model("FEDformer", **{**SMALL, "seq_len": seq_len, "label_len": 0, "pred_len": pred_len}).decoder.layers[0]
    for drawn in (decoder.self_attention.inner_correlation.index, decoder.cross_attention.inner_correlation.index_q):
        assert drawn and max(drawn) <= pred_len // 2


def drawn(steps, modes=32):
    order = list(range(steps // 2))
    np.random.shuffle(order)
    return sorted(order[:modes])


@pytest.mark.parametrize("settings", [dict(label_len=12), dict(label_len=12, pred_len=336), dict(label_len=0, pred_len=0, task_name="imputation"),
                                      dict(label_len=0, pred_len=336)])
def test_fedformer_keeps_its_draws(settings):
    # As the authors' code: half the window and the horizon, whatever label_len. The other tasks pass label_len 0 and never use
    # the decoder, but it is in their checkpoints and its draws come before the encoder's weights.
    settings = {**SMALL, **settings}
    np.random.seed(0)
    layer = build_model("FEDformer", **settings).decoder.layers[0]
    own, cross = layer.self_attention.inner_correlation, layer.cross_attention.inner_correlation
    np.random.seed(0)
    drawn(96)  # the encoder draws first
    steps = 336 if settings == {**SMALL, "label_len": 0, "pred_len": 336} else 48 + settings["pred_len"]
    index, index_q, index_kv = drawn(steps), drawn(steps), drawn(96)
    assert own.index == index and cross.index_kv == index_kv
    if steps == 336:  # no start steps: the lowest of the queries' frequencies makes room for 0
        assert index_q[0] > 0
        index_q[0] = 0
    assert cross.index_q == index_q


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


@pytest.mark.parametrize("gradients", [True, False])
def test_etsformer_level_takes_up_the_growth_of_the_last_step(gradients):
    # Level equation: E_t = a (x_t - s_t) + (1 - a) (E_{t-1} + b_{t-1}); growth that sets in at the last step adds 1 - a of itself there.
    from tslib.layers.ETSformer_EncDec import ExponentialSmoothing
    torch.manual_seed(0)
    smoothing, values, growth = ExponentialSmoothing(1, 2, dropout=0., aux=True).eval(), torch.randn(3, 6, 2, 1), torch.zeros(3, 6, 2, 1)
    growth[:, -1] = 1
    with torch.set_grad_enabled(gradients):
        added = smoothing(values, aux_values=growth) - smoothing(values)
        torch.testing.assert_close(added[:, -1], smoothing.weight.expand(3, 2, 1), atol=1e-5, rtol=0)
    torch.testing.assert_close(added[:, :-1], torch.zeros(3, 5, 2, 1), atol=1e-6, rtol=0)


@pytest.mark.parametrize("gradients", [True, False])
def test_etsformer_level_layer_passes_the_growth_on(gradients):
    from tslib.layers.ETSformer_EncDec import LevelLayer
    torch.manual_seed(0)
    layer, growth = LevelLayer(d_model=2, c_out=2, dropout=0.).eval(), torch.zeros(3, 6, 2)
    growth[:, -1] = 1
    for head in (layer.growth_pred, layer.season_pred):
        nn.init.eye_(head.weight), nn.init.zeros_(head.bias)
    level, season = torch.randn(2, 3, 6, 2)
    with torch.set_grad_enabled(gradients):
        added = layer(level, growth, season) - layer(level, growth * 0, season)
        torch.testing.assert_close(added[:, -1], layer.es.weight.expand(3, 2, 1)[..., 0], atol=1e-5, rtol=0)
    torch.testing.assert_close(added[:, :-1], torch.zeros(3, 5, 2), atol=1e-6, rtol=0)
