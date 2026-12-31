"""Bug hunt, models N to W: each test states a requirement from outside the code."""
import pytest
import torch
from torch import nn

from tslib import build_model, forecast
from tests.known import known_deviation

SMALL = dict(seq_len=96, label_len=48, pred_len=24, enc_in=3, dec_in=3, c_out=3, d_model=32, d_ff=32, n_heads=2)
NEEDS = {"TimeMixer": dict(down_sampling_layers=2, down_sampling_window=2, down_sampling_method="avg")}


def build(name, **overrides):
    torch.manual_seed(0)
    return build_model(name, **{**SMALL, **NEEDS.get(name, {}), **overrides}).eval()


def windows(model, batch=2):
    """Windows, their time features and those of the decoder's label_len + pred_len steps."""
    args, g = model.args, torch.Generator().manual_seed(1)
    x = torch.randn(batch, args.seq_len, args.enc_in, generator=g)
    x_mark = torch.rand(batch, args.seq_len, 4, generator=g) - 0.5
    y_mark = torch.rand(batch, args.label_len + args.pred_len, 4, generator=g) - 0.5
    return x, x_mark, y_mark


@known_deviation("TimeMixer pairs a window's channels with another window's time features, as in the authors' code")
def test_timemixer_forecast_does_not_read_another_windows_time_features():
    # Batch entries are independent in eval mode: window 0's forecast depends on its own time features only.
    model = build("TimeMixer")
    x, x_mark, y_mark = windows(model)
    other = x_mark.clone()
    other[1] = -x_mark[1]
    with torch.no_grad():
        torch.testing.assert_close(forecast(model, x, other, y_mark)[0], forecast(model, x, x_mark, y_mark)[0])


def test_timemixer_dft_decomp_gives_equal_windows_equal_forecasts():
    # --decomp_method dft_decomp: the decomposition of a window does not depend on its place in the batch.
    model = build("TimeMixer", decomp_method="dft_decomp")
    x = windows(model, batch=1)[0].repeat(2, 1, 1)
    with torch.no_grad():
        out = forecast(model, x)
    torch.testing.assert_close(out[0], out[1])


def test_timemixer_conv_downsampling_is_deterministic_in_eval():
    # --down_sampling_method conv ("only support avg, max, conv"): the convolution belongs to the trained model.
    model = build("TimeMixer", down_sampling_method="conv")
    x = windows(model)[0]
    with torch.no_grad():
        torch.testing.assert_close(forecast(model, x), forecast(model, x))


def test_pyraformer_forecast_reads_the_time_features():
    # --embed timeF, the default ("time features encoding"): the time features reach the forecast.
    model = build("Pyraformer")
    x, x_mark, y_mark = windows(model)
    with torch.no_grad():
        difference = (forecast(model, x, x_mark, y_mark) - forecast(model, x, -x_mark, y_mark)).abs().max()
    assert difference > 0, "the forecast is the same for any time features"


def resblock_parameters(n_in, hidden, n_out):
    """TiDE residual block: two dense layers, a linear skip and a layer norm (paper, figure 1)."""
    return (n_in * hidden + hidden) + (hidden * n_out + n_out) + (n_in * n_out + n_out) + 2 * n_out


@pytest.mark.parametrize("task, horizon", [("long_term_forecast", 24), ("imputation", 96)])  # the tasks TiDE offers
@pytest.mark.parametrize("stack, layers", [("encoders", "e_layers"), ("decoders", "d_layers")])
def test_tide_layers_have_their_own_weights(stack, layers, task, horizon):
    # --e_layers, --d_layers "num of encoder / decoder layers": the paper stacks residual blocks, each with its weights.
    future = 0 if task == "imputation" else horizon  # imputation has no steps after the window
    model = build("TiDE", task_name=task, pred_len=future, **{layers: 4})
    n_in, n_out = (96 + (96 + future) * 2, 32) if stack == "encoders" else (32, 3 * horizon)  # the stack's first or last block
    expected = resblock_parameters(n_in, 32, n_out) + 3 * resblock_parameters(32, 32, 32)
    assert sum(p.numel() for p in getattr(model, stack).parameters()) == expected
    x, x_mark, y_mark = windows(model)  # and the widths are those of the task's input
    with torch.no_grad():
        out = model(x, x_mark, None, None, torch.ones_like(x)) if task == "imputation" else forecast(model, x, x_mark, y_mark)
    assert out.shape == (2, horizon, 3)


def test_scinet_applies_the_dropout_argument():
    # --dropout: the SCI blocks drop out between their two convolutions (paper, figure 2; SCIBlock takes dropout).
    model = build("SCINet", dropout=0.5)
    assert {module.p for module in model.modules() if isinstance(module, nn.Dropout)} == {0.5}


def test_wpmixer_forecasts_the_target_from_all_channels_with_features_ms():
    # --features MS "multivariate predict univariate" with --c_out 1, as the exogenous scripts pass it.
    model = build("WPMixer", features="MS", c_out=1)
    x = windows(model)[0]
    with torch.no_grad():
        out, raw = forecast(model, x), model(x, None, None, None)
    assert out.shape == raw.shape == (2, 24, 1)  # --c_out: "output size"


def test_timemixer_dft_decomp_keeps_each_series_strongest_frequencies():
    # DFT decomposition (TimeMixer paper, appendix): the season is the top-k frequencies of the series, the trend the rest.
    from tslib.models.TimeMixer import DFT_series_decomp
    steps = torch.arange(32) * 2 * torch.pi / 32
    season = torch.stack([3 * torch.sin(2 * steps), 0.2 * torch.cos(5 * steps)])  # the strongest wave of each window
    trend = 10 + torch.stack([0.5 * torch.sin(7 * steps), 0.05 * torch.sin(7 * steps)])  # a level and a weaker wave
    got_season, got_trend = DFT_series_decomp(top_k=1)((season + trend)[:, :, None])
    torch.testing.assert_close(got_season[:, :, 0], season, atol=1e-4, rtol=0)
    torch.testing.assert_close(got_trend[:, :, 0], trend, atol=1e-4, rtol=0)


def test_timemixer_dft_decomp_takes_a_window_with_fewer_frequencies_than_top_k():
    # M4 Yearly at the coarsest scale has 6 steps: all frequencies are season, the mean is the trend
    from tslib.models.TimeMixer import DFT_series_decomp
    x = torch.randn(2, 6, 3, generator=torch.Generator().manual_seed(0))
    season, trend = DFT_series_decomp(top_k=5)(x)
    torch.testing.assert_close(trend, x.mean(1, keepdim=True).expand(2, 6, 3), atol=1e-5, rtol=0)
    torch.testing.assert_close(season + trend, x, atol=1e-5, rtol=0)


def test_tft_reads_the_minute_for_freq_15min():
    # run.py --freq: "you can also use more detailed freq like 15min"; with --embed fixed the minute is a known input
    model = build("TemporalFusionTransformer", data="ETTm1", embed="fixed", freq="15min", enc_in=7, dec_in=7, c_out=7)
    x = torch.randn(2, 96, 7, generator=torch.Generator().manual_seed(1))
    marks = torch.tensor([1, 1, 0, 0, 0]).repeat(2, 96 + 24, 1)  # month, day, weekday, hour, minute // 15
    later = marks.clone()
    later[:, :, 4] = 3
    with torch.no_grad():
        first, second = (forecast(model, x, m[:, :96], m[:, 48:]) for m in (marks, later))
    assert not torch.equal(first, second), "00:00 and 00:45 give the same forecast"


@pytest.mark.parametrize("name, more", [("SegRNN", dict(seg_len=12)), ("Autoformer", {})])  # two segments of horizon; lags per window
def test_a_forecast_does_not_depend_on_the_other_windows_of_its_batch(name, more):
    model = build(name, **more)
    x, x_mark, y_mark = windows(model, batch=3)
    with torch.no_grad():
        together = forecast(model, x, x_mark, y_mark)
        alone = torch.cat([forecast(model, *(part[i:i + 1] for part in (x, x_mark, y_mark))) for i in range(3)])
    torch.testing.assert_close(together, alone, atol=1e-4, rtol=0)


def test_timexer_forecasts_the_target_on_its_own_level_and_scale():
    # TimeXer normalises every series by its window and, with features MS, gives the forecast the target's (the last one's) back
    model = build("TimeXer", features="MS")
    x, x_mark, y_mark = windows(model)
    scale, level = torch.tensor([2., 3., 4.]), torch.tensor([0., 10., 20.])
    with torch.no_grad():
        moved, still = (forecast(model, series, x_mark, y_mark) for series in (scale * x + level, x))
    torch.testing.assert_close(moved, 4 * still + 20, atol=1e-2, rtol=0)


def test_tide_adds_a_linear_map_of_the_window():
    # TiDE paper: a global residual connection adds a linear map of the look-back window to the forecast
    model = build("TiDE", seq_len=4, label_len=0, pred_len=2, enc_in=1, c_out=1)
    with torch.no_grad():
        for weights in model.parameters():
            weights.zero_()
        model.residual_proj.weight[0, 0] = model.residual_proj.weight[1, -1] = 1  # the first and the last step
        torch.testing.assert_close(forecast(model, torch.tensor([[[1.], [3.], [5.], [7.]]])), torch.tensor([[[1.], [7.]]]))


@pytest.mark.parametrize("name", ["Transformer", "Nonstationary_Transformer"])
def test_a_decoder_step_does_not_read_the_steps_after_it(name):
    # Transformer paper: the decoder's self-attention is masked "to prevent positions from attending to subsequent positions"
    decoder = build(name).decoder
    steps, encoded = torch.randn(1, 6, 32), torch.randn(1, 6, 32)
    changed = torch.cat([steps[:, :-1], torch.randn(1, 1, 32)], dim=1)
    with torch.no_grad():
        difference = (decoder(changed, encoded) - decoder(steps, encoded)).abs().amax((0, 2))
    assert difference[:-1].max() < 1e-6 < difference[-1]


def test_scinet_block_updates_its_halves_as_the_authors_do():
    # SCINet, models/SCINet.py: d = odd * exp(phi(even)), c = even * exp(psi(odd)); even <- c + U(d), odd <- d - P(c)
    from tslib.models.SCINet import SCIBlock
    torch.manual_seed(0)
    block, x = SCIBlock(3).eval(), torch.randn(2, 12, 3)
    with torch.no_grad():
        even, odd = x[:, ::2].transpose(1, 2), x[:, 1::2].transpose(1, 2)
        d, c = odd * block.modules_odd(even).exp(), even * block.modules_even(odd).exp()
        expected = (c + block.interactor_even(d)).transpose(1, 2), (d - block.interactor_odd(c)).transpose(1, 2)
        torch.testing.assert_close(block(x), expected)
