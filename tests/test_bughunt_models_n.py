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


@known_deviation("Pyraformer loses the time features and --dropout")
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


@pytest.mark.parametrize("stack, layers", [("encoders", "e_layers"), ("decoders", "d_layers")])
def test_tide_layers_have_their_own_weights(stack, layers):
    # --e_layers, --d_layers "num of encoder / decoder layers": the paper stacks residual blocks, each with its weights.
    model = build("TiDE", **{layers: 4})
    n_in, n_out = (96 + (96 + 24) * 2, 32) if stack == "encoders" else (32, 3 * 24)  # the stack's first or last block
    expected = resblock_parameters(n_in, 32, n_out) + 3 * resblock_parameters(32, 32, 32)
    assert sum(p.numel() for p in getattr(model, stack).parameters()) == expected


@known_deviation("SCINet ignores --dropout")
def test_scinet_applies_the_dropout_argument():
    # --dropout: the SCI blocks drop out between their two convolutions (paper, figure 2; SCIBlock takes dropout).
    model = build("SCINet", dropout=0.5)
    assert {module.p for module in model.modules() if isinstance(module, nn.Dropout)} == {0.5}


def test_wpmixer_forecasts_the_target_from_all_channels_with_features_ms():
    # --features MS "multivariate predict univariate" with --c_out 1, as the exogenous scripts pass it.
    model = build("WPMixer", features="MS", c_out=1)
    with torch.no_grad():
        out = forecast(model, windows(model)[0])
    assert out.shape == (2, 24, 1)


def test_timemixer_dft_decomp_keeps_each_series_strongest_frequencies():
    # DFT decomposition (TimeMixer paper, appendix): the season is the top-k frequencies of the series, the trend the rest.
    from models.TimeMixer import DFT_series_decomp
    steps = torch.arange(32) * 2 * torch.pi / 32
    strong = torch.stack([3 * torch.sin(2 * steps), 2 * torch.cos(5 * steps)])  # one wave per window
    weak = 0.3 * torch.sin(7 * steps) + 1.0  # a weaker wave and a level, shared
    season, trend = DFT_series_decomp(top_k=1)((strong + weak)[:, :, None])
    torch.testing.assert_close(season[:, :, 0], strong, atol=1e-4, rtol=0)
    torch.testing.assert_close(trend[:, :, 0], weak.expand(2, 32), atol=1e-4, rtol=0)
