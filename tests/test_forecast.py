"""tslib.forecast calls a model as the forecasting experiments do: newest label_len steps, zeros for the horizon."""
import pytest
import torch
from torch import nn

from tests.test_build_model import MODELS, NEEDS, OPTIONAL, PRETRAINED, READS_DATA
from tslib import build_model, default_args, forecast

SMALL = dict(seq_len=96, label_len=48, pred_len=24, enc_in=3, dec_in=3, c_out=3, d_model=32, d_ff=32, n_heads=2)
SETTINGS = {**NEEDS, "MICN": dict(label_len=96),  # its decoder starts from the whole window
            "SegRNN": dict(seg_len=24),  # a segment length that divides window and horizon
            "TemporalFusionTransformer": dict(enc_in=7, dec_in=7, c_out=7),  # wired to the seven ETT channels
            "TimeMixer": dict(down_sampling_layers=2, down_sampling_window=2, down_sampling_method="avg")}
NO_FORECAST = {"KANAD"}  # anomaly detection only
NEEDS_MARKS = {"TemporalFusionTransformer"}
FORECASTERS = [name for name in MODELS if name not in PRETRAINED | READS_DATA | NO_FORECAST | set(OPTIONAL)]


class Echo(nn.Module):
    """Returns label_len + pred_len steps and keeps what it was called with."""

    def __init__(self, **overrides):
        super().__init__()
        self.args = default_args(**overrides)

    def forward(self, x, x_mark, decoder_input, y_mark):
        self.seen = x, x_mark, decoder_input, y_mark
        return torch.arange(decoder_input.numel(), dtype=torch.float).reshape(decoder_input.shape)


@pytest.mark.parametrize("label_len", [3, 0])
def test_decoder_gets_the_newest_label_len_steps_then_zeros(label_len):
    model, x = Echo(seq_len=8, label_len=label_len, pred_len=2), torch.randn(4, 8, 5)
    out = forecast(model, x, "marks of x", "marks of y")
    assert model.seen[0] is x and model.seen[1] == "marks of x" and model.seen[3] == "marks of y"
    torch.testing.assert_close(model.seen[2], torch.cat([x[:, 8 - label_len:], torch.zeros(4, 2, 5)], dim=1))
    torch.testing.assert_close(out, torch.arange(4.0 * (label_len + 2) * 5).reshape(4, -1, 5)[:, -2:])


def test_a_label_len_longer_than_the_window_is_refused():
    with pytest.raises(ValueError, match="label_len 9"):  # it was cut to the window without a word
        forecast(Echo(seq_len=8, label_len=9, pred_len=2), torch.randn(4, 8, 5))


def test_ms_returns_the_target_channel_only():
    out = forecast(Echo(seq_len=8, label_len=3, pred_len=2, features="MS"), torch.randn(4, 8, 5))
    torch.testing.assert_close(out, torch.arange(100.0).reshape(4, 5, 5)[:, -2:, -1:])


@pytest.mark.parametrize("marks", [True, False], ids=["marks", "no marks"])
@pytest.mark.parametrize("name", FORECASTERS)
def test_model_forecasts_the_horizon(name, marks):
    if name in NEEDS_MARKS and not marks:
        pytest.skip("needs time features")
    torch.manual_seed(0)
    settings = {**SMALL, **SETTINGS.get(name, {})}
    model = build_model(name, **settings).eval()
    x = torch.randn(2, 96, settings["enc_in"])
    x_mark, y_mark = (torch.rand(2, n, 4) - 0.5 for n in (96, settings["label_len"] + 24)) if marks else (None, None)
    with torch.no_grad():
        out = forecast(model, x, x_mark, y_mark)
    assert out.shape == (2, 24, settings["c_out"]) and torch.isfinite(out).all()
