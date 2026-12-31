"""DLinear builds one linear layer per channel when configs.individual is set (upstream PR #856)."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tslib.models.DLinear import Model


def build(**extra):
    return Model(SimpleNamespace(task_name="long_term_forecast", seq_len=8, pred_len=4,
                                 moving_avg=3, enc_in=3, **extra))


def test_individual_gives_each_channel_its_own_layers():
    model = build(individual=True)
    assert len(model.Linear_Seasonal) == len(model.Linear_Trend) == 3
    for layers in (model.Linear_Seasonal, model.Linear_Trend):
        nn.init.zeros_(layers[0].weight)
        nn.init.zeros_(layers[0].bias)
    out = model(torch.randn(2, 8, 3), None, None, None)
    assert out.shape == (2, 4, 3)
    assert torch.all(out[:, :, 0] == 0) and torch.all(out[:, :, 1:] != 0)


def test_shared_layers_without_the_flag():
    for model in (build(individual=False), build()):
        assert isinstance(model.Linear_Seasonal, nn.Linear)
        assert model(torch.randn(2, 8, 3), None, None, None).shape == (2, 4, 3)


@pytest.mark.parametrize("individual", [True, False])
def test_season_and_trend_go_through_their_own_layers(individual):
    # LTSF-Linear, models/DLinear.py: the trend is the moving average with the ends repeated, the season is the rest
    torch.manual_seed(0)
    model, x = build(individual=individual), torch.randn(2, 8, 3)
    for weights in model.parameters():  # both start with the same ones
        nn.init.normal_(weights)
    trend = torch.cat([x[:, :1], x, x[:, -1:]], dim=1).unfold(1, 3, 1).mean(-1)
    for channel, out in enumerate(model(x, None, None, None).unbind(-1)):
        season, level = (layers[channel] if individual else layers for layers in (model.Linear_Seasonal, model.Linear_Trend))
        torch.testing.assert_close(out, season((x - trend)[..., channel]) + level(trend[..., channel]))
