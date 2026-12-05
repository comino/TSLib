"""DLinear builds one linear layer per channel when configs.individual is set (upstream PR #856)."""
from types import SimpleNamespace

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
