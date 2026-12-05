"""A --freq with a multiple, such as 15min or 3h, works wherever time features are counted (upstream PR #261)."""
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from tslib.layers.Embed import TimeFeatureEmbedding
from tslib.models import TemporalFusionTransformer, TiDE
from tslib.utils.timefeatures import time_features


@pytest.mark.parametrize("freq", ["h", "t", "s", "w", "d", "b", "15min", "3h", "10s", "2d", "H"])
def test_embedding_takes_what_time_features_gives(freq):
    dates = pd.date_range("2024-01-01", periods=6, freq="h")
    marks = torch.tensor(time_features(dates, freq=freq).T, dtype=torch.float32)
    assert TimeFeatureEmbedding(d_model=8, freq=freq)(marks).shape == (6, 8)


@pytest.mark.parametrize("freq", ["x", "15", ""])
def test_unknown_freq_is_refused(freq):
    with pytest.raises(KeyError):
        TimeFeatureEmbedding(d_model=8, freq=freq)


def test_tide_and_tft_count_the_same_features():
    configs = SimpleNamespace(task_name="long_term_forecast", seq_len=8, label_len=4, pred_len=4, d_model=8,
                              e_layers=1, d_layers=1, freq="15min", c_out=1, d_ff=8, dropout=0.0)
    assert TiDE.Model(configs).feature_dim == 5
    assert TemporalFusionTransformer.get_known_len("timeF", "15min") == 5
