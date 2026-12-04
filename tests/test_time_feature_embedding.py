"""TimeFeatureEmbedding accepts the --freq values run.py offers, such as 15min or 3h (upstream PR #261)."""
import pandas as pd
import pytest
import torch

from layers.Embed import TimeFeatureEmbedding
from utils.timefeatures import time_features


@pytest.mark.parametrize("freq", ["h", "t", "s", "w", "d", "b", "15min", "3h", "10s", "2d", "H"])
def test_embedding_takes_what_time_features_gives(freq):
    dates = pd.date_range("2024-01-01", periods=6, freq="h")
    marks = torch.tensor(time_features(dates, freq=freq).T, dtype=torch.float32)
    assert TimeFeatureEmbedding(d_model=8, freq=freq)(marks).shape == (6, 8)


@pytest.mark.parametrize("freq", ["x", "15", ""])
def test_unknown_freq_is_refused(freq):
    with pytest.raises(KeyError):
        TimeFeatureEmbedding(d_model=8, freq=freq)
