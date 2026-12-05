"""Dataset_M4 keeps series of unequal length as they are (upstream PR #857)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tslib.data_provider import data_loader
from tslib.data_provider.data_loader import Dataset_M4

NAN = float("nan")
SERIES = {"M1": [1.0, 2.0, 3.0, NAN, NAN], "M2": [4.0, 5.0, 6.0, 7.0, 8.0], "Y1": [9.0, 9.5, NAN, NAN, NAN]}
GROUPS = ["Monthly", "Monthly", "Yearly"]


def fake_m4(**_):
    return SimpleNamespace(ids=np.array(list(SERIES)), groups=np.array(GROUPS),
                           values=np.array(list(SERIES.values())))


def test_equal_length_series_stay_numeric(monkeypatch):
    """The test split holds one horizon per pattern; the experiment turns it into a tensor."""
    fake = SimpleNamespace(ids=np.array(["M1", "M2"]), groups=np.array(["Monthly"] * 2),
                           values=np.array([[1.0, 2.0], [3.0, 4.0]]))
    monkeypatch.setattr(data_loader.M4Dataset, "load", staticmethod(lambda **_: fake))
    data = Dataset_M4(args=None, root_path="", flag="test", size=[4, 2, 2], seasonal_patterns="Monthly")
    assert torch.from_numpy(np.array(data.timeseries)).tolist() == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.parametrize("flag", ["train", "test"])
def test_m4_series_keep_their_length(monkeypatch, flag):
    monkeypatch.setattr(data_loader.M4Dataset, "load", staticmethod(fake_m4))
    data = Dataset_M4(args=None, root_path="", flag=flag, size=[4, 2, 2], seasonal_patterns="Monthly")
    assert list(data.ids) == ["M1", "M2"]
    assert [ts.tolist() for ts in data.timeseries] == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0, 8.0]]
    insample, outsample, insample_mask, outsample_mask = data[0]
    assert insample.shape == insample_mask.shape == (4, 1)
    assert outsample.shape == outsample_mask.shape == (4, 1)
