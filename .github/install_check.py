"""What the CI job `install` runs from another folder after `pip install .`: the installed package forecasts and loads data."""
import tempfile

import numpy as np
import pandas as pd
import torch

import tslib
from tslib import build_model, default_args, forecast
from tslib.data_provider.data_factory import data_provider

assert "site-packages" in tslib.__file__, tslib.__file__  # the installed copy, not the checkout
for name in ("iTransformer", "PatchTST", "DLinear", "TimesNet", "TimeXer"):
    model = build_model(name, seq_len=96, pred_len=24, enc_in=7).eval()
    assert forecast(model, torch.randn(2, 96, 7), torch.zeros(2, 96, 4), torch.zeros(2, 72, 4)).shape == (2, 24, 7)

root = tempfile.mkdtemp()
hours = pd.date_range("2024-01-01", periods=400, freq="h")
pd.DataFrame({"date": hours, "a": np.arange(400.0), "OT": np.arange(400.0)}).to_csv(f"{root}/tiny.csv", index=False)
for embed in ("timeF", "fixed"):  # the two ways the loaders build time features with pandas
    args = default_args(data="custom", root_path=root, data_path="tiny.csv", embed=embed, num_workers=0)
    window = next(iter(data_provider(args, "train")[1]))[0]
    assert window.shape[1:] == (96, 2), window.shape
frame = pd.DataFrame({"a": np.sin(np.arange(300.0)), "b": np.arange(300.0)}, index=pd.date_range("2024-01-01", periods=300, freq="h"))
future = tslib.Forecaster("DLinear", pred_len=24, train_epochs=1, verbose=False).fit(frame).predict()
assert future.shape == (24, 2) and future.index[0] == frame.index[-1] + pd.Timedelta("1h"), future
print("installed package: forecasts, loads data, fits a frame")
