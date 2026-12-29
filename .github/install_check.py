"""What the CI job `install` runs from another folder after `pip install .`: the installed package forecasts, loads data and
reads what it saved, with the newest versions of its dependencies and with the oldest ones pyproject.toml allows."""
import sys
import tempfile
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

import tslib
from tslib import build_model, default_args, forecast, list_models
from tslib.data_provider.data_factory import data_provider
from tslib.forecaster import REFUSED
from tslib.registry import MODELS

assert "site-packages" in tslib.__file__, tslib.__file__  # the installed copy, not the checkout
print("torch", torch.__version__, "numpy", np.__version__, "einops", version("einops"))
for pin in sys.argv[1:]:  # torch==2.3.0: that version is what runs here
    name, asked = pin.split("==")
    assert version(name).split("+")[0] == asked, (pin, version(name))
core = [name for name in list_models("long_term_forecast") if not MODELS[name].needs and name not in REFUSED]
assert len(core) >= 30 and "MambaSimple" in core
for name in core:
    model = build_model(name, seq_len=96, pred_len=24, enc_in=7, d_model=16, d_ff=32).eval()
    assert forecast(model, torch.randn(2, 96, 7), torch.zeros(2, 96, 4), torch.zeros(2, model.args.label_len + 24, 4)).shape == (2, 24, 7)

root = tempfile.mkdtemp()
hours = pd.date_range("2024-01-01", periods=400, freq="h")
pd.DataFrame({"date": hours, "a": np.arange(400.0), "OT": np.arange(400.0)}).to_csv(f"{root}/tiny.csv", index=False)
for embed in ("timeF", "fixed"):  # the two ways the loaders build time features with pandas
    args = default_args(data="custom", root_path=root, data_path="tiny.csv", embed=embed, num_workers=0)
    window = next(iter(data_provider(args, "train")[1]))[0]
    assert window.shape[1:] == (96, 2), window.shape
frame = pd.DataFrame({"a": np.sin(np.arange(300.0)), "b": np.arange(300.0)}, index=pd.date_range("2024-01-01", periods=300, freq="h"))
model = tslib.Forecaster("DLinear", pred_len=24, train_epochs=1, verbose=False).fit(frame)
future = model.predict()
assert future.shape == (24, 2) and future.index[0] == frame.index[-1] + pd.Timedelta("1h"), future
model.save(f"{root}/saved")
pd.testing.assert_frame_equal(tslib.Forecaster.load(f"{root}/saved").predict(frame), future)
print("installed package: forecasts, loads data, fits a frame, reads what it saved")
