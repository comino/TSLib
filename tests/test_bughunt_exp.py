"""Bug hunt, experiment classes and run.py: each test states a requirement from outside the code."""
import os
import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tslib.data_provider import data_loader
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from tslib.exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast
from tslib import default_args

RUN = Path(__file__).resolve().parent.parent / "run.py"


def bare(Exp, stub, **overrides):
    """An experiment around a stub model: the real data provider and arithmetic, no model or data set-up."""
    exp = Exp.__new__(Exp)
    exp.args = default_args(num_workers=0, **overrides)
    exp.device, exp.model, exp.normalizer = torch.device("cpu"), stub, None
    return exp


class Fixed(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def forward(self, *_):
        return self.output


class Level(nn.Module):
    """One weight w that training raises by about the learning rate per step; out(w, x) is the output."""

    def __init__(self, out):
        super().__init__()
        self.w, self.out = nn.Parameter(torch.full((1,), 0.1)), out  # not 0: sMAPE of 0 against 0 has no gradient

    def forward(self, x, *_):
        return self.out(self.w, x)


@pytest.fixture
def csv_dir(tmp_path):
    hours = np.arange(100)
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=100, freq="h"),
                          "x0": np.sin(hours / 4), "x1": np.exp(hours / 20)})
    frame.to_csv(tmp_path / "tiny.csv", index=False)
    return tmp_path


def forecast_args(root):
    return dict(task_name="long_term_forecast", model="DLinear", data="custom", root_path=str(root),
                data_path="tiny.csv", target="x1", seq_len=4, label_len=2, pred_len=2, enc_in=2, dec_in=2, c_out=2,
                batch_size=8, train_epochs=1)


def train_on_m4(monkeypatch, tmp_path, test_value, **overrides):
    """The weight train() returns for a model that forecasts the constant w; the training series stand at 100."""
    def load(training=True, dataset_file=None):
        values = np.full((2, 30), 100.0) if training else np.full((2, 6), test_value)
        return SimpleNamespace(ids=np.array(["Y1", "Y2"]), groups=np.array(["Yearly"] * 2), values=values)

    monkeypatch.setattr(data_loader.M4Dataset, "load", staticmethod(load))
    np.random.seed(0), torch.manual_seed(0)
    model = Level(lambda w, x: w.expand(len(x), 6, 1))
    exp = bare(Exp_Short_Term_Forecast, model, task_name="short_term_forecast", data="m4",
               seasonal_patterns="Yearly", seq_len=12, label_len=6, pred_len=6, batch_size=2, learning_rate=1.0,
               train_epochs=3, patience=3, checkpoints=str(tmp_path), **overrides)
    exp.args.frequency_map = 1
    exp.train(f"m4_{test_value}")
    return model.w.item()


def test_short_term_forecast_trains_with_the_default_loss(monkeypatch, tmp_path):
    # run.py --loss: "loss function", default MSE, and _select_criterion has a branch for it
    try:
        train_on_m4(monkeypatch, tmp_path, 5.0)
    except TypeError as error:
        pytest.fail(f"--loss MSE, the default, stops the first training step: {error}")


@pytest.mark.parametrize("is_training", ["1", "0"])
def test_run_py_finishes_a_run_on_mps(monkeypatch, is_training):
    # run.py --gpu_type: "gpu type", cuda or mps; after each run the script frees that device's cache
    class Done:
        __init__ = train = test = lambda self, *args, **kwargs: None

    monkeypatch.setattr("tslib.exp.exp_long_term_forecasting.Exp_Long_Term_Forecast", Done)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)  # the call that exists; the real one needs a Mac
    monkeypatch.setattr(sys, "argv", ["run.py", "--task_name", "long_term_forecast", "--is_training", is_training,
                                      "--model_id", "mps", "--model", "DLinear", "--data", "custom",
                                      "--gpu_type", "mps"])
    try:
        runpy.run_path(str(RUN), run_name="__main__")
    except AttributeError as error:
        pytest.fail(f"run.py stops after its first run on MPS: {error}")


def test_is_training_0_loads_the_checkpoint_from_checkpoints(monkeypatch, csv_dir):
    # run.py --checkpoints: "location of model checkpoints"; --is_training 0 calls test(setting, test=1)
    monkeypatch.chdir(csv_dir)
    args = default_args(num_workers=0, checkpoints=str(csv_dir / "elsewhere"), **forecast_args(csv_dir))
    trained = Exp_Long_Term_Forecast(args).train("run").state_dict()
    stale = Exp_Long_Term_Forecast(args).model  # an older run of the same setting, left in the default folder;
    for weights in stale.parameters():  # without it, test() stops with a FileNotFoundError
        nn.init.zeros_(weights)
    os.makedirs("checkpoints/run")
    torch.save(stale.state_dict(), "checkpoints/run/checkpoint.pth")
    exp = Exp_Long_Term_Forecast(args)
    exp.test("run", test=1)
    loaded = exp.model.state_dict()
    assert all(torch.equal(loaded[name], trained[name]) for name in trained), "test() read ./checkpoints"


def dtw_l1(a, b):
    """Dynamic time warping of two series [time, channels], Manhattan distance between time steps."""
    cost = np.abs(a[:, None] - b[None]).sum(-1)
    total = np.full((len(a) + 1, len(b) + 1), np.inf)
    total[0, 0] = 0
    for i in range(len(a)):
        for j in range(len(b)):
            total[i + 1, j + 1] = cost[i, j] + min(total[i, j], total[i, j + 1], total[i + 1, j])
    return total[-1, -1]


@pytest.mark.parametrize("Exp, result", [(Exp_Long_Term_Forecast, "long_term_forecast"), (Exp_Zero_Shot_Forecast, "zero_shot_forecast_search")])
def test_dtw_of_a_multivariate_forecast_warps_time_not_channels(monkeypatch, tmp_path, Exp, result):
    # run.py --use_dtw: "enable dtw metric"; DTW aligns time steps, so a distance of 0 means a warped copy
    monkeypatch.chdir(tmp_path)
    true = torch.tensor([[[0.0, 10.0], [10.0, 0.0]]])
    pred = torch.tensor([[[0.0, 10.0], [0.0, 0.0]]])  # channel 0 never reaches 10, channel 1 is exact
    exp = bare(Exp, Fixed(pred), task_name="long_term_forecast", features="M", seq_len=2,
               label_len=0, pred_len=2, use_dtw=True)
    batch = torch.zeros(1, 2, 2), true, torch.zeros(1, 2, 1), torch.zeros(1, 2, 1)
    exp._get_data = lambda flag: (SimpleNamespace(scale=False), [batch])
    exp.test("dtw")
    dtw = float(re.search(r"dtw:([\d.eE+-]+)", (tmp_path / f"result_{result}.txt").read_text()).group(1))
    channels = sum(dtw_l1(pred[0, :, [c]].numpy(), true[0, :, [c]].numpy()) for c in range(2))
    assert dtw_l1(pred[0].numpy(), true[0].numpy()) == channels == 10  # both multivariate definitions agree here
    assert dtw == pytest.approx(10)


def test_every_experiment_loads_its_checkpoint_from_checkpoints():
    # run.py --checkpoints: "location of model checkpoints", for every experiment that loads one
    loads = [line.strip() for path in (RUN.parent / "tslib" / "exp").glob("exp_*.py") for line in path.read_text().splitlines()
             if "torch.load(" in line]
    assert len(loads) == 10  # five experiments: after training, and with --is_training 0
    assert not [line for line in loads if "best_model_path" not in line and "self.args.checkpoints, setting" not in line]
