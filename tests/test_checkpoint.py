"""A run leaves what is needed to use its model later: the arguments and the scaling, next to the weights."""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import tslib
from tests.test_bughunt_data import write_ts
from tslib import build_model, default_args, forecast

ROOT = Path(__file__).resolve().parent.parent
ROWS, SEQ, PRED = 300, 48, 12


@pytest.fixture(scope="module")
def run(tmp_path_factory):  # one epoch of run.py on a small file; returns (folder of the run, the file's values)
    work = tmp_path_factory.mktemp("run")
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(ROWS, 3)).cumsum(0) + [50, -20, 5], columns=list("abc"))
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=ROWS, freq="h"))
    frame.to_csv(work / "data.csv", index=False)
    words = ("--task_name long_term_forecast --is_training 1 --model_id t --model iTransformer --data custom --root_path ./ "
             f"--data_path data.csv --features M --target c --freq h --seq_len {SEQ} --label_len 24 --pred_len {PRED} "
             "--enc_in 3 --dec_in 3 --c_out 3 --d_model 16 --d_ff 32 --n_heads 2 --train_epochs 1 --num_workers 0").split()
    done = subprocess.run([sys.executable, "-m", "tslib.cli", *words], cwd=work, env={**os.environ, "PYTHONPATH": str(ROOT)},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return next((work / "checkpoints").iterdir()), frame[list("abc")].to_numpy()


def test_load_model_gives_the_runs_model_and_its_scaling(run):
    folder, values = run
    model = tslib.load_model(folder)
    assert not model.training and (model.args.d_model, model.args.seq_len, model.args.pred_len) == (16, SEQ, PRED)
    train = values[:int(ROWS * 0.7)]
    np.testing.assert_allclose(model.scaling["mean"], train.mean(0), rtol=1e-5)  # series in the file's order: c is last
    np.testing.assert_allclose(model.scaling["std"], train.std(0), rtol=1e-5)


def test_a_loaded_model_forecasts_what_the_run_forecast(run):
    folder, values = run
    model = tslib.load_model(folder)
    first = ROWS - int(ROWS * 0.2)  # the first step the run's test forecast
    window = torch.tensor(values[first - SEQ:first], dtype=torch.float32)
    stamps = pd.date_range("2024-01-01", periods=ROWS, freq="h")
    from tslib.utils.timefeatures import time_features
    marks = torch.tensor(time_features(stamps, freq="h").T, dtype=torch.float32)
    scaled = (window - model.scaling["mean"]) / model.scaling["std"]
    with torch.no_grad():
        got = forecast(model, scaled[None], marks[None, first - SEQ:first], marks[None, first - 24:first + PRED])[0]
    pred = np.load(next((folder.parent.parent / "results").glob("*/pred.npy")))
    np.testing.assert_allclose(got, pred[0], atol=1e-5)


def test_load_model_ignores_what_an_experiment_added_to_the_arguments(tmp_path):
    from tslib.utils.tools import save_config
    args = default_args(model="DLinear", seq_len=48, pred_len=12, enc_in=3, dec_in=3, c_out=3)
    model = build_model("DLinear", seq_len=48, pred_len=12, enc_in=3, dec_in=3, c_out=3)
    args.frequency_map, args.device = "Monthly", torch.device("cpu")  # set by experiments, not arguments of run.py
    torch.save(model.state_dict(), tmp_path / "checkpoint.pth")
    save_config(tmp_path, args, data=None)
    loaded = tslib.load_model(tmp_path)
    x = torch.randn(2, 48, 3)
    assert loaded.scaling is None
    torch.testing.assert_close(forecast(loaded, x), forecast(model.eval(), x))


def test_numbers_an_experiment_took_from_the_data_stay_numbers(tmp_path):
    from tslib.utils.tools import save_config
    args = default_args(model="DLinear", task_name="classification", pred_len=0, label_len=0, enc_in=3, num_class=4)
    args.seq_len, args.enc_in, args.dropout = np.int64(24), np.int64(3), np.float32(0.1)  # as the UEA loader gives them
    model = build_model("DLinear", task_name="classification", seq_len=24, pred_len=0, label_len=0, enc_in=3, num_class=4)
    torch.save(model.state_dict(), tmp_path / "checkpoint.pth")
    save_config(tmp_path, args, data=None)
    loaded = tslib.load_model(tmp_path)
    assert type(loaded.args.seq_len) is int and loaded(torch.randn(2, 24, 3), torch.ones(2, 24), None, None).shape == (2, 4)


def test_load_model_takes_the_checkpoint_of_a_multi_gpu_run(tmp_path):  # saved from the DataParallel wrapper
    from tslib.utils.tools import save_config
    settings = dict(seq_len=48, pred_len=12, enc_in=3, dec_in=3, c_out=3)
    model = build_model("DLinear", **settings)
    torch.save(torch.nn.DataParallel(model).state_dict(), tmp_path / "checkpoint.pth")
    save_config(tmp_path, default_args(model="DLinear", **settings), data=None)
    x = torch.randn(2, 48, 3)
    torch.testing.assert_close(forecast(tslib.load_model(tmp_path), x), forecast(model.eval(), x))


def test_a_classification_run_loads_with_its_normalisation(tmp_path):  # series of equal length: numpy numbers in the arguments
    rng = np.random.default_rng(0)
    rows = lambda count: [(rng.normal(size=(2, 24)) + [[100], [-5]] + 3 * (i % 2), "ab"[i % 2]) for i in range(count)]
    train = rows(16)
    (tmp_path / "Tiny").mkdir()
    write_ts(tmp_path / "Tiny", "Tiny", "TRAIN", train)
    write_ts(tmp_path / "Tiny", "Tiny", "TEST", rows(8))
    words = ("--task_name classification --is_training 1 --model_id Tiny --model DLinear --data UEA --root_path ./Tiny/ "
             "--batch_size 4 --train_epochs 1 --patience 1 --num_workers 0").split()
    done = subprocess.run([sys.executable, "-m", "tslib.cli", *words], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    model = tslib.load_model(next((tmp_path / "checkpoints").iterdir()))
    steps = np.concatenate([channels.T for channels, _ in train])  # every time step of the training split
    np.testing.assert_allclose(model.scaling["mean"], steps.mean(0), rtol=1e-5)
    np.testing.assert_allclose(model.scaling["std"], steps.std(0, ddof=1), rtol=1e-5)
    assert model(torch.randn(3, 24, 2), torch.ones(3, 24), None, None).shape == (3, 2)


def test_every_experiment_that_trains_writes_the_config():
    trains = [path for path in (ROOT / "tslib" / "exp").glob("exp_*.py")
              if "def train(self, setting)" in path.read_text() and path.stem != "exp_basic"]
    assert len(trains) == 5 and all("save_config(path, self.args, train_data)" in path.read_text() for path in trains)


def test_load_model_builds_with_every_argument_of_the_run(tmp_path):
    from tslib.utils.tools import save_config
    model = build_model("DLinear", seq_len=48, label_len=7, pred_len=12, enc_in=3, dec_in=3, c_out=1, features="MS", freq="t",
                        embed="fixed", moving_avg=13, p_hidden_dims=[16, 8], dropout=0.3)
    torch.save(model.state_dict(), tmp_path / "checkpoint.pth")
    save_config(tmp_path, model.args, data=None)
    assert vars(tslib.load_model(tmp_path).args) == vars(model.args)


def test_a_run_on_the_target_only_forecasts_one_series_and_keeps_the_scaling_of_all(tmp_path):  # the save page, --features MS
    from sklearn.preprocessing import StandardScaler
    from tslib.utils.tools import save_config
    model = build_model("DLinear", seq_len=48, pred_len=12, enc_in=3, dec_in=3, c_out=3, features="MS")
    torch.save(model.state_dict(), tmp_path / "checkpoint.pth")
    data = type("Data", (), {"scaler": StandardScaler().fit(np.random.default_rng(0).normal(size=(50, 3)))})
    save_config(tmp_path, model.args, data)
    loaded = tslib.load_model(tmp_path)
    assert forecast(loaded, torch.randn(2, 48, 3)).shape == (2, 12, 1) and loaded.scaling["mean"].shape == (3,)


def test_load_model_puts_the_model_and_its_scaling_on_the_device(run):
    model = tslib.load_model(run[0], device="meta")
    assert next(model.parameters()).device.type == "meta" and model.scaling["std"].device.type == "meta"


def test_load_model_reads_weights_and_nothing_else_from_a_checkpoint(tmp_path):
    from tslib.utils.tools import save_config
    torch.save({"weights": Path("not a tensor")}, tmp_path / "checkpoint.pth")  # a pickled object that is no weight
    save_config(tmp_path, default_args(model="DLinear"), data=None)
    with pytest.raises(Exception, match="(?i)weights_only|unsupported global"):
        tslib.load_model(tmp_path)


def test_a_run_from_before_says_what_is_missing(tmp_path):
    (tmp_path / "checkpoint.pth").touch()
    with pytest.raises(FileNotFoundError, match="config.json"):
        tslib.load_model(tmp_path)


def test_a_folder_that_is_not_a_run_says_so(tmp_path):
    for folder in (tmp_path / "nothing", tmp_path):
        with pytest.raises(FileNotFoundError, match="checkpoint.pth"):
            tslib.load_model(folder)


def test_the_experiments_load_a_checkpoint_onto_their_device():  # a GPU run's checkpoint on a machine without one
    loads = [line.strip() for path in (ROOT / "tslib" / "exp").glob("*.py") for line in path.read_text().splitlines()
             if "torch.load(" in line]
    assert len(loads) == 10 and all(re.search(r"map_location=self\.device\)", line) for line in loads), loads
