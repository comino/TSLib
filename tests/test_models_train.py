"""Each model taken in from an upstream PR trains and tests through run.py on a tiny dataset."""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

RUN = Path(__file__).resolve().parent.parent / "run.py"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    hours = np.arange(600)
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=600, freq="h")})
    for i in range(3):  # a daily cycle per channel, shifted, plus a little noise
        frame[f"x{i}"] = np.sin(2 * np.pi * (hours + 6 * i) / 24) + 0.1 * np.random.default_rng(i).normal(size=600)
    frame.to_csv(root / "tiny.csv", index=False)
    return root


# DLinear is the control: if it fails too, the harness is broken, not the new model.
# Times2D has five fixed periods and needs a patch length for each (the values of its ETTh1 script).
MODELS = {"DLinear": [], "FISformer": [], "LMSAutoTSF": [],
          "Times2D": ["--patch_length", "48", "32", "16", "6", "3"]}


def train(model, data_dir, tmp_path, *extra):
    args = ["--task_name", "long_term_forecast", "--is_training", "1", "--model_id", "tiny", "--model", model,
            "--data", "custom", "--root_path", str(data_dir), "--data_path", "tiny.csv", "--features", "M",
            "--target", "x2",
            "--seq_len", "96", "--label_len", "48", "--pred_len", "24", "--enc_in", "3", "--dec_in", "3",
            "--c_out", "3", "--d_model", "16", "--d_ff", "32", "--e_layers", "1", "--n_heads", "2",
            "--train_epochs", "1", "--batch_size", "16", "--num_workers", "0", "--itr", "1", *extra]
    done = subprocess.run([sys.executable, str(RUN), *args], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    mse = float(re.search(r"mse:\s*([0-9.eE+-]+|nan|inf)", done.stdout).group(1))
    assert np.isfinite(mse) and mse < 2.0, done.stdout[-500:]  # predicting zero scores about 1 on scaled data


@pytest.mark.parametrize("model", MODELS)
def test_model_trains_one_epoch(model, data_dir, tmp_path):
    train(model, data_dir, tmp_path, "--no_use_gpu", *MODELS[model])


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_default_flags_work_without_a_gpu(data_dir, tmp_path):
    train("DLinear", data_dir, tmp_path)
