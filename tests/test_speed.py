"""A run does not pay for what it does not need: loader processes for data in memory, figures that stay open."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tslib import default_args
from tslib.data_provider.data_factory import data_provider
from tslib.utils.tools import visual

ROOT = Path(__file__).resolve().parent.parent


def test_run_py_loads_in_its_own_process_unless_asked():  # 10 loader processes cost seconds per pass where they are spawned
    assert default_args().num_workers == 0


def test_loader_processes_do_not_change_the_batches(tmp_path, capsys):  # so the default above changes no result
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(400, 3)), columns=["a", "b", "OT"])
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=400, freq="h"))
    frame.to_csv(tmp_path / "data.csv", index=False)

    def batches(workers):
        torch.manual_seed(0)
        args = default_args(data="custom", root_path=str(tmp_path), data_path="data.csv", seq_len=24, label_len=12, pred_len=12,
                            num_workers=workers)
        return [torch.cat([part.flatten().double() for part in batch]) for batch in data_provider(args, "train")[1]]

    alone, helped = batches(0), batches(2)
    assert len(alone) == len(helped) > 3 and all(torch.equal(one, other) for one, other in zip(alone, helped))


def test_a_plot_closes_its_figure(tmp_path):  # the test step draws one every 20 batches
    import matplotlib.pyplot as plt
    for number in range(3):
        visual(np.arange(5.0), np.arange(5.0) + 1, str(tmp_path / f"{number}.pdf"))
    assert plt.get_fignums() == [] and (tmp_path / "2.pdf").stat().st_size > 0


def test_the_speed_benchmark_runs():
    done = subprocess.run([sys.executable, "benchmarks/speed.py", "--models", "DLinear", "iTransformer", "--steps", "1", "--rows", "1000",
                           "--workers", "0"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    rows = {line.split("|")[1].strip(): line for line in done.stdout.splitlines() if line.startswith("| ")}
    assert {"DLinear", "iTransformer", "0"} <= set(rows) and rows["iTransformer"].count("|") == 8  # two widths, three numbers each
