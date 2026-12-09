"""A run does not pay for what it does not need: loader processes for data in memory, figures that stay open."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tslib import default_args
from tslib.utils.tools import visual

ROOT = Path(__file__).resolve().parent.parent


def test_run_py_loads_in_its_own_process_unless_asked():  # 10 loader processes cost seconds per pass where they are spawned
    assert default_args().num_workers == 0


BATCHES = """
import hashlib, sys, torch
from tslib import default_args
from tslib.data_provider.data_factory import data_provider
for workers in (0, 2):
    torch.manual_seed(0)
    args = default_args(data="custom", root_path=sys.argv[1], data_path="data.csv", seq_len=24, label_len=12, pred_len=12,
                        num_workers=workers)
    digest = hashlib.sha256()
    for batch in data_provider(args, "train")[1]:
        digest.update(b"".join(part.numpy().tobytes() for part in batch))
    print("BATCHES", digest.hexdigest())
"""


def test_loader_processes_do_not_change_the_batches(tmp_path):  # so the default above changes no result
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(400, 3)), columns=["a", "b", "OT"])
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=400, freq="h"))
    frame.to_csv(tmp_path / "data.csv", index=False)
    # in a process of its own: after this one has forked loader processes, scipy's solver hangs in it (FiLM's constructor)
    done = subprocess.run([sys.executable, "-c", BATCHES, str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    digests = [line.split()[1] for line in done.stdout.splitlines() if line.startswith("BATCHES")]
    assert len(digests) == 2 and digests[0] == digests[1], done.stderr[-2000:]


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
    numbers = [float(cell.replace(",", "")) for cell in rows["iTransformer"].split("|")[2:8]]  # two widths, three numbers each
    assert {"DLinear", "iTransformer", "0"} <= set(rows) and numbers[0] > numbers[3] > 0 and min(numbers) > 0
