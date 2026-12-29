"""A run does not pay for what it does not need: loader processes for data in memory, figures that stay open."""
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tslib import default_args, list_models
from tslib.data_provider import data_factory
from tslib.data_provider.data_factory import data_dict, workers
from tslib.data_provider.uea import collate_fn
from tslib.utils.print_args import print_args
from tslib.utils.tools import visual

ROOT = Path(__file__).resolve().parent.parent


def test_a_run_starts_no_loader_processes_unless_asked_or_its_samples_are_drawn_in_them():
    count = lambda **given: workers(default_args(**given))
    assert default_args().num_workers is None  # not given: the rule below decides
    assert count() == 0 and count(task_name="classification") == 0 and count(task_name="anomaly_detection", data="PSM") == 0
    assert count(data="m4") == 10 and count(task_name="classification", augmentation_ratio=1) == 10  # upstream's: it decides the draws
    assert count(num_workers=3) == 3 and count(data="m4", num_workers=0) == 0  # asked
    assert count(augmentation_ratio=1) == 0  # forecasting augments once, when it reads the file


def test_the_datasets_that_draw_per_sample_are_the_two_of_the_rule():  # as far as __getitem__ and collate_fn show it
    draws = {name for name, dataset in data_dict.items() if re.search("rand|augment", inspect.getsource(dataset.__getitem__))}
    assert draws == {"m4", "UEA"} and not re.search("rand|augment", inspect.getsource(collate_fn))


def test_arguments_without_a_count_can_be_printed(capsys):
    print_args(default_args())
    assert "Num Workers:" in capsys.readouterr().out


def test_every_loader_takes_the_count_of_the_rule():
    source = inspect.getsource(data_factory.data_provider)
    assert source.count("DataLoader(") == 3 == source.count("num_workers=workers(args)")


@pytest.fixture
def csv(tmp_path):
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(400, 3)), columns=["a", "b", "OT"])
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=400, freq="h"))
    frame.to_csv(tmp_path / "data.csv", index=False)
    return tmp_path


def test_run_py_prints_the_count_it_uses(csv):
    words = ("--task_name long_term_forecast --is_training 1 --model_id t --model DLinear --data custom --root_path ./ --data_path data.csv "
             "--features M --seq_len 24 --label_len 12 --pred_len 12 --enc_in 3 --dec_in 3 --c_out 3 --train_epochs 1").split()
    done = subprocess.run([sys.executable, "-m", "tslib.cli", *words], cwd=csv, env={**os.environ, "PYTHONPATH": str(ROOT)},
                          capture_output=True, text=True)
    assert done.returncode == 0 and re.search(r"Num Workers:\s+0\s", done.stdout), done.stderr[-2000:]


BATCHES = """
import hashlib, sys, torch
from tslib import default_args, list_models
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


def test_loader_processes_do_not_change_the_batches_of_a_dataset_that_draws_nothing(csv):
    # in a process of its own: after this one has forked loader processes, scipy's solver hangs in it (FiLM's constructor)
    done = subprocess.run([sys.executable, "-c", BATCHES, str(csv)], cwd=ROOT, capture_output=True, text=True)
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


def test_the_speed_benchmark_runs_without_matplotlib(tmp_path):  # the core installation; the test step of a run draws plots
    block = "import runpy, sys; sys.modules['matplotlib'] = None; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    done = subprocess.run([sys.executable, "-c", block, "benchmarks/speed.py", "--models", "DLinear", "--steps", "1", "--rows", "1000",
                           "--workers", "0"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    last = [cell.strip() for cell in done.stdout.splitlines()[-1].split("|")[1:-1]]
    assert last[0] == "0" and min(map(float, last[1:3])) >= 0 and "matplotlib" in last[3]
    assert "`plot`" in (ROOT / "docs" / "reference" / "speed.md").read_text().split("## Measure your machine")[1]


def test_the_speed_page_says_which_models_it_covers():
    page = (ROOT / "docs" / "reference" / "speed.md").read_text()
    measured = {name for name in re.findall(r"^\| (\w+) \|", page.split("## Loading")[0], flags=re.M) if name != "Model"}
    source = (ROOT / "benchmarks" / "speed.py").read_text()
    everything = set(list_models("long_term_forecast"))
    assert len(measured) == 30 and measured < everything
    left_out = next((line for line in page.splitlines() if line.startswith("- **Not measured")), "")
    assert set(re.findall(r"\w+", left_out)) & everything == everything - measured
    for text in (page, source):
        assert not re.search("# every forecasting model[,:]", text)  # the default leaves out five


def test_the_speed_benchmark_measures_the_models_of_its_page_by_default():
    page = (ROOT / "docs" / "reference" / "speed.md").read_text()
    done = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'benchmarks'); import speed; print(*speed.MODELS)"], cwd=ROOT,
                          capture_output=True, text=True)
    assert set(done.stdout.split()) == set(re.findall(r"^\| (\w+) \|", page.split("## Loading")[0], flags=re.M)) - {"Model"}
