"""The documentation tells the truth: its Python runs, its commands are run.py's, its generated pages are current."""
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_scripts import known
from tools.gen_docs import PAGES
from tslib import default_args
from tslib.registry import MODELS

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
MARKDOWN = sorted(DOCS.rglob("*.md"))


def blocks(page, language):
    return re.findall(rf"^```{language}\n(.*?)^```", page.read_text(), flags=re.M | re.S)


def run(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a page may write a file
    torch.manual_seed(0)
    names = {}
    for block in blocks(page, "python"):
        exec(block, names)
    return names


@pytest.mark.parametrize("page", [page for page in MARKDOWN if blocks(page, "python")], ids=lambda page: page.stem)
def test_the_python_of_a_page_runs_and_gives_the_shapes_it_states(page, tmp_path, monkeypatch, capsys):
    names = run(page, tmp_path, monkeypatch)
    code = "\n".join(blocks(page, "python"))
    for name, shape in re.findall(r"^\s*(\w+) = .*#\s*\[([\d, ]+)\]", code, flags=re.M):  # y = ...  # [32, 24, 7]
        assert list(names[name].shape) == [int(size) for size in shape.split(",")], name
    for printed in re.findall(r"print\(\w+\)\s+# (.+)$", code, flags=re.M):  # print(error)   # the message
        assert printed in capsys.readouterr().out


def test_the_first_forecast_is_in_the_units_of_the_data(tmp_path, monkeypatch):
    names = run(DOCS / "use" / "forecast.md", tmp_path, monkeypatch)
    assert names["future"].shape == (24, 3) and torch.isfinite(names["future"]).all()
    assert (names["future"].mean(0) - names["series"][-96:].mean(0)).abs().max() < 5 * names["std"].max()  # not scaled units


def test_a_saved_model_forecasts_like_the_one_it_was_saved_from(tmp_path, monkeypatch):
    names = run(DOCS / "use" / "save.md", tmp_path, monkeypatch)
    x = torch.randn(2, 96, 3)
    torch.testing.assert_close(names["again"](x, None, None, None), names["model"](x, None, None, None))


def test_the_model_of_the_own_model_page_runs_as_an_experiment_calls_it(tmp_path, monkeypatch):
    model = run(DOCS / "research" / "own-model.md", tmp_path, monkeypatch)["Model"](default_args(seq_len=96, pred_len=24))
    assert model(torch.randn(2, 96, 7), None, torch.zeros(2, 72, 7), None).shape == (2, 24, 7)


def commands():
    return [line.split("#")[0] for page in MARKDOWN for block in blocks(page, "bash") for line in block.splitlines()
            if "run.py" in line or "tslib.cli" in line]


def test_the_commands_of_the_pages_are_run_pys():
    assert len(commands()) >= 3
    for command in commands():
        arguments = re.split(r"run\.py|tslib\.cli", command, maxsplit=1)[1]
        assert all(known(flag) for flag in re.findall(r"\s(--?[A-Za-z_]\w*)", arguments)), command
        model, task = (re.search(rf"--{flag}\s+(\S+)", arguments).group(1) for flag in ("model", "task_name"))
        assert model == "MyModel" or task in MODELS[model].tasks, command


def test_the_csv_page_trains_on_a_file_like_its_example(tmp_path):
    page = DOCS / "use" / "csv.md"
    columns = re.search(r"^date,(.+)$", page.read_text(), flags=re.M).group(1).split(",")
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(600, len(columns))).cumsum(0), columns=columns)
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=600, freq="h"))
    frame.to_csv(tmp_path / "my_data.csv", index=False)
    command = next(line for line in blocks(page, "bash")[0].splitlines() if "tslib.cli" in line)
    done = subprocess.run([sys.executable, *shlex.split(command)[1:], "--train_epochs", "1", "--num_workers", "0"],
                          cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert re.search(r"mse:\s*[\d.]+, mae:\s*[\d.]+", done.stdout)
    for path in ("checkpoints/*/checkpoint.pth", "results/*/pred.npy", "results/*/true.npy", "test_results/*",
                 "result_long_term_forecast.txt"):  # the table "What it writes"
        assert list(tmp_path.glob(path)), path


@pytest.mark.parametrize("path", PAGES)
def test_a_generated_page_is_current(path):  # python -m tools.gen_docs
    assert (ROOT / path).read_text() == PAGES[path]()


def test_every_page_is_in_the_navigation_and_every_entry_is_a_page():
    navigation = re.findall(r'"([\w/-]+\.md)"', (ROOT / "zensical.toml").read_text())
    assert sorted(navigation) == sorted(str(page.relative_to(DOCS)) for page in MARKDOWN)


def test_every_paper_line_belongs_to_a_model_file():
    files = [line.split(",")[0] for line in (ROOT / "tools" / "papers.csv").read_text().splitlines()[1:]]
    assert set(filter(None, files)) == set(MODELS) and len(files) == len(set(files))
