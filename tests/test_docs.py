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
from tslib import build_model, default_args, forecast, list_models, load_model
from tslib.registry import MODELS

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
MARKDOWN = sorted(DOCS.rglob("*.md"))


def blocks(page, language):
    return re.findall(rf"^```{language}\n(.*?)^```", page.read_text(), flags=re.M | re.S)


def run(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a page may write a file
    torch.manual_seed(0)
    np.random.seed(0)
    names = {}
    for block in blocks(page, "python"):
        exec(block, names)
    return names


@pytest.mark.parametrize("page", [page for page in [*MARKDOWN, ROOT / "README.md", ROOT / "README_zh.md"]
                                  if blocks(page, "python")], ids=lambda page: page.stem)
def test_the_python_of_a_page_runs_and_gives_the_shapes_it_states(page, tmp_path, monkeypatch, capsys):
    names = run(page, tmp_path, monkeypatch)
    code = "\n".join(blocks(page, "python"))
    for name, shape in re.findall(r"^\s*(\w+) = .*#\s*\[([\d, ]+)\]", code, flags=re.M):  # y = ...  # [32, 24, 7]
        assert list(names[name].shape) == [int(size) for size in shape.split(",")], name
    for printed in re.findall(r"print\(\w+\)\s+# (.+)$", code, flags=re.M):  # print(error)   # the message
        assert printed in capsys.readouterr().out


def test_the_first_forecast_continues_the_frame_in_its_units(tmp_path, monkeypatch):
    names = run(DOCS / "use" / "forecast.md", tmp_path, monkeypatch)
    frame, future = names["frame"], names["future"]
    assert future.index.equals(pd.date_range(frame.index[-1], periods=25, freq="h")[1:]) and list(future.columns) == list(frame.columns)
    assert future["load"].between(380, 620).all() and np.isfinite(future["price"]).all()  # load swings from 400 to 600
    error = names["model"].validation_error  # the page says: load far below 1, the random walk price near 1
    assert error["load"] < 0.3 and 0.7 < error["price"] < 1.5
    assert names["later"].index[0] == frame.index[-48] and names["again"].equals(future)


def test_the_loop_of_the_first_forecast_page_gives_the_units_of_the_data(tmp_path, monkeypatch):
    names = run(DOCS / "use" / "forecast.md", tmp_path, monkeypatch)
    assert names["ahead"].shape == (24, 3) and torch.isfinite(names["ahead"]).all()
    last, spread = names["series"][-1], names["std"].min()
    assert (names["prediction"][0, 0] - last).abs().max() > spread  # the check below tells the units apart
    assert (names["ahead"][0] - last).abs().max() < spread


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


def csv_run(tmp_path, target=None):  # the page's command on a file like its example, with the fewest rows it names
    page = (DOCS / "use" / "csv.md").read_text()
    columns = re.search(r"^date,(.+)$", page, flags=re.M).group(1).split(",")
    rows = int(re.search(r"at least (\d+) rows", page).group(1))
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(rows, len(columns))).cumsum(0), columns=columns)
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=rows, freq="h"))
    frame.to_csv(tmp_path / "my_data.csv", index=False)
    command = next(line for line in blocks(DOCS / "use" / "csv.md", "bash")[0].splitlines() if "tslib.cli" in line)
    words = shlex.split(command)[1:] + ["--train_epochs", "1", "--num_workers", "0"]
    if target:
        words[words.index("--target") + 1] = target
    done = subprocess.run([sys.executable, *words], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return frame, done.stdout


def test_the_csv_page_trains_on_a_file_like_its_example(tmp_path):
    _, printed = csv_run(tmp_path)
    assert re.search(r"mse:\s*[\d.]+, mae:\s*[\d.]+", printed)
    for path in ("checkpoints/*/checkpoint.pth", "checkpoints/*/config.json", "results/*/pred.npy", "results/*/true.npy",
                 "test_results/*", "result_long_term_forecast.txt"):  # the table "What it writes"
        assert list(tmp_path.glob(path)), path
    model = load_model(next(tmp_path.glob("checkpoints/*")))  # the save page
    window = torch.randn(96, 3)
    with torch.no_grad():
        future = forecast(model, ((window - model.scaling["mean"]) / model.scaling["std"])[None])[0]
    assert future.shape == (24, 3)


def test_the_csv_page_says_how_the_data_is_scaled_and_ordered(tmp_path):
    page = (DOCS / "use" / "csv.md").read_text()
    assert "first 70 %" in page and "last series" in page  # the two statements this test checks
    frame, _ = csv_run(tmp_path, target="temperature")  # the first column of the file
    values = frame["temperature"].to_numpy()
    train, test = values[:int(len(values) * 0.7)], values[len(values) - int(len(values) * 0.2):]
    true = np.load(next(tmp_path.glob("results/*/true.npy")))
    np.testing.assert_allclose(true[0, :, -1], (test[:24] - train.mean()) / train.std(), atol=1e-4)


def test_the_imputation_of_the_tasks_page_fills_every_gap():
    first, names = blocks(DOCS / "use" / "tasks.md", "python")[0], {}  # a later block uses the name rebuilt again
    exec(first, names)
    x, filled, known = names["x"], names["filled"], names["mask"] == 1
    assert torch.equal(filled[~known], names["rebuilt"][~known]) and filled[~known].count_nonzero()
    assert names["gaps"].isnan().any() and filled.isfinite().all() and torch.equal(filled[known], x[known])


CALLS = {  # the calls of the pages "Your first forecast" and "Other tasks"
    "long_term_forecast": (dict(pred_len=24), lambda model, x: forecast(model, x), (2, 24, 3)),
    "imputation": (dict(pred_len=0, label_len=0), lambda model, x: model(x, None, None, None, torch.ones_like(x)), (2, 96, 3)),
    "anomaly_detection": (dict(pred_len=0, label_len=0), lambda model, x: model(x, None, None, None), (2, 96, 3)),
    "classification": (dict(pred_len=0, label_len=0, num_class=4), lambda model, x: model(x, torch.ones(2, 96), None, None), (2, 4)),
}


@pytest.mark.parametrize("task", CALLS)
def test_the_call_of_a_page_works_for_every_model_without_a_note(task):  # the notes of the model table are the exceptions
    settings, call, shape = CALLS[task]
    wrong = {}
    for name in list_models(task):
        if MODELS[name].needs or MODELS[name].note:
            continue
        try:
            model = build_model(name, task_name=task, seq_len=96, enc_in=3, d_model=16, d_ff=32, **settings).eval()
            with torch.no_grad():
                got = tuple(call(model, torch.randn(2, 96, 3)).shape)
        except Exception as error:
            got = type(error).__name__
        if got != shape:
            wrong[name] = got
    assert not wrong


def test_the_scripts_of_the_pages_exist():
    scripts = re.findall(r"bash (\./scripts/\S+)", "".join(page.read_text() for page in MARKDOWN))
    assert len(scripts) >= 5 and all((ROOT / script).is_file() for script in scripts)


def test_the_install_page_names_the_extras_and_the_python_of_the_package():
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    page = (DOCS / "use" / "index.md").read_text()
    table = page[page.index("| Extra | For |"):]
    assert set(re.findall(r"`(\w+)`", table.split("\n\n")[0])) == set(project["optional-dependencies"])
    assert f"Python {project['requires-python'].removeprefix('>=')} or newer" in page


@pytest.mark.parametrize("path", PAGES)
def test_a_generated_page_is_current(path):  # python -m tools.gen_docs
    assert (ROOT / path).read_text() == PAGES[path]()


def test_every_page_is_in_the_navigation_and_every_entry_is_a_page():
    navigation = re.findall(r'"([\w/-]+\.md)"', (ROOT / "zensical.toml").read_text())
    assert sorted(navigation) == sorted(str(page.relative_to(DOCS)) for page in MARKDOWN)


def test_every_paper_line_belongs_to_a_model_file():
    files = [line.split(",")[0] for line in (ROOT / "tools" / "papers.csv").read_text().splitlines()[1:]]
    assert set(filter(None, files)) == set(MODELS) and len(files) == len(set(files))
