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

from tests.test_scripts import PARSER, problem
from tools.gen_docs import PAGES
from tslib import build_model, default_args, forecast, list_models, load_model
from tslib.data_provider.data_factory import data_dict
from tslib.data_provider.m4 import M4Meta
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.registry import ALL, MODELS

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
MARKDOWN = sorted(DOCS.rglob("*.md"))
PAGES_WITH_COMMANDS = [*MARKDOWN, ROOT / "README.md", ROOT / "README_zh.md", ROOT / "CONTRIBUTING.md"]
OPTIONS = [option for action in PARSER._actions for option in action.option_strings]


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


def commands(text):
    """The arguments of every run.py call in the bash blocks of a page."""
    lines = [line for block in re.findall(r"^```bash\n(.*?)^```", text, flags=re.M | re.S) for line in block.splitlines()]
    return [shlex.split(re.split(r"run\.py|tslib\.cli", line, maxsplit=1)[1].rstrip("\\"), comments=True) for line in lines
            if "run.py" in line or "tslib.cli" in line]


def test_the_commands_of_the_pages_are_run_pys():
    calls = [words for page in PAGES_WITH_COMMANDS for words in commands(page.read_text())]
    assert len(calls) >= 8
    for words in calls:
        assert problem(words) is None, (problem(words), words)
        args = PARSER.parse_args(words)
        assert args.model == "MyModel" or args.task_name in MODELS[args.model].tasks, words
        assert args.data in data_dict, words


@pytest.mark.parametrize("flag", ["--warmup_steps", "--clip_grad", "--data", "--model_id"])  # on the lines 5, 6, 2 and 1 of the call
def test_a_typo_in_a_command_of_a_page_is_seen_on_every_line_of_it(flag):
    text = (DOCS / "research" / "training.md").read_text()
    command = next(block for block in blocks(DOCS / "research" / "training.md", "bash") if flag in block)
    assert not any(map(problem, commands(text)))
    assert any(map(problem, commands(text.replace(command, command.replace(f"{flag} ", f"{flag}z ")))))


def test_the_flags_named_in_the_text_of_the_pages_exist():
    flags = {(page.name, flag) for page in PAGES_WITH_COMMANDS for flag in re.findall(r"`(--\w+)", page.read_text())}
    speed = re.findall(r"add_argument\('(--\w+)'", (ROOT / "benchmarks" / "speed.py").read_text())
    assert len(flags) > 30
    assert not {(page, flag) for page, flag in flags if problem([flag]) and "unrecognized" in problem([flag])
                and flag not in OPTIONS and not (page == "speed.md" and flag in speed)}


def test_the_walkthrough_of_every_task_runs_the_five_experiments():
    page = (DOCS / "research" / "reproduce.md").read_text()
    calls = [PARSER.parse_args(words) for words in commands(page)]
    assert [args.task_name for args in calls] == list(ALL)  # as its numbered headings announce


def test_the_short_term_command_of_the_walkthrough_trains_and_forecasts_m4(tmp_path):
    page = (DOCS / "research" / "reproduce.md").read_text()
    words = commands(page)[1]
    assert PARSER.parse_args(words).data == "m4"
    pattern, folder = PARSER.parse_args(words).seasonal_patterns, tmp_path / "dataset" / "m4"
    folder.mkdir(parents=True)  # the three files of the dataset, with 20 series
    rng, horizon = np.random.default_rng(0), M4Meta.horizons_map[pattern]
    pd.DataFrame({"M4id": [f"X{n}" for n in range(20)], "SP": pattern, "Frequency": 1, "Horizon": horizon}).to_csv(folder / "M4-info.csv")
    for name, length in (("training.npz", 20 * horizon), ("test.npz", horizon)):
        with open(folder / name, "wb") as file:
            np.save(file, 100 + rng.normal(size=(20, length)))
    done = subprocess.run([sys.executable, str(ROOT / "run.py"), *words, "--num_workers", "0"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    written = pd.read_csv(next(tmp_path.glob("m4_results/*/*_forecast.csv")))  # where the page's table says
    assert written.shape == (20, horizon + 1)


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


def trained_on_ett(tmp_path, monkeypatch, **given):
    """The file's frame, load_model of a run on it, and the first window of the run's test split."""
    monkeypatch.chdir(tmp_path)
    rows = 14400  # the ETT loaders cut at fixed rows: 12, 4 and 4 months
    columns = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(rows, 7)) + 10 * np.arange(7), columns=columns)  # each at its own level
    frame.insert(0, "date", pd.date_range("2016-07-01", periods=rows, freq="h"))
    frame.to_csv("ETTh1.csv", index=False)
    args = default_args(model="DLinear", root_path="./", data_path="ETTh1.csv", seq_len=48, label_len=24, pred_len=24, train_epochs=1,
                        batch_size=512, **given)
    run = Exp_Long_Term_Forecast(args)
    run.train("run")
    return frame, load_model("checkpoints/run"), run._get_data("test")[0][0][0]


@pytest.mark.parametrize("data", ["ETTh1", "custom"])
@pytest.mark.parametrize("features", ["M", "MS", "S"])
@pytest.mark.parametrize("target", ["HUFL", "OT"])
def test_a_window_built_as_the_save_page_says_is_what_the_run_read(tmp_path, monkeypatch, data, features, target):
    count = 1 if features == "S" else 7
    frame, model, window = trained_on_ett(tmp_path, monkeypatch, data=data, features=features, target=target, enc_in=count, dec_in=count,
                                          c_out=count)
    page = (DOCS / "use" / "save.md").read_text()
    rule = next((block for block in blocks(DOCS / "use" / "save.md", "text") if "series = " in block),
                "series = [name for name in frame.columns if name not in ('date', model.args.target) and features != 'S'] + [model.args.target]")
    names = {"frame": frame, "model": model, "features": features}
    exec(rule, names)
    first = 12 * 30 * 24 + 4 * 30 * 24 if data == "ETTh1" else len(frame) - int(len(frame) * 0.2)
    ours = torch.tensor(frame[names["series"]].to_numpy()[first - 48:first], dtype=torch.float32)
    np.testing.assert_allclose((ours - model.scaling["mean"]) / model.scaling["std"], window, atol=1e-4)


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


def slug(heading):  # as GitHub makes an anchor of a heading
    return re.sub(r"[^\w\- ]", "", re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", heading).strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("page", ["README.md", "README_zh.md", "CONTRIBUTING.md"])
def test_every_link_of_the_readmes_into_the_repository_leads_somewhere(page):
    links = re.findall(r"\]\(([^)\s]+)\)", (ROOT / page).read_text())
    site = "https://comino.github.io/TSLib/"
    dead, checked = [], 0
    for link in links:
        path, _, anchor = link.partition("#")
        if path.startswith(site):  # a page of docs/
            name = path.removeprefix(site).strip("/")
            target = next((file for file in (DOCS / f"{name}.md", DOCS / name / "index.md") if file.is_file()), None)
        elif "://" in path:
            continue
        else:
            target = ROOT / (path or page)
        checked += 1
        if target is None or not target.exists():
            dead.append(link)
        elif anchor and anchor not in map(slug, re.findall(r"^#+ (.+)$", target.read_text(), flags=re.M)):
            dead.append(link)
    assert checked and not dead


@pytest.mark.parametrize("path", PAGES)
def test_a_generated_page_is_current(path):  # python -m tools.gen_docs
    assert (ROOT / path).read_text() == PAGES[path]()


def test_every_page_is_in_the_navigation_and_every_entry_is_a_page():
    navigation = re.findall(r'"([\w/-]+\.md)"', (ROOT / "zensical.toml").read_text())
    assert sorted(navigation) == sorted(str(page.relative_to(DOCS)) for page in MARKDOWN)


def test_every_paper_line_belongs_to_a_model_file():
    files = [line.split(",")[0] for line in (ROOT / "tools" / "papers.csv").read_text().splitlines()[1:]]
    assert set(filter(None, files)) == set(MODELS) and len(files) == len(set(files))
