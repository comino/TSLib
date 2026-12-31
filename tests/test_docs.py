"""The documentation tells the truth: its Python runs, its commands are run.py's, its generated pages are current."""
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from tests.test_scripts import PARSER, problem
from tools.gen_docs import PAGES
from tslib import build_model, default_args, forecast, list_models, load_model
from tslib.data_provider.data_factory import data_dict
from tslib.data_provider.m4 import M4Meta
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.registry import ALL, MODELS
from tslib.utils.tools import save_run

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
    """The arguments of every run.py call in the bash blocks of a page, with its continuation lines."""
    lines = [line for block in re.findall(r"^```bash\n(.*?)^```", text, flags=re.M | re.S) for line in block.replace("\\\n", " ").splitlines()]
    return [shlex.split(re.split(r"run\.py|tslib\.cli", line, maxsplit=1)[1], comments=True) for line in lines
            if "run.py" in line or "tslib.cli" in line]


def test_the_commands_of_the_pages_are_run_pys():
    calls = [words for page in PAGES_WITH_COMMANDS for words in commands(page.read_text())]
    assert len(calls) >= 8
    for words in calls:
        assert problem(words) is None, (problem(words), words)
        args = PARSER.parse_args(words)
        assert args.model == "MyModel" or args.task_name in MODELS[args.model].tasks, words
        assert args.data in data_dict, words


@pytest.mark.parametrize("program", ["python -u run.py", "python -m tslib.cli"])
def test_a_typo_in_a_command_of_a_page_is_seen_on_every_line_of_it(program):
    words = commands((DOCS / "research" / "training.md").read_text())[0]
    lines = re.split(r" (?=--)", " ".join([program, *words]))  # an option per line
    assert len(lines) > 15
    page = lambda lines: "```bash\n" + " \\\n  ".join(lines) + "\n```\n"
    assert commands(page(lines)) == [words] and problem(words) is None
    for number, line in enumerate(lines[1:], 1):
        flag = line.split()[0]
        typo = commands(page([*lines[:number], line.replace(flag, flag + "z"), *lines[number + 1:]]))
        assert flag in (problem(typo[0]) or ""), flag


def test_the_flags_named_in_the_text_of_the_pages_exist():
    flags = {(page.name, flag) for page in PAGES_WITH_COMMANDS for flag in re.findall(r"`(--\w+)", page.read_text())}
    speed = re.findall(r"add_argument\('(--\w+)'", (ROOT / "benchmarks" / "speed.py").read_text())
    assert len(flags) > 30
    assert not {(page, flag) for page, flag in flags if flag not in OPTIONS and not (page == "speed.md" and flag in speed)}


def test_the_walkthrough_of_every_task_runs_the_five_experiments():
    page = (DOCS / "research" / "reproduce.md").read_text()
    calls = [PARSER.parse_args(words) for words in commands(page)]
    assert [args.task_name for args in calls] == list(ALL)  # as its numbered headings announce


def test_the_short_term_command_of_the_walkthrough_trains_and_forecasts_m4(tmp_path):
    page = (DOCS / "research" / "reproduce.md").read_text()
    words = commands(page)[1]
    args = PARSER.parse_args(words)
    assert (args.data, args.seasonal_patterns, args.num_workers) == ("m4", "Hourly", 2)
    folder, rng, horizon = tmp_path / "dataset" / "m4", np.random.default_rng(0), 48  # TimesNet, table 3: two days of hours
    folder.mkdir(parents=True)  # the three files of the dataset, with 20 series
    info = {"M4id": [f"H{n}" for n in range(20)], "SP": "Hourly", "Frequency": 24, "Horizon": horizon}
    pd.DataFrame(info).to_csv(folder / "M4-info.csv")
    for name, length in (("training.npz", 20 * horizon), ("test.npz", horizon)):
        with open(folder / name, "wb") as file:
            np.save(file, 100 + rng.normal(size=(20, length)))
    output = "m4_results/TimesNet/Hourly_forecast.csv"
    earlier = tmp_path / output
    earlier.parent.mkdir(parents=True)
    earlier.write_text("the forecasts of a run before")
    heading = page.index("# 2. Short-term")
    assert output in page[page.index("## One epoch"):heading]  # the page warns before the command overwrites it
    keep = re.search(r"`(mv m4_results/TimesNet \S+)`", page).group(1)
    subprocess.run(shlex.split(keep), cwd=tmp_path, check=True)
    done = subprocess.run([sys.executable, str(ROOT / "run.py"), *words], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    written = pd.read_csv(tmp_path / output, index_col="id")
    assert list(written.index) == info["M4id"]
    assert written.shape == (20, horizon) and np.isfinite(written.to_numpy()).all()
    assert (tmp_path / keep.split()[-1] / "Hourly_forecast.csv").read_text() == "the forecasts of a run before"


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


FILES = {"ETTh1": ("ETTh1.csv", "h", 14400, 11520), "ETTm1": ("ETTm1.csv", "15min", 57600, 46080), "custom": ("my.csv", "h", 2000, 1600)}
#        rows of the file, and the first the run's test forecast: ETT is cut after 12 and 4 months, any other file before its newest fifth


def save_recipe(frame):
    """The names after the recipe of the save page, for the run in this folder and this data."""
    frame.to_csv("newest.csv", index=False)
    names = {}
    exec("\n".join(blocks(DOCS / "use" / "save.md", "text")).replace("<run name>", "run").replace("my_data.csv", "newest.csv"), names)
    return names


@pytest.mark.parametrize("features, outputs", [("M", 2), ("M", 1), ("MS", 2), ("MS", 1)])  # one output stands for every series
@pytest.mark.parametrize("dates", ["B", "h", "zone", "zones", "compact"])
def test_the_recipe_of_the_save_page_reads_the_dates_and_gives_the_series_of_the_run(tmp_path, monkeypatch, dates, features, outputs):
    monkeypatch.chdir(tmp_path)
    index = pd.date_range("2024-01-01", periods=400, freq="B" if dates == "B" else "h")
    if dates == "zones":  # the clock changes on March 31
        index = pd.date_range("2024-03-20", periods=400, freq="h", tz="Europe/Berlin")
    written = {"zone": [f"{date}+02:00" for date in index], "compact": index.strftime("%Y%m%d%H").astype(int)}
    frame = pd.DataFrame({"date": written.get(dates, index.astype(str)),
                          "a": np.random.default_rng(0).normal(10, 1, 400), "OT": np.random.default_rng(1).normal(100, 5, 400)})
    frame.to_csv("my.csv", index=False)
    args = default_args(model="Transformer", data="custom", root_path="./", data_path="my.csv", features=features, seq_len=5, label_len=3, pred_len=4,
                        enc_in=2, dec_in=2, c_out=outputs, train_epochs=1, d_model=8, d_ff=8, n_heads=1, e_layers=1, inverse=True)
    run = Exp_Long_Term_Forecast(args)
    run.train("run")
    run.test("run")
    names = save_recipe(frame.iloc[:320])
    _, _, encoder, decoder = run._get_data("test")[0][0]
    np.testing.assert_allclose(names["marks"][0, :5], encoder, atol=1e-6)
    np.testing.assert_allclose(names["marks"][0, 2:], decoder, atol=1e-6)
    saved = np.load("results/run/pred.npy")[0]  # in the units of the file
    assert names["future"].shape == saved.shape == (4, 2 if features == "M" else 1)
    np.testing.assert_allclose(names["future"], saved, rtol=0, atol=1e-4)


def dated_run(tmp_path, monkeypatch, dates, **settings):  # an untrained run in a folder of its own, and its file
    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame({"date": dates.astype(str), "OT": np.random.default_rng(0).normal(size=len(dates))})
    args = default_args(model="Transformer", data="custom", features="S", seq_len=4, label_len=2, pred_len=3, enc_in=1, dec_in=1, c_out=1,
                        d_model=8, d_ff=8, n_heads=1, e_layers=1, **settings)
    folder = tmp_path / "checkpoints" / "run"
    folder.mkdir(parents=True)
    save_run(str(folder), build_model("Transformer", **vars(args)), args, SimpleNamespace(scaler=StandardScaler().fit(frame[["OT"]].to_numpy()), scale=True))
    return frame


@pytest.mark.parametrize("freq, days, ahead", [
    *[(freq, [1, 2, 3, 4, 5], [8, 9, 10]) for freq in ("b", "B", "1B", "1b")], ("2B", [1, 3, 5, 9, 11], [15, 17, 19])])  # 1 January 2024 is a Monday
def test_the_recipe_of_the_save_page_knows_business_days_from_the_run(tmp_path, monkeypatch, freq, days, ahead):
    names = save_recipe(dated_run(tmp_path, monkeypatch, pd.DatetimeIndex([f"2024-01-{day:02}" for day in days]), freq=freq))
    assert [str(day.date()) for day in names["ahead"]] == [f"2024-01-{day:02}" for day in ahead]


@pytest.mark.parametrize("start, end, freq, zone", [
    ("2024-03-20", "2024-04-10", "B", "Europe/Berlin"),  # Monday 00:00 is a Sunday in UTC, whose Friday is followed by a Saturday
    ("2024-03-20", "2024-04-10", "B", "Etc/GMT-2"),  # the same without a clock change
    ("2024-03-27", "2024-04-04", "2B", "Europe/Berlin"),  # Tuesday, Thursday, Monday and Wednesday in UTC; the next one is a Friday there
    ("2024-03-04 22:00", "2024-03-07 22:00", "B", "America/New_York")])  # Tuesday to Friday in UTC
def test_the_recipe_of_the_save_page_refuses_business_days_that_are_others_in_utc(tmp_path, monkeypatch, start, end, freq, zone):
    days = pd.date_range(start, end, freq=freq, tz=zone)
    with pytest.raises(AssertionError, match="write the future ones down"):
        save_recipe(dated_run(tmp_path, monkeypatch, days, freq=freq))


@pytest.mark.parametrize("start, end, zone, ahead", [
    ("2024-03-01", "2024-03-15", "America/New_York", ["2024-03-18", "2024-03-19", "2024-03-20"]),  # the clock changes on March 10
    ("2024-03-18 12:00", "2024-04-05 12:00", "Europe/Berlin", ["2024-04-08", "2024-04-09", "2024-04-10"])])  # and on March 31
def test_the_recipe_of_the_save_page_takes_business_days_that_are_the_same_in_utc(tmp_path, monkeypatch, start, end, zone, ahead):
    names = save_recipe(dated_run(tmp_path, monkeypatch, pd.date_range(start, end, freq="B", tz=zone), freq="b"))
    assert [str(day.date()) for day in names["ahead"]] == ahead


def test_the_recipe_of_the_save_page_refuses_business_hours(tmp_path, monkeypatch):  # pandas' own end at 17:00, the file's need not
    hours = pd.date_range("2024-01-01", "2024-01-12 23:00", freq="h")
    hours = hours[(hours.weekday < 5) & (hours.hour >= 8) & (hours.hour < 16)]
    with pytest.raises(AssertionError, match="write the future ones down"):
        save_recipe(dated_run(tmp_path, monkeypatch, hours, freq="h"))


def test_every_page_gives_the_number_of_protocol_choices_that_the_protocol_lists():
    page = (DOCS / "research" / "protocol.md").read_text()
    count = {6: "six", 7: "seven", 8: "eight"}[len(re.findall(r"^- ", page.split("\n## ")[0], re.M))]
    assert f"{count} of the protocol's choices" in page.lower()
    assert f"{count} of its choices" in (DOCS / "research" / "reproduce.md").read_text().lower()
    assert f"{count} choices of the evaluation protocol" in (DOCS.parent / "README.md").read_text().lower()


@pytest.mark.parametrize("data", FILES)
@pytest.mark.parametrize("features", ["M", "MS", "S"])
def test_the_recipe_of_the_save_page_repeats_the_forecast_of_the_run(tmp_path, monkeypatch, data, features):
    monkeypatch.chdir(tmp_path)
    name, freq, rows, first = FILES[data]
    columns = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    levels = 10.0 ** np.arange(7)  # each series at its own level and with its own spread
    frame = pd.DataFrame((np.random.default_rng(0).normal(size=(rows, 7)) + 5) * levels, columns=columns)
    frame.insert(0, "date", pd.date_range("2016-07-01", periods=rows, freq=freq))
    frame.to_csv(name, index=False)
    count = 1 if features == "S" else 7
    args = default_args(model="iTransformer", data=data, root_path="./", data_path=name, features=features, target="MUFL", seq_len=48, label_len=24,
                        pred_len=24, enc_in=count, dec_in=count, c_out=count, train_epochs=1, batch_size=1024, d_model=8, d_ff=8, n_heads=1,
                        e_layers=1, freq="h")
    run = Exp_Long_Term_Forecast(args)
    run.train("run")
    run.test("run")
    saved = np.load("results/run/pred.npy")[0]  # of the first window, in scaled units
    names = save_recipe(frame.iloc[:first])  # the data until the first forecast of the test
    shown = columns if features == "M" else ["MUFL"]  # custom data moves the target to the end
    if data == "custom" and features == "M":
        shown = [column for column in columns if column != "MUFL"] + ["MUFL"]
    train = frame[shown].to_numpy()[:int(rows * 0.7) if data == "custom" else first * 3 // 4]
    assert names["future"].shape == (24, len(shown)) and list(names["series"][-len(shown):]) == shown
    expected = saved.astype(float) * train.std(0) + train.mean(0)
    np.testing.assert_allclose((names["future"].numpy() - expected) / train.std(0), 0, atol=1e-5)


def test_the_save_page_names_what_an_apple_gpu_and_a_model_with_known_inputs_need():
    page = (DOCS / "use" / "save.md").read_text()
    sentence = next(line for line in page.splitlines() if "Apple GPU" in line)
    assert "single precision" in sentence and "on the CPU" in sentence
    model = build_model("TemporalFusionTransformer", data="ETTh1", seq_len=48, label_len=24, pred_len=24, enc_in=7, d_model=8).eval()
    with pytest.raises(ValueError, match="time features"):
        forecast(model, torch.randn(1, 48, 7))
    assert "TemporalFusionTransformer" in next(line for line in page.splitlines() if "Without them" in line)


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


def test_the_readmes_send_the_pretrained_models_to_their_packages():
    import tomllib
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    for page, words in {"README.md": "Pretrained models for zero-shot", "README_zh.md": "零样本预测的预训练模型"}.items():
        paragraph = next(line for line in (ROOT / page).read_text().splitlines() if words in line)
        (path, anchor), = re.findall(r"\]\(\./(docs/\S+?)#(\S+)\)", paragraph)
        sections = re.split(r"^#+ ", (ROOT / path).read_text(), flags=re.M)
        section = next(part for part in sections if slug(part.partition("\n")[0]) == anchor)
        row = next(line for line in section.splitlines() if "the pretrained models" in line)
        assert {"chronos", "tirex", "timesfm", "transformers"} <= set(re.findall(r"`(\w+)`", row)) & set(extras), page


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


def test_the_pointwise_benchmark_is_described_as_what_it_times():
    source = (ROOT / "benchmarks/pointwise_conv.py").read_text()
    _, described, code = source.split('"""', 2)
    entry = next(line for line in (ROOT / "CHANGELOG.md").read_text().splitlines() if "benchmarks/pointwise_conv.py" in line)
    assert ".backward()" in code and "optim" not in code  # it times no optimizer step, so neither text may promise one
    for text in described, entry:
        assert "forward and backward pass" in text.lower() and "training step" not in text.lower().replace("-", " ")
