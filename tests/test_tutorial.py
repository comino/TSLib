"""The code cells of the TimesNet tutorial, put together as its text says, do what the package does."""
import ast
import json
import math
import re
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tslib import default_args
from tslib.cli import build_parser
from tslib.data_provider import data_factory
from tslib.exp import exp_long_term_forecasting as packaged
from tslib.models import TimesNet
from tslib.utils.tools import EarlyStopping

NOTEBOOK = Path(__file__).resolve().parent.parent / "tutorial" / "TimesNet_tutorial.ipynb"
CELLS = [(cell["cell_type"], "".join(cell["source"])) for cell in json.loads(NOTEBOOK.read_text())["cells"]]
TEXT = "\n".join(source for _, source in CELLS)


@pytest.fixture(scope="module")
def tutorial():
    """The names of the notebook. A cell with methods fills in the class that was announced with "..." before, else the experiment."""
    names, announced = {}, None
    names["Exp"] = type("Exp", (packaged.Exp_Long_Term_Forecast,), {})  # builds the model; the rest is the notebook's
    for number, (kind, source) in enumerate(CELLS):
        if kind != "code" or source.startswith("%pip"):
            continue
        exec(compile(source, f"cell {number}", "exec"), names)
        for part in ast.parse(source).body:
            if isinstance(part, ast.ClassDef) and any(getattr(node, "value", None) is Ellipsis for node in ast.walk(part)):
                announced = names[part.name]
            elif isinstance(part, ast.FunctionDef) and [arg.arg for arg in part.args.args][:1] == ["self"]:
                setattr(announced if part.name in vars(announced) else names["Exp"], part.name, names[part.name])
    return names


def test_the_tutorial_shows_what_the_tests_below_run(tutorial):  # not a method the experiment inherits from the package
    shown = {"Exp": "train vali test _get_data _select_optimizer _select_criterion", "TimesBlock": "__init__ forward",
             "Model": "__init__ forecast imputation anomaly_detection classification forward",
             "Dataset_ETT_hour": "__init__ __read_data__ __getitem__ __len__ inverse_transform", "EarlyStopping": "__call__ save_checkpoint"}
    for name, methods in shown.items():
        for method in methods.split():
            code = vars(tutorial[name])[method].__code__
            assert code.co_filename.startswith("cell ") and len(code.co_code) > 10, (name, method)  # more than its "..."
    for function in ("data_provider", "adjust_learning_rate", "visual", "FFT_for_Period"):
        assert tutorial[function].__code__.co_filename.startswith("cell "), function
    assert "split over several cells" in TEXT  # it says that a class is announced first and filled in later


@pytest.fixture(scope="module")
def ett(tmp_path_factory):  # a file with the rows and the columns of ETTh1
    folder, rows = tmp_path_factory.mktemp("ett"), 17420
    values = np.random.default_rng(0).normal(size=(rows, 7)).cumsum(0)
    frame = pd.DataFrame(values, columns=["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"])
    frame.insert(0, "date", pd.date_range("2016-07-01", periods=rows, freq="h"))
    frame.to_csv(folder / "ETTh1.csv", index=False)
    return folder


def arguments(ett, **given):
    return default_args(data="ETTh1", root_path=str(ett), data_path="ETTh1.csv", seq_len=96, label_len=48, pred_len=96, **given)


@pytest.mark.parametrize("task", ["long_term_forecast", "short_term_forecast", "imputation", "anomaly_detection", "classification"])
def test_the_model_of_the_tutorial_is_the_packages(tutorial, task):
    args = default_args(task_name=task, model="TimesNet", seq_len=24, label_len=12, pred_len=8 if "forecast" in task else 0, enc_in=3,
                        dec_in=3, c_out=3, d_model=8, d_ff=8, top_k=2, num_class=4)
    torch.manual_seed(0)
    model, package = tutorial["Model"](args).eval(), TimesNet.Model(args).eval()
    package.load_state_dict(model.state_dict())
    x, marks = torch.randn(2, 24, 3), torch.randn(2, 24, 4)
    inputs = (x, torch.ones(2, 24) if task == "classification" else marks, None, None, (torch.rand_like(x) > 0.3).float())
    torch.testing.assert_close(model(*inputs), package(*inputs), rtol=0, atol=1e-6)


@pytest.mark.parametrize("features, embed", [("M", "timeF"), ("MS", "fixed"), ("S", "timeF")])
@pytest.mark.parametrize("own", [False, True], ids=["packaged dataset", "tutorial's dataset"])
def test_the_data_of_the_tutorial_is_the_packages(tutorial, ett, monkeypatch, features, embed, own):
    if own:
        monkeypatch.setitem(tutorial["data_dict"], "ETTh1", tutorial["Dataset_ETT_hour"])
    args = arguments(ett, features=features, embed=embed, target="MUFL")
    for flag in ("train", "val", "test"):
        (_, ours), (_, package) = tutorial["data_provider"](args, flag), data_factory.data_provider(args, flag)
        assert len(ours) == len(package)
        torch.manual_seed(0)
        first = next(iter(ours))
        torch.manual_seed(0)
        assert len(first) == 4  # window, target, and the calendar features of both
        for got, expected in zip(first, next(iter(package)), strict=True):
            np.testing.assert_allclose(got, expected)


TINY = dict(d_model=4, d_ff=4, top_k=1, n_heads=1, num_kernels=1, e_layers=1, factor=1)


@pytest.mark.parametrize("given, outputs", [
    (dict(model="DLinear"), 7), (dict(model="DLinear", features="MS", c_out=1, inverse=True), 7),
    (dict(model="Informer", features="MS", c_out=1, inverse=True, **TINY), 1),  # its raw output is the target alone
    (dict(model="Informer", features="MS", c_out=2, inverse=True, **TINY), 2),  # the target is the last of them
    (dict(model="TimesNet", **TINY), 7),
    (dict(model="DLinear", use_amp=True), 7)], ids=["M", "MS inverse", "one output", "two outputs", "TimesNet", "AMP"])  # no GPU: AMP's calls without its rounding
def test_an_experiment_of_the_tutorial_gives_the_packages_forecasts(tutorial, ett, tmp_path, monkeypatch, given, outputs):
    args = arguments(ett, batch_size=512, train_epochs=1 if given["model"] == "TimesNet" else 2, **given)
    forecasts = []
    for number, experiment in enumerate((tutorial["Exp"], packaged.Exp_Long_Term_Forecast)):
        folder = tmp_path / str(number)
        folder.mkdir()
        monkeypatch.chdir(folder)
        torch.manual_seed(0)
        run = experiment(args)
        run.train("run")
        run.test("run")
        forecasts.append([np.load(folder / "results" / "run" / f"{name}.npy") for name in ("pred", "true", "metrics")])
    with torch.no_grad():
        assert run.model(torch.zeros(1, 96, 7), torch.zeros(1, 96, 4), torch.zeros(1, 144, 7), torch.zeros(1, 144, 4)).shape[-1] == outputs
    assert forecasts[0][0].shape == (2785, 96, 1 if args.features == "MS" else 7)
    for got, expected in zip(*forecasts):
        np.testing.assert_allclose(got, expected, rtol=1e-6)


@pytest.mark.parametrize("own", [True, False], ids=["tutorial", "package"])
@pytest.mark.parametrize("losses, saved, end", [
    ([np.nan] * 4, [0], 2), ([np.inf] * 4, [0], 2), ([np.nan, 1, 2, 3], [0, 1], 3), ([1, np.nan, np.inf, 0], [0], 2), ([3, 2, 2, 4, 5], [0, 1, 2], 4)])
def test_early_stopping_saves_the_first_epoch_and_better_ones_and_ends_after_patience(tutorial, own, losses, saved, end):
    stopping, kept = (tutorial["EarlyStopping"] if own else EarlyStopping)(patience=2), []
    stopping.save_checkpoint = lambda loss, model, path: kept.append(epoch)
    for epoch, loss in enumerate(losses):
        stopping(loss, None, None)
        if stopping.early_stop:
            break
    assert (kept, epoch) == (saved, end)


@pytest.mark.parametrize("features", ["M", "MS"])
def test_the_amp_excerpt_compares_the_horizon_alone_as_the_training_does(tutorial, ett, features):
    excerpt = next(source for kind, source in CELLS if kind == "markdown" and source.startswith("```python") and "autocast" in source)
    args = arguments(ett, model="DLinear", features=features, use_amp=True)
    run = tutorial["Exp"](args)
    batch = [part.float() for part in next(iter(run._get_data("train")[1]))]
    names = dict(torch=torch, self=run, criterion=torch.nn.MSELoss(), model_optim=torch.optim.SGD(run.model.parameters(), lr=0.1),
                 scaler=torch.cuda.amp.GradScaler(), dec_inp=torch.zeros_like(batch[1]),
                 **dict(zip(("batch_x", "batch_y", "batch_x_mark", "batch_y_mark"), batch)))
    with torch.no_grad():
        target, future = (part[:, -96:, -1:] if features == "MS" else part[:, -96:] for part in (batch[1], run.model(batch[0], None, None, None)))
    before = [weight.clone() for weight in run.model.parameters()]
    exec(excerpt.removeprefix("```python").rsplit("```", 1)[0], names)
    torch.testing.assert_close(names["loss"].detach(), ((future - target) ** 2).mean())
    assert any(not torch.equal(old, new) for old, new in zip(before, run.model.parameters()))  # the step was made


@pytest.fixture(scope="module")
def shell():
    """Folder, program and arguments of every call the bash blocks of the notebook make, started where it says it runs: tutorial/."""
    calls = []
    for source in (source for _, source in CELLS if source.startswith("```bash")):
        block = source.removeprefix("```bash").rsplit("```", 1)[0]
        record = "python() { printf '%s\\037' \"$PWD\" \"$@\"; echo; }\nexport -f python\n"  # python only writes down how it was called
        done = subprocess.run(["bash", "-c", record + block], cwd=NOTEBOOK.parent, capture_output=True, text=True)
        assert done.returncode == 0 and not done.stderr, done.stderr
        calls.append([line.split("\037")[:-1] for line in done.stdout.splitlines()])
    return calls


def test_the_commands_of_the_tutorial_are_run_pys_and_find_their_files_from_its_folder(shell):
    (own,), script = shell
    for folder, *words in [own, *script]:
        words.remove("-u")
        assert (Path(folder) / words[0]).resolve() == NOTEBOOK.parent.parent / "run.py"
        args = build_parser().parse_args(words[1:])
        assert (Path(folder) / args.root_path).resolve() == NOTEBOOK.parent.parent / "dataset" / "ETT-small"
        assert (args.model, args.data, args.data_path, args.seq_len) == ("TimesNet", "ETTh1", "ETTh1.csv", 96)
    assert len(script) == 4 and own[1:] == script[0][1:]  # the command shown is the first of the script


def test_the_counts_the_tutorial_names_are_those_of_its_command(shell, ett):
    args = build_parser().parse_args(shell[0][0][3:])
    args.root_path = str(ett)
    shown = lambda pattern: [int(number) for number in re.search(pattern, TEXT, flags=re.M).groups()]
    for flag, windows in (("train", 8449), ("val", 2785), ("test", 2785)):  # 12 and 4 months of hours, less the 96 steps of the last target
        assert shown(rf"^{flag} (\d+)") == [windows] == [len(data_factory.data_provider(args, flag)[0])]
    size = args.batch_size
    for flag, windows, batches, text in (("train", 8449, 265, r"`Steps: (\d+)` .*: (\d+) of (\d+) windows and a last one with a single window"),
                                         ("test", 2785, 88, r"in (\d+) batches \((\d+) of (\d+) windows and a last one with a single window")):
        loader = data_factory.data_provider(args, flag)[1]
        assert len(loader) == math.ceil(windows / size) == batches and shown(text) == [batches, batches - 1, size]
        *_, last = (len(batch[0]) for batch in loader)
        assert last == windows - (batches - 1) * size == 1


def test_the_tutorial_installs_from_files_that_are_there():  # it runs in its own folder
    lines = [shlex.split(line) for line in re.findall(r"^%pip (.+)$", TEXT, flags=re.M)]
    assert lines == [["install", "-r", "../requirements.txt"], ["install", "--no-deps", "-e", ".."]]
    assert (NOTEBOOK.parent / "../requirements.txt").is_file() and (NOTEBOOK.parent / ".." / "pyproject.toml").is_file()
