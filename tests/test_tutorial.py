"""The code cells of the TimesNet tutorial, put together as its text says, do what the package does."""
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tslib import default_args
from tslib.data_provider import data_factory
from tslib.exp import exp_long_term_forecasting as packaged
from tslib.models import TimesNet

NOTEBOOK = Path(__file__).resolve().parent.parent / "tutorial" / "TimesNet_tutorial.ipynb"
CELLS = [(cell["cell_type"], "".join(cell["source"])) for cell in json.loads(NOTEBOOK.read_text())["cells"]]
TEXT = "\n".join(source for _, source in CELLS)


@pytest.fixture(scope="module")
def tutorial():
    """The names of the notebook. A cell with methods fills in the class that was announced with "..." before, else the experiment."""
    names, announced = {}, None
    names["Exp"] = type("Exp", (packaged.Exp_Long_Term_Forecast,), {})  # builds the model; the rest is the notebook's
    for kind, source in CELLS:
        if kind != "code" or source.startswith("%pip"):
            continue
        exec(source, names)
        for part in ast.parse(source).body:
            if isinstance(part, ast.ClassDef) and any(getattr(node, "value", None) is Ellipsis for node in ast.walk(part)):
                announced = names[part.name]
            elif isinstance(part, ast.FunctionDef) and [arg.arg for arg in part.args.args][:1] == ["self"]:
                setattr(announced if part.name in vars(announced) else names["Exp"], part.name, names[part.name])
    return names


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
        for got, expected in zip(first, next(iter(package))):
            np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("given", [{}, dict(features="MS", c_out=1, inverse=True)], ids=["M", "MS inverse"])
def test_an_experiment_of_the_tutorial_gives_the_packages_forecasts(tutorial, ett, tmp_path, monkeypatch, given):
    args = arguments(ett, model="DLinear", batch_size=512, train_epochs=2, **given)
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
    assert forecasts[0][0].shape == (2785, 96, 1 if given else 7)
    for got, expected in zip(*forecasts):
        np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_the_counts_the_tutorial_names_are_those_of_a_run(ett):
    args = arguments(ett)  # batches of 32, as run.py has it
    for flag in ("train", "val", "test"):
        assert int(re.search(rf"^{flag} (\d+)", TEXT, flags=re.M).group(1)) == len(data_factory.data_provider(args, flag)[0])
    steps, batches = (len(data_factory.data_provider(args, flag)[1]) for flag in ("train", "test"))
    assert int(re.search(r"Steps: (\d+)", TEXT).group(1)) == steps
    assert int(re.search(r"in (\d+) batches", TEXT).group(1)) == batches


def test_the_tutorial_installs_from_files_that_are_there():  # it runs in its own folder
    paths = re.findall(r"^%pip install .*?(\S+)$", TEXT, flags=re.M)
    assert paths == ["../requirements.txt", ".."] and all((NOTEBOOK.parent / path).exists() for path in paths)


def test_the_commands_of_the_tutorial_are_run_pys():
    from tslib.cli import build_parser
    command = next(source for _, source in CELLS if "python -u run.py" in source)
    words = command.replace("\\\n", " ").split("run.py", 1)[1].split("```")[0].replace("$model_name", "TimesNet").split()
    args = build_parser().parse_args(words)
    assert (args.model, args.data, args.seq_len, args.pred_len) == ("TimesNet", "ETTh1", 96, 96)
    for script in re.findall(r"bash \./(\S+\.sh)", TEXT):
        assert (NOTEBOOK.parent.parent / script).is_file()
