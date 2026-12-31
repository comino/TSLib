"""Every run.py command that a script in scripts/ starts can start: its flags, model, task and dataset exist and fit each other."""
import contextlib
import io
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_experiments import starts
from tests.test_fidelity_mixers import check_wpmixer
from tslib import registry
from tslib.cli import build_parser
from tslib.data_provider.data_factory import data_dict
from tslib.data_provider.data_loader import Dataset_Custom
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.models import WPMixer

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
PARSER = build_parser()
SERIES = {  # columns of the benchmark files beside the date, as the papers' dataset tables give them
    **dict.fromkeys(["ETTh1.csv", "ETTh2.csv", "ETTm1.csv", "ETTm2.csv", "national_illness.csv"], 7), "exchange_rate.csv": 8,
    "weather.csv": 21, "electricity.csv": 321, "traffic.csv": 862, "MSL": 55, "SMAP": 25, "SMD": 38, "PSM": 25, "SWAT": 51,
    **dict.fromkeys(["NP.csv", "PJM.csv", "BE.csv", "FR.csv", "DE.csv"], 3), "m4": 1}
RECORD = r"""python() { printf '%s\037' "$script" "$@"; echo; }
for script in "$@"; do ( . "$script" ) | grep $'\037'; done"""  # python only writes down how it was called


@pytest.fixture(scope="module")
def commands(tmp_path_factory):
    """(script, arguments of run.py) of every command, with the variables and loops of the scripts run by bash."""
    scripts = [str(path) for path in sorted(SCRIPTS.rglob("*.sh")) if "run.py" in path.read_text()]
    done = subprocess.run(["bash", "-c", RECORD, "bash", *scripts], cwd=tmp_path_factory.mktemp("empty"), capture_output=True, text=True)
    assert not done.stderr  # a line bash cannot run, for example flags after a missing backslash
    calls = [line.split("\037")[:-1] for line in done.stdout.splitlines()]
    assert {call[0] for call in calls} == set(scripts) and len(calls) > 1290
    return [(str(Path(script).relative_to(SCRIPTS)), words[words.index("run.py") + 1:]) for script, *words in calls]


def problem(words):
    """What run.py's parser says against these arguments, or None."""
    with contextlib.redirect_stderr(io.StringIO()) as said:
        try:
            PARSER.parse_args(words)
        except SystemExit:
            return said.getvalue().splitlines()[-1]


def test_scripts_pass_only_arguments_run_py_takes(commands):  # flags and the type of their values
    assert not {script: problem(words) for script, words in commands if problem(words)}


def parsed(commands):
    return [(script, PARSER.parse_args(words)) for script, words in commands if not problem(words)]


def test_scripts_run_models_on_tasks_the_registry_offers(commands):
    # a script is the authors' record that the model runs the task: the registry must not refuse any of them
    assert not {(script, args.model, args.task_name) for script, args in parsed(commands)
                if args.model not in registry.MODELS or args.task_name not in registry.MODELS[args.model].tasks}


def test_scripts_name_datasets_that_exist_in_the_documented_folder(commands):  # docs/research/index.md: ./dataset
    assert not {(script, args.data) for script, args in parsed(commands) if args.data not in data_dict}
    assert not {(script, args.root_path) for script, args in parsed(commands) if not args.root_path.startswith("./dataset/")}


def test_scripts_pass_no_option_their_experiment_refuses(commands, monkeypatch):
    # 148 of them name a loss and WPMixer's mixed precision; an experiment looks its model up after it has checked the options
    given = [args for _, args in parsed(commands)]
    assert sum(args.loss != "MSE" for args in given) == 148 and any(args.use_amp for args in given)
    for args in given:
        starts(monkeypatch, **vars(args))


def reads(model, argument):
    return re.search(rf"\b(configs|args)\.{argument}\b", (SCRIPTS.parent / "tslib" / "models" / f"{model}.py").read_text())


def test_scripts_size_a_model_for_the_series_of_its_dataset(commands):
    wrong, checked = set(), 0
    for script, args in parsed(commands):
        if args.task_name == "classification":  # the experiment takes the size from the data
            continue
        series = SERIES[args.data if args.data in SERIES else args.data_path]
        inside = 1 if args.features == "S" else series
        outside = {inside, 1} if args.features == "MS" else {inside}  # MS: all series or the target alone
        decoder = [("dec_in", {inside})] if "forecast" in args.task_name else []  # the other tasks build none
        for argument, fits in [("enc_in", {inside}), *decoder, ("c_out", outside)]:
            if reads(args.model, argument) and (args.model, argument) != ("TiDE", "c_out"):  # TiDE's decoder width
                checked += 1
                if getattr(args, argument) not in fits:
                    wrong.add((script, argument, getattr(args, argument), series, args.features))
    assert checked > 1500 and not wrong


@pytest.mark.parametrize("folder, name, file", [("ECL", "ECL", "electricity.csv"), ("Traffic", "traffic", "traffic.csv"), ("Weather", "weather", "weather.csv")])
def test_the_wpmixer_scripts_score_every_series_of_their_dataset(commands, tmp_path, monkeypatch, folder, name, file):
    runs = [args for script, args in parsed(commands) if script == f"long_term_forecast/{folder}_script/WPMixer.sh"]
    assert sorted(args.pred_len for args in runs) == [96, 192, 336, 720]
    assert {args.model_id for args in runs} == {f"{name}_wpmixer"}  # the folder of a run names the dataset only here: --data is custom for all
    series, rows = SERIES[file], 3600  # a fifth of them is the longest horizon
    frame = pd.DataFrame(np.random.default_rng(0).integers(0, 100, (rows, series)), columns=[*map(str, range(series - 1)), "OT"])
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=rows, freq="h"))
    frame.to_csv(tmp_path / file, index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Dataset_Custom, "__len__", lambda self: 1)  # one window is enough
    for args in runs:
        assert (args.data_path, args.data, args.model, args.features) == (file, "custom", "WPMixer", "M")
        args.root_path, args.use_gpu, args.device = "./", False, torch.device("cpu")  # the rest is the script's
        Exp_Long_Term_Forecast(args).test("run")
        scored = np.load("results/run/pred.npy")
        assert scored.shape == (1, args.pred_len, series) == np.load("results/run/true.npy").shape and np.isfinite(scored).all()


# wavelet, level, expansion factors, stride, dropout of the mixers and of the embedding for the horizons 96, 192, 336, 720. The
# authors' scripts (WPMixer repository, scripts/Full_HyperSearch at 74104c9) and table 7 of the paper, which has level 3 and
# the rates 0.1 and 0.4 for weather at 720
TUNED = {
    "ETTh1": [("db2", 2, 5, 8, 8, 0.4, 0.1), ("db3", 2, 5, 5, 8, 0.05, 0.2), ("db2", 1, 3, 3, 8, 0.0, 0.4), ("db2", 1, 5, 3, 8, 0.2, 0.4)],
    "ETTh2": [("db2", 2, 5, 5, 8, 0.0, 0.1), ("db2", 3, 3, 8, 8, 0.0, 0.0), ("db2", 5, 5, 3, 8, 0.1, 0.1), ("db2", 5, 5, 5, 8, 0.4, 0.0)],
    "ETTm1": [("db2", 1, 5, 3, 24, 0.4, 0.2), ("db3", 1, 3, 7, 24, 0.4, 0.05), ("db5", 1, 7, 7, 24, 0.4, 0.0), ("db5", 4, 3, 8, 24, 0.4, 0.05)],
    "ETTm2": [("bior3.1", 1, 3, 8, 24, 0.4, 0.0), ("db2", 1, 3, 7, 24, 0.2, 0.1), ("db2", 1, 3, 5, 24, 0.4, 0.0), ("db2", 1, 3, 8, 24, 0.4, 0.0)],
    "weather": [("db3", 2, 3, 7, 8, 0.4, 0.1), ("db3", 1, 3, 7, 8, 0.4, 0.0), ("db3", 2, 7, 7, 8, 0.4, 0.4), ("db2", 1, 7, 5, 8, 0.4, 0.2)],
    "electricity": [("sym3", 2, 3, 5, 8, 0.1, 0.0), ("coif5", 3, 7, 5, 8, 0.1, 0.05), ("sym4", 1, 5, 7, 8, 0.2, 0.05), ("db2", 2, 7, 8, 8, 0.1, 0.0)],
    "traffic": [("db3", 1, 3, 5, 8, 0.05, 0.05), ("db3", 1, 3, 5, 8, 0.05, 0.0), ("bior3.1", 1, 7, 7, 8, 0.0, 0.1), ("db3", 1, 7, 3, 8, 0.05, 0.2)]}
RUNS = {(name, horizon): run for name, runs in TUNED.items() for horizon, run in zip((96, 192, 336, 720), runs)}


def test_the_wpmixer_scripts_train_the_authors_tuned_models(commands):
    built = {(Path(args.data_path).stem, args.pred_len): WPMixer.Model(args) for _, args in parsed(commands) if args.model == "WPMixer"}
    assert set(built) == set(RUNS)
    for run, model in built.items():
        check_wpmixer(model, *RUNS[run])


def test_scripts_that_call_other_scripts_find_them():
    called = {(path.name, name) for path in SCRIPTS.rglob("*.sh") for name in re.findall(r"^\./(scripts/\S+\.sh)", path.read_text(), flags=re.M)}
    assert len(called) == 8 and all((SCRIPTS.parent / name).is_file() for _, name in called)
