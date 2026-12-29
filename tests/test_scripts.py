"""Every run.py command that a script in scripts/ starts can start: its flags, model, task and dataset exist and fit each other."""
import contextlib
import io
import re
import subprocess
from pathlib import Path

import pytest
import torch

from tslib import build_model, forecast, registry
from tslib.cli import build_parser
from tslib.data_provider.data_factory import data_dict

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
    assert {call[0] for call in calls} == set(scripts) and len(calls) > 1300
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


def test_the_wpmixer_scripts_forecast_every_series_of_their_dataset(commands):
    runs = [args for script, args in parsed(commands) if script.endswith("_script/WPMixer.sh")]
    assert len(runs) == 12  # electricity, traffic and weather with four horizons each
    for args in runs:
        given = {name: getattr(args, name) for name in ("seq_len", "pred_len", "label_len", "enc_in", "dec_in", "c_out", "d_model", "patch_len")}
        window = torch.randn(1, args.seq_len, SERIES[args.data_path])
        with torch.no_grad():
            assert forecast(build_model("WPMixer", **given).eval(), window).shape == (1, args.pred_len, window.shape[-1])
    folders = {(args.model_id, args.data, args.seq_len, args.pred_len, args.d_model) for args in runs}  # in a run's folder name
    assert len(folders) == 12  # with --data custom the name of the dataset has to be in --model_id


def test_scripts_that_call_other_scripts_find_them():
    called = {(path.name, name) for path in SCRIPTS.rglob("*.sh") for name in re.findall(r"^\./(scripts/\S+\.sh)", path.read_text(), flags=re.M)}
    assert len(called) == 8 and all((SCRIPTS.parent / name).is_file() for _, name in called)
