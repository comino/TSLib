"""tslib.registry says what each model file offers; build_model and the experiments keep to it."""
import importlib
import importlib.util
import inspect
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import tslib
from tests.test_build_model import MODELS as FILES, OPTIONAL, PRETRAINED, READS_DATA
from tslib import build_model, default_args, forecast, list_models
from tslib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
from tslib.exp.exp_classification import Exp_Classification
from tslib.exp.exp_imputation import Exp_Imputation
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from tslib.registry import MODELS, TASKS

RUNNABLE = [name for name in FILES if name not in PRETRAINED | READS_DATA | set(OPTIONAL)
            and (name != "Reformer" or importlib.util.find_spec("reformer_pytorch"))]
SMALL = dict(seq_len=96, enc_in=7, dec_in=7, c_out=7, d_model=32, d_ff=32, n_heads=2)
B = 2


# a forecaster that ignores the task rebuilds the window when its horizon is the window
EXTRA = {pair: dict(pred_len=96) for pair in [("PAttn", "anomaly_detection"), ("LMSAutoTSF", "imputation"),
                                              ("LMSAutoTSF", "anomaly_detection"), ("Times2D", "imputation"),
                                              ("Times2D", "anomaly_detection")]}
EXTRA["TimeMixer", "classification"] = dict(channel_independence=0)  # what it needs with several channels


def sizes(task, name=None):  # what the scripts of the task pass, and what the pair needs besides
    base = dict(pred_len=24) if "forecast" in task else dict(label_len=0, pred_len=0, num_class=4)
    return {**base, **EXTRA.get((name, task), {})}


def offered(name):
    return MODELS[name].tasks if name in MODELS else ()


def output_and_shape(model, task):
    a = model.args
    x, marks = torch.randn(B, a.seq_len, a.enc_in), torch.zeros(B, a.seq_len, 4)
    if task == "short_term_forecast":  # the M4 experiment has no time features
        return forecast(model, x), (B, a.pred_len, a.c_out)
    if "forecast" in task:
        return forecast(model, x, marks, torch.zeros(B, a.label_len + a.pred_len, 4)), (B, a.pred_len, a.c_out)
    if task == "imputation":
        mask = (torch.rand_like(x) > 0.25).float()
        return model(x.masked_fill(mask == 0, 0), marks, None, None, mask), (B, a.seq_len, a.c_out)
    if task == "anomaly_detection":
        return model(x, None, None, None), (B, a.seq_len, a.c_out)
    return model(x, torch.ones(B, a.seq_len), None, None), (B, a.num_class)


def keeps_the_contract(model, task):
    try:
        out, shape = output_and_shape(model.eval(), task)
        return out is not None and tuple(out.shape) == shape and bool(torch.isfinite(out).all())
    except Exception:
        return False


def test_every_model_file_has_an_entry_and_every_entry_a_file():
    assert set(MODELS) == set(FILES)
    assert all(set(entry.tasks) <= set(TASKS) and entry.tasks for entry in MODELS.values())


@pytest.mark.parametrize("task", TASKS[:5])
@pytest.mark.parametrize("name", RUNNABLE)
def test_an_offered_task_gives_its_shape_and_any_other_task_is_refused(name, task):
    torch.manual_seed(0)
    if task in offered(name):
        assert keeps_the_contract(build_model(name, task_name=task, **SMALL, **sizes(task, name)), task)
        return
    with pytest.raises(ValueError, match=f"{name} .*{offered(name)[0] if offered(name) else 'offers'}"):
        build_model(name, task_name=task, **SMALL, **sizes(task))
    # and the registry does not hide a task that works: built past the check, the model fails the task
    first = offered(name)[0]
    args = build_model(name, task_name=first, **SMALL, **sizes(first)).args
    for horizon in ((24,) if "forecast" in task else (0, 96)):  # 96: the horizon is the window
        vars(args).update({**sizes(task), "task_name": task, "pred_len": horizon})
        try:
            model = importlib.import_module(f"tslib.models.{name}").Model(args).float()
        except Exception:
            continue
        model.args = args
        assert not keeps_the_contract(model, task)


@pytest.mark.parametrize("name", [name for name in RUNNABLE if name != "KANAD"])
def test_a_model_forecasts_from_window_horizon_and_channels_alone(name):
    # README: build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7) - the same call for every model
    model = build_model(name, seq_len=96, pred_len=24, enc_in=7).eval()
    with torch.no_grad():
        out = forecast(model, torch.randn(B, 96, 7), torch.zeros(B, 96, 4), torch.zeros(B, model.args.label_len + 24, 4))
    assert out.shape == (B, 24, 7) and torch.isfinite(out).all()


def test_an_argument_the_caller_gives_wins_over_the_models_default():
    assert build_model("TimeMixer", seq_len=96, pred_len=24, enc_in=7, down_sampling_layers=1).args.down_sampling_layers == 1
    assert build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7).args == default_args(
        model="iTransformer", seq_len=96, pred_len=24, enc_in=7)  # a model that runs on the command line's defaults keeps them


def test_a_model_with_one_task_is_built_for_it():
    assert build_model("KANAD", seq_len=96, pred_len=0, enc_in=7).args.task_name == "anomaly_detection"


def test_list_models_names_the_models_of_a_task():
    assert list_models() == sorted(FILES)
    for task in TASKS:
        assert list_models(task) == sorted(name for name in FILES if task in MODELS[name].tasks)
    assert "KANAD" in list_models("anomaly_detection") and "TimeXer" not in list_models("anomaly_detection")
    assert set(list_models("zero_shot_forecast")) == PRETRAINED
    with pytest.raises(ValueError) as refusal:
        list_models("forecasting")
    assert all(task in str(refusal.value) for task in TASKS)


def test_a_refusal_names_every_choice():
    with pytest.raises(ValueError) as unknown:
        build_model("itransformer", seq_len=96, pred_len=24, enc_in=7)
    assert all(name in str(unknown.value) for name in FILES)
    with pytest.raises(ValueError) as refused:
        build_model("TiDE", task_name="classification", seq_len=96, pred_len=24, enc_in=7)
    assert all(task in str(refused.value) for task in MODELS["TiDE"].tasks)


@pytest.mark.parametrize("name", ["missing.Model", "DLinear.Model", "", "a b", "../DLinear", "__init__", "my-model"])
def test_a_name_that_cannot_be_a_file_gets_the_names_too(name):
    for call in (lambda: build_model(name), lambda: Exp_Long_Term_Forecast(default_args(model=name))):
        with pytest.raises(ValueError, match="no model .*DLinear.*iTransformer"):
            call()


def test_a_note_speaks_only_of_tasks_the_model_offers():
    words = {"imputation": "imputation", "anomaly detection": "anomaly_detection", "classification": "classification"}
    assert not [(name, task) for name, entry in MODELS.items() for word, task in words.items()
                if word in entry.note and task not in entry.tasks]
    assert "anomaly detection: pred_len = seq_len" in MODELS["PAttn"].note  # what it does need stays said


@pytest.mark.parametrize("name", [name for name in list_models("classification") if name not in OPTIONAL])
def test_classification_asks_for_the_number_of_classes(name):  # run.py has no default for it: it comes from the data
    with pytest.raises(ValueError, match="num_class"):
        build_model(name, task_name="classification", seq_len=96, pred_len=0, enc_in=7)


@pytest.mark.parametrize("task", [None, "", "forecast"])
def test_a_task_name_that_is_no_task_is_refused(task):
    with pytest.raises(ValueError, match="iTransformer does not offer"):  # None used to pass as "do not check"
        build_model("iTransformer", task_name=task, seq_len=96, pred_len=24, enc_in=7)


@pytest.mark.parametrize("experiment, name, task", [
    (Exp_Long_Term_Forecast, "KANAD", "long_term_forecast"), (Exp_Short_Term_Forecast, "KANAD", "short_term_forecast"),
    (Exp_Imputation, "FreTS", "imputation"), (Exp_Anomaly_Detection, "TimeXer", "anomaly_detection"),
    (Exp_Classification, "SCINet", "classification")])
def test_the_experiments_refuse_a_task_the_model_does_not_offer(experiment, name, task):
    # run.py --model KANAD --task_name long_term_forecast used to fail inside the first forward pass
    with pytest.raises(ValueError, match=f"{name} does not offer '{task}'"):
        experiment(default_args(model=name, task_name=task))


def test_entries_say_what_cannot_be_built_offline():
    assert {name for name, entry in MODELS.items() if entry.note == "downloads weights"} == PRETRAINED
    assert {name for name, entry in MODELS.items() if entry.note == "reads data"} == READS_DATA
    assert {name: MODELS[name].needs for name in OPTIONAL} == OPTIONAL
    assert MODELS["Reformer"].needs == "reformer_pytorch" and MODELS["iTransformer"].needs == ""


def test_a_model_file_without_an_entry_runs_as_before(monkeypatch):
    # README "Develop Your Own Model": add the model file to tslib/models - nothing else
    monkeypatch.delitem(MODELS, "DLinear")
    assert forecast(build_model("DLinear", seq_len=96, pred_len=24, enc_in=7), torch.randn(B, 96, 7)).shape == (B, 24, 7)
    Exp_Long_Term_Forecast(default_args(model="DLinear", task_name="long_term_forecast"))


def test_a_model_file_with_a_hyphen_in_its_name_runs(tmp_path):
    # docs/research/own-model.md: "The experiments find the file by its name." In a copy, to leave the package alone
    shutil.copytree(Path(tslib.__file__).parent, tmp_path / "tslib", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(tmp_path / "tslib" / "models" / "DLinear.py", tmp_path / "tslib" / "models" / "my-model.py")
    code = """if True:
        import tslib
        from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        print(tslib.__file__)
        for model in (tslib.build_model("my-model"), Exp_Long_Term_Forecast(tslib.default_args(model="my-model")).model):
            print(type(model).__module__)"""
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONIOENCODING": "utf-8"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert str(tmp_path) in done.stdout and done.stdout.count("tslib.models.my-model\n") == 2


FORECASTERS = [name for name in RUNNABLE if "long_term_forecast" in offered(name)]
MASKED = [name for name in FORECASTERS
          if "mask" in inspect.signature(importlib.import_module(f"tslib.models.{name}").Model.forward).parameters]


@pytest.mark.parametrize("name", MASKED)
def test_a_fifth_argument_does_not_change_a_forecast(name):
    # it is the mask of imputation; in Times2D it was batch_y, and the future must not reach a forecast
    torch.manual_seed(0)
    model = build_model(name, **{**SMALL, "pred_len": 96}).eval()
    x, marks, dec = torch.randn(B, 96, 7), torch.zeros(B, 96, 4), torch.zeros(B, model.args.label_len + 96, 7)
    calls = [lambda *y: model(x, marks, dec, torch.zeros(*dec.shape[:2], 4), *y)]
    if name == "Times2D":
        calls.append(lambda *y: model(x, marks, dec, None, **dict(zip(["batch_y"], y))))

    def run(call, *y):
        torch.manual_seed(1)  # Informer and Reformer sample
        with torch.no_grad():
            return call(*y)

    for call in calls:
        for y in (torch.zeros(B, 96, 7), torch.randn(B, 24, 7)):
            assert torch.equal(run(call, y), run(call))


def test_the_forecast_page_names_the_models_that_need_time_features():
    page = (Path(__file__).resolve().parent.parent / "docs" / "use" / "forecast.md").read_text()
    [line] = [line for line in page.splitlines() if "x_mark, y_mark" in line]
    needs = set()
    for name in FORECASTERS:
        try:
            forecast(build_model(name, **SMALL, pred_len=24).eval(), torch.randn(B, 96, 7))
        except ValueError as error:
            assert "time features" in str(error)
            needs.add(name)
    assert needs == set(MODELS) & set(re.findall(r"\w+", line)) != set()


def test_the_experiments_answer_a_name_without_a_file_with_the_names():
    with pytest.raises(ValueError, match="no model 'MTSMixer'.*TSMixer"):
        Exp_Long_Term_Forecast(default_args(model="MTSMixer", task_name="long_term_forecast"))


def test_a_default_is_filled_only_where_the_command_lines_value_fails():
    assert build_model("SegRNN", seq_len=192, pred_len=192, enc_in=7).args.seg_len == 96  # 96 divides both
    assert build_model("SegRNN", seq_len=96, pred_len=24, enc_in=7).args.seg_len == 24
    scales = build_model("TimeMixer", seq_len=96, pred_len=24, enc_in=7, down_sampling_layers=1,
                         down_sampling_method="avg").args  # the caller chose the scales: the window stays run.py's
    assert (scales.down_sampling_layers, scales.down_sampling_window) == (1, 1)


@pytest.mark.parametrize("channels", [3, 21])
@pytest.mark.parametrize("name", [name for name in RUNNABLE if name not in ("KANAD", "TemporalFusionTransformer")])
def test_the_channel_count_alone_sizes_the_model(name, channels):
    # enc_in is the number of channels: decoder input and output follow it (run.py leaves them at 7)
    narrow = dict(d_model=32, d_ff=32, n_heads=2)  # for speed; TFT is left out: wired to the channels of --data
    model = build_model(name, seq_len=96, pred_len=24, enc_in=channels, **narrow).eval()
    with torch.no_grad():
        out = forecast(model, torch.randn(B, 96, channels), torch.zeros(B, 96, 4),
                       torch.zeros(B, model.args.label_len + 24, 4))
    assert out.shape == (B, 24, channels) and torch.isfinite(out).all()
    assert build_model(name, seq_len=96, pred_len=24, enc_in=channels, c_out=1).args.c_out == 1


@pytest.mark.parametrize("name", ["Autoformer", "Informer", "iTransformer", "DLinear"])
def test_a_window_shorter_than_the_start_token_gets_half_of_itself(name):
    # run.py's label_len is 48; the scripts with a window of 36 pass 18
    model = build_model(name, seq_len=36, pred_len=12, enc_in=7).eval()
    assert model.args.label_len == 18
    with torch.no_grad():
        assert forecast(model, torch.randn(B, 36, 7), torch.zeros(B, 36, 4), torch.zeros(B, 30, 4)).shape == (B, 12, 7)
    assert build_model(name, seq_len=96, pred_len=24, enc_in=7).args.label_len == 48


@pytest.mark.parametrize("name, sizes_, expected", [
    ("ETSformer", dict(seq_len=96, pred_len=24, e_layers=3), dict(d_layers=3)),
    ("MICN", dict(seq_len=48, pred_len=24), dict(label_len=48)),
    ("SegRNN", dict(seq_len=60, pred_len=20), dict(seg_len=20)),
    ("SegRNN", dict(seq_len=96, pred_len=0, task_name="imputation"), dict(seg_len=96))])
def test_a_default_follows_the_sizes_of_the_call(name, sizes_, expected):
    model = build_model(name, enc_in=7, **sizes_).eval()
    assert {key: getattr(model.args, key) for key in expected} == expected
    if model.args.pred_len:
        with torch.no_grad():
            out = forecast(model, torch.randn(B, model.args.seq_len, 7), torch.zeros(B, model.args.seq_len, 4),
                           torch.zeros(B, model.args.label_len + model.args.pred_len, 4))
        assert out.shape == (B, model.args.pred_len, 7)


@pytest.mark.parametrize("name, given", [
    ("MICN", dict(label_len=24)), ("SegRNN", dict(seg_len=12)), ("SegRNN", dict(seg_len=96)),
    ("Times2D", dict(patch_length=[48, 32, 16, 6, 2])), ("TimeMixer", dict(down_sampling_method="max")),
    ("TimeMixer", dict(down_sampling_window=4)), ("TimeMixer", dict(down_sampling_layers=0)),
    ("iTransformer", dict(label_len=96)), ("iTransformer", dict(dec_in=5))])
def test_every_argument_the_caller_gives_wins(name, given):  # also where it is run.py's own default
    args = build_model(name, seq_len=96, pred_len=24, enc_in=7, **given).args
    assert {key: getattr(args, key) for key in given} == given


def test_a_call_like_a_scripts_builds_the_model_the_script_trains():
    # the anomaly scripts pass --enc_in and --c_out and leave --dec_in at 7; classification leaves both at 7.
    # a checkpoint of such a run must load into the model of the same arguments
    script = build_model("Informer", task_name="anomaly_detection", seq_len=24, pred_len=0, enc_in=5, c_out=5).args
    assert (script.dec_in, script.c_out) == (7, 5)
    classified = build_model("Informer", task_name="classification", seq_len=24, pred_len=0, enc_in=5, num_class=3).args
    assert (classified.dec_in, classified.c_out) == (7, 7)


@pytest.mark.parametrize("channels", [1, 21])
def test_tide_keeps_its_decoder_width(channels):  # its c_out is a width (the script passes 8 for 7 channels)
    model = build_model("TiDE", seq_len=96, pred_len=24, enc_in=channels).eval()
    assert model.args.c_out == default_args().c_out
    with torch.no_grad():
        assert forecast(model, torch.randn(B, 96, channels), torch.zeros(B, 96, 4), torch.zeros(B, 72, 4)).shape == (B, 24, channels)


def test_timemixer_gets_a_method_when_the_caller_names_only_the_layers():
    model = build_model("TimeMixer", seq_len=96, pred_len=24, enc_in=7, down_sampling_layers=1, down_sampling_window=2).eval()
    assert model.args.down_sampling_method == "avg"
    with torch.no_grad():
        assert forecast(model, torch.randn(B, 96, 7), torch.zeros(B, 96, 4), torch.zeros(B, 72, 4)).shape == (B, 24, 7)


@pytest.mark.parametrize("sizes_, seg_len", [
    (dict(seq_len=144, pred_len=96), 48),  # 96 divides the horizon, not the window
    (dict(seq_len=96, pred_len=48), 48),   # 96 divides the window, not the horizon
    (dict(seq_len=192, pred_len=24, task_name="anomaly_detection"), 96)])  # no horizon in this task: 96 fits
def test_segrnn_replaces_its_segment_only_where_it_does_not_fit(sizes_, seg_len):
    assert build_model("SegRNN", enc_in=7, **sizes_).args.seg_len == seg_len


def test_a_label_len_of_the_caller_or_one_that_fits_stays():
    assert build_model("iTransformer", seq_len=36, pred_len=12, enc_in=7, label_len=48).args.label_len == 48
    assert build_model("iTransformer", seq_len=48, pred_len=12, enc_in=7).args.label_len == 48


def test_a_model_file_without_an_entry_runs_every_task(monkeypatch):
    monkeypatch.delitem(MODELS, "DLinear")
    model = build_model("DLinear", task_name="anomaly_detection", seq_len=96, pred_len=0, enc_in=7)
    assert model(torch.randn(B, 96, 7), None, None, None).shape == (B, 96, 7)


def test_the_pairs_that_need_one_more_argument_are_offered():
    assert all(task in MODELS[name].tasks for name, task in EXTRA)
    # zero-shot evaluation is for pretrained models: an untrained one finishes the experiment with a meaningless number
    assert all(MODELS[name].note == "downloads weights" for name in list_models("zero_shot_forecast"))
