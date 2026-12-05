"""tslib.registry says what each model file offers; build_model and the experiments keep to it."""
import importlib
import importlib.util

import pytest
import torch

from tests.test_build_model import MODELS as FILES, OPTIONAL, PRETRAINED, READS_DATA
from tslib import build_model, default_args, forecast, list_models
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.registry import MODELS, TASKS

RUNNABLE = [name for name in FILES if name not in PRETRAINED | READS_DATA | set(OPTIONAL)
            and (name != "Reformer" or importlib.util.find_spec("reformer_pytorch"))]
SMALL = dict(seq_len=96, enc_in=7, dec_in=7, c_out=7, d_model=32, d_ff=32, n_heads=2)
B = 2


def sizes(task):  # what the scripts of the task pass
    return dict(pred_len=24) if "forecast" in task else dict(label_len=0, pred_len=0, num_class=4)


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
        assert keeps_the_contract(build_model(name, task_name=task, **SMALL, **sizes(task)), task)
        return
    with pytest.raises(ValueError, match=f"{name} .*{offered(name)[0] if offered(name) else 'offers'}"):
        build_model(name, task_name=task, **SMALL, **sizes(task))
    # and the registry does not hide a task that works: built past the check, the model fails the task
    first = offered(name)[0]
    args = build_model(name, task_name=first, **SMALL, **sizes(first)).args
    vars(args).update(task_name=task, **sizes(task))
    try:
        model = importlib.import_module(f"tslib.models.{name}").Model(args).float()
    except Exception:
        return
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
    assert "KANAD" in list_models("anomaly_detection") and "TimeXer" not in list_models("anomaly_detection")
    assert set(list_models("zero_shot_forecast")) == PRETRAINED
    with pytest.raises(ValueError, match="long_term_forecast"):
        list_models("forecasting")


def test_an_unknown_model_is_answered_with_the_names():
    with pytest.raises(ValueError, match="iTransformer"):
        build_model("itransformer", seq_len=96, pred_len=24, enc_in=7)


def test_the_experiments_refuse_a_task_the_model_does_not_offer():
    # run.py --model KANAD --task_name long_term_forecast used to fail inside the first forward pass
    with pytest.raises(ValueError, match="KANAD .*anomaly_detection"):
        Exp_Long_Term_Forecast(default_args(model="KANAD", task_name="long_term_forecast"))


def test_entries_say_what_cannot_be_built_offline():
    assert {name for name, entry in MODELS.items() if entry.note == "downloads weights"} == PRETRAINED
    assert {name for name, entry in MODELS.items() if entry.note == "reads data"} == READS_DATA
    assert {name: MODELS[name].needs for name in OPTIONAL} == OPTIONAL
    assert MODELS["Reformer"].needs == "reformer_pytorch" and MODELS["iTransformer"].needs == ""
