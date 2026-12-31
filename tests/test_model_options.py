"""An option reaches the model it is for, or its help says that nothing reads it: then no value of it changes the authors' model."""
import importlib
import json
import re
from pathlib import Path

import pytest
import torch
from torch import nn

from tslib import build_model, default_args, forecast, load_model
from tslib.cli import build_parser
from tslib.models import DLinear
from tslib.registry import MODELS

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
SMALL = dict(seq_len=96, pred_len=24, enc_in=3, d_model=16, d_ff=16, n_heads=2, e_layers=1)
PATCHES = [48, 32, 16, 6, 3]


def commands(*scripts):
    """The arguments of the run.py calls in these scripts, their shell variables filled in."""
    for script in scripts:
        text = script.read_text().replace("\\\n", " ")
        variables = dict(re.findall(r"^\s*(\w+)=[\"']?([\w./-]+)[\"']?\s*$", text, flags=re.M))
        for line in text.splitlines():
            if "run.py" in line:
                words = re.sub(r"\$\{?(\w+)\}?", lambda found: variables.get(found.group(1), "0"), line.split("run.py", 1)[1])
                yield words.replace("'", "").replace('"', "").split()


def run_folder(folder, model, **recorded):
    """The folder of a run that trained this model while its command line said something else."""
    args = {**vars(model.args), **recorded, "device": "cpu"}
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(dict(args=args, scaling=None)))
    torch.save(model.state_dict(), folder / "checkpoint.pth")
    return folder


# --- LMSAutoTSF: the authors fix three down-sampling layers of window 2 (the paper's four scales) and read no option

MONTHLY = dict(task_name="short_term_forecast", seq_len=36, label_len=18, pred_len=18, enc_in=1, d_model=16, d_ff=16)


@pytest.mark.parametrize("recorded", [
    dict(down_sampling_layers=1, down_sampling_window=2, down_sampling_method="avg"),  # the M4 script until now
    dict(down_sampling_layers=2, down_sampling_window=4, down_sampling_method="max"), dict(down_sampling_method="conv")])
def test_a_checkpoint_of_lmsautotsf_forecasts_as_before_whatever_its_run_asked_for(recorded, tmp_path):
    torch.manual_seed(0)
    trained = build_model("LMSAutoTSF", **MONTHLY).eval()
    shapes = {name: tuple(p.shape) for name, p in trained.named_parameters()}
    assert shapes["cutoff_frequencies"] == shapes["stepness"] == (4, 1) and shapes["projection.weight"] == (18, 4 * 18)
    x = torch.randn(2, 36, 1)
    with torch.no_grad():
        assert torch.equal(forecast(load_model(run_folder(tmp_path / "run", trained, **recorded)), x), forecast(trained, x))


def test_lmsautotsf_halves_the_series_three_times():
    model, lengths = build_model("LMSAutoTSF", **SMALL, down_sampling_layers=1, down_sampling_window=3).eval(), []
    for encoder in model.encoder_Seasonal:
        encoder.register_forward_pre_hook(lambda _, inputs: lengths.append(inputs[0].shape[1]))
    with torch.no_grad():
        forecast(model, torch.randn(2, 96, 3))
    assert lengths == [96, 48, 24, 12]


# --- Times2D: the authors put the patches side by side and read no --stride

@pytest.mark.parametrize("seq_len, stride", [
    (96, [48, 32, 16, 6, 1]),    # read as a step, it would change the shapes
    (720, [47, 32, 16, 6, 3]),   # the shapes would stay, the forecast would not
    (96, [1]), (96, PATCHES)])
def test_a_checkpoint_of_times2d_forecasts_as_before_whatever_its_run_asked_for(seq_len, stride, tmp_path):
    torch.manual_seed(0)
    trained = build_model("Times2D", **{**SMALL, "seq_len": seq_len}).eval()
    x = torch.randn(2, seq_len, 3)
    with torch.no_grad():
        assert torch.equal(forecast(load_model(run_folder(tmp_path / "run", trained, stride=stride)), x), forecast(trained, x))


def test_the_patches_of_times2d_lie_side_by_side():
    # periods 720, 360, 110, 96, 48: a window of 96 steps fills one row of each but the last, which has two
    model = build_model("Times2D", **SMALL, stride=[1, 1, 1, 1, 1]).model
    assert [conv.stride for conv in model.conv2D] == [(1, 48), (1, 32), (1, 16), (1, 6), (2, 3)]
    assert [backbone[0].patch_num for backbone in model.backbone] == [15, 12, 7, 16, 16]


# --- what the scripts and the help say about both

OWN = {"LMSAutoTSF": {"down_sampling_layers", "down_sampling_window", "down_sampling_method"},
       "Times2D": {"patch_length", "add", "affine", "head_dropout", "subtract_last", "attn_dropout", "kernel_list",
                   "period_list", "stride", "fc_dropout", "top_k", "num_kernels"}}


@pytest.mark.parametrize("name, calls", [("LMSAutoTSF", 30), ("Times2D", 40)])
def test_the_scripts_pass_only_what_the_model_reads(name, calls):
    read, args = set(), default_args(**SMALL, patch_length=PATCHES)

    class Record:
        def __getattr__(self, option):
            read.add(option)
            return getattr(args, option)

    importlib.import_module(f"tslib.models.{name}").Model(Record())
    parser, passed, lines = build_parser(), set(), list(commands(*SCRIPTS.rglob(f"*{name}*.sh")))
    for words in lines:
        flags = {word for word in words if word.startswith("--")}
        passed |= {action.dest for flag in flags for option, action in parser._option_string_actions.items()
                   if option == flag or (flag not in parser._option_string_actions and option.startswith(flag))}
        if name == "Times2D":
            assert len(parser.parse_args(words).patch_length) == 5  # one per period
    assert len(lines) >= calls
    assert passed & OWN[name] <= read


def test_the_help_says_which_options_no_model_reads():
    code = "".join(path.read_text() for folder in ("models", "layers", "exp") for path in (SCRIPTS.parent / "tslib" / folder).glob("*.py"))
    code = re.sub(r"#.*", "", code)
    for action in build_parser()._actions:
        if action.dest in OWN["Times2D"]:
            read = re.search(rf"(configs|args)(\.|, '){action.dest}\b", code)  # also getattr(args, 'stride', None)
            assert ("not read by any model" in action.help) == (read is None), action.dest
        if action.dest in OWN["LMSAutoTSF"]:
            assert "TimeMixer" in action.help
    assert "--down_sampling" in MODELS["LMSAutoTSF"].note and "--stride" in MODELS["Times2D"].note


# --- DLinear individual

def test_dlinear_takes_individual_as_its_constructor_did_before_the_fork():
    # upstream: Model(configs, individual=False)
    args = default_args(**SMALL)
    x = torch.randn(2, 96, 3)
    for model in (DLinear.Model(args, individual=True), DLinear.Model(args, True)):
        assert isinstance(model.Linear_Trend, nn.ModuleList) and len(model.Linear_Trend) == 3
        assert model(x, None, None, None).shape == (2, 24, 3)
    args.individual = True  # --individual
    assert isinstance(DLinear.Model(args).Linear_Trend, nn.ModuleList)
    assert isinstance(DLinear.Model(args, individual=False).Linear_Trend, nn.Linear)  # the argument is the nearer word
