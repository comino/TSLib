"""An option of the command line reaches the model it is for, and its default is the model the authors published."""
import re
from pathlib import Path

import pytest
import torch
from torch import nn

from tslib import build_model, default_args, forecast
from tslib.cli import build_parser
from tslib.models import DLinear, Times2D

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


# --- LMSAutoTSF --down_sampling_layers, --down_sampling_window ("num of down sampling layers", "down sampling window size")

def scales(**options):
    """The length of the series at each scale of a forecast."""
    model, lengths = build_model("LMSAutoTSF", **SMALL, **options).eval(), []
    for encoder in model.encoder_Seasonal:
        encoder.register_forward_pre_hook(lambda _, inputs: lengths.append(inputs[0].shape[1]))
    with torch.no_grad():
        assert forecast(model, torch.randn(2, 96, 3)).shape == (2, 24, 3)
    return lengths


@pytest.mark.parametrize("options, expected", [
    ({}, [96, 48, 24, 12]),  # the authors' model: three layers, each halves
    (dict(down_sampling_layers=1, down_sampling_window=2), [96, 48]),
    (dict(down_sampling_layers=2), [96, 48, 24]),
    (dict(down_sampling_layers=2, down_sampling_window=4), [96, 24, 6]),
    (dict(down_sampling_window=3), [96, 32, 10, 3])])
def test_lmsautotsf_down_samples_as_asked(options, expected):
    assert scales(**options) == expected


def test_lmsautotsf_refuses_a_down_sampling_it_does_not_have():
    assert scales(down_sampling_method="avg") == scales()
    with pytest.raises(ValueError, match="avg"):
        build_model("LMSAutoTSF", **SMALL, down_sampling_method="max")


def test_the_m4_script_of_lmsautotsf_trains_the_authors_model():
    # their M4 script passed one layer and their model ran three (github.com/mribrahim/LMS-TSF)
    calls = [build_parser().parse_args(words) for words in commands(SCRIPTS / "short_term_forecast" / "LMSAutoTSF_M4.sh")]
    assert len(calls) == 6
    assert {(call.down_sampling_layers, call.down_sampling_window) for call in calls} == {(3, 2)}


# --- Times2D

def times2d(**options):
    torch.manual_seed(0)
    return build_model("Times2D", **SMALL, **options).eval()


def test_times2d_moves_its_patches_by_the_stride():
    # the last period has 48 steps and a patch of 3: 16 patches side by side, 46 when each moves by one step
    side_by_side, overlapping = times2d(), times2d(stride=[48, 32, 16, 6, 1])
    assert [m.model.backbone[4][0].patch_num for m in (side_by_side, overlapping)] == [2 // 2 * 16, 2 // 2 * 46]
    with torch.no_grad():
        assert forecast(overlapping, torch.randn(2, 96, 3)).isfinite().all()


def test_times2d_without_a_stride_puts_the_patches_side_by_side():
    x = torch.randn(2, 96, 3)
    with torch.no_grad():
        assert torch.equal(forecast(times2d(stride=PATCHES), x), forecast(times2d(), x))


def test_the_scripts_of_times2d_pass_only_what_the_model_reads():
    read, args = set(), default_args(**SMALL, patch_length=PATCHES)

    class Record:
        def __getattr__(self, name):
            read.add(name)
            return getattr(args, name)

    Times2D.Model(Record())
    own = {"patch_length", "add", "affine", "head_dropout", "subtract_last", "attn_dropout", "kernel_list", "period_list",
           "stride", "fc_dropout"}  # the parser's Times2D group
    parser, passed, calls = build_parser(), set(), 0
    for words in commands(*SCRIPTS.rglob("Times2D.sh")):
        flags = {word for word in words if word.startswith("--")}
        passed |= {action.dest for flag in flags for option, action in parser._option_string_actions.items()
                   if option == flag or (flag not in parser._option_string_actions and option.startswith(flag))}
        calls += 1
    assert calls > 30 and "patch_length" in passed
    assert passed & own <= read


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
