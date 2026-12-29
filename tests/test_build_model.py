"""tslib.build_model gives the model of a run.py call, with the command line's defaults, for every model file."""
import importlib.util
from pathlib import Path

import pytest
import torch

from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.cli import build_parser
from tslib import build_model, default_args

MODELS = sorted(path.stem for path in (Path(__file__).resolve().parent.parent / "tslib" / "models").glob("*.py") if path.stem != "__init__")
PRETRAINED = {"Chronos", "Chronos2", "Moirai", "Sundial", "TimeMoE", "TimesFM", "TiRex"}  # building them downloads weights
READS_DATA = {"Koopa"}  # its constructor loads the training split
OPTIONAL = {"Mamba": "mamba_ssm", "MambaSingleLayer": "mamba_ssm"}  # needs CUDA to install: neither is built or run here
NEEDS = {"ETSformer": dict(d_layers=2),  # as many decoder as encoder layers
         "MambaSingleLayer": dict(num_class=4),  # it only classifies, and the classes come from the data
         "Times2D": dict(patch_length=[48, 32, 16, 6, 3])}  # five patch lengths


def test_defaults_are_the_command_lines():
    required = "--task_name long_term_forecast --is_training 1 --model_id test --model Autoformer --data ETTh1".split()
    command_line, defaults = vars(build_parser().parse_args(required)), vars(default_args())
    assert defaults.pop("device") == torch.device("cpu") and defaults.pop("use_gpu") is False
    assert defaults == {key: value for key, value in command_line.items() if key != "use_gpu"}


def test_overrides_replace_fields_and_a_typo_is_refused():
    args = default_args(seq_len=48, num_class=3)
    assert (args.seq_len, args.num_class, args.pred_len) == (48, 3, 96)
    with pytest.raises(TypeError, match="seqlen"):
        default_args(seqlen=48)


@pytest.mark.parametrize("name", [name for name in MODELS if name not in PRETRAINED | READS_DATA])
def test_model_builds_with_the_defaults(name):
    if name in OPTIONAL and importlib.util.find_spec(OPTIONAL[name]) is None:
        with pytest.raises(ModuleNotFoundError, match=OPTIONAL[name]):
            build_model(name, **NEEDS.get(name, {}))
        return
    model = build_model(name, **NEEDS.get(name, {}))
    assert sum(p.numel() for p in model.parameters()) > 0


@pytest.mark.parametrize("name", ["DLinear", "iTransformer", "PatchTST"])
def test_same_model_as_the_forecasting_experiment_builds(name):
    small = dict(d_model=32, d_ff=32, n_heads=2, enc_in=3, dec_in=3, c_out=3)
    torch.manual_seed(0)
    mine = build_model(name, **small)
    torch.manual_seed(0)
    theirs = Exp_Long_Term_Forecast(default_args(model=name, **small)).model
    assert type(mine) is type(theirs) and list(mine.state_dict()) == list(theirs.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(mine.state_dict().values(), theirs.state_dict().values()))
