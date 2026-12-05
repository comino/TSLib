"""Use the models without run.py: the command line's defaults, a model by name, a forecast from a window."""
import importlib

import torch


def default_args(**overrides):
    """The arguments of a bare run.py call, on the CPU; overrides replace fields (seq_len=96, d_model=64)."""
    from tslib.cli import build_parser  # here, so that `python -m tslib.cli` starts without a runpy warning
    parser = build_parser()
    for action in parser._actions:
        action.required = False
    args = parser.parse_args([])
    args.use_gpu, args.device = False, torch.device('cpu')
    unknown = set(overrides) - set(vars(args)) - {'num_class'}  # num_class: the classification experiment sets it
    if unknown:
        raise TypeError(f'not a run.py argument: {sorted(unknown)}')
    vars(args).update(overrides)
    return args


def list_models(task=None):
    return []


def build_model(name, **overrides):
    """build_model('iTransformer', seq_len=96, pred_len=24, enc_in=7): the model `run.py --model iTransformer` trains."""
    args = default_args(model=name, **overrides)
    model = importlib.import_module(f'tslib.models.{name}').Model(args).float()
    model.args = args  # forecast() reads label_len, pred_len and features from it
    return model


def forecast(model, x, x_mark=None, y_mark=None):
    """The forecast [B, pred_len, c] of a build_model() model for windows x [B, seq_len, c], called as the experiments do.

    x_mark, y_mark: time features of the window and of the label_len + pred_len steps the decoder sees, or None;
    pass them if the model was trained with them. Mode (train or eval) and gradients are the caller's.
    """
    args = model.args
    if args.label_len > x.shape[1]:
        raise ValueError(f'label_len {args.label_len} is longer than the window of {x.shape[1]} steps')
    horizon = x.new_zeros(len(x), args.pred_len, x.shape[-1])
    decoder_input = torch.cat([x[:, x.shape[1] - args.label_len:], horizon], dim=1)
    first = -1 if args.features == 'MS' else 0  # MS: only the target, the last channel
    return model(x, x_mark, decoder_input, y_mark)[:, -args.pred_len:, first:]
