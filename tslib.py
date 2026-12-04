"""Use the models without run.py: the command line's defaults and a model by name."""
import importlib

import torch

from run import build_parser


def default_args(**overrides):
    """The arguments of a bare run.py call, on the CPU; overrides replace fields (seq_len=96, d_model=64)."""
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


def build_model(name, **overrides):
    """build_model('iTransformer', seq_len=96, pred_len=24, enc_in=7): the model `run.py --model iTransformer` trains."""
    args = default_args(model=name, **overrides)
    return importlib.import_module(f'models.{name}').Model(args).float()
