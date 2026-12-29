"""Use the models without run.py: the command line's defaults, a model by name or from a run, a forecast from a window."""
import importlib
import json
from pathlib import Path

import torch

from tslib import registry
from tslib.utils.tools import load_weights, sha256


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
    """The model names, or those that offer a task (one of registry.TASKS)."""
    if task is not None and task not in registry.TASKS:
        raise ValueError(f'no task {task!r}; the tasks: {", ".join(registry.TASKS)}')
    return sorted(name for name, entry in registry.MODELS.items() if task is None or task in entry.tasks)


def build_model(name, **overrides):
    """build_model('iTransformer', seq_len=96, pred_len=24, enc_in=7): the model `run.py --model iTransformer` trains.

    Arguments are run.py's, with its defaults, so the checkpoint of a run loads into the model built with the
    run's arguments. Where the caller gives nothing and the default cannot work, it is filled: a model that does
    not offer run.py's default task is built for its own first task; dec_in and c_out follow enc_in when the
    caller names neither (not in classification, which does not use them); a label_len longer than the window
    is half the window; a model that cannot run on a default gets the value its registry entry names.
    Classification needs num_class from the caller.
    """
    entry = registry.entry(name)
    task = overrides.get('task_name', default_args().task_name)
    if 'task_name' not in overrides and task not in entry.tasks:
        task = entry.tasks[0]
    registry.check(name, task)
    if task == 'classification' and 'num_class' not in overrides:
        raise ValueError(f'classification needs num_class, the number of classes: build_model({name!r}, ..., num_class=4)')
    follow = 'enc_in' in overrides and task != 'classification' and not {'dec_in', 'c_out'} & set(overrides)
    channels = dict.fromkeys(('dec_in', 'c_out'), overrides['enc_in']) if follow else {}
    args = default_args(**{**channels, **overrides, 'model': name, 'task_name': task})
    if 'label_len' not in overrides and args.label_len > args.seq_len:
        args.label_len = args.seq_len // 2
    if entry.defaults:
        vars(args).update({key: value for key, value in entry.defaults(args).items() if key not in overrides})
    model = importlib.import_module(f'tslib.models.{name}').Model(args).float()
    model.args = args  # forecast() reads label_len, pred_len and features from it
    return model


def forecast(model, x, x_mark=None, y_mark=None):
    """The forecast [B, pred_len, c] of a build_model() model for windows x [B, seq_len, c], called as the experiments do.

    x_mark, y_mark: time features of the window and of the label_len + pred_len steps the decoder sees, or None;
    pass them if the model was trained with them. Mode (train or eval) and gradients are the caller's.
    """
    args = model.args
    if x.dtype == torch.float64 and any(weight.dtype != x.dtype for weight in model.parameters()):
        x = x.float()  # a window scaled in double precision; the models normalise in single precision, half ones too
    if args.label_len > x.shape[1]:
        raise ValueError(f'label_len {args.label_len} is longer than the window of {x.shape[1]} steps')
    horizon = x.new_zeros(len(x), args.pred_len, x.shape[-1])
    decoder_input = torch.cat([x[:, x.shape[1] - args.label_len:], horizon], dim=1)
    first = -1 if args.features == 'MS' else 0  # MS: only the target, the last channel
    return model(x, x_mark, decoder_input, y_mark)[:, -args.pred_len:, first:]


def load_model(folder, device='cpu'):
    """The trained model of a run.py run from its folder under ./checkpoints, in eval mode on `device`.

    model.args are the run's arguments. model.scaling holds the 'mean' and 'std' of each series the model reads, as
    the run scaled its data, in double precision (single on an Apple GPU, which has no other): scale the input with it
    before a call and turn a forecast back. forecast() takes such an input; for a call of the model itself turn it into
    single precision with .float(). It is None for a run that scaled nothing this way (M4). A model whose constructor
    reads the training data (Koopa) needs that data in place again.
    """
    return load_run(folder, device)[0]


def load_run(folder, device='cpu'):
    """load_model's model and the config.json it was read with."""
    folder = Path(folder)
    if not (folder / 'checkpoint.pth').exists():
        raise FileNotFoundError(f'{folder} is not the folder of a run: it has no checkpoint.pth')
    if not (folder / 'config.json').exists():
        raise FileNotFoundError(f'{folder} has no config.json: runs write it since load_model exists; '
                                'for an older run use build_model with its arguments')
    text = (folder / 'config.json').read_text()
    config = json.loads(text)
    with open(folder / 'checkpoint.pth', 'rb') as weights:
        named = config.get('checkpoint_sha256')  # older runs did not record it: there the config must still be the same
        if named != sha256(weights) if named else (folder / 'config.json').read_text() != text:
            raise ValueError(f'{folder}: checkpoint.pth is not the one that config.json was written with. A save was '
                             'interrupted, or another run or program wrote into the folder, so the arguments and the '
                             'scaling may be of another model. Train again, or use build_model with the arguments of the weights')
        known = set(vars(default_args())) - {'model', 'use_gpu', 'device'} | {'num_class'}  # the rest is the experiment's
        model = build_model(config['args']['model'], **{key: value for key, value in config['args'].items() if key in known})
        load_weights(model, weights)
    scaling = config['scaling']
    exact = torch.float32 if torch.device(device).type == 'mps' else torch.float64
    model.scaling = scaling and {key: torch.tensor(value, dtype=exact, device=device) for key, value in scaling.items()}
    return model.to(device).eval(), config


from tslib.forecaster import Forecaster  # noqa: E402 (it builds on the functions above)
