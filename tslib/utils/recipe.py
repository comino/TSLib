"""The opt-in training recipe of long-term forecasting: optimizer, schedule per optimizer step, start weights."""
import math
import os

import torch
from torch import nn, optim

OFF = dict(optim='adam', weight_decay=None, no_decay_norm_bias=False, warmup_steps=0, lr_min=0.0, clip_grad=None, init=None,
           report=False)
LATER = dict(lradj='type1', run_seed=None, deterministic=False, is_training=1)  # other fields that arguments built by hand may lack
PER_EPOCH, PER_STEP = ('type1', 'type2', 'type3', 'cosine'), ('constant', 'warmup_cosine')


def asked(args):
    """The recipe's flags that a run sets."""
    flags = [name for name, off in OFF.items() if getattr(args, name, off) != off]
    return flags + ['lradj'] * (args.lradj in PER_STEP)


def check(args, offered):
    """Refuse what would be ignored or cannot work; `offered`: the experiment trains with the recipe.
    Arguments built by hand get the fields they lack (a dotdict answers None for those), switched off."""
    for name, off in {**OFF, **LATER}.items():
        if getattr(args, name, None) is None:
            setattr(args, name, off)
    if offered and args.is_training and args.lradj not in PER_EPOCH + PER_STEP:  # where training reads it
        raise ValueError(f'--lradj {args.lradj}: not one of {", ".join(PER_EPOCH + PER_STEP)}')
    flags = asked(args)
    if flags and not offered:
        raise ValueError(f'{", ".join(flags)}: only long_term_forecast offers this, not {args.task_name}')
    wrong = {'weight_decay': args.optim != 'adamw' and 'needs --optim adamw: its decay is the decoupled one',
             'no_decay_norm_bias': args.optim != 'adamw' and 'needs --optim adamw',
             'warmup_steps': args.lradj not in PER_STEP and 'needs --lradj constant or warmup_cosine',
             'lr_min': args.lradj != 'warmup_cosine' and 'needs --lradj warmup_cosine',
             'init': not os.path.isfile(args.init or '') and f'{args.init!r}: no such file',
             'clip_grad': args.clip_grad is not None and args.clip_grad <= 0 and 'must be above 0'}
    training = [name for name in flags if name not in ('report', 'run_seed', 'deterministic')]
    if training and not args.is_training:
        raise ValueError(f'{", ".join(training)}: only a training reads this, and --is_training 0 trains nothing')
    for name in flags:
        if wrong.get(name):
            raise ValueError(f'--{name} {wrong[name]}')
    if args.warmup_steps < 0:
        raise ValueError('--warmup_steps must not be negative')


def optimizer(model, args):
    """run.py's Adam, or AdamW with its decoupled decay, on request not on parameters with one dimension."""
    if args.optim == 'adam':
        return optim.Adam(model.parameters(), lr=args.learning_rate)
    weights = [weight for weight in model.parameters() if weight.requires_grad]
    decay = {} if args.weight_decay is None else {'weight_decay': args.weight_decay}
    if args.no_decay_norm_bias:
        weights = [{'params': [weight for weight in weights if weight.ndim > 1]},
                   {'params': [weight for weight in weights if weight.ndim <= 1], 'weight_decay': 0.0}]
    return optim.AdamW(weights, lr=args.learning_rate, **decay)


def schedule(args, steps):
    """The learning rate of each of a run's `steps` optimizer steps (counted from 0), or None for a schedule per epoch."""
    if args.lradj not in PER_STEP:
        return None
    warm, top = args.warmup_steps, args.learning_rate
    room = steps - 2 if args.lradj == 'warmup_cosine' else steps  # a cosine needs two steps to go from top to lr_min
    if warm > room:
        raise ValueError(f'--warmup_steps {warm}: the run has {steps} optimizer steps, so --lradj {args.lradj} '
                         f'takes at most {max(room, 0)}')

    def rate(step):
        if step < warm:
            return top * (step + 1) / warm
        if args.lradj == 'constant':
            return top
        done = min(1.0, (step - warm) / max(1, steps - warm - 1))
        return args.lr_min + (top - args.lr_min) * (1 + math.cos(math.pi * done)) / 2
    return rate


def start(model, path):
    """Load a checkpoint's weights into the model where the names match, and say which names did not."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {name.removeprefix('module.'): weights for name, weights in state.items()}
    inner = model.module if isinstance(model, nn.DataParallel) else model
    missing, unused = inner.load_state_dict(state, strict=False)
    print(f'--init {path}: {len(state) - len(unused)} tensors loaded; not in the file: {", ".join(missing) or "none"}; '
          f'not in the model: {", ".join(unused) or "none"}')
