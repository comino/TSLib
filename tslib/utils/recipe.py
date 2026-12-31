"""The opt-in training recipe of long-term forecasting: optimizer, schedule per optimizer step, start weights."""
import math
import os

from torch import optim

from tslib.utils.tools import load_weights

OFF = dict(optim='adam', weight_decay=None, no_decay_norm_bias=False, warmup_steps=0, lr_min=0.0, clip_grad=None, init=None,
           report=False, pct_start=0.3)
LATER = dict(lradj='type1', run_seed=None, deterministic=False, is_training=1, loss='MSE', use_amp=False)  # other fields that arguments built by hand may lack
PER_EPOCH, WARM = ('type1', 'type2', 'type3', 'cosine'), ('constant', 'warmup_cosine')
AUTHORS = ('TST', 'segrnn', 'micn')  # the schedules of models' own repositories, for the scripts that repeat their experiments
PER_STEP = WARM + AUTHORS


def asked(args):
    """The recipe's flags that a run sets."""
    flags = [name for name, off in OFF.items() if getattr(args, name, off) != off]
    return flags + ['lradj'] * (args.lradj in PER_STEP)


def check(args, offered):
    """Refuse what would be ignored or cannot work; `offered`: the experiment trains with the recipe, or only with this schedule.
    Arguments built by hand get the fields they lack (a dotdict answers None for those), switched off."""
    for name, off in {**OFF, **LATER}.items():
        if getattr(args, name, None) is None:
            setattr(args, name, off)
    if offered is True and args.is_training and args.lradj not in PER_EPOCH + PER_STEP:  # where training reads it
        raise ValueError(f'--lradj {args.lradj}: not one of {", ".join(PER_EPOCH + PER_STEP)}')
    flags = asked(args)
    refused = [name for name in flags if offered != args.lradj or name not in ('lradj', 'pct_start')]
    if refused and offered is not True:
        raise ValueError(f'{", ".join(refused)}: only long_term_forecast offers this, not {args.task_name}')
    wrong = {'weight_decay': args.optim != 'adamw' and 'needs --optim adamw: its decay is the decoupled one',
             'no_decay_norm_bias': args.optim != 'adamw' and 'needs --optim adamw',
             'warmup_steps': args.lradj not in WARM and 'needs --lradj constant or warmup_cosine',
             'pct_start': (args.lradj != 'TST' and 'needs --lradj TST')
                          or (not 0 <= args.pct_start <= 1 and 'must be a share, from 0 to 1'),
             'lr_min': (args.lradj != 'warmup_cosine' and 'needs --lradj warmup_cosine')
                       or (not math.isfinite(args.lr_min) and 'must be a finite number'),
             'init': not os.path.isfile(args.init or '') and f'{args.init!r}: no such file',
             'clip_grad': args.clip_grad is not None and not args.clip_grad > 0 and 'must be above 0'}
    # a shipped script, which names its schedule, tests its model with --is_training 0
    training = [name for name in flags if name not in ('report', 'run_seed', 'deterministic', 'lradj', 'pct_start')]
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


def one_cycle(top, pct_start, steps):
    """PyTorch's OneCycleLR(max_lr=top, pct_start=pct_start, total_steps=steps): the rate rises from top / 25 and falls to
    top / 250000, each along half a cosine, and Adam's first beta moves against it, 0.95 to 0.85 and back."""
    peak, last = pct_start * steps - 1, steps - 1

    def settings(step):
        low, done = (top / 25, step / peak) if step < peak else (top / 25e4, 1 - (step - peak) / ((last - peak) or 1))
        near = (1 - math.cos(math.pi * done)) / 2  # 0 at the ends, 1 at the peak
        return {'lr': low + (top - low) * near, 'betas': (0.95 - 0.1 * near, 0.999)}
    return settings


def segrnn(top, epoch_steps):
    """The schedule of SegRNN's repository, its `type3`: the rate for three epochs, then times 0.8 per epoch. It creates a OneCycleLR
    and never steps it, which leaves the first epoch at top / 25 and Adam's first beta at 0.95."""
    def settings(step):
        epoch = step // epoch_steps
        return {'lr': top * 0.8 ** max(0, epoch - 3) if epoch else top / 25, 'betas': (0.95, 0.999)}
    return settings


def micn(top, epoch_steps):
    """The schedule of MICN's repository, its `type1`: the rate for two epochs, then times 0.75 per epoch."""
    return lambda step: {'lr': top * 0.75 ** max(0, step // epoch_steps - 1)}


def schedule(args, steps):
    """What each of a run's `steps` optimizer steps (counted from 0) sets in the optimizer, or None for a schedule per epoch."""
    if args.lradj not in PER_STEP or not steps:  # without a step there is nothing to set
        return None
    if args.lradj == 'TST':
        return one_cycle(args.learning_rate, args.pct_start, steps)
    if args.lradj in ('segrnn', 'micn'):
        return {'segrnn': segrnn, 'micn': micn}[args.lradj](args.learning_rate, steps // args.train_epochs)
    warm, top = args.warmup_steps, args.learning_rate
    room = steps - 2 if args.lradj == 'warmup_cosine' else steps  # a cosine needs two steps to go from top to lr_min
    if warm > room:
        raise ValueError(f'--warmup_steps {warm}: the run has {steps} optimizer steps, so --lradj {args.lradj} '
                         f'takes at most {max(room, 0)}')

    def rate(step):
        if step < warm:
            return {'lr': top * (step + 1) / warm}
        if args.lradj == 'constant':
            return {'lr': top}
        done = min(1.0, (step - warm) / max(1, steps - warm - 1))
        return {'lr': args.lr_min + (top - args.lr_min) * (1 + math.cos(math.pi * done)) / 2}
    return rate


def start(model, path):
    """Load a checkpoint's weights into the model where the names match, and say which names did not."""
    state, (missing, unused) = load_weights(model, path, strict=False)
    print(f'--init {path}: {len(state) - len(unused)} tensors loaded; not in the file: {", ".join(missing) or "none"}; '
          f'not in the model: {", ".join(unused) or "none"}')
