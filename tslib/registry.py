"""What each model file offers: its tasks, the package it needs, the arguments it cannot run without.

A task is offered when the model runs it with some arguments; a refused pair fails with all of them.
Two refusals are on purpose: zero-shot evaluation is offered by pretrained models only (an untrained model
finishes it with a meaningless number), and short-term forecasting is the M4 experiment, which passes no time
features (TemporalFusionTransformer needs them). A model file without an entry is not checked.
"""
from math import gcd
from pkgutil import iter_modules
from typing import Callable, NamedTuple

from tslib import models

FORECAST = ('long_term_forecast', 'short_term_forecast')
TASKS = FORECAST + ('imputation', 'anomaly_detection', 'classification', 'zero_shot_forecast')
ALL = TASKS[:5]
REBUILD = ('imputation', 'anomaly_detection')  # a forecaster rebuilds the window with --pred_len = --seq_len


class Entry(NamedTuple):
    tasks: tuple                 # the tasks the model returns the right output for; the first is its default
    needs: str = ''              # a package outside the core that the model imports
    note: str = ''               # what a caller has to know: what building does besides, or what a task needs
    defaults: Callable = None    # args -> the arguments the model fails without, where run.py's defaults do not fit


WINDOW = 'anomaly detection: pred_len = seq_len'


def classes(a):  # these two size their layers by c_out in classification too, as their scripts pass it
    return dict(c_out=a.enc_in) if a.task_name == 'classification' else {}


def horizon(a):  # only forecasting has one; the other tasks rebuild or label the window
    return a.pred_len if 'forecast' in a.task_name else 0


SMALL_STATE = lambda a: dict(d_ff=16)  # --d_ff is the size of Mamba's state: at most 256 on CUDA, and 16 is mamba_ssm's default


def pretrained(package):
    return Entry(('zero_shot_forecast',), package, 'downloads weights')


MODELS = {
    'Autoformer': Entry(ALL),
    'Chronos': pretrained('chronos'),
    'Chronos2': pretrained('chronos'),
    'Crossformer': Entry(ALL),
    'DLinear': Entry(ALL),
    'ETSformer': Entry(ALL, defaults=lambda a: dict(d_layers=a.e_layers)),  # as many decoder as encoder layers
    'FEDformer': Entry(ALL),
    'FISformer': Entry(ALL),
    'FiLM': Entry(ALL),
    'FreTS': Entry(FORECAST),
    'Informer': Entry(ALL),
    'KANAD': Entry(('anomaly_detection',)),
    'Koopa': Entry(('long_term_forecast',), note='reads data'),  # its constructor loads the training split
    'LMSAutoTSF': Entry(FORECAST + REBUILD, note='imputation and ' + WINDOW + '; always 3 down-sampling layers of window 2: --down_sampling_* is not read'),
    'LightTS': Entry(ALL),
    'MICN': Entry(ALL, defaults=lambda a: dict(label_len=a.seq_len, **classes(a))),  # its decoder starts from the whole window
    'MSGNet': Entry(ALL),
    'Mamba': Entry(FORECAST, 'mamba_ssm', defaults=SMALL_STATE),
    'MambaSimple': Entry(FORECAST),
    'MambaSingleLayer': Entry(('classification',), 'mamba_ssm', defaults=SMALL_STATE),
    'Moirai': pretrained('uni2ts'),
    'MultiPatchFormer': Entry(FORECAST, note='forecasts from a window of 96 steps'),
    'Nonstationary_Transformer': Entry(ALL),
    'PAttn': Entry(FORECAST + REBUILD[1:], note=WINDOW),
    'PatchTST': Entry(ALL, note='each layer adds the attention scores of the one before to its own, as in the authors\' code; the paper does not mention it'),
    'Pyraformer': Entry(ALL),
    'Reformer': Entry(ALL, 'reformer_pytorch'),
    'SCINet': Entry(FORECAST),
    # a segment length that divides window and horizon, where run.py's does not
    'SegRNN': Entry(ALL, defaults=lambda a: {} if a.seq_len % a.seg_len == horizon(a) % a.seg_len == 0
                    else dict(seg_len=gcd(a.seq_len, horizon(a)))),
    'Sundial': pretrained('transformers'),
    'TSMixer': Entry(FORECAST),
    'TemporalFusionTransformer': Entry(('long_term_forecast',), note='for the benchmark datasets: wired to the series of --data, needs time features'),
    'TiDE': Entry(FORECAST + ('imputation',), note='imputation needs time features', defaults=lambda a: dict(c_out=7)),  # its decoder width, run.py's value
    'TiRex': pretrained('tirex'),
    'TimeFilter': Entry(ALL, defaults=lambda a: classes(a)),
    # the scales of its scripts; with run.py's default (no down-sampling) its forward pass stops
    'TimeMixer': Entry(ALL, note='classification: channel_independence=0; with time features and several series, a batch\'s windows get each other\'s features (known deviation, as in the authors\' code)', defaults=lambda a: dict(
        {} if a.down_sampling_layers else dict(down_sampling_layers=3, down_sampling_window=2),
        **({} if a.down_sampling_method else dict(down_sampling_method='avg')))),
    'TimeMoE': pretrained('transformers'),
    'TimeXer': Entry(FORECAST),
    'Times2D': Entry(FORECAST + REBUILD, note='imputation and ' + WINDOW + '; its patches lie side by side: --stride is not read', defaults=lambda a: dict(patch_length=[48, 32, 16, 6, 3])),  # one per fixed period
    'TimesFM': pretrained('timesfm'),
    'TimesNet': Entry(ALL, note='over a billion parameters at the default width: pass d_model and d_ff'),
    'Transformer': Entry(ALL),
    'WPMixer': Entry(FORECAST, 'pywt'),
    'iTransformer': Entry(ALL),
}


def entry(name):
    """The entry of a model; a ValueError with the model names for a name without a model file."""
    if name not in MODELS:
        if name not in {module.name for module in iter_modules(models.__path__)}:
            raise ValueError(f'no model {name!r}; the models: {", ".join(sorted(MODELS))}')
        return Entry(TASKS)  # a model file of your own
    return MODELS[name]


def fit_state(args):
    """run.py's --d_ff is made for a feed-forward layer: where it is Mamba's state, its default can never run."""
    from tslib.cli import build_parser  # here: cli reads this package too
    if entry(args.model).defaults is SMALL_STATE and args.d_ff == build_parser().get_default('d_ff'):
        for name, value in SMALL_STATE(args).items():
            setattr(args, name, value)  # not vars(): a dotdict keeps its fields elsewhere


def check(name, task):
    """A ValueError that names the model's tasks when it does not offer this one."""
    if task not in entry(name).tasks:
        raise ValueError(f'{name} does not offer {task!r}; it offers: {", ".join(entry(name).tasks)}')
