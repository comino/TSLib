"""What each model file offers: its tasks, the package it needs, the arguments it cannot run without."""
from math import gcd
from typing import Callable, NamedTuple

FORECAST = ('long_term_forecast', 'short_term_forecast')
TASKS = FORECAST + ('imputation', 'anomaly_detection', 'classification', 'zero_shot_forecast')
ALL = TASKS[:5]


class Entry(NamedTuple):
    tasks: tuple                 # the tasks the model returns the right output for; the first is its default
    needs: str = ''              # a package outside the core that the model imports
    note: str = ''               # 'downloads weights' or 'reads data': what building the model does besides
    defaults: Callable = None    # args -> the arguments the model fails without, where run.py's defaults do not fit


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
    'LMSAutoTSF': Entry(FORECAST),
    'LightTS': Entry(ALL),
    'MICN': Entry(ALL, defaults=lambda a: dict(label_len=a.seq_len)),  # its decoder starts from the whole window
    'MSGNet': Entry(ALL),
    'Mamba': Entry(FORECAST, 'mamba_ssm'),
    'MambaSimple': Entry(FORECAST),
    'MambaSingleLayer': Entry(('classification',), 'mamba_ssm'),
    'Moirai': pretrained('uni2ts'),
    'MultiPatchFormer': Entry(FORECAST),
    'Nonstationary_Transformer': Entry(ALL),
    'PAttn': Entry(FORECAST),
    'PatchTST': Entry(ALL),
    'Pyraformer': Entry(ALL),
    'Reformer': Entry(ALL, 'reformer_pytorch'),
    'SCINet': Entry(FORECAST),
    # a segment length that divides window and horizon
    'SegRNN': Entry(ALL, defaults=lambda a: dict(seg_len=gcd(a.seq_len, a.pred_len or a.seq_len))),
    'Sundial': pretrained('transformers'),
    'TSMixer': Entry(FORECAST),
    'TemporalFusionTransformer': Entry(('long_term_forecast',)),
    'TiDE': Entry(FORECAST + ('imputation',)),
    'TiRex': pretrained('tirex'),
    'TimeFilter': Entry(ALL),
    # the values of its scripts; with run.py's defaults (no down-sampling) its forward pass stops
    'TimeMixer': Entry(ALL[:4], defaults=lambda a: dict(down_sampling_layers=3, down_sampling_window=2,
                                                        down_sampling_method='avg')),
    'TimeMoE': pretrained('transformers'),
    'TimeXer': Entry(FORECAST),
    'Times2D': Entry(FORECAST, defaults=lambda a: dict(patch_length=[48, 32, 16, 6, 3])),  # one per fixed period
    'TimesFM': pretrained('timesfm'),
    'TimesNet': Entry(ALL),
    'Transformer': Entry(ALL),
    'WPMixer': Entry(FORECAST, 'pywt'),
    'iTransformer': Entry(ALL),
}


def entry(name, task=None):
    """The entry of a model; a ValueError that names the choices for an unknown model or a task it does not offer."""
    if name not in MODELS:
        raise ValueError(f'no model {name!r}; the models: {", ".join(sorted(MODELS))}')
    if task is not None and task not in MODELS[name].tasks:
        raise ValueError(f'{name} does not offer {task!r}; it offers: {", ".join(MODELS[name].tasks)}')
    return MODELS[name]
