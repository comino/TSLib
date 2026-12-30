"""A run's report: its arguments, the commit of the code, the losses of every epoch and the errors on the windows."""
import json
import math
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from tslib.utils.tools import arguments

ROOT = Path(__file__).resolve().parents[2]  # of a checkout; of an installed package: site-packages


def revision():
    """The commit of the code: the checkout's (with -dirty when tracked files differ from it), else the one pip
    installed from, else None."""
    if (ROOT / '.git').exists():
        try:
            git = lambda *words: subprocess.run(['git', '-C', str(ROOT), *words], capture_output=True, text=True, check=True).stdout
            return git('rev-parse', 'HEAD').strip() + '-dirty' * bool(git('status', '--porcelain', '--untracked-files=no').strip())
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        return json.loads(metadata.distribution('tslib-torch').read_text('direct_url.json'))['vcs_info']['commit_id']
    except (metadata.PackageNotFoundError, TypeError, KeyError, ValueError):
        return None


def errors(preds, trues):
    """Squared and absolute error of forecasts [windows, steps, channels]: overall, per channel and per step."""
    gap = preds.astype(np.float64) - trues
    square, absolute = gap ** 2, np.abs(gap)
    return {'windows': len(gap), 'mse': square.mean(), 'mae': absolute.mean(),
            'mse_per_channel': square.mean((0, 1)).tolist(), 'mae_per_channel': absolute.mean((0, 1)).tolist(),
            'mse_per_step': square.mean((0, 2)).tolist(), 'mae_per_step': absolute.mean((0, 2)).tolist()}


def write(folder, args, history, best_epoch, val, test):
    """run.json in the folder of a run's results."""
    told = {'args': arguments(args), 'revision': revision(), 'seed': args.run_seed, 'torch': torch.__version__,
            'threads': torch.get_num_threads(), 'best_epoch': best_epoch, 'history': history, 'val': val, 'test': test}
    plain = lambda value: value.item() if hasattr(value, 'item') else str(value)
    with open(Path(folder) / 'run.json', 'w') as file:
        file.write(json.dumps(strict(json.loads(json.dumps(told, default=plain))), indent=1, allow_nan=False))


def strict(value):
    """NaN and infinity as null: JSON has neither."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: strict(item) for key, item in value.items()}
    return [strict(item) for item in value] if isinstance(value, list) else value
