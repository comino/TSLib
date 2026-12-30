"""Where a run spends its time on this machine: one step of each model, loading, a whole run. Prints markdown tables.

python benchmarks/speed.py                                     # the models of docs/reference/speed.md: five to ten minutes
python benchmarks/speed.py --models DLinear PatchTST --workers 0 2 10 --threads 4
"""
import argparse
import contextlib
import io
import os
import platform
import statistics
import sys
import tempfile
import time
import warnings
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tslib import build_model, default_args, forecast, list_models, registry  # noqa: E402
from tslib.data_provider.data_factory import data_provider  # noqa: E402
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast  # noqa: E402
from tslib.forecaster import REFUSED  # noqa: E402
from tslib.utils.auxiliary import with_auxiliary  # noqa: E402

SMALL = dict(d_model=64, d_ff=128)
TOO_LARGE = {'TimesNet', 'MambaSimple'}  # at run.py's width: over a billion weights; over 12 GB of memory for a step
MODELS = [name for name in list_models('long_term_forecast') if not registry.MODELS[name].needs and name not in REFUSED]


def quiet(call):
    with contextlib.redirect_stdout(io.StringIO()):
        return call()


def seconds(call):
    start = time.perf_counter()
    quiet(call)
    return time.perf_counter() - start


def step_times(name, steps, **width):
    """Weights, and the milliseconds of a training step and of a forecast: 32 windows of 96 steps and 7 series, 96 ahead."""
    if name in TOO_LARGE and not width:
        return ['', '', '']
    model = quiet(lambda: build_model(name, seq_len=96, pred_len=96, enc_in=7, **width))
    x, y, marks = torch.randn(32, 96, 7), torch.randn(32, 96, 7), torch.randn(32, 192, 4)
    optimizer = torch.optim.Adam(model.parameters())
    predict = lambda: forecast(model, x, marks[:, :96], marks[:, 96 - model.args.label_len:])

    def train():
        loss = torch.nn.functional.mse_loss(predict(), y)
        optimizer.zero_grad()
        with_auxiliary(model, loss).backward()
        optimizer.step()

    def median(call):
        call()  # the first call warms up
        times, start = [], time.perf_counter()
        while not times or (len(times) < steps and time.perf_counter() - start < 2 * steps):  # a slow model: fewer steps
            times.append(seconds(call))
        middle = statistics.median(times) * 1000
        return f'{middle:,.0f}' if middle >= 10 else f'{middle:.1f}'

    model.train()
    trained = median(train)
    model.eval()
    with torch.no_grad():
        return [f'{sum(weight.numel() for weight in model.parameters()):,}', trained, median(predict)]


def run_times(workers, rows):
    """Seconds of one pass over the training loader and of a one-epoch run of DLinear with this many loader processes."""
    args = default_args(model='DLinear', data='custom', root_path='./', data_path='data.csv', features='M', enc_in=7, dec_in=7,
                        c_out=7, train_epochs=1, num_workers=workers)
    loader, run = quiet(lambda: data_provider(args, 'train'))[1], quiet(lambda: Exp_Long_Term_Forecast(args))
    times = [f"{seconds(call):.1f}" for call in (lambda: [None for _ in loader], lambda: run.train('speed'))]
    return times + [f"{seconds(lambda: run.test('speed')):.1f}" if find_spec('matplotlib') else 'needs matplotlib']  # it plots


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--models', nargs='*', default=MODELS, help='default: the forecasting models that need no extra package and no benchmark file')
    parser.add_argument('--workers', nargs='*', type=int, default=[0, 2, 10], help='numbers of loader processes to compare')
    parser.add_argument('--threads', type=int, default=torch.get_num_threads())
    parser.add_argument('--steps', type=int, default=5, help='steps per measurement; the median counts')
    parser.add_argument('--rows', type=int, default=17420, help='rows of the file of the whole run; ETTh1 has 17420')
    parser.add_argument('--start', help='how loader processes start: fork or spawn; default: as the system does')
    args = parser.parse_args()
    warnings.filterwarnings('ignore')
    torch.set_num_threads(args.threads)
    if args.start:
        torch.multiprocessing.set_start_method(args.start)
    start = torch.multiprocessing.get_start_method()
    print(f'{platform.system()} {platform.machine()}, torch {torch.__version__}, {args.threads} threads, loader processes start by {start}\n')

    print('| Model | Weights | Training step, ms | Forecast, ms | Weights, small | Training step, ms | Forecast, ms |\n|---|---|---|---|---|---|---|')
    for name in args.models:
        try:
            print(f"| {name} | {' | '.join(step_times(name, args.steps) + step_times(name, args.steps, **SMALL))} |", flush=True)
        except Exception as error:  # one model that fails does not end the table
            print(f'| {name} | {type(error).__name__}: {str(error)[:80]} | | | | | |', flush=True)

    os.chdir(tempfile.mkdtemp())
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(args.rows, 7)).cumsum(0), columns=[*'abcdef', 'OT'])
    frame.insert(0, 'date', pd.date_range('2016-07-01', periods=args.rows, freq='h'))
    frame.to_csv('data.csv', index=False)
    print(f'\n| Loader processes | One pass over the training data, s | DLinear: one epoch, s | DLinear: test, s |\n|---|---|---|---|')
    for workers in args.workers:
        print(f"| {workers} | {' | '.join(run_times(workers, args.rows))} |", flush=True)


if __name__ == '__main__':
    main()
