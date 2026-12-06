"""Forecaster: fit a model on a table of series and forecast the steps after its end, in the units of the data."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tslib import build_model, default_args, forecast, load_model, registry
from tslib.utils.timefeatures import time_features_from_frequency_str
from tslib.utils.tools import save_config

FRAME_DECIDES = {'task_name', 'features', 'enc_in', 'dec_in', 'c_out', 'freq', 'embed'}
NOT_READ = {'lradj', 'loss', 'seed', 'use_amp', 'num_workers', 'itr'}  # arguments of run.py's training that mean nothing here
RUNNER = NOT_READ
REFUSED = {'Koopa': 'its constructor reads a benchmark file',
           'TemporalFusionTransformer': 'it is wired to the series of the benchmark datasets'}
LETTER = {6: 's', 5: 't', 4: 'h', 3: 'd', 2: 'w', 1: 'm'}  # the --freq whose embedding takes this many calendar features


def numbers(frame):
    """The values [steps, series] of a frame; a ValueError for columns that are not numbers and for gaps."""
    other = [str(column) for column in frame.columns if not pd.api.types.is_numeric_dtype(frame[column])]
    if other:
        raise ValueError(f'the columns {other} hold no numbers: every column is a series, dates go into the index '
                         'with set_index')
    if frame.isna().any().any():
        raise ValueError('missing values: fill them first, for example with interpolate()')
    return frame.to_numpy(dtype=float)


def frequency(index):
    """The pandas frequency of dates that can be continued, None for an index without dates; a ValueError otherwise."""
    drop = 'or drop them with reset_index(drop=True)'
    if not isinstance(index, pd.DatetimeIndex):
        if not pd.api.types.is_numeric_dtype(index):
            raise ValueError(f'the index holds text: turn it into dates with pd.to_datetime, {drop}')
        return None
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError(f'the dates must increase without repeats: sort_index() and remove the repeats, {drop}')
    freq = pd.infer_freq(index)
    if freq is None:
        steps = index[1:] - index[:-1]
        odd = index[1:][steps != steps.value_counts().idxmax()][0]
        raise ValueError(f'the dates are not regular, first at {odd}: fill the gaps with asfreq, {drop}')
    return freq


def calendar(index, freq):
    """Calendar features [steps, features] of dates as the loaders build them; None without dates or features."""
    try:
        features = time_features_from_frequency_str(freq) if freq else []
    except RuntimeError:  # a frequency the library has no calendar features for, such as month start
        features = []
    return torch.tensor(np.vstack([feature(index) for feature in features]).T, dtype=torch.float32) if features else None


def following(index, freq, steps):
    """The index of the steps after the end of this one."""
    if freq:
        return pd.date_range(index[-1], periods=steps + 1, freq=freq)[1:]
    return pd.RangeIndex(int(index[-1]) + 1, int(index[-1]) + 1 + steps)


def steps_of(freq):
    return f'steps of {freq}' if freq else 'no dates'


class Forecaster:
    """A forecasting model by name that trains on a pandas DataFrame and continues it.

    name: a model of list_models('long_term_forecast'). It reads the newest seq_len steps and forecasts pred_len.
    settings: the model's arguments as run.py names them, for example d_model=64.
    A fit shuffles with torch's random numbers: torch.manual_seed before it repeats a result.
    """

    def __init__(self, name, pred_len, seq_len=96, train_epochs=30, learning_rate=1e-3, batch_size=32, patience=3,
                 device='cpu', verbose=True, **settings):
        registry.check(name, 'long_term_forecast')
        if name in REFUSED:
            raise ValueError(f'{name} is not for a Forecaster: {REFUSED[name]}')
        refused = sorted(set(settings) & (FRAME_DECIDES | NOT_READ))
        if refused:
            raise TypeError(f'{refused}: the frame decides these, or a Forecaster does not read them')
        default_args(**settings)  # a TypeError for a name that is no argument
        note = registry.entry(name).note
        if note and verbose:
            print(f'{name}: {note}')
        self.name, self.settings, self.device, self.verbose = name, settings, device, verbose
        self.pred_len, self.seq_len, self.train_epochs = pred_len, seq_len, train_epochs
        self.learning_rate, self.batch_size, self.patience = learning_rate, batch_size, patience
        self.model = self.tail = None

    def fit(self, frame, validation=0.2):
        """Train a new model on a frame with one column per series and one row per step, oldest first.

        The newest `validation` share of the steps is held back: training stops when the error on it has not improved
        for `patience` epochs, and the weights of the best epoch are kept. validation_error is the error there relative
        to repeating the last value: below 1 the model beats that.
        """
        if not 0 < validation < 1:
            raise ValueError('validation is the share of the newest steps that is held back: between 0 and 1')
        values, self.freq, self.columns = numbers(frame), frequency(frame.index), list(frame.columns)
        rows, span = len(values), self.seq_len + self.pred_len
        cut = int(rows * (1 - validation))
        if cut < span or rows - cut < self.pred_len:
            raise ValueError(f'{rows} rows are too few: training needs {span} (seq_len + pred_len) and gets {cut}, the '
                             f'held-back part needs {self.pred_len} and gets {rows - cut}; pass more rows or a smaller seq_len')
        std = values[:cut].std(0)
        self.scaling = {'mean': values[:cut].mean(0), 'std': np.where(std > 0, std, 1.0)}
        self.tail = frame.iloc[-self.seq_len:].copy()
        stamps = calendar(frame.index, self.freq)
        self.model = build_model(self.name, seq_len=self.seq_len, pred_len=self.pred_len, features='M',
                                 freq=LETTER[stamps.shape[1]] if stamps is not None else 'h',
                                 **dict.fromkeys(('enc_in', 'dec_in', 'c_out'), len(self.columns)), **self.settings).to(self.device)
        data = self._scaled(values), stamps if stamps is None else stamps.to(self.device)
        train, held = torch.arange(cut - span + 1), torch.arange(cut - self.seq_len, rows - span + 1)
        self._train(data, train, held)
        forecasts, targets = self._held_back(data, held)
        last = data[0][held + self.seq_len - 1][:, None]
        self.validation_error = ((forecasts - targets).abs().mean() / (last - targets).abs().mean()).item()
        if self.verbose:
            print(f'on the held-back steps the error is {self.validation_error:.2f} of that of repeating the last value')
        return self

    def predict(self, frame=None):
        """The pred_len steps after the end of a frame (default: the one of fit), as a frame with the same series."""
        frame = self.tail if frame is None else frame
        if frame is None:
            raise ValueError('a loaded Forecaster holds no data: pass the frame to continue')
        missing = [column for column in self.columns if column not in frame.columns]
        if missing:
            raise ValueError(f'the frame lacks the series {missing}')
        frame = frame[self.columns].iloc[-self.seq_len:]
        if len(frame) < self.seq_len:
            raise ValueError(f'{len(frame)} rows: the model reads the newest {self.seq_len}')
        freq = frequency(frame.index)
        if freq != self.freq:
            raise ValueError(f'the model was fitted on a frame with {steps_of(self.freq)}, this one has {steps_of(freq)}')
        index = following(frame.index, freq, self.pred_len)
        stamps = calendar(frame.index.append(index), freq) if freq else None
        self.model.eval()
        with torch.no_grad():
            scaled = self._forecast(self._scaled(numbers(frame))[None], stamps if stamps is None else stamps.to(self.device)[None])
        values = scaled[0].cpu().numpy() * self.scaling['std'] + self.scaling['mean']
        return pd.DataFrame(values, index=index, columns=self.columns)

    def save(self, folder):
        """Write the fitted model to a folder. Forecaster.load reads it; so does tslib.load_model, as the folder of a run."""
        Path(folder).mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), Path(folder) / 'checkpoint.pth')
        arguments = dict(pred_len=self.pred_len, seq_len=self.seq_len, train_epochs=self.train_epochs, patience=self.patience,
                         learning_rate=self.learning_rate, batch_size=self.batch_size, verbose=self.verbose, **self.settings)
        save_config(folder, self.model.args, scaling={key: value.tolist() for key, value in self.scaling.items()},
                    forecaster={'columns': self.columns, 'freq': self.freq, 'arguments': arguments})

    @classmethod
    def load(cls, folder, device='cpu'):
        """The Forecaster that save() wrote to a folder. It holds no data: predict needs a frame."""
        model = load_model(folder, device)
        config = json.loads((Path(folder) / 'config.json').read_text())
        if 'forecaster' not in config:
            raise ValueError(f'{folder} is the folder of a run of run.py: read it with tslib.load_model')
        kept = config['forecaster']
        self = cls(model.args.model, device=device, **kept['arguments'])
        self.model, self.columns, self.freq = model, kept['columns'], kept['freq']
        self.scaling = {key: np.array(value) for key, value in config['scaling'].items()}
        return self

    def _scaled(self, values):
        return torch.tensor((values - self.scaling['mean']) / self.scaling['std'], dtype=torch.float32, device=self.device)

    def _forecast(self, x, stamps):
        """The forecast for windows x; stamps are the calendar features of each window and its horizon, or None."""
        label = self.model.args.label_len
        marks = (None, None) if stamps is None else (stamps[:, :self.seq_len], stamps[:, self.seq_len - label:])
        return forecast(self.model, x, *marks)

    def _windows(self, data, starts):
        """Forecast and target of the windows that start at these rows."""
        series, stamps = data
        rows = starts[:, None] + torch.arange(self.seq_len + self.pred_len)
        return self._forecast(series[rows[:, :self.seq_len]], stamps if stamps is None else stamps[rows]), series[rows[:, self.seq_len:]]

    def _held_back(self, data, held):
        self.model.eval()
        with torch.no_grad():
            pairs = [self._windows(data, starts) for starts in held.split(256)]
        return [torch.cat(part) for part in zip(*pairs)]

    def _train(self, data, train, held):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        full = len(train) // self.batch_size * self.batch_size or len(train)  # as run.py: no incomplete last batch
        best, waited = float('inf'), 0
        for epoch in range(self.train_epochs):
            self.model.train()
            for starts in train[torch.randperm(len(train))[:full]].split(self.batch_size):
                loss = torch.nn.functional.mse_loss(*self._windows(data, starts))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss = torch.nn.functional.mse_loss(*self._held_back(data, held)).item()
            if self.verbose:
                print(f'epoch {epoch + 1}: error on the held-back steps {loss:.6f}')
            if epoch == 0 or loss < best:
                best, weights, waited = loss, copy.deepcopy(self.model.state_dict()), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.model.load_state_dict(weights)
