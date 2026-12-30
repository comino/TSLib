"""Forecaster: fit a model on a table of series and forecast the steps after its end, in the units of the data."""
import copy
import datetime as dt
import json
import re
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from pandas.tseries.frequencies import to_offset
from pytz.exceptions import InvalidTimeError
from sklearn.preprocessing import StandardScaler

from tslib import build_model, default_args, forecast, load_run, registry
from tslib.utils.auxiliary import with_auxiliary
from tslib.utils.timefeatures import time_features_from_frequency_str
from tslib.utils.tools import save_run

FRAME_DECIDES = {'task_name', 'features', 'enc_in', 'dec_in', 'c_out', 'freq', 'embed'}
RUNNER = set(  # run.py's arguments about its run, its data and its devices: they would change nothing here
    'is_training model_id model data root_path data_path target checkpoints seasonal_patterns inverse mask_rate anomaly_ratio '
    'num_workers itr des loss lradj use_amp use_gpu gpu gpu_type use_multi_gpu devices use_dtw augmentation_ratio seed '
    'jitter scaling permutation randompermutation magwarp timewarp windowslice windowwarp rotation spawner dtwwarp shapedtwwarp '
    'wdba discdtw discsdtw extra_tag optim weight_decay no_decay_norm_bias warmup_steps lr_min clip_grad init report run_seed deterministic'.split())
REFUSED = {'Koopa': 'its constructor reads a benchmark file',
           'TemporalFusionTransformer': 'it is wired to the series of the benchmark datasets'}
LETTER = {6: 's', 5: 't', 4: 'h', 3: 'd', 2: 'w', 1: 'm'}  # the --freq whose embedding takes this many calendar features
ENDS = {pd.offsets.MonthBegin: pd.offsets.MonthEnd, pd.offsets.QuarterBegin: pd.offsets.QuarterEnd}  # same calendar features
LABELS = {  # column labels JSON has no type for: the parts that are written, and how they are read
    'Timestamp': (lambda label: [label.isoformat(), zone_of(label)], lambda text, zone: pd.Timestamp(text).tz_convert(zone) if zone else pd.Timestamp(text)),
    'Timedelta': (lambda label: [label.isoformat()], pd.Timedelta),
    'Period': (lambda label: [label.start_time.isoformat(), label.freqstr], pd.Period),
    'Interval': (lambda label: [packed(label.left), packed(label.right), label.closed],
                 lambda left, right, closed: pd.Interval(unpacked(left), unpacked(right), closed)),
    'datetime': (lambda label: [label.isoformat()], dt.datetime.fromisoformat),
    'date': (lambda label: [label.isoformat()], dt.date.fromisoformat),
    'time': (lambda label: [label.isoformat()], dt.time.fromisoformat),
    'timedelta': (lambda label: [label.days, label.seconds, label.microseconds], dt.timedelta)}
DROP = 'or drop it with reset_index(drop=True)'
SLOW = 60  # seconds per epoch from which fit names the way to a faster model


def estimate(seconds):
    """What fit says about the time of an epoch, with the way out when it is long."""
    time = f'{seconds / 60:.0f} min' if seconds >= 120 else f'{seconds:.0f} s' if seconds >= 10 else f'{max(seconds, 0.1):.1f} s'
    hint = ': most models train faster with a smaller d_model, for example d_model=64, d_ff=128' if seconds >= SLOW else ''
    return f'about {time} per epoch{hint}'


def table(frame):
    """A frame with one column per series: a pandas Series is one series."""
    if isinstance(frame, pd.Series):
        return frame.to_frame()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('pass a pandas DataFrame: one column per series, one row per step')
    return frame


def numbers(frame):
    """The values [steps, series] of a frame; a ValueError for columns that are not real numbers and for gaps."""
    if not frame.columns.is_unique:
        raise ValueError('column names repeat: every series needs its own name')
    other = [str(name) for name, kind in frame.dtypes.items()
             if not pd.api.types.is_numeric_dtype(kind) or pd.api.types.is_complex_dtype(kind)]
    if other:
        raise ValueError(f'the columns {other} hold no real numbers: every column is a series, dates go into the index '
                         'with set_index')
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('missing or infinite values: fill them first, for example with interpolate(), and drop the rows '
                         'before every series has started with dropna()')
    return values


def packed(label):
    """A column label as JSON holds it: a tuple as a list, a type JSON lacks as {type: parts}."""
    if isinstance(label, tuple):
        return [packed(part) for part in label]
    if isinstance(label, np.generic) and label.dtype.kind in 'biufU':
        label = label.item()
    if label is None or isinstance(label, (str, int, float)):
        return label
    kind = type(label).__name__
    try:
        entry = {kind: LABELS[kind][0](label)}
        back = unpacked(entry)
        if back == label and str(getattr(back, 'tzinfo', None)) == str(getattr(label, 'tzinfo', None)):
            return entry
    except (KeyError, ValueError):  # no such type; a time zone or a date that cannot be read back
        pass
    raise TypeError(f'the column label {label!r} of type {kind} cannot be saved: rename the column, for example to its str()')


def unpacked(label):
    if isinstance(label, list):
        return tuple(map(unpacked, label))
    if isinstance(label, dict):
        (kind, parts), = label.items()
        return LABELS[kind][1](*parts)
    return label


def said(own):
    """The name of a frequency, or None if it says less than the frequency: "C" is every calendar, with or without holidays."""
    try:
        named = to_offset(own.freqstr)
    except ValueError:  # DateOffset(months=1): pandas writes its name but does not read it
        return None
    week = lambda offset: getattr(getattr(offset, 'calendar', None), 'weekmask', None)
    return own.freqstr if named == own and np.array_equal(week(named), week(own)) else None


def name_of(index, own):
    """The name of the frequency an index carries: the usual one that pandas reads from the dates (h for 60min) if it means the
    same steps, else its own; a ValueError for a frequency that no name says in full."""
    name, usual = said(own), pd.infer_freq(index)
    hours = lambda offset: (isinstance(offset, pd.offsets.Tick) and not isinstance(offset, pd.offsets.Day)
                            or type(offset) is pd.DateOffset and 'hours' in offset.kwds)
    clock = index.tz_localize(None)[-1:]
    try:
        if (usual and (name or type(own) is pd.DateOffset) and counts_on(index, usual)
                and (index.tz is None or hours(own) == hours(to_offset(usual)))  # 24 hours are no day where the clocks change
                and following(clock, usual, 40).equals(following(clock, own, 40))):  # two weeks tell days from business days, 40 years 1 January
            return usual
    except ValueError:  # pandas' dates end in 2262
        pass
    if name:
        return name
    raise ValueError(f'the dates count in steps of {own!r}, and no name of a frequency says all of that (holidays, for example): {DROP[3:]}')


def other_reading(index, freq):
    """A frequency that gives the same dates as the inferred one but continues differently, or None: business days up to
    their first weekend, a weekday of the month (every third Friday) up to the first gap of five weeks."""
    calendar = re.fullmatch(r'(\d*)(D|h|H|M|MS|ME|Q|QS|QE|A|AS|Y|YS|YE)(-\w+)?', freq)
    if calendar:
        count, name, anchor = calendar.groups('')
        others = ['B'] + [f'{days}B' for days in range(2, int(count or 1) + 1)] if name == 'D' else [
            count + {'h': 'bh'}.get(name, 'B' + name) + anchor]  # 5 days may be 3 or 4 business days
    elif freq.startswith('4W-') and index[0].day <= 28:
        others = [f'WOM-{(index[0].day + 6) // 7}{freq[3:]}']
    else:
        return None
    return next((other for other in others if counts_on(index, other)), None)


def step_of(index):
    """How an index counts on: a pandas frequency for dates, a number for a count; a ValueError if it does not."""
    if isinstance(index, pd.DatetimeIndex):
        if not (index.is_monotonic_increasing and index.is_unique):
            raise ValueError('the dates must increase without repeats: sort_index(); a table with a row per date and '
                             'series needs a column per series first (pivot)')
        if index.freq is not None and counts_on(index, index.freq):
            return name_of(index, index.freq)
        freq = pd.infer_freq(index)
        other = other_reading(index, freq) if freq else None
        if other:
            raise ValueError(f'{len(index)} dates are too few to tell steps of {freq} from steps of {other} (B: business days): '
                             f"say which with asfreq('{other}') or asfreq('{freq}'), {DROP}")
        if freq is None:
            gaps = index[1:] - index[:-1]
            odd = index[1:][gaps != gaps.value_counts().idxmax()]
            if len(odd):
                raise ValueError(f'the dates are not regular, first at {odd[0]}: fill the gaps with asfreq, {DROP}')
            raise ValueError(f'the dates count in equal steps, but not on the clock of their time zone: tz_convert("UTC") them, {DROP}')
        if not counts_on(index, freq):  # working hours other than pandas' own, for example
            raise ValueError(f'pandas reads steps of {freq} from the dates but does not continue them like that: {DROP[3:]}')
        return freq
    if isinstance(index, pd.MultiIndex) or not pd.api.types.is_numeric_dtype(index) or index.dtype.kind in 'bc':
        raise ValueError('the index holds neither dates nor a count: turn it into dates with pd.to_datetime '
                         f'(periods with to_timestamp), {DROP}')
    gaps = np.diff(index.to_numpy(dtype=float))
    if not ((gaps > 0).all() and np.allclose(gaps, gaps[0], rtol=1e-3, atol=0)):
        raise ValueError(f'the index does not count on in equal steps: {DROP[3:]}')
    return index[1] - index[0]


def zone_of(dates):
    return str(dates.tz) if isinstance(dates, (pd.DatetimeIndex, pd.Timestamp)) and dates.tz is not None else None


def counts_on(index, step):
    """Whether an index counts on in this step: the name of a frequency or a frequency of dates, a number of a count."""
    if isinstance(step, (str, pd.DateOffset)):
        try:
            expected = pd.date_range(index[0], periods=len(index), freq=step) if isinstance(index, pd.DatetimeIndex) else []
        except InvalidTimeError:  # a step onto a time that a clock change skips
            return False
        return len(expected) == len(index) and bool((index == expected).all())
    if isinstance(index, (pd.DatetimeIndex, pd.MultiIndex)) or not pd.api.types.is_numeric_dtype(index):
        return False
    return np.allclose(np.diff(index.to_numpy(dtype=float)), float(step), rtol=1e-3, atol=0)


def following(index, step, steps):
    """The index of the steps after the end of this one."""
    if isinstance(step, (str, pd.DateOffset)):
        return pd.date_range(index[-1], periods=steps + 1, freq=step)[1:]
    return pd.Index(index[-1] + step * np.arange(1, steps + 1))


def calendar(index, step):
    """Calendar features [steps, features] of dates as the loaders build them; None for a count or a frequency without."""
    try:
        offset = to_offset(step) if isinstance(step, str) else None
        features = time_features_from_frequency_str(ENDS.get(type(offset), lambda: offset)().freqstr) if offset else []
    except RuntimeError:  # a frequency the library has no calendar features for, such as business hours
        features = []
    return torch.tensor(np.vstack([feature(index) for feature in features]).T, dtype=torch.float32) if features else None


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
        refused = sorted(set(settings) & (FRAME_DECIDES | RUNNER))
        if refused:
            raise TypeError(f'{refused}: the frame decides these, or they belong to a run of run.py; a Forecaster takes '
                            'the arguments of the model')
        default_args(**settings)  # a TypeError for a name that is no argument
        counts = dict(pred_len=pred_len, seq_len=seq_len, train_epochs=train_epochs, batch_size=batch_size, patience=patience)
        if any(int(value) != value or value < 1 for value in counts.values()):
            raise ValueError(f'{", ".join(counts)} must be whole numbers of at least 1')
        note = registry.entry(name).note
        if note and verbose:
            print(f'{name}: {note}')
        self.name, self.settings, self.device, self.verbose = name, settings, device, verbose
        self.pred_len, self.seq_len, self.train_epochs, self.batch_size, self.patience = map(int, counts.values())
        self.learning_rate = learning_rate
        self.model = self.tail = None

    def fit(self, frame, validation=0.2):
        """Train a new model on a frame with one column per series and one row per step, oldest first.

        The newest `validation` share of the steps is held back: training stops when the error on it has not improved
        for `patience` epochs, and the weights of the best epoch are kept. validation_error is the error there relative
        to repeating the last value, one number per series: below 1 the model beats that.
        """
        if not 0 < validation < 1:
            raise ValueError('validation is the share of the newest steps that is held back: between 0 and 1')
        self.model = self.tail = None  # a fit that fails leaves nothing half fitted
        frame = table(frame)
        values = numbers(frame)
        rows, span = len(values), self.seq_len + self.pred_len
        cut = int(rows * (1 - Fraction(str(validation))))  # exactly: 90 * (1 - 0.3) is a hair below 63
        if cut < span or rows - cut < self.pred_len:
            raise ValueError(f'{rows} rows are too few: training needs {span} (seq_len + pred_len) and gets {cut}, the '
                             f'held-back part needs {self.pred_len} and gets {rows - cut}; pass more rows or a smaller seq_len')
        scaler = StandardScaler().fit(values[:cut])  # as the loaders scale: a constant series keeps its level
        self.columns, self.step, self.zone = list(frame.columns), step_of(frame.index), zone_of(frame.index)
        self.scaling = {'mean': scaler.mean_, 'std': scaler.scale_}
        self.calendar = isinstance(self.step, str) and pd.infer_freq(frame.index) or self.step  # its features: 24h in winter reads as D
        stamps = calendar(frame.index, self.calendar)
        training = dict(train_epochs=self.train_epochs, learning_rate=self.learning_rate, batch_size=self.batch_size,
                        patience=self.patience)  # for the record: a Forecaster trains itself
        self.model = build_model(self.name, seq_len=self.seq_len, pred_len=self.pred_len, features='M',
                                 freq=LETTER[stamps.shape[1]] if stamps is not None else 'h', **training,
                                 **dict.fromkeys(('enc_in', 'dec_in', 'c_out'), len(self.columns)), **self.settings).to(self.device)
        data = self._scaled(values), stamps if stamps is None else stamps.to(self.device)
        try:
            self._train(data, torch.arange(cut - span + 1), torch.arange(cut - self.seq_len, rows - span + 1))
        except BaseException:  # also a fit that is interrupted
            self.model = None
            raise
        self.tail = frame.iloc[-self.seq_len:].copy()
        if self.verbose:
            error = self.validation_error.round(2)
            few = error.to_dict() if len(error) <= 5 else f'median {error.median()}, worst {error.max()} ({error.idxmax()})'
            print(f'error on the held-back steps relative to repeating the last value: {few}')
        return self

    def predict(self, frame=None):
        """The pred_len steps after the end of a frame (default: the one of fit), as a frame with the same series."""
        self._fitted()
        if frame is None and self.tail is None:
            raise ValueError('a loaded Forecaster holds no data: pass the frame to continue')
        frame = self.tail if frame is None else table(frame)
        missing = [column for column in self.columns if column not in frame.columns]
        if missing:
            raise ValueError(f'the frame lacks the series {missing}')
        frame = frame[self.columns].iloc[-self.seq_len:]
        if len(frame) < self.seq_len:
            raise ValueError(f'{len(frame)} rows: the model reads the newest {self.seq_len}')
        if not counts_on(frame.index, self.step):
            raise ValueError(f'the model was fitted on an index in steps of {self.step}; the newest {self.seq_len} rows of '
                             'this frame do not count on like that')
        if zone_of(frame.index) != self.zone:
            fitted = f'in the time zone {self.zone}' if self.zone else 'without a time zone'
            raise ValueError(f'the model was fitted on dates {fitted}: convert the dates of this frame to that')
        index, own = following(frame.index, self.step, self.pred_len), getattr(frame.index, 'freq', None)
        if own is not None and counts_on(frame.index, own) and not following(frame.index, own, self.pred_len).equals(index):
            raise ValueError(f'the model was fitted on an index in steps of {self.step}, this frame goes on in steps of {own.freqstr}')
        stamps = calendar(frame.index.append(index), self.calendar)
        self.model.eval()
        with torch.no_grad():
            scaled = self._forecast(self._scaled(numbers(frame))[None], stamps if stamps is None else stamps.to(self.device)[None])
        values = scaled[0].cpu().numpy() * self.scaling['std'] + self.scaling['mean']
        return pd.DataFrame(values, index=index, columns=frame.columns)

    def save(self, folder):
        """Write the fitted model to a folder. Forecaster.load reads it; so does tslib.load_model, as the folder of a run."""
        self._fitted()
        columns = [packed(label) for label in self.columns]
        Path(folder).mkdir(parents=True, exist_ok=True)
        arguments = dict(pred_len=self.pred_len, seq_len=self.seq_len, train_epochs=self.train_epochs, patience=self.patience,
                         learning_rate=self.learning_rate, batch_size=self.batch_size, verbose=self.verbose, **self.settings)
        errors = [None if np.isnan(error) else error for error in self.validation_error]  # no NaN in a JSON file
        kept = {'columns': columns, 'step': self.step, 'calendar': self.calendar, 'zone': self.zone, 'validation_error': errors, 'arguments': arguments}
        save_run(folder, self.model, self.model.args, scaling={key: value.tolist() for key, value in self.scaling.items()}, forecaster=kept)

    @classmethod
    def load(cls, folder, device='cpu'):
        """The Forecaster that save() wrote to a folder. It holds no data: predict needs a frame."""
        path = Path(folder) / 'config.json'
        config = json.loads(path.read_text()) if path.exists() else None
        if config is not None and 'forecaster' not in config:
            raise ValueError(f'{folder} is the folder of a run of run.py: read it with tslib.load_model')
        model, config = load_run(folder, device)  # says what a folder lacks
        kept = config['forecaster']
        self = cls(model.args.model, device=device, **kept['arguments'])
        self.model, self.step, self.zone = model, kept['step'], kept['zone']
        self.calendar = kept.get('calendar', self.step)  # Forecasters saved before had one name for both
        self.columns = [unpacked(label) for label in kept['columns']]
        self.validation_error = pd.Series(kept['validation_error'], index=self.columns, dtype=float)
        self.scaling = {key: np.array(value) for key, value in config['scaling'].items()}
        return self

    def _fitted(self):
        if self.model is None:
            raise ValueError('fit the Forecaster first')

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
        """On the held-back windows: the mean squared error, and per series the absolute error relative to repeating
        the last value (not a number for a series that stands still there)."""
        self.model.eval()
        squared = absolute = naive = count = 0
        with torch.no_grad():
            for starts in held.split(256):
                forecasts, targets = self._windows(data, starts)
                last = data[0][starts + self.seq_len - 1][:, None]
                squared += ((forecasts - targets) ** 2).sum().item()
                absolute += (forecasts - targets).abs().sum((0, 1))
                naive += (last - targets).abs().sum((0, 1))
                count += targets.numel()
        return squared / count, torch.where(naive > 0, absolute / naive, torch.nan).tolist()

    def _train(self, data, train, held):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        if self.verbose:
            weights = sum(parameter.numel() for parameter in self.model.parameters())
            print(f'training {self.name} ({weights:,} weights) on {len(train)} windows for up to {self.train_epochs} epochs')
        best, waited = float('inf'), 0
        for epoch in range(self.train_epochs):
            self.model.train()
            batches = train[torch.randperm(len(train))].split(self.batch_size)
            began, seen = perf_counter(), 0
            for number, starts in enumerate(batches):
                if len(starts) > 1 or self.batch_size == 1 or len(train) == 1:  # batch statistics need two windows
                    loss = torch.nn.functional.mse_loss(*self._windows(data, starts))
                    optimizer.zero_grad()
                    with_auxiliary(self.model, loss).backward()
                    optimizer.step()
                    seen += len(starts)
                if self.verbose and epoch == 0 and number == min(2, len(batches) - 1):
                    print(estimate((perf_counter() - began) * len(train) / seen))
            loss, relative = self._held_back(data, held)
            if self.verbose:
                print(f'epoch {epoch + 1}: error on the held-back steps {loss:.6f}')
            if loss < best:  # never for an error that is not a number
                best, error, weights, waited = loss, relative, copy.deepcopy(self.model.state_dict()), 0
            elif (waited := waited + 1) >= self.patience:
                break
        if best == float('inf'):
            raise FloatingPointError('training gave no finite error on the held-back steps: try a lower learning_rate')
        self.model.load_state_dict(weights)
        self.validation_error = pd.Series(error, index=self.columns)
