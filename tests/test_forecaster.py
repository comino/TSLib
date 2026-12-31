"""Forecaster: a table of series in, the steps after its end out, in the units of the data."""
import datetime as dt
import json
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import torch
from pandas.tseries.holiday import USFederalHolidayCalendar

import tslib
from tslib import Forecaster, build_model, default_args, forecast, list_models, registry
from tslib.cli import build_parser
from tslib.forecaster import FRAME_DECIDES, RUNNER, estimate, following, step_of
from tslib.forecaster import LABELS as LABELS_AS_WRITTEN
from tslib.utils.timefeatures import time_features
from tslib.utils.tools import save_config

SEQ, PRED = 96, 24
SMALL = dict(d_model=16, d_ff=32, n_heads=2)
REFUSED = {"Koopa", "TemporalFusionTransformer"}  # built around the benchmark files
WIDTH = {"h": 4, "t": 5, "s": 6, "d": 3, "w": 2, "m": 1}  # calendar features per frequency letter, as the embeddings expect


def signal(rows=700, dates=True):
    """Two series whose continuation is known (level, trend and a daily wave, far apart in scale) and that continuation."""
    step = np.arange(rows + PRED)[:, None]
    clean = [1000, -5] + [0.05, 0.001] * step + [20, 0.5] * np.sin(2 * np.pi * step / 24)
    noisy = clean + np.random.default_rng(0).normal(size=clean.shape) * [1, 0.02]
    index = pd.date_range("2024-01-01", periods=rows + PRED, freq="h") if dates else pd.RangeIndex(rows + PRED)
    frames = [pd.DataFrame(values, index=index, columns=["load", "price"]) for values in (noisy, clean)]
    return frames[0].iloc[:rows], frames[1].iloc[rows:]


@pytest.mark.parametrize("name", ["DLinear", "iTransformer"])
def test_the_forecast_follows_a_known_signal_in_the_units_of_each_series(name):
    torch.manual_seed(0)
    frame, truth = signal()
    model = Forecaster(name, pred_len=PRED, verbose=False, **SMALL).fit(frame)
    future = model.predict()
    assert future.index.equals(truth.index) and list(future.columns) == ["load", "price"]
    error, naive = (future - truth).abs().mean(), (truth - frame.iloc[-1]).abs().mean()  # naive: repeat the last value
    assert (error < 0.5 * naive).all(), (error, naive)
    assert list(model.validation_error.index) == ["load", "price"] and (model.validation_error < 0.5).all()
    pd.testing.assert_frame_equal(model.predict(), future)  # no dropout at predict
    pd.testing.assert_frame_equal(model.predict(frame[["price", "load"]]), future)  # series go by name, not by position


@pytest.mark.parametrize("dates", [True, False])
def test_predict_continues_the_frame_it_is_given(dates):
    frame, _ = signal(400, dates)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    following = pd.date_range(frame.index[-10], periods=PRED, freq="h") if dates else pd.RangeIndex(390, 390 + PRED)
    assert model.predict(frame.iloc[:-10]).index.equals(following)
    assert model.predict().index[0] == (frame.index[-1] + pd.Timedelta("1h") if dates else 400)


class Spy(torch.nn.Module):
    """Keeps every call with the mode it was made in; its forecast is one learned number."""

    def __init__(self, **settings):
        super().__init__()
        self.args, self.level, self.calls = default_args(**settings), torch.nn.Parameter(torch.zeros(1)), []

    def forward(self, x, x_mark, decoder_input, y_mark):
        self.calls.append((self.training, x, x_mark, y_mark))
        return self.level + torch.zeros_like(decoder_input)


def spied(monkeypatch, frame, validation=0.2, **settings):
    """A Forecaster fitted for one epoch with a Spy as its model, the spy, and the targets of its training batches."""
    spies, targets, loss = [], [], torch.nn.functional.mse_loss
    monkeypatch.setattr("tslib.forecaster.build_model", lambda name, **given: spies.append(Spy(**given)) or spies[-1])
    monkeypatch.setattr(torch.nn.functional, "mse_loss", lambda forecasts, target: targets.append(target) or loss(forecasts, target))
    model = Forecaster("DLinear", pred_len=PRED, seq_len=48, train_epochs=1, verbose=False, **settings)
    return model.fit(frame, validation), spies[0], targets


@pytest.mark.parametrize("freq, label_len", [("h", 48), ("h", 0), ("h", 12), ("15min", 48), ("D", 48), ("B", 48), ("W", 48), ("ME", 48)])
def test_windows_are_split_in_time_and_get_the_calendar_features_of_their_own_dates(monkeypatch, freq, label_len):
    rows, cut = 300, 240  # the newest fifth is held back
    index = pd.date_range("2024-03-01", periods=rows, freq=freq)
    other = np.random.default_rng(0).normal(size=rows) + 100 * (np.arange(rows) >= cut)  # a jump in the held-back part
    frame = pd.DataFrame({"step": np.arange(rows, dtype=float), "other": other}, index=index)
    model, spy, targets = spied(monkeypatch, frame, label_len=label_len)
    features = torch.tensor(time_features(index, freq=freq).T, dtype=torch.float32)
    assert (spy.args.enc_in, spy.args.c_out, spy.args.features, WIDTH[spy.args.freq]) == (2, 2, "M", features.shape[1])
    np.testing.assert_allclose(model.scaling["mean"], frame.iloc[:cut].mean())  # scaled with the training part only
    np.testing.assert_allclose(model.scaling["std"], frame.iloc[:cut].std(ddof=0))
    mean, std = model.scaling["mean"][0], model.scaling["std"][0]
    row = lambda scaled: torch.round(scaled * std + mean).long()  # the row of a value of the series "step"
    starts, targets = {True: [], False: []}, iter(targets)
    for training, x, x_mark, y_mark in spy.calls:
        first = row(x[:, 0, 0])
        starts[training] += first.tolist()
        assert (row(x[:, :, 0]) == first[:, None] + torch.arange(48)).all()
        torch.testing.assert_close(x_mark, features[first[:, None] + torch.arange(48)])
        torch.testing.assert_close(y_mark, features[first[:, None] + torch.arange(48 - label_len, 48 + PRED)])
        if training:  # the loss compares with the PRED rows that follow the window
            assert (row(next(targets)[:, :, 0]) == first[:, None] + torch.arange(48, 48 + PRED)).all()
    assert sorted(starts[True]) == list(range(cut - 48 - PRED + 1))  # every training window once, no target held back
    assert set(starts[False]) == set(range(cut - 48, rows - 48 - PRED + 1))  # every held-back target, inputs reaching back

    spy.calls.clear()
    newer = frame.assign(other=frame["other"] - 7).iloc[:-5]  # predict reads the frame it is given, not the fitted one
    future = model.predict(newer)
    (training, x, x_mark, y_mark), = spy.calls
    after = pd.date_range(newer.index[-1], periods=PRED + 1, freq=freq)[1:]  # the true next dates
    assert not training and future.index.equals(after) and after[0] == index[-5]
    assert (row(x[0, :, 0]) == torch.arange(rows - 5 - 48, rows - 5)).all()
    np.testing.assert_allclose(x[0, :, 1], (newer["other"].iloc[-48:] - model.scaling["mean"][1]) / model.scaling["std"][1], rtol=1e-5)
    np.testing.assert_allclose(x_mark[0], time_features(newer.index[-48:], freq=freq).T, atol=1e-6)
    expected = time_features(newer.index[len(newer) - label_len:].append(after), freq=freq).T
    np.testing.assert_allclose(y_mark[0], expected.reshape(label_len + PRED, -1), atol=1e-6)


def test_a_frequency_without_calendar_features_passes_none(monkeypatch):
    index = pd.date_range("2020-01-01", periods=200, freq="YS")  # years: the library has no features for them
    model, spy, _ = spied(monkeypatch, pd.DataFrame({"a": np.arange(200.0), "b": np.ones(200)}, index=index))
    assert all(x_mark is None and y_mark is None for _, _, x_mark, y_mark in spy.calls)
    assert model.predict().index.equals(pd.date_range(index[-1], periods=PRED + 1, freq="YS")[1:])


def test_one_training_window_and_one_held_back_are_enough(monkeypatch):
    frame = pd.DataFrame({"step": np.arange(96.0), "other": np.ones(96)})  # 48 + 24 rows to train on, 24 held back
    model, spy, _ = spied(monkeypatch, frame, validation=0.25)
    row = lambda scaled: round(float(scaled * model.scaling["std"][0] + model.scaling["mean"][0]))
    assert sorted({(training, row(x[0, 0, 0])) for training, x, _, _ in spy.calls}) == [(False, 24), (True, 0)]
    with pytest.raises(ValueError, match="rows"):
        Forecaster("DLinear", pred_len=PRED, seq_len=48, verbose=False).fit(frame.iloc[:95], validation=0.25)


@pytest.mark.parametrize("windows", [1, 4])
@pytest.mark.parametrize("rows, validation, cut", [(90, 0.3, 63), (90, 0.300000001, 62), (110, 0.3, 77), (100, 0.1, 90), (100, 0.42, 58), (97, 0.3, 67),
                                                   (2170, np.float32(0.5), 1085), (100, np.float32(0.33), 67), (100, np.float64(0.33), 67)])
def test_the_split_is_that_of_the_share_not_of_its_rounding(monkeypatch, rows, validation, cut, windows):
    frame = pd.DataFrame({"step": np.arange(float(rows))})  # 90 * (1 - 0.3) is 62.99999999999999 in floating point; 97: 67.9 is cut
    spies, seq_len = [], cut - 10 - windows + 1  # exactly enough rows for so many training windows
    monkeypatch.setattr("tslib.forecaster.build_model", lambda name, **given: spies.append(Spy(**given)) or spies[-1])
    model = Forecaster("DLinear", seq_len=seq_len, pred_len=10, label_len=8, train_epochs=1, verbose=False).fit(frame, validation)
    starts = {mode: sorted(round(float(first * model.scaling["std"][0] + model.scaling["mean"][0]))
                           for training, x, _, _ in spies[0].calls if training is mode for first in x[:, 0, 0]) for mode in (True, False)}
    assert starts[True] == list(range(windows)) and starts[False] == list(range(cut - seq_len, rows - seq_len - 9))
    assert model.scaling["mean"][0] == (cut - 1) / 2
    with pytest.raises(ValueError, match=f"gets {cut},"):
        Forecaster("DLinear", seq_len=cut - 9, pred_len=10, verbose=False).fit(frame, validation)


def test_validation_error_is_the_error_on_the_held_back_steps_relative_to_repeating_the_last_value():
    frame, _ = signal(1500)  # 277 held-back windows: more than one batch of them
    torch.manual_seed(0)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    scaled = (frame - model.scaling["mean"]) / model.scaling["std"]
    errors = naive = 0
    for end in range(1200, 1500 - PRED + 1):  # every forecast whose 24 steps lie in the held-back fifth
        truth = scaled.iloc[end:end + PRED]
        errors += (model.predict(frame.iloc[:end]) - frame.iloc[end:end + PRED]).abs().sum() / model.scaling["std"]
        naive += (truth - scaled.iloc[end - 1]).abs().sum()
    pd.testing.assert_series_equal(model.validation_error, errors / naive, rtol=1e-4)  # one number per series


def test_validation_error_tells_a_series_that_cannot_be_forecast_from_one_that_can():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"wave": 500 + 100 * np.sin(np.arange(1000) * 2 * np.pi / 24) + rng.normal(size=1000),
                          "walk": 40 + rng.normal(size=1000).cumsum()}, index=pd.date_range("2024-01-01", periods=1000, freq="h"))
    torch.manual_seed(0)
    error = Forecaster("DLinear", pred_len=PRED, verbose=False).fit(frame).validation_error
    assert error["wave"] < 0.3 and error["walk"] > 0.8  # nothing beats the last value of a random walk by much


def test_fit_says_what_it_trains_and_how_long_an_epoch_takes(capsys, monkeypatch):
    clock = iter(range(0, 10 ** 6, 2))  # two seconds pass between two looks at the clock
    monkeypatch.setattr("tslib.forecaster.perf_counter", lambda: next(clock))
    Forecaster("DLinear", pred_len=PRED, train_epochs=1).fit(signal(400)[0])
    first, second, third = capsys.readouterr().out.splitlines()[:3]
    assert first.startswith("training DLinear") and "201 windows" in first and third.startswith("epoch 1")  # 320 - 120 + 1
    assert second == "about 4.2 s per epoch"  # 2 s for the first 96 of 201 windows

    monkeypatch.setattr("tslib.forecaster.SLOW", 4)
    Forecaster("DLinear", pred_len=PRED, train_epochs=1).fit(signal(400)[0])
    assert re.fullmatch("about 4.2 s per epoch: .*d_model.*", capsys.readouterr().out.splitlines()[1])  # a long one: the way out


@pytest.mark.parametrize("batch_size", [200, 199, 100, 500])  # batches of [200, 1], [199, 2], [100, 100, 1], [201] windows
def test_the_estimate_comes_for_any_split_into_batches(capsys, monkeypatch, batch_size):
    clock = iter(range(0, 10 ** 6, 2))
    monkeypatch.setattr("tslib.forecaster.perf_counter", lambda: next(clock))
    Forecaster("DLinear", pred_len=PRED, train_epochs=1, batch_size=batch_size).fit(signal(400)[0])
    assert capsys.readouterr().out.splitlines()[1] == "about 2.0 s per epoch"  # 2 s for (nearly) all windows


def test_batches_of_one_window_train_when_they_are_asked_for(monkeypatch):
    frame = pd.DataFrame({"step": np.arange(120.0), "other": np.ones(120)})
    _, spy, _ = spied(monkeypatch, frame, batch_size=1)
    assert sum(training for training, *_ in spy.calls) == 96 - 48 - PRED + 1  # every training window, one by one


def test_an_estimate_reads_in_the_unit_of_its_size():
    hint = estimate(60).split(": ")[1]
    assert "d_model" in hint and [estimate(seconds) for seconds in (0.004, 0.26, 45, 61, 600)] == [
        "about 0.1 s per epoch", "about 0.3 s per epoch", "about 45 s per epoch", f"about 61 s per epoch: {hint}",
        f"about 10 min per epoch: {hint}"]


def test_training_is_adam_at_the_given_constant_rate(monkeypatch):
    made, adam = [], torch.optim.Adam
    monkeypatch.setattr(torch.optim, "Adam", lambda *given, **named: made.append(adam(*given, **named)) or made[-1])
    Forecaster("DLinear", pred_len=PRED, train_epochs=3, learning_rate=0.004, verbose=False).fit(signal(300)[0])
    assert len(made) == 1 and [group["lr"] for group in made[0].param_groups] == [0.004]


def test_one_series_may_come_as_a_pandas_series():
    frame, _ = signal(300)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame["load"])
    assert model.predict().shape == (PRED, 1) and model.predict(frame["load"]).equals(model.predict(frame[["load"]]))
    with pytest.raises(TypeError, match="DataFrame"):
        model.fit(frame.to_numpy())


@pytest.mark.parametrize("freq", ["MS", "QS"])
def test_months_and_quarters_stamped_at_their_start_get_the_month_of_the_year(monkeypatch, freq):
    index = pd.date_range("2000-01-01", periods=200, freq=freq)
    model, spy, _ = spied(monkeypatch, pd.DataFrame({"step": np.arange(200.0)}, index=index))
    _, x, x_mark, _ = spy.calls[0]
    rows = np.round(x[:, :, 0].numpy() * model.scaling["std"][0] + model.scaling["mean"][0]).astype(int)
    np.testing.assert_allclose(x_mark[:, :, 0], (index.month.to_numpy()[rows] - 1) / 11 - 0.5, atol=1e-6)
    assert spy.args.freq == "m" and x_mark.shape[-1] == 1


def test_a_saved_forecaster_forecasts_the_same_and_its_folder_reads_as_a_run(tmp_path):
    frame, _ = signal(400)
    given = dict(train_epochs=1, learning_rate=0.002, batch_size=16, patience=7)
    model = Forecaster("iTransformer", pred_len=PRED, verbose=False, **given, **SMALL).fit(frame)
    future = model.predict()
    model.save(tmp_path / "saved")
    loaded = Forecaster.load(tmp_path / "saved")
    pd.testing.assert_frame_equal(loaded.predict(frame), future)
    assert {name: getattr(loaded, name) for name in given} == given and loaded.settings == SMALL  # a second fit trains the same way
    pd.testing.assert_series_equal(loaded.validation_error, model.validation_error)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Forecaster.load(tmp_path / "saved")
    assert not [warning for warning in caught if "weights_only" in str(warning.message)]
    with pytest.raises(ValueError, match="frame"):
        loaded.predict()  # the data is not saved

    raw = tslib.load_model(tmp_path / "saved")  # as the page "Save and load" uses a run's folder
    assert {name: getattr(raw.args, name) for name in given} == given  # the arguments say how it was trained
    marks = torch.tensor(time_features(frame.index[-SEQ:].append(future.index), freq="h").T, dtype=torch.float32)[None]
    window = torch.tensor(frame.to_numpy()[-SEQ:], dtype=torch.float32)
    mean, std = raw.scaling["mean"], raw.scaling["std"]
    with torch.no_grad():
        scaled = forecast(raw, ((window - mean) / std)[None], marks[:, :SEQ], marks[:, SEQ - raw.args.label_len:])[0]
    np.testing.assert_allclose(scaled * std + mean, future.to_numpy(), rtol=1e-4)


def test_load_sends_the_folder_of_a_run_to_load_model_before_it_builds_anything(tmp_path):
    (tmp_path / "checkpoint.pth").touch()
    (tmp_path / "config.json").write_text('{"args": {"model": "a model that cannot be built"}, "scaling": null}')
    with pytest.raises(ValueError, match="load_model"):
        Forecaster.load(tmp_path)
    with pytest.raises(FileNotFoundError, match="checkpoint.pth"):
        Forecaster.load(tmp_path / "nothing")


def test_series_named_by_tuples_come_back_from_a_saved_forecaster(tmp_path):
    frame, _ = signal(300)
    frame.columns = pd.MultiIndex.from_tuples([("north", "load"), ("north", "price")])
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    model.save(tmp_path)
    pd.testing.assert_frame_equal(Forecaster.load(tmp_path).predict(frame), model.predict())


LABELS = {  # labels of every kind a frame's columns can have, next to a plain one
    "date": dt.date(2024, 1, 1), "datetime": dt.datetime(2024, 1, 1, 12, 30),
    "utc": dt.datetime(2024, 1, 1, 12, 30, tzinfo=dt.timezone.utc), "zoneinfo": pd.Timestamp("2024-10-27 01:30Z").tz_convert(ZoneInfo("Europe/Berlin")), "time": dt.time(12, 30), "timedelta": dt.timedelta(days=1, seconds=2),
    "Timestamp": pd.Timestamp("2024-01-01 00:00:00.000000001"), "zone": pd.Timestamp("2024-07-01", tz="Europe/Berlin"),
    "Timedelta": pd.Timedelta("1D 00:00:00.000000001"), "Period": pd.Period("2024-03", "M"), "week": pd.Period("2024-01-03", "W"),
    "Interval": pd.Interval(0, 5, closed="left"), "dates": pd.Interval(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01")),
    "tuple": ("north", dt.date(2024, 1, 1)), "nested": ("north", ("a", 1)), "int": 7, "float": 0.5, "none": None, "bool": True,
    "numpy": np.int64(3), "text": "2024-01-01"}


@pytest.mark.parametrize("label", LABELS.values(), ids=LABELS)
def test_a_column_label_comes_back_from_a_saved_forecaster_with_its_type(tmp_path, label):
    columns = pd.Index([label, "load"], dtype=object, tupleize_cols=False)
    frame = pd.DataFrame(signal(300)[0].to_numpy(), columns=columns)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    model.save(tmp_path)
    loaded = Forecaster.load(tmp_path)
    pd.testing.assert_frame_equal(loaded.predict(frame), model.predict())
    back = loaded.columns[0]
    assert back == label and type(back) is (int if isinstance(label, np.integer) else type(label))
    assert str(getattr(back, "tzinfo", None)) == str(getattr(label, "tzinfo", None))
    assert loaded.validation_error.index[0] == label


@pytest.mark.parametrize("columns", [
    pd.date_range("2024-01-01", periods=2), pd.date_range("2024-01-01", periods=2, tz="Europe/Berlin"),
    pd.interval_range(0, 10, periods=2), pd.period_range("2024-01", periods=2, freq="M"), pd.timedelta_range("1D", periods=2)], ids=lambda columns: type(columns).__name__)
def test_a_frame_with_an_index_of_dates_or_intervals_as_columns_goes_through_save_and_load(tmp_path, columns):  # after a pivot, a cut
    frame = signal(300)[0].set_axis(columns, axis=1)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    model.save(tmp_path)
    pd.testing.assert_frame_equal(Forecaster.load(tmp_path).predict(frame), model.predict())


LOST = {  # labels that would come back as something else, or not at all
    "frozenset": frozenset("ab"), "datetime64": np.datetime64("2024-01-01", "ns"), "day": np.datetime64("2024-01-01"),
    "timedelta64": np.timedelta64(1, "ns"), "dateutil": pd.Timestamp("2024-01-01", tz="dateutil/Etc/GMT-1"),
    "fold": dt.datetime(2024, 10, 27, 2, 30, tzinfo=ZoneInfo("Europe/Berlin"), fold=1),
    "zone": dt.datetime(2024, 7, 1, tzinfo=ZoneInfo("Europe/Berlin")), "bytes": np.bytes_(b"a"), "nested": ("north", np.datetime64("2024-01-01", "ns"))}


@pytest.mark.parametrize("label", LOST.values(), ids=LOST)
def test_a_label_that_cannot_be_written_is_refused_before_anything_is(tmp_path, label):
    frame = signal(300)[0].set_axis(pd.Index([label, "load"], dtype=object, tupleize_cols=False), axis=1)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    with pytest.raises(TypeError, match="column label.*rename"):
        model.save(tmp_path / "saved")
    assert not (tmp_path / "saved").exists()


def test_a_label_that_would_come_back_as_another_is_refused(tmp_path, monkeypatch):
    write, _ = LABELS_AS_WRITTEN["date"]
    monkeypatch.setitem(LABELS_AS_WRITTEN, "date", (write, lambda text: dt.date(1970, 1, 1)))  # a reader with a bug
    frame = signal(300)[0].set_axis(pd.Index([dt.date(2024, 1, 1), "load"], dtype=object), axis=1)
    with pytest.raises(TypeError, match="column label.*rename"):
        Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame).save(tmp_path / "saved")


def test_a_forecaster_saved_before_labels_kept_their_type_still_loads(tmp_path):
    frame = signal(300)[0].set_axis(pd.MultiIndex.from_tuples([("north", 1), ("north", 2)]), axis=1)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    model.save(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["forecaster"]["columns"] = [["north", 1], ["north", 2]]  # a tuple was a list, everything else as JSON has it
    (tmp_path / "config.json").write_text(json.dumps(config))
    pd.testing.assert_frame_equal(Forecaster.load(tmp_path).predict(frame), model.predict())
    config["forecaster"]["columns"] = ["load", None]
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert Forecaster.load(tmp_path).columns == ["load", None]


def test_a_second_fit_starts_anew_and_a_refused_one_leaves_nothing_half_fitted():
    hourly, _ = signal(300)
    counted = pd.DataFrame({"only": np.sin(np.arange(250) / 5)})

    def fitted(model):
        torch.manual_seed(1)
        return model.fit(counted).predict()

    again = Forecaster("DLinear", pred_len=PRED, train_epochs=2, verbose=False).fit(hourly)
    pd.testing.assert_frame_equal(fitted(again), fitted(Forecaster("DLinear", pred_len=PRED, train_epochs=2, verbose=False)))
    with pytest.raises(ValueError, match="rows"):
        again.fit(hourly.iloc[:50])
    with pytest.raises(ValueError, match="fit"):
        again.predict(counted)  # not the old model under new names


def test_predict_and_save_need_a_fit(tmp_path):
    model = Forecaster("DLinear", pred_len=PRED, verbose=False)
    for call in (model.predict, lambda: model.predict(signal(300)[0]), lambda: model.save(tmp_path)):
        with pytest.raises(ValueError, match="fit"):
            call()


@pytest.mark.parametrize("name", ["pred_len", "seq_len", "train_epochs", "batch_size", "patience"])
@pytest.mark.parametrize("value", [0, 2.5])
def test_counts_that_are_no_whole_number_from_one_are_refused(name, value):
    with pytest.raises(ValueError, match=name):
        Forecaster("DLinear", **{"pred_len": PRED, name: value})


def test_training_that_gives_no_finite_error_says_so():
    model = Forecaster("DLinear", pred_len=PRED, learning_rate=1e30, verbose=False)
    with pytest.raises(FloatingPointError, match="learning_rate"):
        model.fit(signal(300)[0])
    with pytest.raises(ValueError, match="fit"):
        model.predict()


def test_a_fit_that_breaks_while_training_leaves_no_model(monkeypatch):
    frame, _ = signal(300)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    monkeypatch.setattr(torch.optim, "Adam", lambda *given, **named: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        model.fit(frame)
    with pytest.raises(ValueError, match="fit"):
        model.predict(frame)  # not the untrained model of the fit that broke


def test_a_last_batch_of_one_window_does_not_break_a_model_with_batch_statistics():
    frame = pd.DataFrame({"a": np.sin(np.arange(75) / 3)})  # 33 training windows in batches of 32
    future = Forecaster("Pyraformer", pred_len=4, seq_len=24, train_epochs=1, verbose=False, **SMALL).fit(frame).predict()
    assert future.shape == (4, 1) and np.isfinite(future.to_numpy()).all()


def test_a_series_that_stands_still_in_the_held_back_part_has_no_validation_error(tmp_path):
    frame, _ = signal(300)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame.assign(flat=3.0))
    assert np.isnan(model.validation_error["flat"]) and model.validation_error[["load", "price"]].notna().all()
    model.save(tmp_path)
    assert "Infinity" not in (text := (tmp_path / "config.json").read_text()) and "NaN" not in text  # a file any parser reads
    pd.testing.assert_series_equal(Forecaster.load(tmp_path).validation_error, model.validation_error)


def test_dates_are_continued_in_the_time_zone_of_the_fit():
    index = pd.date_range("2024-01-01", periods=300, freq="h", tz="Europe/Berlin")
    frame = pd.DataFrame({"a": np.sin(np.arange(300) / 3)}, index=index)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    for other in (frame.tz_convert("UTC"), frame.tz_localize(None)):  # the calendar features would be those of another clock
        with pytest.raises(ValueError, match="Europe/Berlin"):
            model.predict(other)
    assert str(model.predict().index.tz) == "Europe/Berlin"


def test_dates_that_cannot_be_continued_in_their_inferred_step_are_refused():
    days = pd.bdate_range("2024-01-01", periods=40)
    hours = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in days for hour in range(8, 16)])  # an 8 to 16 working day
    with pytest.raises(ValueError, match="reset_index"):
        Forecaster("DLinear", pred_len=4, seq_len=24, train_epochs=1, verbose=False).fit(pd.DataFrame({"a": np.arange(320.0)}, index=hours))
    berlin = pd.date_range("2025-01-01", periods=200, freq="24h", tz="UTC").tz_convert("Europe/Berlin")  # over the clock change
    berlin = pd.DatetimeIndex(list(berlin))  # as read from a file: it does not say that it counts hours
    with pytest.raises(ValueError, match="tz_convert"):
        Forecaster("DLinear", pred_len=4, seq_len=24, train_epochs=1, verbose=False).fit(pd.DataFrame({"a": np.arange(200.0)}, index=berlin))


def test_a_step_that_only_the_index_can_name_is_continued():
    halves = pd.date_range("2024-01-01", periods=100, freq="SME")  # the middle and the end of every month
    berlin = pd.date_range("2025-01-01", periods=200, freq="24h", tz="UTC").tz_convert("Europe/Berlin")  # over the clock change
    for index in (halves, berlin):
        frame = pd.DataFrame({"a": np.sin(np.arange(len(index)) / 3)}, index=index)
        model = Forecaster("DLinear", pred_len=3, seq_len=24, train_epochs=1, verbose=False).fit(frame.iloc[:-3])
        assert list(model.predict().index) == list(index[-3:])


def small(index, seq_len=4, pred_len=1, name="DLinear", **settings):
    frame = pd.DataFrame({"a": np.sin(np.arange(len(index)))}, index=index)
    return Forecaster(name, seq_len=seq_len, pred_len=pred_len, train_epochs=1, verbose=False, **settings).fit(frame), frame


@pytest.mark.parametrize("start, freq, rows", [("2024-03-01", "3B", 7), ("2024-01-01", "6B", 8), ("2024-01-01", "8B", 8)])
def test_steps_of_several_business_days_are_not_read_as_calendar_days(start, freq, rows):
    index = pd.date_range(start, periods=rows, freq=freq)
    for length in range(3, rows):  # without the frequency they are too few to tell, or pandas names none
        with pytest.raises(ValueError, match=f"steps of {freq}|asfreq|regular"):
            small(pd.DatetimeIndex(list(index[:length])), seq_len=1)


@pytest.mark.parametrize("zone", [None, "UTC", "Europe/Berlin"])
def test_an_offset_of_one_hour_is_the_hourly_frequency(zone):
    index = pd.date_range("2024-01-01", periods=31, freq=pd.DateOffset(hours=1), tz=zone)
    assert small(index[:30])[0].predict().index[0] == index[30]


@pytest.mark.parametrize("freq, hour", [("D", 12), ("24h", 13)])  # the clocks go forward in the night to March 31
def test_days_and_24_hours_part_at_a_clock_change_after_the_fit(tmp_path, freq, hour):
    index = pd.date_range("2024-03-22 12:00", periods=10, freq=freq, tz="Europe/Berlin")
    model, frame = small(index[:9])
    model.save(tmp_path)
    for future in (model.predict(), model.predict(frame), Forecaster.load(tmp_path).predict(frame)):
        assert list(future.index) == [index[9]] and index[9] == pd.Timestamp(f"2024-03-31 {hour}:00", tz="Europe/Berlin")


@pytest.mark.parametrize("carries", [True, False])
@pytest.mark.parametrize("start", ["1700-01-01", "1900-01-01", "1950-01-01", "1965-01-01"])
def test_dates_of_any_century_continue(tmp_path, start, carries):
    index = pd.date_range(start, periods=31, freq="D")
    model, frame = small(index[:30] if carries else pd.DatetimeIndex(list(index[:30])))
    model.save(tmp_path)
    for future in (model.predict(), Forecaster.load(tmp_path).predict(frame)):
        assert list(future.index) == [index[30]]


@pytest.mark.parametrize("freq", ["D", "24h"])
@pytest.mark.parametrize("start", ["2024-01-01 02:30", "2024-02-25 02:30", "2024-07-01 02:30"])  # 02:30 is missing on March 31 and there twice on October 27
def test_a_clock_change_after_the_forecast_does_not_matter(start, freq):
    index = pd.date_range(start, periods=11, freq=freq, tz="Europe/Berlin")
    model, frame = small(index[:10])
    assert list(model.predict().index) == list(model.predict(frame).index) == [index[10]]


@pytest.mark.parametrize("freq", [
    *[pd.offsets.CustomBusinessDay(holidays=[day]) for day in ("2023-12-25", "2024-01-08", "2025-03-03", "2050-01-03")],  # past, in the frame, later
    pd.offsets.CustomBusinessHour(holidays=["2027-01-04"]), pd.offsets.CustomBusinessMonthBegin(holidays=["2050-01-03"]),
    pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar()), pd.offsets.CustomBusinessDay(weekmask="Sun Mon Tue Wed Thu"),
    pd.offsets.CustomBusinessDay(calendar=np.busdaycalendar(weekmask="1111001"))], ids=lambda freq: f"{freq.freqstr}")
@pytest.mark.parametrize("rows", [5, 30])
def test_a_calendar_of_its_own_is_refused_instead_of_replaced(rows, freq):  # its name is the plain calendar's
    with pytest.raises(ValueError, match="holidays.*reset_index"):
        small(pd.date_range("2024-01-01 09:00", periods=rows, freq=freq), seq_len=2)


def test_a_frequency_whose_name_says_too_little_continues_as_its_dates_do_or_is_refused():
    for plain, after in (("C", "2024-02-12"), ("cbh", "2024-01-04 15:00")):  # the calendar without holidays is that of business days
        assert small(pd.date_range("2024-01-01", periods=30, freq=plain))[0].predict().index[0] == pd.Timestamp(after)
    months = pd.date_range("2024-01-01", periods=30, freq=pd.DateOffset(months=1))  # pandas writes its name but does not read it
    assert small(months)[0].predict().index[0] == pd.Timestamp("2026-07-01")
    shift = pd.offsets.BusinessHour(start="08:00", end="16:00")  # named "bh": 9 to 17
    for own in (shift, pd.DateOffset(months=1, days=1)):
        with pytest.raises(ValueError, match="no name of a frequency.*reset_index"):
            small(pd.date_range("2024-01-01 08:00", periods=40, freq=own))
    berlin = pd.date_range("2025-01-01", periods=200, freq="D", tz="UTC").tz_convert("Europe/Berlin")
    assert berlin.freq == "D"  # pandas keeps the name, but in summer these are no days of Berlin
    with pytest.raises(ValueError, match="tz_convert"):
        small(berlin)
    with pytest.raises(ValueError, match="tz_convert"):  # one of the days it names has no such time
        small(pd.date_range("2025-01-01 01:30", periods=200, freq="D", tz="UTC").tz_convert("Europe/Berlin"))
    decades = pd.date_range("1800-01-01", periods=12, freq="10YS")  # names itself; 40 steps on there are no dates any more
    assert small(decades)[0].predict().index[0] == pd.Timestamp("1920-01-01")


def test_a_count_is_checked_at_predict_too():
    frame, _ = signal(300, dates=False)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    with pytest.raises(ValueError, match="steps of 1"):
        model.predict(frame.set_axis(np.arange(300) * 10))


def test_a_series_that_is_constant_while_training_does_not_blow_up_when_it_moves_later():
    frame, truth = signal(500)
    torch.manual_seed(0)
    model = Forecaster("TSMixer", pred_len=PRED, train_epochs=3, verbose=False, **SMALL).fit(frame.assign(flat=230.4))
    assert model.scaling["std"][2] == 1  # as the loaders scale a constant series; 230.4 is not exact in binary
    moved = frame.assign(flat=np.where(np.arange(500) < 440, 230.4, 231.4))
    assert (model.predict(moved)["load"] - truth["load"]).abs().max() < 200  # load is near 1000


@pytest.mark.parametrize("step, last", [(10, 2990), (0.5, 149.5), (3600, 1701076400)])
def test_an_index_that_counts_is_continued_in_its_own_step(step, last):
    frame, _ = signal(300)
    frame.index = pd.Index(last - step * np.arange(299, -1, -1))
    future = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame).predict()
    np.testing.assert_allclose(future.index, last + step * np.arange(1, PRED + 1))


@pytest.mark.parametrize("freq, seq_len", [("B", 3), ("B", 5), ("h", 2), ("W", 3), ("ME", 4)])
def test_short_windows_of_dates_continue_from_every_end(freq, seq_len):
    index = pd.date_range("2024-01-01", periods=120, freq=freq)
    frame = pd.DataFrame({"a": np.sin(np.arange(120) / 3)}, index=index)
    model = Forecaster("DLinear", pred_len=2, seq_len=seq_len, train_epochs=1, verbose=False).fit(frame)
    for end in range(100, 120):
        assert model.predict(frame.iloc[:end]).index[0] == index[end], end


FREQUENCIES = ["D", "B", "h", "bh", "2D", "2B", "3h", "15min", "W", "4W-FRI", "WOM-3FRI", "MS", "BMS", "ME", "BME", "QS", "BQS", "QE", "BQE",
               "YS", "BYS", "YE", "BYE", "BQE-NOV", "BYE-JUN"]


def stretches(freq):
    """Short pieces of an index of this frequency, each with the dates that truly follow."""
    for start in pd.date_range("2024-01-01", periods=24, freq="37D"):  # any weekday, month and quarter
        dates = pd.date_range(start, periods=24, freq=freq)
        for rows in range(4, 13):
            yield dates[:rows], dates[rows:rows + 6]


@pytest.mark.parametrize("freq", FREQUENCIES)
def test_a_step_read_from_the_dates_is_right_or_refused(freq):
    read = 0
    for index, after in stretches(freq):
        try:
            step = step_of(pd.DatetimeIndex(list(index)))  # a list of dates carries no frequency
        except ValueError:
            continue
        read += 1
        assert list(following(index, step, len(after))) == list(after), (list(index), step)
    assert read > 24 or freq in ("2B", "WOM-3FRI")  # most pieces are long enough to tell


@pytest.mark.parametrize("freq", FREQUENCIES)
def test_a_step_the_index_carries_is_the_one_that_counts(freq):
    for index, after in stretches(freq):
        assert index.freq is not None
        assert list(following(index, step_of(index), len(after))) == list(after), list(index)


def test_five_business_days_are_not_followed_by_a_saturday():
    index = pd.bdate_range("2024-01-01", periods=5)  # Monday to Friday
    frame = pd.DataFrame({"a": [1.0, 2, 3, 2, 1]}, index=index)
    model = lambda: Forecaster("DLinear", seq_len=2, pred_len=1, train_epochs=1, verbose=False)
    assert model().fit(frame).predict().index[0] == pd.Timestamp("2024-01-08")
    days = model().fit(frame.set_axis(pd.date_range("2024-01-01", periods=5, freq="D")))
    assert days.predict().index[0] == pd.Timestamp("2024-01-06")

    unsaid = frame.set_axis(pd.DatetimeIndex(list(index)))  # as read from a file
    with pytest.raises(ValueError, match=r"business.*asfreq\('B'\).*asfreq\('D'\)"):
        model().fit(unsaid)
    assert model().fit(unsaid.asfreq("B")).predict().index[0] == pd.Timestamp("2024-01-08")  # the way out it names
    week = pd.DataFrame({"a": np.arange(7.0)}, index=pd.DatetimeIndex(list(pd.date_range("2024-01-01", periods=7))))
    assert model().fit(week).predict().index[0] == pd.Timestamp("2024-01-08")  # a weekend tells


def test_predict_heeds_the_frequency_of_its_frame_too():
    frame = pd.DataFrame({"a": np.sin(np.arange(60) / 3)}, index=pd.date_range("2024-01-01", periods=60, freq="D"))
    days = Forecaster("DLinear", seq_len=5, pred_len=1, train_epochs=1, verbose=False).fit(frame)
    business = pd.DataFrame({"a": np.arange(5.0)}, index=pd.bdate_range("2024-01-01", periods=5))
    with pytest.raises(ValueError, match="steps of D.*steps of B"):
        days.predict(business)
    assert days.predict(business.asfreq("D")).index[0] == pd.Timestamp("2024-01-06")
    assert days.predict(business.set_axis(pd.DatetimeIndex(list(business.index)))).index[0] == pd.Timestamp("2024-01-06")  # says nothing


@pytest.mark.parametrize("step", [None, "W-MON"])
def test_two_names_for_the_same_dates_are_no_contradiction(tmp_path, step):
    model, frame = small(pd.date_range("2024-01-01", periods=10, freq="5B"))  # every Monday
    if step:  # as Forecasters saved it before
        model.step = step
    model.save(tmp_path)
    for future in (model.predict(), model.predict(frame), Forecaster.load(tmp_path).predict(frame)):
        assert list(future.index) == [pd.Timestamp("2024-03-11")]


def test_a_frame_whose_dates_agree_but_go_on_differently_is_refused():
    model, _ = small(pd.date_range("2024-01-05", periods=30, freq="4W-FRI"), seq_len=3)
    third = pd.DataFrame({"a": np.arange(3.0)}, index=pd.date_range("2024-01-01", periods=3, freq="WOM-3FRI"))
    assert list(third.index) == list(pd.to_datetime(["2024-01-19", "2024-02-16", "2024-03-15"]))  # next: April 19, not April 12
    with pytest.raises(ValueError, match="steps of 4W-FRI.*steps of WOM-3FRI"):
        model.predict(third)
    days, _ = small(pd.date_range("2024-01-01 12:00", periods=30, freq="D", tz="Europe/Berlin"))
    hours = pd.DataFrame({"a": np.arange(9.0)}, index=pd.date_range("2024-03-22 12:00", periods=9, freq="24h", tz="Europe/Berlin"))
    with pytest.raises(ValueError, match="steps of D.*steps of 24h"):
        days.predict(hours)


def test_an_index_whose_frequency_has_another_name_keeps_its_calendar_features(monkeypatch):
    index = pd.date_range("2024-01-01", periods=200, freq="60min")  # one step, two names: hourly features either way
    model, spy, _ = spied(monkeypatch, pd.DataFrame({"a": np.arange(200.0)}, index=index))
    assert model.step == "h" and spy.args.freq == "h" and spy.calls[0][2].shape[-1] == WIDTH["h"]


@pytest.mark.parametrize("start, rows, freq, letter", [
    ("2023-11-01", 40, "24h", "d"), ("2023-11-01", 16, "168h", "w"),  # winter: pandas reads days and weeks from the dates
    ("2024-09-20", 60, "24h", "h")])  # over the clock change it reads 24h: hours
def test_steps_of_24_hours_keep_the_calendar_features_their_dates_were_read_with(tmp_path, start, rows, freq, letter):
    model, frame = small(pd.date_range(start, periods=rows, freq=freq, tz="Europe/Berlin"), name="iTransformer", **SMALL)
    assert model.step == freq and model.model.args.freq == letter
    model.save(tmp_path)
    pd.testing.assert_frame_equal(Forecaster.load(tmp_path).predict(frame), model.predict())
    config = json.loads((tmp_path / "config.json").read_text())
    config["forecaster"]["step"] = {"d": "D", "w": "W-WED", "h": "24h"}[letter]  # as it was saved before: one name for both
    del config["forecaster"]["calendar"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    np.testing.assert_array_equal(Forecaster.load(tmp_path).predict(frame), model.predict())


def test_days_counted_in_another_time_zone_continue():
    index = pd.date_range("2024-03-01", periods=300, freq="24h", tz="UTC").tz_convert("Europe/Berlin")  # crosses a clock change
    frame = pd.DataFrame({"a": np.sin(np.arange(300) / 3)}, index=index)
    future = Forecaster("DLinear", pred_len=3, seq_len=24, train_epochs=1, verbose=False).fit(frame).predict()
    assert list(future.index) == [index[-1] + pd.Timedelta(hours=24 * day) for day in (1, 2, 3)]


def test_training_stops_after_patience_worse_epochs_and_keeps_the_weights_of_the_best(capsys):
    frame, _ = signal(400)

    def run(epochs):
        torch.manual_seed(0)
        future = Forecaster("DLinear", pred_len=PRED, train_epochs=epochs, learning_rate=0.3, patience=2).fit(frame).predict()
        return future, [float(line.split()[-1]) for line in capsys.readouterr().out.splitlines() if line.startswith("epoch")]

    late, losses = run(30)
    best = int(np.argmin(losses)) + 1
    assert best == len(losses) - 2 < 28, losses  # two worse epochs after the best, then the end
    pd.testing.assert_frame_equal(run(best)[0], late)  # not the weights of the last epoch


FORECASTERS = [name for name in list_models("long_term_forecast") if not registry.MODELS[name].needs]


@pytest.mark.parametrize("dates", [True, False])
@pytest.mark.parametrize("name", FORECASTERS)
def test_every_forecasting_model_fits_and_predicts_or_is_refused_with_the_reason(name, dates):
    frame, _ = signal(260, dates)
    frame = frame if dates else frame[["load"]]  # three kinds of input in two runs: dates or none, two series or one
    if name in REFUSED:
        with pytest.raises(ValueError, match=name):
            Forecaster(name, pred_len=PRED)
        return
    future = Forecaster(name, pred_len=PRED, train_epochs=1, verbose=False, **SMALL).fit(frame).predict()
    assert future.shape == (PRED, frame.shape[1]) and np.isfinite(future.to_numpy()).all()


def test_the_models_of_the_test_above_are_the_forecasting_models():
    assert len(FORECASTERS) >= 30 and {"DLinear", "iTransformer", "PatchTST", "TimesNet", "TimeMixer"} <= set(FORECASTERS)


@pytest.mark.parametrize("spoil, words", [
    (lambda frame: frame.iloc[:100], "rows"),
    (lambda frame: frame.assign(load=frame["load"].mask(frame.index == frame.index[5])), "missing"),
    (lambda frame: frame.reset_index(), "set_index"),  # the dates as a column
    (lambda frame: frame.set_index(frame.index.astype(str)), "to_datetime"),
    (lambda frame: frame.drop(frame.index[50]), f"{pd.Timestamp('2024-01-03 03:00')}.*asfreq"),  # a gap: the stamp after it
    (lambda frame: frame.iloc[::-1], "sort_index"),
    (lambda frame: pd.concat([frame.assign(shop=shop) for shop in (1, 2, 3)]).sort_index(), "pivot"),  # a row per date and shop
    (lambda frame: frame.assign(load=frame["load"].mask(frame.index < frame.index[5])), "dropna"),  # a series that starts later
    (lambda frame: frame.assign(load=frame["load"].mask(frame.index == frame.index[5], np.inf)), "infinite"),
    (lambda frame: frame.astype(complex), "real numbers"),
    (lambda frame: frame.set_axis(["load", "load"], axis=1), "repeat"),
    (lambda frame: frame.set_axis(frame.index.to_period()), "to_timestamp"),
    (lambda frame: frame.reset_index(drop=True).drop(50), "equal steps.*reset_index"),  # a count with a gap
    (lambda frame: frame.reset_index(drop=True).iloc[::-1], "equal steps.*reset_index"),  # a count that runs backwards
    (lambda frame: frame.set_axis(np.arange(400, 0, -1, dtype="uint64")), "equal steps.*reset_index"),
    (lambda frame: frame.reset_index(drop=True).iloc[:1], "rows"),
    (lambda frame: frame.set_axis(pd.MultiIndex.from_product([["a"], frame.index])), "to_datetime"),
    (lambda frame: pd.concat([frame, frame.iloc[-1:]]), "sort_index"),  # a repeated stamp
])
def test_a_frame_that_cannot_be_used_says_why(spoil, words):
    frame, _ = signal(400)
    with pytest.raises(ValueError, match=words):
        Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(spoil(frame))


def test_a_series_that_never_changes_does_not_spoil_the_others():
    frame, _ = signal(400)
    torch.manual_seed(0)
    future = Forecaster("DLinear", pred_len=PRED, train_epochs=3, verbose=False).fit(frame.assign(flat=3.0)).predict()
    assert np.isfinite(future.to_numpy()).all() and (future["flat"] - 3).abs().max() < 1


def test_a_held_back_part_shorter_than_the_horizon_is_refused():
    with pytest.raises(ValueError, match="held-back part needs 24 and gets 10"):
        Forecaster("DLinear", pred_len=PRED, seq_len=48, verbose=False).fit(signal(100)[0], validation=0.1)


@pytest.mark.parametrize("share", [0, 1, -0.1])
def test_the_held_back_share_lies_between_0_and_1(share):
    with pytest.raises(ValueError, match="validation"):
        Forecaster("DLinear", pred_len=PRED, verbose=False).fit(signal(400)[0], validation=share)


@pytest.mark.parametrize("setting", sorted(FRAME_DECIDES | RUNNER) + ["no_such"])
def test_arguments_the_frame_decides_or_that_belong_to_a_run_are_refused(setting):
    with pytest.raises(TypeError, match=setting):
        Forecaster("DLinear", pred_len=PRED, **{setting: 1})


def test_the_refused_arguments_are_arguments_of_run_py_and_leave_the_models_theirs():
    parser = set(vars(default_args()))
    run = "use_gpu gpu augmentation_ratio inverse target model lradj pct_start seed data seasonal_patterns root_path use_amp num_workers itr loss"
    assert FRAME_DECIDES | RUNNER <= parser and set(run.split() + ["is_training", "checkpoints", "des", "devices"]) <= RUNNER
    assert {"d_model", "e_layers", "label_len", "dropout", "top_k", "patch_len", "moving_avg"}.isdisjoint(FRAME_DECIDES | RUNNER)


def test_a_forecaster_takes_no_argument_that_nothing_reads():
    code = "".join(path.read_text() for folder in ("models", "layers") for path in (Path(tslib.__file__).parent / folder).glob("*.py"))
    own = {"train_epochs", "batch_size", "patience", "learning_rate", "seq_len", "pred_len"}  # parameters of the class
    unread = {action.dest for action in build_parser()._actions
              if action.dest not in FRAME_DECIDES | RUNNER | own | {"help"} and "not read by any model" not in action.help
              and not re.search(rf"\b(configs?|args)(\.|, '){action.dest}\b", code)}
    assert not unread


def test_a_model_without_forecasting_is_refused():
    with pytest.raises(ValueError, match="long_term_forecast"):
        Forecaster("KANAD", pred_len=PRED)


def test_predict_says_what_is_wrong_with_its_frame():
    frame, _ = signal(400)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    daily = frame.set_axis(pd.date_range("2024-01-01", periods=400, freq="D"))
    for spoiled, words in [(frame.rename(columns={"price": "cost"}), "price"), (frame.iloc[-50:], "rows"),
                           (daily, "steps of h"), (frame.reset_index(drop=True), "steps of h"), (frame.drop(frame.index[-5]), "steps of h"),
                           (frame.set_axis(frame.index[:-10].append(frame.index[-10:-9] + pd.Timedelta("30min")).append(frame.index[-9:])),
                            "steps of h")]:  # one stamp inside the newest rows is off; first and last are right
        with pytest.raises(ValueError, match=words):
            model.predict(spoiled)


def test_two_fits_from_the_same_seed_are_the_same():
    frame, _ = signal(300)

    def run():
        torch.manual_seed(3)
        return Forecaster("iTransformer", pred_len=PRED, train_epochs=2, verbose=False, **SMALL).fit(frame).predict()

    first = run()
    assert first.shape == (PRED, 2)
    pd.testing.assert_frame_equal(run(), first)


@pytest.mark.parametrize("name", [name for name in FORECASTERS if name not in REFUSED])
def test_a_forecast_keeps_nothing_in_the_model_that_another_one_could_change(name):
    # Threads that share a Forecaster switch at any point. Here a whole second forecast runs wherever the first enters a layer
    frame = signal(160)[0]
    other = frame + 1000  # a forecast that takes the statistics of the other frame is far off
    model = Forecaster(name, pred_len=PRED, train_epochs=1, verbose=False, **{**SMALL, "e_layers": 1}).fit(frame)

    def predict(frame):
        torch.manual_seed(0)  # Informer and Reformer draw numbers in every forecast
        return model.predict(frame)
    alone, other_alone = predict(frame), predict(other)
    assert (other_alone - alone).abs().max().max() > 0.01, "precondition: the two forecasts differ"
    inside, meanwhile = [], []

    def enter(*_):
        if not inside:
            inside.append(True)
            with torch.random.fork_rng():
                meanwhile.append(predict(other))
            inside.clear()
    for layer in model.model.modules():
        layer.register_forward_pre_hook(enter)
    pd.testing.assert_frame_equal(predict(frame), alone, check_exact=True)
    assert len(meanwhile) > 3
    for forecast in meanwhile:
        pd.testing.assert_frame_equal(forecast, other_alone, check_exact=True)


@pytest.mark.parametrize("name", ["TimeMixer", "TimeFilter", "LMSAutoTSF", "Times2D"])
def test_threads_share_a_forecaster(name):
    frame = signal(160)[0]
    frames = [frame + by for by in (0, 1000, 2000, 3000)]
    model = Forecaster(name, pred_len=PRED, train_epochs=1, verbose=False, **{**SMALL, "e_layers": 1}).fit(frame)
    alone = [model.predict(frame) for frame in frames]
    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(lambda turn: model.predict(frames[turn % 4]), range(80)))
    for turn, forecast in enumerate(together):
        pd.testing.assert_frame_equal(forecast, alone[turn % 4], check_exact=True)
