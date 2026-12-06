"""Forecaster: a table of series in, the steps after its end out, in the units of the data."""
import numpy as np
import pandas as pd
import pytest
import torch

import tslib
from tslib import Forecaster, build_model, default_args, forecast, list_models, registry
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
    assert model.validation_error < 0.5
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


def spied(monkeypatch, frame, **settings):
    spies = []
    monkeypatch.setattr("tslib.forecaster.build_model", lambda name, **given: spies.append(Spy(**given)) or spies[-1])
    model = Forecaster("DLinear", pred_len=PRED, seq_len=48, train_epochs=1, verbose=False, **settings).fit(frame)
    return model, spies[0]


def test_windows_are_split_in_time_and_get_the_calendar_features_of_their_own_dates(monkeypatch):
    rows, cut = 300, 240  # the newest fifth is held back
    index = pd.date_range("2024-03-01", periods=rows, freq="h")
    frame = pd.DataFrame({"step": np.arange(rows, dtype=float), "other": np.random.default_rng(0).normal(size=rows)}, index=index)
    model, spy = spied(monkeypatch, frame)
    assert (spy.args.enc_in, spy.args.c_out, spy.args.features, spy.args.freq) == (2, 2, "M", "h")
    features = torch.tensor(time_features(index, freq="h").T, dtype=torch.float32)
    mean, std = np.arange(cut).mean(), np.arange(cut).std()  # scaled with the training part only
    starts = {True: set(), False: set()}
    for training, x, x_mark, y_mark in spy.calls:
        first = torch.round(x[:, 0, 0] * std + mean).long()  # the row a window starts at, read from the series "step"
        starts[training] |= set(first.tolist())
        torch.testing.assert_close(x_mark, features[first[:, None] + torch.arange(48)])
        torch.testing.assert_close(y_mark, features[first[:, None] + torch.arange(48 - spy.args.label_len, 48 + PRED)])
    assert starts[True] and max(starts[True]) + 48 + PRED <= cut  # no training target in the held-back part
    assert starts[False] == set(range(cut - 48, rows - 48 - PRED + 1))  # every held-back target, inputs reaching back

    spy.calls.clear()
    future = model.predict()
    (training, x, x_mark, y_mark), = spy.calls
    after = pd.date_range(index[-1], periods=PRED + 1, freq="h")[1:]  # the true next dates
    assert not training and future.index.equals(after)
    torch.testing.assert_close(x_mark[0], features[-48:])
    expected = time_features(index[rows - spy.args.label_len:].append(after), freq="h").T
    np.testing.assert_allclose(y_mark[0], expected, atol=1e-6)


@pytest.mark.parametrize("freq, letter", [("15min", "t"), ("D", "d"), ("B", "d"), ("W", "w"), ("ME", "m"), ("MS", None)])
def test_the_frequency_of_the_dates_decides_the_calendar_features(monkeypatch, freq, letter):
    index = pd.date_range("2020-01-01", periods=200, freq=freq)
    frame = pd.DataFrame({"a": np.arange(200.0), "b": np.ones(200)}, index=index)
    model, spy = spied(monkeypatch, frame)
    _, _, x_mark, y_mark = spy.calls[0]
    if letter is None:  # no calendar features for this frequency in the library
        assert x_mark is None and y_mark is None
    else:
        assert x_mark.shape[-1] == y_mark.shape[-1] == WIDTH[letter] == WIDTH[spy.args.freq]
    assert model.predict().index.equals(pd.date_range(index[-1], periods=PRED + 1, freq=freq)[1:])


def test_a_saved_forecaster_forecasts_the_same_and_its_folder_reads_as_a_run(tmp_path):
    frame, _ = signal(400)
    model = Forecaster("iTransformer", pred_len=PRED, train_epochs=1, patience=7, verbose=False, **SMALL).fit(frame)
    future = model.predict()
    model.save(tmp_path / "saved")
    loaded = Forecaster.load(tmp_path / "saved")
    pd.testing.assert_frame_equal(loaded.predict(frame), future)
    assert (loaded.patience, loaded.settings["d_model"]) == (7, 16)  # a second fit would train the same way
    with pytest.raises(ValueError, match="frame"):
        loaded.predict()  # the data is not saved

    raw = tslib.load_model(tmp_path / "saved")  # as the page "Save and load" uses a run's folder
    marks = torch.tensor(time_features(frame.index[-SEQ:].append(future.index), freq="h").T, dtype=torch.float32)[None]
    window = torch.tensor(frame.to_numpy()[-SEQ:], dtype=torch.float32)
    mean, std = raw.scaling["mean"], raw.scaling["std"]
    with torch.no_grad():
        scaled = forecast(raw, ((window - mean) / std)[None], marks[:, :SEQ], marks[:, SEQ - raw.args.label_len:])[0]
    np.testing.assert_allclose(scaled * std + mean, future.to_numpy(), rtol=1e-4)


def test_load_sends_the_folder_of_a_run_to_load_model(tmp_path):
    model = build_model("DLinear", seq_len=48, pred_len=12, enc_in=3)
    torch.save(model.state_dict(), tmp_path / "checkpoint.pth")
    save_config(tmp_path, model.args, data=None)
    with pytest.raises(ValueError, match="load_model"):
        Forecaster.load(tmp_path)


def test_the_weights_of_the_best_epoch_are_kept(capsys):
    frame, _ = signal(400)

    def run(epochs):
        torch.manual_seed(0)
        return Forecaster("DLinear", pred_len=PRED, train_epochs=epochs, learning_rate=0.3, patience=10).fit(frame).predict()

    late = run(5)
    losses = [float(line.split()[-1]) for line in capsys.readouterr().out.splitlines() if line.startswith("epoch")]
    best = int(np.argmin(losses)) + 1
    assert len(losses) == 5 and best < 5, losses  # a later epoch must be worse, or this run proves nothing
    pd.testing.assert_frame_equal(run(best), late)


def test_training_stops_when_the_held_back_error_stops_improving(capsys):
    frame, _ = signal(400)
    torch.manual_seed(0)
    Forecaster("DLinear", pred_len=PRED, train_epochs=30, learning_rate=0.3, patience=2).fit(frame)
    losses = [float(line.split()[-1]) for line in capsys.readouterr().out.splitlines() if line.startswith("epoch")]
    assert len(losses) < 30 and int(np.argmin(losses)) == len(losses) - 3  # two worse epochs after the best, then the end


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


@pytest.mark.parametrize("share", [0, 1, -0.1])
def test_the_held_back_share_lies_between_0_and_1(share):
    with pytest.raises(ValueError, match="validation"):
        Forecaster("DLinear", pred_len=PRED, verbose=False).fit(signal(400)[0], validation=share)


@pytest.mark.parametrize("setting", ["enc_in", "c_out", "features", "freq", "embed", "task_name", "lradj", "loss", "seed", "no_such"])
def test_arguments_the_frame_decides_or_nothing_reads_are_refused(setting):
    with pytest.raises(TypeError, match=setting):
        Forecaster("DLinear", pred_len=PRED, **{setting: 1})


def test_a_model_without_forecasting_is_refused():
    with pytest.raises(ValueError, match="long_term_forecast"):
        Forecaster("KANAD", pred_len=PRED)


def test_predict_says_what_is_wrong_with_its_frame():
    frame, _ = signal(400)
    model = Forecaster("DLinear", pred_len=PRED, train_epochs=1, verbose=False).fit(frame)
    daily = frame.set_axis(pd.date_range("2024-01-01", periods=400, freq="D"))
    for spoiled, words in [(frame.rename(columns={"price": "cost"}), "price"), (frame.iloc[-50:], "rows"),
                           (daily, "steps of h, this one has steps of D"), (frame.reset_index(drop=True), "this one has no dates")]:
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
