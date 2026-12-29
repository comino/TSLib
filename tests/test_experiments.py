"""The arithmetic of the experiments: anomaly detection with --features MS, --inverse, and the M4 files."""
import re

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tests.test_bughunt_exp import bare
from tslib import default_args, forecast
from tslib.data_provider.m4 import M4Meta
from tslib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from tslib.exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast


@pytest.fixture(autouse=True)
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0), np.random.seed(0)
    return tmp_path


class Output(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.out = out

    def forward(self, x, *_):
        return self.out(x)


# --- anomaly detection ------------------------------------------------------------------------------------------------

@pytest.fixture
def machine(work):  # the PSM files, three sensors on different levels; returns the standardised training and test rows
    rng = np.random.default_rng(0)
    train, test = [level + rng.normal(size=(rows, 3)) * [1, 2, 3] for level, rows in (([0, 50, -20], 60), ([1, 49, -22], 40))]
    for name, values in (('train', train), ('test', test), ('test_label', np.arange(40)[:, None] >= 30)):
        frame = pd.DataFrame(values.astype(float))
        frame.insert(0, 'time', range(len(frame)))
        frame.to_csv(work / f'{name}.csv', index=False)
    return [(values - train.mean(0)) / train.std(0) for values in (train, test)]


def anomaly_args(**more):
    return {**dict(task_name='anomaly_detection', model='DLinear', data='PSM', root_path='.', seq_len=8, label_len=0, pred_len=0,
                   enc_in=3, dec_in=3, c_out=3, batch_size=8, train_epochs=2, learning_rate=0.01), **more}


@pytest.mark.parametrize('features', ['M', 'MS'])
def test_an_exact_reconstruction_has_no_loss(machine, features):
    exp = bare(Exp_Anomaly_Detection, Output(lambda x: x), **anomaly_args(features=features))
    assert exp.vali(*exp._get_data('val'), exp._select_criterion()) == 0


def test_features_ms_trains_the_reconstruction_of_every_channel(machine):
    # --features is a "forecasting task" choice; the test step scores the error over all channels, so training has to fit all
    trained = {}
    for features in ('M', 'MS'):
        torch.manual_seed(0)
        exp = Exp_Anomaly_Detection(default_args(num_workers=0, **anomaly_args(features=features)))
        trained[features] = exp.train(features)
    windows = torch.tensor(np.stack([machine[0][i:i + 8] for i in range(53)]), dtype=torch.float32)
    with torch.no_grad():
        errors = {features: ((model(windows, None, None, None) - windows) ** 2).mean((0, 1)) for features, model in trained.items()}
    assert (errors['MS'] < 0.9).all(), f'worse than the mean of the channel (error 1): {errors["MS"].tolist()}'
    assert torch.equal(errors['MS'], errors['M'])


@pytest.mark.parametrize('step', ['train', 'test'])
def test_a_reconstruction_of_fewer_channels_is_refused(machine, step):  # it would be compared with every channel
    weight = nn.Parameter(torch.ones(1))
    model = Output(lambda x: x[:, :, -1:] * weight)
    model.weight = weight
    exp = bare(Exp_Anomaly_Detection, model, **anomaly_args(features='MS', c_out=1))
    with pytest.raises(ValueError, match='c_out.*enc_in'):
        getattr(exp, step)('run')


def test_the_threshold_is_a_percentile_of_training_and_test_errors_together(machine, capsys):
    # the protocol page names this choice; it is the one of the Anomaly Transformer's solver.py (combined_energy)
    bare(Exp_Anomaly_Detection, Output(torch.zeros_like), **anomaly_args(anomaly_ratio=5)).test('run')
    train, test = [np.concatenate([(rows[i:i + 8] ** 2).mean(1) for i in range(len(rows) - 7)]) for rows in machine]
    expected = np.percentile(np.concatenate([train, test]), 95)
    assert abs(expected - np.percentile(train, 95)) > 0.01, 'precondition: the training errors alone give another one'
    assert float(re.search(r'Threshold : ([\d.]+)', capsys.readouterr().out).group(1)) == pytest.approx(expected, rel=1e-4)


# --- --inverse --------------------------------------------------------------------------------------------------------

@pytest.fixture
def series(work):
    values = np.random.default_rng(0).normal(size=(100, 3)) * [1, 10, 100] + [5, -50, 500]
    frame = pd.DataFrame(values, columns=list('abc'))
    frame.insert(0, 'date', pd.date_range('2024-01-01', periods=100, freq='h'))
    frame.to_csv(work / 'data.csv', index=False)
    return values


FORECASTS = [(Exp_Long_Term_Forecast, 'long_term_forecast'), (Exp_Zero_Shot_Forecast, 'zero_shot_forecast')]
SCALED = [0.25, 0.5, -1.0, 2.0]  # what the stub forecasts on its channels, in units of the scaled data


@pytest.mark.parametrize('Exp, task', FORECASTS)
@pytest.mark.parametrize('features, c_out, forecast_of', [  # per output channel of the test: (channel of the model, series)
    ('MS', 1, [(0, 2)]), ('MS', 2, [(1, 2)]), ('MS', 3, [(2, 2)]), ('MS', 4, [(3, 2)]),  # MS: the last one is the target
    ('M', 3, [(0, 0), (1, 1), (2, 2)]), ('S', 1, [(0, 2)]),
    ('S', 3, [(0, 2), (1, 2), (2, 2)])])  # every output is a forecast of the one series, as without --inverse
def test_inverse_gives_the_forecast_in_the_units_of_its_series(series, Exp, task, features, c_out, forecast_of):
    model = Output(lambda x: torch.tensor(SCALED[:c_out]).expand(len(x), 4, c_out))
    exp = bare(Exp, model, task_name=task, data='custom', root_path='.', data_path='data.csv', target='c', features=features,
               seq_len=8, label_len=4, pred_len=4, enc_in=3, c_out=c_out, batch_size=8, inverse=True)
    exp.test('run')
    train = series[:70]  # --data custom: the scaler is fitted on the first 70 %
    expected = [SCALED[channel] * train[:, column].std() + train[:, column].mean() for channel, column in forecast_of]
    pred, true = np.load('results/run/pred.npy'), np.load('results/run/true.npy')
    assert pred.shape == (17, 4, len(forecast_of)) and np.allclose(pred, expected, rtol=1e-5)
    assert np.allclose(true[0], series[80:84] if features == 'M' else series[80:84, 2:], rtol=1e-4)


def test_a_run_with_inverse_and_two_outputs_for_three_series_finishes(series):
    args = default_args(task_name='long_term_forecast', model='Transformer', data='custom', root_path='.', data_path='data.csv',
                        target='c', features='MS', seq_len=8, label_len=4, pred_len=4, enc_in=3, dec_in=3, c_out=2, d_model=8,
                        d_ff=8, n_heads=2, batch_size=8, train_epochs=1, num_workers=0, inverse=True)
    exp = Exp_Long_Term_Forecast(args)
    exp.train('run')
    exp.test('run')
    assert np.load('results/run/pred.npy').shape == (17, 4, 1)


# --- M4 ---------------------------------------------------------------------------------------------------------------

def write_m4(patterns, count):
    """`count` series per pattern: 130 random values to train on, then the constant `last` of each; returns (ids, last)."""
    groups = np.repeat(patterns, count)
    ids = [f'{group[0]}{i + 1}' for i, group in enumerate(groups)]
    train = np.random.default_rng(0).random((len(ids), 130)) + 1
    test = np.full((len(ids), 48), np.nan)
    for row, group in enumerate(groups):
        test[row, :M4Meta.horizons_map[group]] = train[row, -1]
    pd.DataFrame({'M4id': ids, 'SP': groups, 'Frequency': [M4Meta.frequency_map[group] for group in groups],
                  'Horizon': [M4Meta.horizons_map[group] for group in groups]}).to_csv('M4-info.csv')
    for name, values in (('training.npz', train), ('test.npz', test)):
        with open(name, 'wb') as file:
            np.save(file, values)
    pd.DataFrame(2 * test).assign(id=ids)[['id', *range(48)]].to_csv('submission-Naive2.csv', index=False)
    return ids, train[:, -1]


def m4_args(pattern='Yearly', model='DLinear', **more):
    return default_args(task_name='short_term_forecast', model=model, data='m4', root_path='.', seasonal_patterns=pattern, enc_in=1,
                        dec_in=1, c_out=1, batch_size=4, train_epochs=2, num_workers=0, learning_rate=0.01, d_model=8, **more)


def twice_the_last_value(pattern):  # an experiment whose model forecasts that
    exp = Exp_Short_Term_Forecast(m4_args(pattern))
    exp.model = Output(lambda x: 2 * x[:, -1:].expand(-1, exp.args.pred_len, 1))
    return exp


@pytest.mark.parametrize('count, plots', [(1, 1), (9, 9), (10, 10), (25, 13)])  # 25: every second one, as before
def test_m4_tests_any_number_of_series_and_writes_each_forecast_with_its_id(work, count, plots):
    ids, last = write_m4(['Yearly'], count)
    twice_the_last_value('Yearly').test('run')
    written = pd.read_csv('m4_results/DLinear/Yearly_forecast.csv')
    assert list(written.columns) == ['id', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'] and list(written['id']) == ids
    np.testing.assert_allclose(written.drop(columns='id'), np.repeat(2 * last[:, None], 6, axis=1), rtol=1e-5)
    assert len(list((work / 'test_results' / 'run').glob('*.pdf'))) == plots


def test_m4_scores_the_files_the_experiment_wrote(capsys):
    write_m4(M4Meta.seasonal_patterns, 2)
    for pattern in M4Meta.seasonal_patterns:
        twice_the_last_value(pattern).test('run')
    printed = capsys.readouterr().out
    scores = {name: {float(number) for number in re.findall(r'(?<![\w.])\d+\.\d+', line)}
              for name, line in re.findall(r'^(smape|mape|owa): (.*)$', printed, flags=re.M)}
    assert scores == {'smape': {66.667}, 'mape': {100.0}, 'owa': {1.0}}  # 200 * t / 3t, 100 * t / t, as good as Naive2


@pytest.mark.parametrize('model, more', [('SCINet', dict(d_layers=1)), ('SCINet', dict(d_layers=2)), ('DLinear', {})])
def test_a_model_that_returns_its_input_steps_too_runs_the_m4_experiment(model, more):
    # SCINet returns input and horizon; the horizon is the end of it, as the training and tslib.forecast cut it
    ids, _ = write_m4(['Hourly'], 3)
    exp = Exp_Short_Term_Forecast(m4_args('Hourly', model, **more))
    trained = exp.train('run')
    exp.test('run')
    trained.args = exp.args
    with open('training.npz', 'rb') as file:
        past = torch.tensor(np.load(file)[:, -96:, None], dtype=torch.float32)
    with torch.no_grad():
        expected = torch.cat([forecast(trained.eval(), one[None]) for one in past])[:, :, 0]
    written = pd.read_csv('m4_results/' + model + '/Hourly_forecast.csv')
    np.testing.assert_allclose(written[[f'V{i + 1}' for i in range(48)]], expected, rtol=1e-4)
    assert expected.std() > 0, 'precondition: a forecast, not the zeros SCINet puts in place of its input'
