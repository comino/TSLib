"""The arithmetic of the experiments: anomaly detection with --features MS, --inverse, and the M4 files."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tests.test_bughunt_exp import Level, bare, csv_dir, forecast_args  # noqa: F401  (csv_dir is a fixture)
from tslib import default_args, forecast
from tslib.data_provider.m4 import M4Meta
from tslib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
from tslib.exp.exp_classification import Exp_Classification
from tslib.exp.exp_imputation import Exp_Imputation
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


# --- which weights a run keeps ------------------------------------------------------------------------------------------

@pytest.mark.parametrize('Exp, task', [(Exp_Long_Term_Forecast, 'long_term_forecast'), (Exp_Imputation, 'imputation'),
                                       (Exp_Anomaly_Detection, 'anomaly_detection')])
def test_a_run_keeps_the_weights_that_are_best_on_the_validation_split(work, Exp, task):
    # training drives the one weight, the level of the output, by about 1 per epoch past the validation level to the test level
    levels = {'train': 9., 'val': 2., 'test': 3.}
    exp = bare(Exp, Level(lambda w, x: w.expand_as(x)), task_name=task, seq_len=4, label_len=2, pred_len=2, mask_rate=1.0,
               train_epochs=3, learning_rate=1.0, lradj='type3')  # type3: the rate stays for three epochs
    exp._get_data = lambda flag: (None, [[torch.full((1, 4, 1), levels[flag])] * (2 if task == 'anomaly_detection' else 4)])
    assert exp.train('run').w.item() == pytest.approx(2, abs=0.3)


# --- anomaly detection ------------------------------------------------------------------------------------------------

@pytest.fixture
def machine(work):  # the PSM files, three sensors on different levels; returns the standardised training and test rows
    rng = np.random.default_rng(0)
    train, test = [level + rng.normal(size=(rows, 3)) * [1, 2, 3] for level, rows in (([0, 50, -20], 60), ([1, 49, -22], 40))]
    for name, values in (('train', train), ('test', test), ('test_label', np.arange(40)[:, None] >= 30)):
        frame = pd.DataFrame(values.astype(float))
        frame.insert(0, 'time', range(len(frame)))
        frame.to_csv(work / f'{name}.csv', index=False)
    return [(values - train.mean(0)) / train.std(0) for values in (train, test)] + [work]


def anomaly_args(**more):
    return {**dict(task_name='anomaly_detection', model='DLinear', data='PSM', root_path='.', seq_len=8, label_len=0, pred_len=0,
                   enc_in=3, dec_in=3, c_out=3, batch_size=8, train_epochs=2, learning_rate=0.01), **more}


@pytest.mark.parametrize('features', ['M', 'MS'])
@pytest.mark.parametrize('channel', [0, 1, 2])
def test_the_validation_loss_is_the_error_over_every_channel(machine, features, channel):
    exp = bare(Exp_Anomaly_Detection, Output(lambda x: x + 3 * torch.eye(3)[channel]), **anomaly_args(features=features))
    assert exp.vali(*exp._get_data('val'), exp._select_criterion()) == pytest.approx(3, rel=1e-5)  # 3 squared on one of three
    exp.model = Output(lambda x: x)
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


@pytest.mark.parametrize('step', ['train', 'vali', 'test'])
def test_a_reconstruction_of_fewer_channels_is_refused(machine, step):  # it would be compared with every channel
    weight = nn.Parameter(torch.ones(1))
    model = Output(lambda x: x[:, :, -1:] * weight)
    model.weight = weight
    exp = bare(Exp_Anomaly_Detection, model, **anomaly_args(features='MS', c_out=1))
    with pytest.raises(ValueError, match='c_out.*enc_in'):
        getattr(exp, step)(*([*exp._get_data('val'), nn.MSELoss()] if step == 'vali' else ['run']))


def test_the_threshold_is_a_percentile_of_training_and_test_errors_together(machine, capsys):
    # the protocol page names this choice; it is the one of the Anomaly Transformer's solver.py (combined_energy)
    bare(Exp_Anomaly_Detection, Output(torch.zeros_like), **anomaly_args(anomaly_ratio=5)).test('run')
    train, test = [np.concatenate([(rows[i:i + 8] ** 2).mean(1) for i in range(len(rows) - 7)]) for rows in machine[:2]]
    expected = np.percentile(np.concatenate([train, test]), 95)
    assert abs(expected - np.percentile(train, 95)) > 0.01, 'precondition: the training errors alone give another one'
    assert float(re.search(r'Threshold : ([\d.]+)', capsys.readouterr().out).group(1)) == pytest.approx(expected, rel=1e-4)


def test_a_step_at_the_threshold_is_no_anomaly(machine):  # solver.py: test_energy > thresh. An exact model has only ties
    bare(Exp_Anomaly_Detection, Output(lambda x: x), **anomaly_args(anomaly_ratio=5)).test('run')
    labels = np.concatenate([np.arange(40)[i:i + 8] >= 30 for i in range(33)])
    told = re.search(r'Accuracy : ([\d.]+)', (machine[2] / 'result_anomaly_detection.txt').read_text()).group(1)
    assert float(told) == pytest.approx(1 - labels.mean(), abs=1e-4), 'all steps would be anomalies, or some'


def test_an_alarm_in_an_event_finds_all_of_it(work):
    # point adjustment, solver.py of the Anomaly Transformer: one alarm marks every step of its event, a false alarm only itself
    rows = {'train': torch.zeros(1, 8, 1), 'test': torch.tensor([0., 0, 3, 0, 0, 0, 0, 3]).reshape(1, 8, 1)}
    events = torch.tensor([0, 1, 1, 1, 0, 1, 1, 0]).reshape(1, 8, 1)  # the first one is found, the second one missed
    exp = bare(Exp_Anomaly_Detection, Output(torch.zeros_like), task_name='anomaly_detection', anomaly_ratio=25)
    exp._get_data = lambda flag: (None, [(rows[flag], events)])
    exp.test('run')
    told = [float(number) for number in re.findall(r' : ([\d.]+)', (work / 'result_anomaly_detection.txt').read_text())]
    assert told == pytest.approx([5 / 8, 3 / 4, 3 / 5, 2 / 3], abs=1e-4)  # accuracy, precision, recall, F: 3 of 5 steps, 1 false


def test_the_protocol_page_names_the_threshold():
    page = (Path(__file__).parent.parent / 'docs' / 'research' / 'protocol.md').read_text()
    line = next(line for line in page.splitlines() if 'threshold' in line)
    for part in ('percentile', 'training', 'test', '`--anomaly_ratio`', 'above', 'validation', 'solver.py'):
        assert part in line, part


# --- --inverse --------------------------------------------------------------------------------------------------------

@pytest.fixture
def series(work):
    values = np.random.default_rng(0).normal(size=(100, 3)) * [1, 10, 100] + [5, -50, 500]
    frame = pd.DataFrame(values, columns=list('abc'))
    frame.insert(0, 'date', pd.date_range('2024-01-01', periods=100, freq='h'))
    frame.to_csv(work / 'data.csv', index=False)
    return values


FORECASTS = [(Exp_Long_Term_Forecast, 'long_term_forecast'), (Exp_Zero_Shot_Forecast, 'zero_shot_forecast')]
on_forecasts = pytest.mark.parametrize('Exp, task', FORECASTS)
SCALED = np.array([0.25, 0.5, -1.0, 2.0])


def outputs(first, width):  # what the stub forecasts from the first series of the window: [.., 4 steps, width], scaled
    return first[..., -4:, None] * SCALED[:width] + np.arange(4)[:, None] + np.arange(width)


def stub(Exp, task, width, **more):
    model = Output(lambda x: torch.tensor(outputs(x[:, :, 0].numpy(), width), dtype=torch.float32))
    return bare(Exp, model, **{**dict(task_name=task, data='custom', root_path='.', data_path='data.csv', target='c', seq_len=8,
                                      label_len=4, pred_len=4, enc_in=3, c_out=width, batch_size=8), **more})


@on_forecasts
@pytest.mark.parametrize('features, c_out, width, forecast_of', [  # per channel of the result: (output of the model, series)
    ('MS', 1, 1, [(0, 2)]), ('MS', 2, 2, [(1, 2)]), ('MS', 3, 3, [(2, 2)]), ('MS', 4, 4, [(3, 2)]),  # MS: the last is the target
    ('MS', 1, 3, [(2, 2)]),  # DLinear and others return every series whatever --c_out says
    ('M', 3, 3, [(0, 0), (1, 1), (2, 2)]), ('S', 1, 1, [(0, 2)]),
    ('S', 3, 3, [(0, 2), (1, 2), (2, 2)])])  # every output is a forecast of the one series, as without --inverse
def test_inverse_gives_the_forecast_in_the_units_of_its_series(series, Exp, task, features, c_out, width, forecast_of):
    stub(Exp, task, width, c_out=c_out, features=features, inverse=True).test('run')
    mean, std = series[:70].mean(0), series[:70].std(0)  # --data custom: the scaler is fitted on the first 70 %
    first = ((series - mean) / std)[:, 2 if features == 'S' else 0]
    scaled = np.stack([outputs(first[start - 8:start], width) for start in range(80, 97)])  # the windows of the last 20 %
    expected = np.stack([scaled[:, :, output] * std[column] + mean[column] for output, column in forecast_of], axis=-1)
    pred, true = np.load('results/run/pred.npy'), np.load('results/run/true.npy')
    assert pred.shape == expected.shape
    np.testing.assert_allclose(pred, expected, rtol=1e-4)
    truth = np.stack([series[start:start + 4] for start in range(80, 97)])
    np.testing.assert_allclose(true, truth if features == 'M' else truth[:, :, 2:], rtol=1e-4, atol=1e-4)


@on_forecasts
@pytest.mark.parametrize('inverse', [False, True])
@pytest.mark.parametrize('width', [2, 4])
def test_a_forecast_of_another_number_of_series_is_refused(series, Exp, task, inverse, width):  # csv.md: --c_out is the count
    with pytest.raises(ValueError, match=f'{width} .*3 series.*--c_out'):
        stub(Exp, task, width, features='M', inverse=inverse).test('run')


def test_a_training_for_another_number_of_series_is_refused(series):
    exp = stub(Exp_Long_Term_Forecast, 'long_term_forecast', 2, features='M', train_epochs=1)
    exp.model.weight = nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match='2 .*3 series.*--c_out'):
        exp.train('run')


@on_forecasts
@pytest.mark.parametrize('features, width', [('M', 3), ('MS', 2)])
def test_inverse_of_a_half_precision_forecast_does_not_overflow(work, series, Exp, task, features, width):
    # float16 ends at 65504; mixed precision returns it. Series around 100000, and the forecast 0: their mean
    frame = pd.read_csv('data.csv')
    frame[['a', 'b', 'c']] = 100000 + np.random.default_rng(1).normal(size=(100, 3))
    frame.to_csv('data.csv', index=False)
    exp = stub(Exp, task, width, features=features, inverse=True)
    exp.model = Output(lambda x: torch.zeros(len(x), 4, width, dtype=torch.float16))
    exp.test('run')
    mean = frame[['a', 'b', 'c']][:70].mean().to_numpy()
    np.testing.assert_allclose(np.load('results/run/pred.npy')[0, 0], mean if features == 'M' else mean[2:], atol=0.02)
    assert np.isfinite(np.load('results/run/metrics.npy')).all()


def test_a_run_with_two_outputs_for_three_series_forecasts_the_same_with_inverse(series):
    args = default_args(task_name='long_term_forecast', model='Transformer', data='custom', root_path='.', data_path='data.csv',
                        target='c', features='MS', seq_len=8, label_len=4, pred_len=4, enc_in=3, dec_in=3, c_out=2, d_model=8,
                        d_ff=8, n_heads=2, batch_size=8, train_epochs=1, num_workers=0)
    exp = Exp_Long_Term_Forecast(args)
    exp.train('run')
    exp.test('run')
    scaled = np.load('results/run/pred.npy')
    args.inverse = True
    exp.test('run')
    assert scaled.shape == (17, 4, 1) and scaled.std() > 0
    np.testing.assert_allclose(np.load('results/run/pred.npy'), scaled * series[:70, 2].std() + series[:70, 2].mean(), rtol=1e-4)


# --- M4 ---------------------------------------------------------------------------------------------------------------

def write_m4(patterns, count):
    """`count` series per pattern: 130 random values to train on, then the constant `last` of each; returns (ids, last)."""
    groups = np.repeat(patterns, count)
    ids = [f'{group[0]}{(37 * i + 91) % 101}' for i, group in enumerate(groups)]  # M4 has them in no order a row number gives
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


@pytest.mark.parametrize('count, plots', [(1, 1), (9, 9), (10, 10), (19, 19), (25, 13)])  # from 20 on every second one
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


def test_the_m4_decoder_reads_the_end_of_the_input_window_and_no_target(work):  # as in the authors' experiments
    write_m4(['Yearly'], 6)
    exp, seen = Exp_Short_Term_Forecast(m4_args()), []
    exp.model = Level(lambda w, x: w.expand(len(x), 6, 1))
    exp.model.register_forward_pre_hook(lambda model, inputs: seen.append((model.training, inputs[0], inputs[2])))
    exp.train('run')
    assert {training for training, _, _ in seen} == {True, False}
    for _, window, decoder in seen:
        assert torch.equal(decoder, torch.cat([window[:, -6:], torch.zeros(len(window), 6, 1)], dim=1)) and window[:, -6:].all()


@pytest.mark.parametrize('pattern, horizon', [('Hourly', 48), ('Weekly', 13), ('Yearly', 6)])
@pytest.mark.parametrize('steps_before', [0, 1, 2])  # in units of the input: SCINet returns zeros or its input in front
def test_the_m4_validation_scores_the_horizon(pattern, horizon, steps_before):
    write_m4([pattern], 3)
    exp = Exp_Short_Term_Forecast(m4_args(pattern))  # the series go on with their last value
    exp.model = Output(lambda x: torch.cat([torch.zeros(len(x), steps_before * x.shape[1], 1), x[:, -1:].expand(-1, horizon, 1)], 1))
    loss = exp.vali(exp._get_data('train')[1], exp._get_data('val')[1], exp._select_criterion())
    assert float(loss) == pytest.approx(0, abs=1e-10)
    exp.model = Output(lambda x: torch.cat([x[:, -1:].expand(-1, horizon, 1)] * (1 + steps_before) + [x[:, -1:].expand(-1, horizon, 1) + 3], 1))
    assert float(exp.vali(exp._get_data('train')[1], exp._get_data('val')[1], exp._select_criterion())) == pytest.approx(9, rel=1e-5)


@pytest.mark.parametrize('pattern, horizon', [('Hourly', 48), ('Weekly', 13)])
@pytest.mark.parametrize('model, more', [('SCINet', dict(d_layers=1)), ('SCINet', dict(d_layers=2)), ('DLinear', {})])
def test_a_model_that_returns_its_input_steps_too_runs_the_m4_experiment(pattern, horizon, model, more):
    # SCINet returns input and horizon; the horizon is the end of it, as the training and tslib.forecast cut it
    ids, _ = write_m4([pattern], 3)
    exp = Exp_Short_Term_Forecast(m4_args(pattern, model, **more))
    trained = exp.train('run')
    exp.test('run')
    trained.args = exp.args
    with open('training.npz', 'rb') as file:
        past = torch.tensor(np.load(file)[:, -2 * horizon:, None], dtype=torch.float32)
    with torch.no_grad():
        expected = torch.cat([forecast(trained.eval(), one[None]) for one in past])[:, :, 0]
    written = pd.read_csv('m4_results/' + model + f'/{pattern}_forecast.csv')
    np.testing.assert_allclose(written[[f'V{i + 1}' for i in range(horizon)]], expected, rtol=1e-4)
    assert expected.std() > 0, 'precondition: a forecast, not the zeros SCINet puts in place of its input'


# --- options an experiment does not have ---------------------------------------------------------------------------------

EXPERIMENTS = {'long_term_forecast': Exp_Long_Term_Forecast, 'short_term_forecast': Exp_Short_Term_Forecast, 'imputation': Exp_Imputation,
               'anomaly_detection': Exp_Anomaly_Detection, 'classification': Exp_Classification, 'zero_shot_forecast': Exp_Zero_Shot_Forecast}
M4_LOSSES = ['MSE', 'MAPE', 'MASE', 'SMAPE']


class Accepted(Exception):
    pass


def start(monkeypatch, **options):
    """Builds an experiment up to the look at its model, which comes after the look at its options and is Accepted here."""
    def check(*_):
        raise Accepted
    monkeypatch.setattr('tslib.registry.check', check)
    EXPERIMENTS[options['task_name']](default_args(**options))


def starts(monkeypatch, **options):
    with pytest.raises(Accepted):
        start(monkeypatch, **options)


@pytest.mark.parametrize('task, loss', [(task, loss) for task in EXPERIMENTS if task not in ('short_term_forecast', 'zero_shot_forecast')
                                        for loss in ('smoothL1', 'SMAPE', 'mse') if (task, loss) != ('long_term_forecast', 'smoothL1')])
def test_a_loss_the_task_does_not_train_with_is_refused(monkeypatch, task, loss):  # run.py --loss: "loss function"
    with pytest.raises(ValueError, match=f'--loss {loss}.*{task}'):
        start(monkeypatch, task_name=task, loss=loss)


def test_long_term_forecasting_names_its_losses(monkeypatch):
    with pytest.raises(ValueError, match='--loss mae.*MSE, smoothL1'):
        start(monkeypatch, task_name='long_term_forecast', loss='mae')


@pytest.mark.parametrize('loss', ['MSE', 'smoothL1'])
def test_the_smooth_loss_trains_and_the_squared_one_chooses_the_epoch(csv_dir, monkeypatch, loss):  # noqa: F811
    # WPMixer at 74104c9, exp/exp_main.py: criterion is torch's SmoothL1Loss() in train, vali returns the MSE. By hand, threshold 1
    monkeypatch.chdir(csv_dir)
    model = Level(lambda w, x: 20 * w * x[:, -2:, :])
    exp = bare(Exp_Long_Term_Forecast, model, **{**forecast_args(csv_dir), 'batch_size': 99, 'learning_rate': 0.0, 'loss': loss})
    exp.train('run')

    def errors(flag):
        windows = exp._get_data(flag)[0]
        x, y = (torch.tensor(np.stack([windows[i][part] for i in range(len(windows))])) for part in (0, 1))
        return (2 * x[:, -2:] - y[:, -2:]).abs()
    train = errors('train')
    wide = train > 1
    assert wide.any() and not wide.all(), 'precondition: errors on both sides of the threshold'
    huber = torch.where(wide, train - 0.5, train ** 2 / 2)
    [told] = exp.history
    assert told['train'] == pytest.approx((huber if loss == 'smoothL1' else train ** 2).mean().item(), rel=1e-5)
    assert [told['val'], told['test']] == pytest.approx([(errors(flag) ** 2).mean().item() for flag in ('val', 'test')], rel=1e-5)


@pytest.mark.parametrize('loss', ['smoothL1', 'smape'])
def test_short_term_forecasting_names_its_losses(monkeypatch, loss):
    with pytest.raises(ValueError, match=f'--loss {loss}.*MSE, MAPE, MASE, SMAPE'):
        start(monkeypatch, task_name='short_term_forecast', loss=loss)


def test_the_losses_of_a_task_and_a_test_without_training_are_taken(monkeypatch):
    for task in EXPERIMENTS:
        for loss in dict(short_term_forecast=M4_LOSSES, long_term_forecast=['MSE', 'smoothL1']).get(task, ['MSE']):
            starts(monkeypatch, task_name=task, loss=loss)
        starts(monkeypatch, task_name=task, loss='smoothL1', is_training=0)  # nothing reads it


@pytest.mark.parametrize('is_training', [1, 0])
@pytest.mark.parametrize('task', ['short_term_forecast', 'imputation', 'anomaly_detection', 'classification'])
def test_mixed_precision_is_refused_where_nothing_uses_it(monkeypatch, task, is_training):  # run.py --use_amp: "use automatic mixed precision training"
    with pytest.raises(ValueError, match=f'--use_amp.*{task}'):
        start(monkeypatch, task_name=task, use_amp=True, is_training=is_training)


@pytest.mark.parametrize('task', ['long_term_forecast', 'zero_shot_forecast'])
def test_mixed_precision_is_taken_where_the_model_runs_in_it(monkeypatch, task):
    starts(monkeypatch, task_name=task, use_amp=True)


@pytest.mark.parametrize('is_training', [1, 0])
def test_wpmixer_uses_mixed_precision_of_its_own_on_m4(work, monkeypatch, is_training):
    # The authors' wavelet layers enter autocast themselves with use_amp. Autocast is on for a GPU only: the CPU's stands in for it
    entered = []

    def autocast():
        entered.append(torch.autocast('cpu', dtype=torch.bfloat16))
        return entered[-1]
    monkeypatch.setattr('torch.cuda.amp.autocast', autocast)
    write_m4(['Yearly'], 9)
    exp = Exp_Short_Term_Forecast(m4_args(model='WPMixer', use_amp=True, is_training=is_training, patch_len=4))
    entered.clear()  # building it measures the layers
    if is_training:
        exp.train('run')
    exp.test('run')
    assert entered and np.isfinite(pd.read_csv('m4_results/WPMixer/Yearly_forecast.csv').iloc[:, 1:].to_numpy(float)).all()
