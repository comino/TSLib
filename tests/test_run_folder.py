"""What a run leaves behind belongs together: weights and config.json, results and run.json; and every experiment reads
the weights back, whether one device or several GPUs wrote them."""
import io
import json
import os
import pickle
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import tslib
from tests.test_bughunt_data import write_ts
from tests.test_bughunt_exp import bare
from tslib import cli, default_args
from tslib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
from tslib.exp.exp_classification import Exp_Classification
from tslib.exp.exp_imputation import Exp_Imputation
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from tslib.exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast
from tslib.utils import recipe
from tslib.utils.auxiliary import Auxiliary
from tslib.utils.tools import EarlyStopping, dotdict, load_weights, save_config

EXPERIMENTS = {'long_term_forecast': Exp_Long_Term_Forecast, 'short_term_forecast': Exp_Short_Term_Forecast,
               'imputation': Exp_Imputation, 'anomaly_detection': Exp_Anomaly_Detection, 'classification': Exp_Classification}
SETTINGS = {'long_term_forecast': dict(data='custom', data_path='data.csv', target='b', seq_len=8, label_len=4, pred_len=4),
            'short_term_forecast': dict(data='m4', seasonal_patterns='Yearly', enc_in=1, dec_in=1, c_out=1),
            'imputation': dict(data='custom', data_path='data.csv', target='b', seq_len=8, label_len=0, pred_len=0),
            'anomaly_detection': dict(data='PSM', seq_len=8, label_len=0, pred_len=0),
            'classification': dict(data='UEA', model_id='Tiny')}
every_task = pytest.mark.parametrize('task', EXPERIMENTS)


def write_data(root, level):
    """A small dataset of every task: two series around `level`."""
    root.mkdir()
    rng = np.random.default_rng(int(level))
    values = level + level / 10 * rng.normal(size=(100, 2))
    frame = pd.DataFrame(values, columns=['a', 'b'])
    dated = frame.assign(date=pd.date_range('2024-01-01', periods=100, freq='h'))[['date', 'a', 'b']]
    dated.to_csv(root / 'data.csv', index=False)
    dated[:60].to_csv(root / 'train.csv', index=False)  # PSM: the first column is the time
    dated[60:].to_csv(root / 'test.csv', index=False)
    pd.DataFrame({'time': range(40), 'label': [0] * 30 + [1] * 10}).to_csv(root / 'test_label.csv', index=False)
    pd.DataFrame({'M4id': range(10), 'SP': 'Yearly', 'Frequency': 1, 'Horizon': 6}).to_csv(root / 'M4-info.csv')
    yearly = values.reshape(10, 20)
    for name, rows in (('training.npz', yearly[:, :14]), ('test.npz', yearly[:, 14:])):
        with open(root / name, 'wb') as file:
            np.save(file, rows)
    for split in ('TRAIN', 'TEST'):
        write_ts(root, 'Tiny', split, [(level + level / 10 * rng.normal(size=(2, 12)), 'ab'[i % 2]) for i in range(8)])


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0), np.random.seed(0)
    write_data(tmp_path / 'ten', 10.0)
    write_data(tmp_path / 'thousand', 1000.0)
    return tmp_path


def arguments(task, data='ten', **more):
    base = dict(task_name=task, model='DLinear', root_path=data, enc_in=2, dec_in=2, c_out=2, batch_size=8, train_epochs=2,
                num_workers=0, learning_rate=0.01)
    return default_args(**{**base, **SETTINGS[task], **more})


def experiment(task, data='ten', **more):
    return EXPERIMENTS[task](arguments(task, data, **more))


def interrupted(exp, calls=1):  # Ctrl-C after some batches of the first epoch
    def stop(*_):
        nonlocal calls
        calls -= 1
        if calls < 0:
            raise KeyboardInterrupt
    exp.model.register_forward_pre_hook(stop)
    with pytest.raises(KeyboardInterrupt):
        exp.train('run')


def same(one, other):
    return one.keys() == other.keys() and all(torch.equal(one[name], other[name]) for name in one)


def scaling(model):
    return model.scaling and {name: numbers.tolist() for name, numbers in model.scaling.items()}


# --- weights and config.json -----------------------------------------------------------------------------------------

@every_task
def test_an_interrupted_run_leaves_the_trained_model_of_its_folder_alone(work, task):
    experiment(task).train('run')
    before = tslib.load_model('checkpoints/run')
    assert before.args.root_path == 'ten', 'precondition: the first run is saved'
    interrupted(experiment(task, 'thousand'))
    after = tslib.load_model('checkpoints/run')
    assert same(after.state_dict(), before.state_dict())
    assert after.args.root_path == 'ten', 'the weights of one training beside the arguments of another'
    assert scaling(after) == scaling(before)


@every_task
def test_a_second_run_that_trains_replaces_weights_and_config_together(work, task):
    experiment(task).train('run')
    first = tslib.load_model('checkpoints/run')
    trained = experiment(task, 'thousand').train('run').state_dict()
    second = tslib.load_model('checkpoints/run')
    assert second.args.root_path == 'thousand' and same(second.state_dict(), trained)
    assert not same(first.state_dict(), trained), 'precondition: the second training gave other weights'
    if task != 'short_term_forecast':  # M4 is not scaled
        assert all(500 < mean < 1500 for mean in scaling(second)['mean']) and all(5 < mean < 15 for mean in scaling(first)['mean'])
    assert sorted(os.listdir('checkpoints/run')) == ['checkpoint.pth', 'config.json']


@every_task
def test_an_interrupted_run_writes_no_config_beside_a_checkpoint_without_one(work, task):  # upstream writes none
    experiment(task).train('run')
    os.remove('checkpoints/run/config.json')
    interrupted(experiment(task, 'thousand'))
    with pytest.raises(FileNotFoundError, match='config.json'):
        tslib.load_model('checkpoints/run')


def command(monkeypatch, data, more='', training=1):  # run.py on a series file of one of the two datasets
    line = (f'run.py --task_name long_term_forecast --is_training {training} --model_id t --model iTransformer --data custom '
            f'--target b --root_path {data} --data_path data.csv --seq_len 8 --label_len 4 --pred_len 4 --enc_in 2 --dec_in 2 '
            f'--c_out 2 --d_model 8 --d_ff 8 --n_heads 2 --train_epochs 1 --num_workers 0 --no_use_gpu {more}')
    monkeypatch.setattr(sys, 'argv', line.split())
    cli.main()


@pytest.mark.parametrize('error, flags', [
    (ValueError, '--lradj warmup_cosine --warmup_steps 5000'),  # more than the run has: refused
    (RuntimeError, '--init other.pth')])  # weights of a model for more series: size mismatch
def test_a_refused_command_on_another_file_does_not_change_the_forecast_of_the_trained_model(work, monkeypatch, error, flags):
    def prediction():  # as the documentation's page on saving does it
        model = tslib.load_model(next((work / 'checkpoints').iterdir()))
        mean, std = model.scaling['mean'], model.scaling['std']
        with torch.no_grad():
            return tslib.forecast(model, ((window - mean) / std)[None])[0] * std + mean
    window = torch.tensor(pd.read_csv('ten/data.csv')[['a', 'b']].to_numpy()[-8:], dtype=torch.float32)
    torch.save({'enc_embedding.value_embedding.weight': torch.zeros(3, 5)}, 'other.pth')
    command(monkeypatch, 'ten')
    before = prediction()
    assert ((before > 0) & (before < 20)).all(), 'precondition: the series stand around 10'
    with pytest.raises(error):
        command(monkeypatch, 'thousand', flags)
    assert len(os.listdir('checkpoints')) == 1, 'precondition: both commands name the same folder'
    assert torch.equal(prediction(), before)


class Killed(BaseException):
    pass


def at_step(patch, at, act):
    """act(half) runs right before the `at`-th step that touches a file; half() leaves half of what that step would write.
    Returns the names of the steps so far."""
    steps, save, dump, replace = [], torch.save, json.dump, os.replace

    def step(name, do, half=lambda *_: None):
        def spied(*args, **kwargs):
            if isinstance(args[-1], io.BytesIO):  # a copy in memory is no file
                return do(*args, **kwargs)
            steps.append(name)
            if len(steps) - 1 == at:
                act(lambda: half(*args))
            return do(*args, **kwargs)
        return spied
    patch.setattr(torch, 'save', step('save', save, lambda _, path: open(path, 'wb').write(b'half')))
    patch.setattr(json, 'dump', step('dump', dump, lambda _, file: file.write('{"args": ')))
    patch.setattr(os, 'replace', step('replace', replace))
    return steps


def raises(error, halfway):
    def act(half):
        halfway and half()
        raise error
    return act


def pair(folder):
    """What load_model makes of a folder: the root_path and the scaling of its config, the weights; None if it refuses the pair."""
    try:
        model = tslib.load_model(folder)
    except ValueError as error:
        assert 'config.json' in str(error) and 'checkpoint.pth' in str(error)
        return None
    return scaling(model), model.state_dict()


def equal(one, other):
    return one is not None and one[0] == other[0] and same(one[1], other[1])


def two_writers(kind):
    """(folder, write the model of the series around 10, write the one of those around 1000)"""
    if kind == 'run':  # one epoch: a run writes once
        def write(data):
            torch.manual_seed(0)  # the same weights each time
            experiment('long_term_forecast', data, train_epochs=1).train('run')
        return 'checkpoints/run', lambda: write('ten'), lambda: write('thousand')
    fitted = [tslib.Forecaster('DLinear', pred_len=4, seq_len=8, train_epochs=1, verbose=False).fit(
        pd.read_csv(f'{data}/data.csv', index_col='date', parse_dates=True)) for data in ('ten', 'thousand')]
    return 'saved', lambda: fitted[0].save('saved'), lambda: fitted[1].save('saved')


def forget_the_pairing(folder):  # as runs wrote config.json before it named its checkpoint
    path = os.path.join(folder, 'config.json')
    config = json.load(open(path))
    config.pop('checkpoint_sha256', None)
    open(path, 'w').write(json.dumps(config))


writers = pytest.mark.parametrize('kind', ['run', 'forecaster'])


@writers
@pytest.mark.parametrize('older', [False, True], ids=['', 'older config'])
@pytest.mark.parametrize('error, halfway', [(Killed(), False), (Killed(), True), (OSError('disk full'), True)],
                         ids=['killed', 'killed halfway', 'disk full'])
def test_a_save_that_fails_leaves_the_old_model_or_a_refusal(work, monkeypatch, kind, older, error, halfway):
    folder, first, second = two_writers(kind)
    first()
    older and forget_the_pairing(folder)
    old = pair(folder)
    shutil.copytree(folder, 'kept')
    for at in range(20):
        shutil.rmtree(folder)
        shutil.copytree('kept', folder)
        with monkeypatch.context() as patch:
            steps = at_step(patch, at, raises(error, halfway))
            try:
                second()
            except (Killed, OSError):
                pass
        left = pair(folder)
        if len(steps) <= at:
            assert {'save', 'dump', 'replace'} <= set(steps), 'precondition: the writes were seen'
            assert left and not same(left[1], old[1]) and left[0] != old[0], 'precondition: a complete save replaces the model'
            return
        if 'replace' not in steps[:at]:
            assert equal(left, old), f'failed at {steps}, before anything was replaced: the old model is gone'
        elif left:
            assert same(left[1], old[1]) == (left[0] == old[0]), f'failed at {steps}: weights and scaling of two trainings'
    pytest.fail('more steps than expected')


@writers
def test_two_overlapping_saves_never_pair_the_weights_of_one_with_the_scaling_of_the_other(work, monkeypatch, kind):
    folder, first, second = two_writers(kind)
    second()
    thousand = pair(folder)
    first()
    ten = pair(folder)
    assert ten[0] != thousand[0] and not same(ten[1], thousand[1]), 'precondition: two trainings'
    for at in range(20):  # the first writer waits before its at-th step while the second one writes everything
        with monkeypatch.context() as patch:
            steps = at_step(patch, at, lambda half: second())
            first()
        left = pair(folder)
        assert left is None or equal(left, ten) or equal(left, thousand), f'overlap at {steps[at:at + 1]}: a mixed pair'
        if at >= len(steps):
            assert equal(left, ten), 'precondition: without an overlap the pair loads'
            return
    pytest.fail('more steps than expected')


@writers
@pytest.mark.parametrize('older', [False, True], ids=['', 'older config'])
def test_a_model_read_while_another_is_saved_has_its_own_scaling(work, monkeypatch, kind, older):
    folder, first, second = two_writers(kind)
    second()
    thousand = pair(folder)
    first()
    older and forget_the_pairing(folder)
    ten, loads = pair(folder), json.loads

    def slow(text, *args, **kwargs):  # the reader has read config.json, then the other model is saved
        told = loads(text, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(json, 'loads', loads)
            second()
        return told
    with monkeypatch.context() as patch:
        patch.setattr(json, 'loads', slow)
        left = pair(folder)
        assert left is None or equal(left, ten) or equal(left, thousand)
    if kind == 'forecaster':
        frame = pd.read_csv('ten/data.csv', index_col='date', parse_dates=True)
        first()
        older and forget_the_pairing(folder)
        with monkeypatch.context() as patch:
            patch.setattr(json, 'loads', slow)
            try:
                loaded = tslib.Forecaster.load(folder)
            except ValueError as error:
                assert 'checkpoint.pth' in str(error)
                return
        assert loaded.predict(frame).equals(tslib.Forecaster.load(folder).predict(frame))


@writers
def test_weights_that_something_else_wrote_beside_a_config_are_refused(work, kind):  # upstream writes no config.json
    folder, first, second = two_writers(kind)
    second()
    foreign = torch.load(f'{folder}/checkpoint.pth', weights_only=True)
    first()
    torch.save(foreign, f'{folder}/checkpoint.pth')
    for load in (tslib.load_model, tslib.Forecaster.load) if kind == 'forecaster' else (tslib.load_model,):
        with pytest.raises(ValueError, match='checkpoint.pth.*config.json'):
            load(folder)


@writers
def test_a_folder_from_before_the_pairing_loads(work, kind):
    folder, first, _ = two_writers(kind)
    first()
    before = pair(folder)
    forget_the_pairing(folder)
    assert equal(pair(folder), before)


def test_early_stopping_without_arguments_leaves_the_config_its_caller_wrote(work):  # a training loop of one's own
    exp = experiment('long_term_forecast')
    data, _ = exp._get_data('train')
    os.makedirs('own')
    save_config('own', exp.args, data)
    EarlyStopping(patience=3)(0.5, exp.model, 'own')
    loaded = tslib.load_model('own')
    assert same(loaded.state_dict(), exp.model.state_dict())
    np.testing.assert_allclose(scaling(loaded)['mean'], data.scaler.mean_, rtol=1e-6)


# --- results and run.json --------------------------------------------------------------------------------------------

def reported():  # the error run.json tells, None without the file; and the error of the results beside it
    path = 'results/run/run.json'
    told = (json.load(open(path))['test']['mse'],) if os.path.exists(path) else None
    return told and told[0], results_error('results/run')


def results_error(folder):
    return ((np.load(f'{folder}/pred.npy').astype(float) - np.load(f'{folder}/true.npy')) ** 2).mean()


def complete(data='ten', **flags):
    exp = experiment('long_term_forecast', data, **flags)
    exp.train('run')
    exp.test('run')


def test_a_rerun_without_report_leaves_no_report_of_the_earlier_run(work):
    complete(report=True)
    told, first = reported()
    assert told == pytest.approx(first, rel=1e-5), 'precondition: the first report is of the first results'
    complete('thousand')
    told, second = reported()
    assert not os.path.exists('results/run/run.json'), f'run.json tells {told}, the results beside it have {second}'
    assert second != pytest.approx(first, rel=1e-3), 'precondition: the second run has other results'
    complete(report=True)
    told, third = reported()
    assert told == pytest.approx(third, rel=1e-5)


def test_a_rerun_that_ends_before_its_results_leaves_results_and_report(work):
    complete(report=True)
    before = reported()
    interrupted(experiment('long_term_forecast', 'thousand'))
    exp = experiment('long_term_forecast')
    exp.model.register_forward_pre_hook(lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        exp.test('run', test=1)
    assert reported() == before and before[0] is not None


def test_a_report_that_fails_leaves_none_of_the_earlier_run(work, monkeypatch):
    complete(report=True)
    monkeypatch.setattr('tslib.utils.report.revision', lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        complete('thousand', report=True)
    assert not os.path.exists('results/run/run.json')


@pytest.mark.parametrize('error', ['the run\'s', None])  # null: the report of a run that diverged
def test_a_test_only_rerun_without_report_leaves_no_report(work, monkeypatch, error):
    command(monkeypatch, 'ten', '--report')
    folder = str(next((work / 'results').iterdir()))
    told, scaled = json.load(open(folder + '/run.json')), results_error(folder)
    assert told['test']['mse'] == pytest.approx(scaled, rel=1e-5), 'precondition: a report of these results'
    if error is None:
        told['test']['mse'] = None
        json.dump(told, open(folder + '/run.json', 'w'))
    command(monkeypatch, 'ten', '--inverse', training=0)
    assert not os.path.exists(folder + '/run.json')
    assert results_error(folder) != pytest.approx(scaled, rel=1e-2), 'precondition: the results are in other units now'
    assert np.load(folder + '/metrics.npy')[1] == pytest.approx(results_error(folder), rel=1e-4)


@pytest.mark.parametrize('made', [dotdict, lambda fields: default_args(**fields)], ids=['dotdict', 'namespace'])
def test_arguments_in_a_dotdict_are_saved_as_those_in_a_namespace(work, made):
    given = vars(arguments('long_term_forecast', report=True, features='MS', label_len=3, moving_avg=5, run_seed=7, p_hidden_dims=[4, 2]))
    exp = Exp_Long_Term_Forecast(made(dict(given)))
    trained = exp.train('run').eval()
    exp.test('run')
    expected = {name: 'cpu' if name == 'device' else value for name, value in given.items()}
    for path in ('checkpoints/run/config.json', 'results/run/run.json'):
        assert json.load(open(path))['args'] == expected, path
    loaded, x = tslib.load_model('checkpoints/run'), torch.randn(2, 8, 2)
    trained.args = default_args(**{name: value for name, value in given.items() if name != 'device'})
    assert tslib.forecast(loaded, x).shape == (2, 4, 1)
    assert torch.equal(tslib.forecast(loaded, x), tslib.forecast(trained, x))


# --- reading the weights back ----------------------------------------------------------------------------------------

class Several(nn.DataParallel):
    """nn.DataParallel's names without its devices: the real one looks for GPUs and behaves differently where there are some."""

    def __init__(self, module, device_ids=None):
        nn.Module.__init__(self)
        self.module = module

    def forward(self, *inputs):
        return self.module(*inputs)


@pytest.fixture
def on(monkeypatch):  # makes an experiment on one device or on several GPUs
    monkeypatch.setattr(nn, 'DataParallel', Several)

    def make(devices, task):
        args = arguments(task, **(dict(use_gpu=True, use_multi_gpu=True, gpu_type='cpu') if devices == 'several' else {}))
        args.device_ids = [0, 1]
        exp = EXPERIMENTS[task](args)
        assert isinstance(exp.model, Several) == (devices == 'several')
        return exp
    return make


def known(model):  # other weights than any initialisation or training gives
    return {name: torch.full_like(weights, 0.25 + number) for number, (name, weights) in enumerate(model.state_dict().items())}


@every_task
@pytest.mark.parametrize('wrote', ['one', 'several'])
@pytest.mark.parametrize('reads', ['one', 'several'])
def test_a_test_only_run_reads_the_checkpoint_of_one_device_and_of_several(work, on, task, wrote, reads):
    weights = known(on('one', task).model)
    os.makedirs('checkpoints/run')
    torch.save({'module.' * (wrote == 'several') + name: value for name, value in weights.items()}, 'checkpoints/run/checkpoint.pth')
    exp = on(reads, task)
    exp.test('run', test=1)
    assert same(exp.model.module.state_dict() if reads == 'several' else exp.model.state_dict(), weights)


@every_task
def test_a_training_on_several_devices_writes_their_names_and_load_model_reads_them(work, on, task):
    trained = on('several', task).train('run').module.state_dict()
    assert all(name.startswith('module.') for name in torch.load('checkpoints/run/checkpoint.pth', weights_only=True))
    assert same(tslib.load_model('checkpoints/run').state_dict(), trained)


class Head(nn.Module):  # a child of the name that nn.DataParallel puts in front
    def __init__(self, bias=False):
        super().__init__()
        self.module = nn.Linear(3, 3)
        if bias:
            self.bias = nn.Parameter(torch.zeros(3))


@pytest.mark.parametrize('bias', [False, True], ids=['only child', 'beside a weight of the same last name'])
@pytest.mark.parametrize('wrote', [lambda model: model, Several], ids=['one', 'several'])
@pytest.mark.parametrize('reads', [lambda model: model, Several], ids=['one', 'several'])
def test_a_model_with_a_child_called_module_keeps_its_names(work, monkeypatch, bias, wrote, reads):
    monkeypatch.setattr(nn, 'DataParallel', Several)
    model, fresh, started = Head(bias), Head(bias), Head(bias)
    model.load_state_dict(known(model))
    torch.save(wrote(model).state_dict(), 'checkpoint.pth')
    load_weights(reads(fresh), 'checkpoint.pth')  # what the experiments and load_model call
    recipe.start(reads(started), 'checkpoint.pth')  # --init
    assert same(fresh.state_dict(), model.state_dict()) and same(started.state_dict(), model.state_dict())


def test_the_checkpoint_of_an_averaged_model_gives_its_weights(work):  # its counter has no module. before the name
    averaged = torch.optim.swa_utils.AveragedModel(nn.Linear(3, 3))
    torch.save(averaged.state_dict(), 'checkpoint.pth')
    model = nn.Linear(3, 3)
    recipe.start(model, 'checkpoint.pth')
    assert same(model.state_dict(), averaged.module.state_dict())


def test_a_checkpoint_with_a_name_twice_but_for_the_prefix_loses_no_tensor(work, capsys):
    # nn.DataParallel prefixes every name: where one has none, module. belongs to the names
    mixed = {'weight': torch.full((3, 3), 1.0), 'module.weight': torch.full((3, 3), 2.0), 'module.bias': torch.full((3,), 3.0)}
    torch.save(mixed, 'checkpoint.pth')
    with pytest.raises(RuntimeError, match='module.weight'):
        load_weights(nn.Linear(3, 3), 'checkpoint.pth')
    model = nn.Linear(3, 3)
    fresh = model.bias.detach().clone()
    recipe.start(model, 'checkpoint.pth')  # --init loads what matches and names the rest
    assert torch.equal(model.weight, mixed['weight']) and torch.equal(model.bias, fresh)
    told = capsys.readouterr().out
    assert '1 tensors loaded' in told and 'module.weight' in told and 'module.bias' in told


@every_task
def test_a_checkpoint_of_another_model_is_refused(work, task):
    experiment(task).train('run')
    state = torch.load('checkpoints/run/checkpoint.pth', weights_only=True)
    state.pop(sorted(state)[0])
    torch.save(state, 'checkpoints/run/checkpoint.pth')
    with pytest.raises(RuntimeError, match='(?i)missing key'):
        experiment(task).test('run', test=1)


@every_task
def test_every_experiment_loads_from_checkpoints_onto_its_device(work, monkeypatch, task):
    # --checkpoints: "location of model checkpoints"; a GPU's checkpoint opens on a machine without one only if it is mapped
    loads, load = [], torch.load

    def spy(path, map_location=None, **how):
        loads.append(('memory' if isinstance(path, io.BytesIO) else os.path.normpath(path), str(map_location)))
        return load(path, map_location=map_location, **how)
    monkeypatch.setattr(torch, 'load', spy)
    experiment(task, checkpoints='elsewhere').train('run')
    experiment(task, checkpoints='elsewhere').test('run', test=1)
    assert loads == [('memory', 'cpu'), (os.path.normpath('elsewhere/run/checkpoint.pth'), 'cpu')]  # the training's best weights, the test


# --- a training that diverges ----------------------------------------------------------------------------------------

@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_a_run_without_a_finite_validation_loss_stops_and_still_tests(work, bad):
    class Diverged(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, x, *_):
            return x[:, -4:] * self.w * bad
    exp = bare(Exp_Long_Term_Forecast, Diverged())
    exp.args = arguments('long_term_forecast', train_epochs=9, patience=2)
    exp.train('run')
    assert len(exp.history) == 3, '--patience 2: the first epoch and two that are no better'
    assert exp.best_epoch == 1, 'the weights in the checkpoint are those of the first epoch'
    exp.test('run')
    assert not np.isfinite(np.load('results/run/metrics.npy')[1])


# --- an imputation batch without a masked value ----------------------------------------------------------------------

class Masks:  # stands in for the random masks: per batch, whether the last step of the window is masked
    def __init__(self, monkeypatch, masked):
        self.masked, rand = iter(masked), torch.rand

        def draw(shape, *args, **kwargs):
            if not isinstance(shape, tuple):
                return rand(shape, *args, **kwargs)
            values = torch.ones(shape)
            values[:, -1] = 0.0 if next(self.masked) else 1.0
            return values
        monkeypatch.setattr(torch, 'rand', draw)


class Shift(nn.Module):
    def __init__(self):
        super().__init__()
        self.by = nn.Parameter(torch.tensor(2.0))
        self.target = None

    def forward(self, x, *_):
        return self.target + self.by


def imputation(monkeypatch, masked, batches, **more):
    exp = bare(Exp_Imputation, Shift(), task_name='imputation', learning_rate=0.0, **more)
    truth = torch.randn(1, 4, 2)
    exp.model.target = truth
    Masks(monkeypatch, masked)
    return exp, [(truth, truth, torch.zeros(1, 4, 1), torch.zeros(1, 4, 1))] * batches


def test_a_validation_batch_without_a_masked_value_does_not_count(work, monkeypatch):
    exp, batches = imputation(monkeypatch, [True, False, True], 3)
    assert exp.vali(None, batches, nn.MSELoss()) == pytest.approx(4)  # 2 squared; the empty batch had no error to tell


def test_a_training_batch_without_a_masked_value_does_not_count(work, monkeypatch, capsys):
    exp, batches = imputation(monkeypatch, [True, False] + [True] * 2, 2, train_epochs=1)
    steps, step = [], torch.optim.Adam.step
    monkeypatch.setattr(torch.optim.Adam, 'step', lambda self, *args, **kwargs: (steps.append(1), step(self, *args, **kwargs))[1])
    exp._get_data = lambda flag: (None, batches if flag == 'train' else batches[:1])
    exp.train('run')
    assert 'Train Loss: 4.0000000 Vali Loss: 4.0000000 Test Loss: 4.0000000' in capsys.readouterr().out
    assert len(steps) == 1, 'a batch without an error moved the optimizer'


def test_a_skipped_batch_leaves_no_loss_of_its_own_to_the_next(work, monkeypatch):
    # a model with a routing loss keeps one per GPU until a step uses them. Two windows, one per GPU; then one window
    class Routed(Shift):
        def __init__(self):
            super().__init__()
            self.auxiliary, self.router = Auxiliary(), nn.Parameter(torch.zeros(2))

        def forward(self, x, *_):
            if self.training:
                self.auxiliary.update({f'cuda:{gpu}': self.router[gpu] * 1.0 for gpu in range(len(x))})
            return x * 0 + self.by
    exp = bare(Exp_Imputation, Routed(), task_name='imputation', learning_rate=0.0, train_epochs=1)
    Masks(monkeypatch, [False, True, True, True])
    batches = [(torch.randn(size, 4, 2), None, torch.zeros(size, 4, 1), None) for size in (2, 1)]
    exp._get_data = lambda flag: (None, batches if flag == 'train' else batches[1:])
    grads, step = [], torch.optim.Adam.step
    monkeypatch.setattr(torch.optim.Adam, 'step', lambda self, *args, **kwargs: (
        grads.append(exp.model.router.grad.tolist()), step(self, *args, **kwargs))[1])
    exp.train('run')
    assert grads == [[1.0, 0.0]], 'the step used the loss of the skipped batch'
    assert not exp.model.auxiliary


# --- two runs of one name -----------------------------------------------------------------------------------------------

@every_task
def test_a_run_tests_the_weights_it_trained_while_another_of_its_name_trains(work, monkeypatch, capsys, task):
    # The name of a run holds neither its seed nor its learning rate, so a sweep started in parallel shares one folder. Here a
    # second run trains from start to end right after the first saved its best epoch
    def run():
        torch.manual_seed(1), np.random.seed(1)
        exp = experiment(task, train_epochs=1)
        weights = {name: value.clone() for name, value in exp.train('run').state_dict().items()}
        capsys.readouterr()
        exp.test('run')
        return weights, capsys.readouterr().out, [file.read_text() for file in work.glob('m4_results/*/*.csv')]

    weights, said, forecasts = run()
    save, other = EarlyStopping.save_checkpoint, []

    def overtaken(self, *given):
        save(self, *given)
        if not other:
            other.append(None)
            numpy_state = np.random.get_state()
            with torch.random.fork_rng():
                other[0] = experiment(task, train_epochs=1, learning_rate=0.5).train('run').state_dict()
            np.random.set_state(numpy_state)
    monkeypatch.setattr(EarlyStopping, 'save_checkpoint', overtaken)
    got = run()
    assert not same(other[0], weights), 'precondition: the second run trained other weights'
    assert same(tslib.load_model('checkpoints/run').state_dict(), other[0]), 'precondition: the folder holds the second run'
    assert same(got[0], weights), 'the run returns other weights than the same run alone'
    assert got[1:] == (said, forecasts), 'the run reports other numbers than the same run alone'


@every_task
def test_a_run_of_no_epoch_does_not_pass_off_the_checkpoint_of_an_earlier_one_as_its_own(work, task):
    experiment(task).train('run')
    with pytest.raises(ValueError, match='--train_epochs.*--is_training 0'):
        experiment(task, train_epochs=0).train('run')


@pytest.mark.parametrize('lradj', ['TST', 'segrnn', 'micn', 'constant', 'warmup_cosine'])
def test_a_schedule_per_step_leaves_the_reason_for_refusing_a_run_of_no_epoch(work, lradj):
    with pytest.raises(ValueError, match='--train_epochs.*--is_training 0'):
        experiment('long_term_forecast', train_epochs=0, lradj=lradj).train('run')


def test_the_best_weights_come_back_with_the_state_that_is_no_tensor(tmp_path):
    # torch, Module.get_extra_state: a state dict may hold any picklable object of a module
    class Counts(nn.Linear):
        seen = {'epochs': [1]}

        def get_extra_state(self):
            return self.seen

        def set_extra_state(self, state):
            self.seen = state
    model, stopping = Counts(1, 1), EarlyStopping()
    with torch.no_grad():
        model.weight.fill_(3)
        stopping(0.5, model, tmp_path)
        model.weight.fill_(4)
        model.seen['epochs'].append(2)
    stopping.restore(model, 'cpu')
    assert model.weight.item() == 3 and model.seen == {'epochs': [1]}


@pytest.fixture
def raced(monkeypatch):
    """Another run creates every folder right before this one does; the names of the folders."""
    names, makedirs = [], os.makedirs

    def second(path, *how, **more):
        if os.path.dirname(os.path.normpath(path)) and not os.path.isdir(path):  # makedirs calls itself for the folder above
            names.append(os.path.normpath(path))
            makedirs(path)
        return makedirs(path, *how, **more)
    monkeypatch.setattr(os, 'makedirs', second)
    return names


@every_task
def test_two_first_runs_may_create_a_folder_at_the_same_time(work, raced, task):
    exp = experiment(task, train_epochs=1)
    exp.train('run')
    exp.test('run')
    results = {'short_term_forecast': ['m4_results/DLinear'], 'anomaly_detection': []}.get(task, ['results/run'])
    assert raced == ['checkpoints/run', 'test_results/run', *results]


def test_two_first_zero_shot_runs_may_create_a_folder_at_the_same_time(work, raced):
    class Last(nn.Module):
        def forward(self, x, *_):
            return x[:, -1:].expand(-1, 4, -1)
    exp = bare(Exp_Zero_Shot_Forecast, Last())
    exp.args = arguments('long_term_forecast', task_name='zero_shot_forecast')
    exp.test('run')
    assert raced == ['test_results/run', 'results/run']


def test_the_best_weights_come_back_as_from_their_checkpoint(tmp_path):
    # the file holds a computed tensor and keeps two modules on one state; what comes back from memory does so too
    class Keeper(nn.Linear):
        def __init__(self, state):
            super().__init__(2, 2)
            self.state = state

        def get_extra_state(self):
            return self.state

        def set_extra_state(self, state):
            self.state = state
    weight = nn.Parameter(torch.tensor([3.]))
    shared = {'square': weight ** 2, 'seen': 1}
    model, stopping = nn.DataParallel(nn.Sequential(Keeper(shared), Keeper(shared))), EarlyStopping()
    stopping(0.5, model, tmp_path)
    shared.update(square=weight * 0, seen=9)
    with torch.no_grad():
        [value.zero_() for value in model.parameters()]
    stopping.restore(model, 'cpu')
    file, got = torch.load(tmp_path / 'checkpoint.pth', weights_only=True), model.state_dict()
    assert file.keys() == got.keys() and all(torch.equal(got[name], value) for name, value in file.items() if torch.is_tensor(value))
    one, two = model.module
    assert one.state['square'].item() == 9 and one.state['seen'] == 1
    assert one.state is two.state, 'a count of one module is one of the other'


def test_the_best_weights_go_through_the_loader_of_a_model(tmp_path):
    class Squared(nn.Linear):  # its square is in no checkpoint: its loader works it out, which a wrapper around the model does not call
        square = None

        def load_state_dict(self, *state, **how):
            done = super().load_state_dict(*state, **how)
            self.square = self.weight.item() ** 2
            return done
    model, stopping = nn.DataParallel(Squared(1, 1)), EarlyStopping()
    with torch.no_grad():
        model.module.weight.fill_(3)
        stopping(0.5, model, tmp_path)
        model.module.weight.fill_(4)
    stopping.restore(model, 'cpu')
    assert model.module.weight.item() == 3 and model.module.square == 9


class Holder(nn.Module):  # nothing but a state of its own
    def __init__(self, state):
        super().__init__()
        self.state = state

    def get_extra_state(self):
        return self.state

    def set_extra_state(self, state):
        self.state = state


def test_the_best_state_comes_back_on_the_device_of_the_run(tmp_path):
    # a module may keep a copy of its table on the CPU for the checkpoint; the meta device stands in for a GPU
    model, stopping = Holder({'table': torch.ones(2)}), EarlyStopping()
    stopping(0.5, model, tmp_path)
    stopping.restore(model, torch.device('meta'))
    assert model.state['table'].device.type == 'meta'


def test_a_state_that_no_checkpoint_gives_back_stops_the_run(tmp_path):  # rather than leave a folder that load_model cannot read
    model, stopping = Holder({'day': pd.Timestamp('2024-01-01').date()}), EarlyStopping()
    stopping(0.5, model, tmp_path)
    with pytest.raises(pickle.UnpicklingError, match='datetime.date'):
        load_weights(model, tmp_path / 'checkpoint.pth')
    with pytest.raises(pickle.UnpicklingError, match='datetime.date'):
        stopping.restore(model, 'cpu')
