"""What a run reports and how it is seeded. Expected values are computed here from the file, the saved forecasts
and the definitions of the errors, not taken from the report's own code."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import tslib
from tslib.utils import report

ROOT = Path(__file__).resolve().parent.parent
ROWS, SEQ, PRED, BATCH = 300, 48, 12, 32
TRAIN, TEST = int(ROWS * 0.7), int(ROWS * 0.2)  # the split of --data custom: 70 % training, 20 % test, the rest validation
VAL_WINDOWS, TEST_WINDOWS = ROWS - TRAIN - TEST - PRED + 1, TEST - PRED + 1  # each split starts SEQ rows early


def cli(work, *words, model='DLinear', training=1):
    line = (f'--task_name long_term_forecast --is_training {training} --model_id t --model {model} --data custom --root_path ./ '
            f'--data_path data.csv --features M --target c --freq h --seq_len {SEQ} --label_len 24 --pred_len {PRED} '
            f'--enc_in 3 --dec_in 3 --c_out 3 --d_model 16 --d_ff 32 --n_heads 2 --batch_size {BATCH} --learning_rate 0.01').split()
    done = subprocess.run([sys.executable, '-m', 'tslib.cli', *line, *words], cwd=work,
                          env={**os.environ, 'PYTHONPATH': str(ROOT)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def folder(tmp_path_factory, name):
    work = tmp_path_factory.mktemp(name)
    hours = np.arange(ROWS)
    noise = np.random.default_rng(0).normal(scale=0.3, size=(ROWS, 3))
    frame = pd.DataFrame(np.sin(hours[:, None] / [3.0, 5.0, 8.0]) * [1, 10, 100] + [50, -20, 5] + noise, columns=list('abc'))
    frame.insert(0, 'date', pd.date_range('2024-01-01', periods=ROWS, freq='h'))
    frame.to_csv(work / 'data.csv', index=False)
    return work, frame[list('abc')].to_numpy()


def weights(work):
    return torch.load(next((work / 'checkpoints').iterdir()) / 'checkpoint.pth', weights_only=True)


def read(work):
    path = next((work / 'results').iterdir()) / 'run.json'
    assert path.exists(), 'the run wrote no run.json'
    return json.loads(path.read_text())


@pytest.fixture(scope='module')
def run(tmp_path_factory):  # four epochs with a report; returns (folder, the file's values, the report)
    work, values = folder(tmp_path_factory, 'report')
    cli(work, '--train_epochs', '4', '--patience', '4', '--report')
    return work, values, read(work)


def test_every_test_window_is_forecast_and_scored(run):  # 49 windows in batches of 32: none is dropped
    work, _, told = run
    assert TEST_WINDOWS % BATCH, 'precondition: the last batch is not full'
    assert np.load(next((work / 'results').iterdir()) / 'pred.npy').shape == (TEST_WINDOWS, PRED, 3)
    assert told['test']['windows'] == TEST_WINDOWS and told['val']['windows'] == VAL_WINDOWS


def test_the_report_gives_the_errors_of_the_saved_forecasts_overall_per_channel_and_per_step(run):
    work, _, told = run
    results = next((work / 'results').iterdir())
    gap = np.load(results / 'pred.npy').astype(np.float64) - np.load(results / 'true.npy')
    test = told['test']
    assert test['mse'] == pytest.approx((gap ** 2).mean(), rel=1e-5) and test['mae'] == pytest.approx(np.abs(gap).mean(), rel=1e-5)
    assert test['mse_per_channel'] == pytest.approx((gap ** 2).mean(axis=(0, 1)), rel=1e-5)
    assert test['mae_per_channel'] == pytest.approx(np.abs(gap).mean(axis=(0, 1)), rel=1e-5)
    assert test['mse_per_step'] == pytest.approx((gap ** 2).mean(axis=(0, 2)), rel=1e-5)
    assert test['mae_per_step'] == pytest.approx(np.abs(gap).mean(axis=(0, 2)), rel=1e-5)
    assert len(test['mse_per_channel']) == 3 and len(test['mse_per_step']) == PRED
    assert np.ptp(test['mse_per_channel']) > 0, 'precondition: the channels differ'
    assert test['mse'] == pytest.approx(np.load(results / 'metrics.npy')[1], rel=1e-5), 'not the number run.py prints'


def test_the_validation_errors_are_those_of_the_saved_model_on_the_validation_windows(run):
    work, values, told = run
    mean, std = values[:TRAIN].mean(0), values[:TRAIN].std(0)  # the scaler: fitted on the training rows
    rows = ((values - mean) / std)[TRAIN - SEQ:ROWS - TEST]
    model = tslib.load_model(next((work / 'checkpoints').iterdir()))
    starts = range(len(rows) - SEQ - PRED + 1)
    assert len(starts) == VAL_WINDOWS
    past = torch.tensor(np.stack([rows[i:i + SEQ] for i in starts]), dtype=torch.float32)
    truth = np.stack([rows[i + SEQ:i + SEQ + PRED] for i in starts])
    gap = tslib.forecast(model, past).detach().numpy().astype(np.float64) - truth
    assert told['val']['mse'] == pytest.approx((gap ** 2).mean(), rel=1e-4)
    assert told['val']['mae_per_channel'] == pytest.approx(np.abs(gap).mean(axis=(0, 1)), rel=1e-4)
    assert told['val']['mse_per_step'] == pytest.approx((gap ** 2).mean(axis=(0, 2)), rel=1e-4)


def test_the_report_has_the_losses_of_every_epoch_and_the_epoch_of_the_saved_weights(run):
    _, _, told = run
    history = told['history']
    assert [epoch['epoch'] for epoch in history] == [1, 2, 3, 4]
    assert all(set(epoch) >= {'train', 'val', 'test'} and epoch['train'] > 0 for epoch in history)
    losses = [epoch['val'] for epoch in history]
    assert len(set(losses)) == 4, 'precondition: no two epochs tie'
    assert told['best_epoch'] == int(np.argmin(losses)) + 1
    assert VAL_WINDOWS <= BATCH, 'precondition: one validation batch, so the loss of an epoch is the error of all windows'
    assert history[told['best_epoch'] - 1]['val'] == pytest.approx(told['val']['mse'], rel=1e-4), 'the saved weights are another epoch\'s'


def test_the_report_names_the_arguments_the_seed_and_the_code(run):
    _, _, told = run
    assert told['args']['model'] == 'DLinear' and told['args']['pred_len'] == PRED and told['args']['learning_rate'] == 0.01
    assert told['seed'] == 2021, 'run.py without --run_seed seeds with 2021'
    assert told['revision'] is None or re.fullmatch(r'[0-9a-f]{40}(-dirty)?', told['revision'])
    assert told['torch'] == torch.__version__


def test_without_the_flag_a_run_writes_no_report(tmp_path_factory):
    work, _ = folder(tmp_path_factory, 'plain')
    cli(work, '--train_epochs', '1')
    assert sorted(path.name for path in next((work / 'results').iterdir()).iterdir()) == ['metrics.npy', 'pred.npy', 'true.npy']


def test_a_test_only_run_reports_the_errors_without_a_history(run, tmp_path_factory):
    work, _, first = run
    cli(work, '--train_epochs', '4', '--patience', '4', '--report', training=0)
    again = read(work)
    assert again['history'] is None and again['best_epoch'] is None
    for split in ('val', 'test'):
        assert again[split]['windows'] == first[split]['windows']
        assert again[split]['mse'] == pytest.approx(first[split]['mse'], rel=1e-6)
        assert again[split]['mae_per_step'] == pytest.approx(first[split]['mae_per_step'], rel=1e-6)


@pytest.mark.parametrize('model', ['DLinear', 'iTransformer', 'PatchTST', 'TSMixer', 'Informer'])
def test_the_same_seed_gives_the_same_weights_and_another_seed_others(tmp_path_factory, model):
    runs = {}
    for name, seed in [('a', '7'), ('b', '7'), ('c', '8')]:
        work, _ = folder(tmp_path_factory, name)
        cli(work, '--train_epochs', '2', '--run_seed', seed, model=model)
        runs[name] = weights(work)
    assert all(torch.equal(runs['a'][name], runs['b'][name]) for name in runs['a']), 'two runs with one seed differ'
    assert any(not torch.equal(runs['a'][name], runs['c'][name]) for name in runs['a']), 'the seed changes nothing'


def test_without_run_seed_a_run_is_the_run_of_seed_2021(tmp_path_factory):
    runs = []
    for words in ([], ['--run_seed', '2021']):
        work, _ = folder(tmp_path_factory, 'default')
        cli(work, '--train_epochs', '1', '--report', *words, model='iTransformer')
        runs.append((weights(work), read(work)['seed']))
    assert all(torch.equal(runs[0][0][name], runs[1][0][name]) for name in runs[0][0]) and runs[0][1] == runs[1][1] == 2021


def test_deterministic_turns_on_torchs_deterministic_algorithms(monkeypatch):
    class Done:
        __init__ = train = test = lambda self, *args, **kwargs: None

    monkeypatch.setattr('tslib.exp.exp_long_term_forecasting.Exp_Long_Term_Forecast', Done)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    words = ['run.py', '--task_name', 'long_term_forecast', '--is_training', '1', '--model_id', 'd', '--model', 'DLinear',
             '--data', 'custom', '--gpu_type', 'cpu']
    from tslib import cli as command
    try:
        monkeypatch.setattr(sys, 'argv', words)
        command.main()
        assert not torch.are_deterministic_algorithms_enabled(), 'precondition: off without the flag'
        monkeypatch.setattr(sys, 'argv', words + ['--deterministic'])
        command.main()
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(False)


def git(folder, *words):
    return subprocess.run(['git', '-C', str(folder), '-c', 'user.name=t', '-c', 'user.email=t@example.org', *words],
                          capture_output=True, text=True, check=True).stdout.strip()


def test_revision_is_the_commit_of_the_checkout_and_says_when_tracked_files_differ(tmp_path, monkeypatch):
    git(tmp_path, 'init', '-q')
    (tmp_path / 'file.txt').write_text('one')
    git(tmp_path, 'add', 'file.txt')
    git(tmp_path, 'commit', '-q', '-m', 'one')
    sha = git(tmp_path, 'rev-parse', 'HEAD')
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    assert re.fullmatch(r'[0-9a-f]{40}', sha) and report.revision() == sha
    (tmp_path / 'results.npy').write_text('a result, not code')
    assert report.revision() == sha, 'an untracked file is not a change of the code'
    (tmp_path / 'file.txt').write_text('two')
    assert report.revision() == sha + '-dirty'


def test_revision_of_an_installed_package_is_the_commit_pip_installed(tmp_path, monkeypatch):
    class Installed:
        def read_text(self, name):
            return json.dumps({'url': 'https://example.org/x.git', 'vcs_info': {'vcs': 'git', 'commit_id': 'c' * 40}}) if name == 'direct_url.json' else None

    monkeypatch.setattr(report, 'ROOT', tmp_path)  # no checkout: site-packages
    monkeypatch.setattr(report.metadata, 'distribution', lambda name: Installed())
    assert report.revision() == 'c' * 40


def test_revision_is_none_where_the_code_has_no_known_commit(tmp_path, monkeypatch):
    def missing(name):
        raise report.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(report, 'ROOT', tmp_path)
    monkeypatch.setattr(report.metadata, 'distribution', missing)
    assert report.revision() is None


@pytest.mark.parametrize('model', ['DLinear', 'Informer'])  # Informer also draws in its forward pass
def test_the_report_changes_no_later_run_of_itr(tmp_path_factory, model):
    runs = []
    for words in ([], ['--report']):
        work, _ = folder(tmp_path_factory, 'itr')
        cli(work, '--train_epochs', '1', '--itr', '2', *words, model=model)
        later = sorted((work / 'checkpoints').iterdir())[-1]
        assert later.name.endswith('_1'), 'precondition: the second run of the call'
        runs.append((torch.load(later / 'checkpoint.pth', weights_only=True),
                     np.load(work / 'results' / later.name / 'pred.npy')))
    assert all(torch.equal(runs[0][0][name], runs[1][0][name]) for name in runs[0][0]), 'the report moved the next run'
    assert np.array_equal(runs[0][1], runs[1][1])


def test_the_report_of_a_diverged_run_is_strict_json(tmp_path, monkeypatch):  # RFC 8259 has no NaN: null instead
    from tests.test_bughunt_exp import bare, forecast_args
    from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    class Diverged(torch.nn.Module):
        def forward(self, x, *_):
            return x[:, -2:, :] * float('nan')
    hours = np.arange(100)
    pd.DataFrame({'date': pd.date_range('2024-01-01', periods=100, freq='h'), 'x0': np.sin(hours / 4),
                  'x1': np.exp(hours / 20)}).to_csv(tmp_path / 'tiny.csv', index=False)
    monkeypatch.chdir(tmp_path)
    bare(Exp_Long_Term_Forecast, Diverged(), report=True, **forecast_args(tmp_path)).test('diverged')

    def refuse(constant):
        raise ValueError(f'{constant} is not JSON')
    told = json.loads((tmp_path / 'results' / 'diverged' / 'run.json').read_text(), parse_constant=refuse)
    assert told['test']['windows'] > 0 and told['test']['mse'] is None and told['test']['mse_per_step'][0] is None
