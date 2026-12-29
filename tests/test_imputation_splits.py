"""Imputation scores the values of its own split: a window of validation or test holds no row of an earlier one.

The tables hold their row number, so a window says which rows it is made of.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from tslib import default_args
from tslib.data_provider.data_factory import data_provider
from tslib.exp.exp_imputation import Exp_Imputation

MONTH = 30 * 24
SPLITS = {  # the ETT papers' 12, 4 and 4 months; 70, 10 and 20 % of a custom table
    'ETTh1': {'train': (0, 12 * MONTH), 'val': (12 * MONTH, 16 * MONTH), 'test': (16 * MONTH, 20 * MONTH)},
    'ETTh2': {'train': (0, 12 * MONTH), 'val': (12 * MONTH, 16 * MONTH), 'test': (16 * MONTH, 20 * MONTH)},
    'ETTm1': {'train': (0, 48 * MONTH), 'val': (48 * MONTH, 64 * MONTH), 'test': (64 * MONTH, 80 * MONTH)},
    'ETTm2': {'train': (0, 48 * MONTH), 'val': (48 * MONTH, 64 * MONTH), 'test': (64 * MONTH, 80 * MONTH)},
    'custom': {'train': (0, 140), 'val': (140, 160), 'test': (160, 200)},
}


def args_of(root, data, task_name, rows=None, **given):
    rows = rows or SPLITS[data]['test'][1] + 50 * (data != 'custom')  # an ETT file goes on after the 20 months
    step = '15min' if data.startswith('ETTm') else 'h'
    pd.DataFrame({'date': pd.date_range('2024-01-01', periods=rows, freq=step), 'OT': np.arange(float(rows))}
                 ).to_csv(root / 'data.csv', index=False)
    return default_args(**{**dict(task_name=task_name, data=data, root_path=str(root), data_path='data.csv', features='S',
                                  embed='fixed', seq_len=16, label_len=0, pred_len=0, num_workers=0), **given})


def rows_of(data_set, part=0):
    windows = np.stack([data_set[i][part][:, 0] for i in range(len(data_set))])
    return data_set.inverse_transform(windows.reshape(-1, 1)).round().astype(int).reshape(windows.shape)


@pytest.mark.parametrize('data, flag, pred_len', [(data, flag, 0) for data in SPLITS for flag in ('train', 'val', 'test')] + [
    (data, flag, pred_len) for data in ('ETTh1', 'ETTm1', 'custom') for flag in ('val', 'test') for pred_len in (4, 96)])
def test_imputation_windows_cover_exactly_their_split(tmp_path, data, flag, pred_len):
    # imputation reads and scores the input window only: --pred_len, 96 by default, takes no row away
    data_set, loader = data_provider(args_of(tmp_path, data, 'imputation', pred_len=pred_len), flag)
    assert sum(len(batch[0]) for batch in loader) == len(data_set)
    first, end = SPLITS[data][flag]
    rows = rows_of(data_set)
    assert (rows.min(), rows.max()) == (first, end - 1), f'{flag} holds rows {first} to {end - 1}'
    assert np.array_equal(rows, np.arange(first, end - 15)[:, None] + np.arange(16))  # every window once, in order
    hours = np.stack([data_set[i][2][:, 3] for i in range(len(data_set))])
    assert np.array_equal(hours, rows // (4 if data.startswith('ETTm') else 1) % 24)  # the dates move with them


@pytest.mark.parametrize('flag', ['train', 'val', 'test'])
@pytest.mark.parametrize('data', SPLITS)
def test_a_forecast_still_reads_its_history_before_the_split(tmp_path, data, flag):
    # a forecast is scored on its targets only: the first one is the split's first row, its history lies before
    data_set, _ = data_provider(args_of(tmp_path, data, 'long_term_forecast', pred_len=4), flag)
    first, end = SPLITS[data][flag]
    first += 16 * (flag == 'train')
    assert np.array_equal(rows_of(data_set, 1), np.arange(first, end - 3)[:, None] + np.arange(4))
    assert np.array_equal(rows_of(data_set)[:, -1], np.arange(first, end - 3) - 1)


def test_imputation_training_windows_stay_those_of_before(tmp_path):
    data_set, _ = data_provider(args_of(tmp_path, 'custom', 'imputation', pred_len=4), 'train')
    assert np.array_equal(rows_of(data_set), np.arange(140 - 16 - 4 + 1)[:, None] + np.arange(16))


@pytest.mark.parametrize('pred_len', [0, 16, 96])
def test_the_imputation_run_scores_every_row_of_the_test_split_and_no_other(tmp_path, monkeypatch, pred_len):
    class Copy(torch.nn.Module):
        def forward(self, x, *_):
            return x

    args = args_of(tmp_path, 'custom', 'imputation', pred_len=pred_len)
    monkeypatch.chdir(tmp_path)
    exp = Exp_Imputation.__new__(Exp_Imputation)
    exp.args, exp.device, exp.model = args, torch.device('cpu'), Copy()
    exp.test('run')
    scaler = data_provider(args, 'test')[0].scaler
    rows = scaler.inverse_transform(np.load('results/run/true.npy').reshape(-1, 1)).round().astype(int)
    assert sorted(set(rows.ravel())) == list(range(160, 200))


@pytest.mark.parametrize('task_name, pred_len, rows, flag, held, needed', [
    ('imputation', 0, 150, 'val', 15, 16), ('imputation', 96, 75, 'test', 15, 16), ('imputation', 60, 100, 'train', 70, 76),
    ('long_term_forecast', 16, 150, 'val', 31, 32)])
def test_a_split_shorter_than_a_window_is_refused_by_name(tmp_path, task_name, pred_len, rows, flag, held, needed):
    with pytest.raises(ValueError, match=f'{flag} .*{held} rows.*{needed}.*--seq_len'):
        data_provider(args_of(tmp_path, 'custom', task_name, rows=rows, pred_len=pred_len), flag)


@pytest.mark.parametrize('pred_len', [0, 96])
def test_a_split_of_one_window_is_enough(tmp_path, pred_len):
    data_set, loader = data_provider(args_of(tmp_path, 'custom', 'imputation', rows=160, pred_len=pred_len), 'val')
    assert len(data_set) == 1 and rows_of(data_set)[0].tolist() == list(range(112, 128))
    assert len(list(loader)) == 1
