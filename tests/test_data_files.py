"""Which files a run reads: the ones in --root_path, and the hub's only if the data set is not there at all.

The Hugging Face hub is stubbed: it places files as hf_hub_download does (local_dir/filename) and records the requests.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from tslib import default_args
from tslib.data_provider import data_loader, m4
from tslib.data_provider.data_factory import data_provider
from tslib.data_provider.m4 import M4Meta
from tslib.data_provider.uea import collate_fn, padding_mask
from tslib.exp.exp_classification import Exp_Classification
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.layers.Embed import TimeFeatureEmbedding, time_feature_dim
from tslib.models import TiDE
from tslib.models.TemporalFusionTransformer import get_known_len
from tslib.utils.m4_summary import M4Summary
from tslib.utils.timefeatures import time_features


def write_ts(root, name, split, series):
    """A list per sample, or its text with several channels; the samples' classes alternate between a and b."""
    root.mkdir(exist_ok=True, parents=True)
    lines = [(values if isinstance(values, str) else ','.join(map(str, values))) + ':' + 'ab'[i % 2] for i, values in enumerate(series)]
    (root / f'{name}_{split}.ts').write_text(f'@problemName {name}\n@timestamps false\n@univariate false\n'
                                             '@classLabel true a b\n@data\n' + '\n'.join(lines) + '\n')


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """The hub's folder; hub.asked lists what was requested."""
    folder, asked = tmp_path / 'hub', []

    def download(repo_id=None, filename=None, repo_type=None, local_dir=None, **_):
        assert repo_id == 'thuml/Time-Series-Library' and repo_type == 'dataset'
        asked.append(filename)
        if local_dir is None:
            return str(folder / filename)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((folder / filename).read_bytes())
        return str(target)

    def load(repo_id, name=None):
        asked.append(name)
        return {path.stem: SimpleNamespace(to_pandas=lambda path=path: pd.read_csv(path))
                for path in sorted((folder / name).glob('*.csv'))}

    monkeypatch.setattr(data_loader, 'hf_hub_download', download)
    monkeypatch.setattr(m4, 'hf_hub_download', download)
    monkeypatch.setattr(data_loader, 'load_dataset', load)
    return SimpleNamespace(folder=folder, asked=asked)


# --- classification ---------------------------------------------------------------------------------------------------

def uea(root, flag, model_id):
    args = default_args(task_name='classification', data='UEA', model_id=model_id, root_path=str(root), num_workers=0)
    return data_provider(args, flag)[0]


@pytest.mark.parametrize('model_id', ['experiment1', 'Heartbeat'])
def test_model_id_is_only_a_name_when_the_files_are_there(tmp_path, hub, model_id):
    # run.py --root_path: "root path of the data file"; --model_id: "model id". The hub has a set of that name too.
    root = tmp_path / 'data'
    write_ts(root, 'Heartbeat', 'TRAIN', [[1, 2, 3], [2, 3, 5]]), write_ts(root, 'Heartbeat', 'TEST', [[4, 5, 6]] * 3)
    for split in ('TRAIN', 'TEST'):
        write_ts(hub.folder / model_id, model_id, split, [[9, 9, 9, 8]] * 5)
    assert [len(uea(root, flag, model_id)) for flag in ('TRAIN', 'TEST')] == [2, 3]
    assert hub.asked == []


def test_model_id_picks_among_several_local_sets(tmp_path, hub):
    write_ts(tmp_path, 'One', 'TRAIN', [[1, 2, 3]] * 2), write_ts(tmp_path, 'Two', 'TRAIN', [[1, 2, 3]] * 4)
    assert [len(uea(tmp_path, 'TRAIN', name)) for name in ('One', 'Two')] == [2, 4]
    with pytest.raises(ValueError, match="One.*Two.*--model_id"):
        uea(tmp_path, 'TRAIN', 'experiment1')
    with pytest.raises(FileNotFoundError, match='One_TEST.ts'):
        uea(tmp_path, 'TEST', 'One')
    (tmp_path / 'One_TRAIN.ts').rename(tmp_path / 'One_train.ts')
    assert len(uea(tmp_path, 'TRAIN', 'One')) == 2
    assert hub.asked == []


@pytest.mark.parametrize('model_id, file', [('.Heartbeat', '.Heartbeat_TRAIN.ts'), ('Heartbeat', 'Heartbeat_train.ts'), ('run7', 'Heartbeat_train.ts'),
                                            ('sets/Heartbeat', 'sets/Heartbeat_TRAIN.ts')])
def test_a_readable_local_file_is_found_however_it_is_spelt(tmp_path, hub, model_id, file):
    # the file --model_id names is read before any search of the folder, which would miss the one in a subfolder (and on
    # macOS other spellings of the same file); macOS' own ._ companions are no data set
    (tmp_path / 'sets').mkdir()
    write_ts(tmp_path, 'Heartbeat', 'TRAIN', [[1, 2, 3], [2, 3, 5]])
    (tmp_path / 'Heartbeat_TRAIN.ts').rename(tmp_path / file)
    (tmp_path / '._Heartbeat_TRAIN.ts').write_text('')
    assert len(uea(tmp_path, 'TRAIN', model_id)) == 2 and hub.asked == []


@pytest.mark.parametrize('model_id', ['experiment1', 'Heartbeat'])
def test_a_missing_split_is_named_and_not_taken_from_the_hub(tmp_path, hub, model_id):
    write_ts(tmp_path, 'Heartbeat', 'TRAIN', [[1, 2, 3], [2, 3, 5]])
    for name in {model_id, 'Heartbeat'}:
        write_ts(hub.folder / name, name, 'TEST', [[9, 9, 9]] * 5)
    with pytest.raises(FileNotFoundError, match='Heartbeat_TEST.ts'):
        uea(tmp_path, 'TEST', model_id)
    assert hub.asked == []


@pytest.mark.parametrize('other', [True, False])
def test_both_splits_of_a_run_come_from_one_data_set(tmp_path, hub, other):
    # the accuracy of a run is that of its own test split: another set in the folder above is none
    write_ts(tmp_path / 'sets', 'Heartbeat', 'TRAIN', [[1, 2, 3], [2, 3, 5]])
    if other:
        write_ts(tmp_path, 'Other', 'TRAIN', [[7, 8, 9]] * 2), write_ts(tmp_path, 'Other', 'TEST', [[7, 8, 9]] * 4)
    write_ts(hub.folder / 'sets/Heartbeat/sets', 'Heartbeat', 'TEST', [[9, 9, 9]] * 5)
    exp = Exp_Classification.__new__(Exp_Classification)
    exp.args = default_args(task_name='classification', data='UEA', model_id='sets/Heartbeat', root_path=str(tmp_path), num_workers=0)
    assert len(exp._get_data('TRAIN')[0]) == 2
    with pytest.raises(FileNotFoundError, match='sets/Heartbeat_TEST.ts'):
        exp._get_data('TEST')
    assert hub.asked == []
    write_ts(tmp_path / 'sets', 'Heartbeat', 'TEST', [[4, 5, 6]] * 3)
    assert len(exp._get_data('TEST')[0]) == 3


@pytest.mark.parametrize('model_id', ['run7', 'Heartbeat', 'heartbeat', 'HEARTBEAT'])
def test_a_data_set_is_one_however_its_two_files_are_capitalised(tmp_path, hub, model_id):
    write_ts(tmp_path, 'Heartbeat', 'TRAIN', [[1, 2, 3], [2, 3, 5]]), write_ts(tmp_path, 'heartbeat', 'TEST', [[4, 5, 6]] * 3)
    (tmp_path / 'heartbeat_TEST.ts').rename(tmp_path / 'heartbeat_test.ts')
    assert [len(uea(tmp_path, flag, model_id)) for flag in ('TRAIN', 'TEST')] == [2, 3] and hub.asked == []


def test_an_empty_root_path_is_the_working_directory(tmp_path, monkeypatch, hub):
    write_ts(tmp_path, 'Heartbeat', 'TRAIN', [[1, 2, 3], [2, 3, 5]])
    monkeypatch.chdir(tmp_path)
    assert len(uea('', 'TRAIN', 'Heartbeat')) == 2 and hub.asked == []


@pytest.mark.parametrize('model_id', ['run7', 'Heartbeat'])
@pytest.mark.parametrize('names', [['Heartbeat_TRAIN.ts', 'Heartbeat_train.ts'], ['Heartbeat_train.ts', 'Heartbeat_TRAIN.ts']])
def test_two_files_for_one_split_are_refused_in_any_order(tmp_path, monkeypatch, hub, model_id, names):
    # the listing is stubbed: a disk that ignores case cannot hold both files, and no disk promises an order
    write_ts(tmp_path, 'Heartbeat', 'TRAIN', [[1, 2, 3], [2, 3, 5]])
    listdir = os.listdir
    monkeypatch.setattr(os, 'listdir', lambda path='.': names if Path(path) == tmp_path else listdir(path))
    with pytest.raises(ValueError, match='Heartbeat_TRAIN.ts, Heartbeat_train.ts'):
        uea(tmp_path, 'TRAIN', model_id)
    assert hub.asked == []


@pytest.mark.parametrize('folder', ['empty', 'absent'])
def test_classification_without_local_files_downloads_the_set_named_by_model_id(tmp_path, hub, folder):
    (tmp_path / 'empty').mkdir()
    write_ts(hub.folder / 'Heartbeat', 'Heartbeat', 'TRAIN', [[1, 2, 3]] * 4)
    assert len(uea(tmp_path / folder, 'TRAIN', 'Heartbeat')) == 4
    assert hub.asked == ['Heartbeat/Heartbeat_TRAIN.ts']


# --- anomaly detection ------------------------------------------------------------------------------------------------

ANOMALY = {'PSM': ['train.csv', 'test.csv', 'test_label.csv'], 'SWAT': ['swat_train2.csv', 'swat2.csv'],
           **{name: [f'{name}_train.npy', f'{name}_test.npy', f'{name}_test_label.npy'] for name in ('MSL', 'SMAP', 'SMD')}}
ON_THE_HUB = {'PSM': ['PSM-data/train.csv', 'PSM-data/test.csv', 'PSM-label/test.csv'],
              'SWAT': ['SWaT/train.csv', 'SWaT/test.csv'],
              **{name: [f'{name}/{file}' for file in ANOMALY[name]] for name in ('MSL', 'SMAP', 'SMD')}}


def anomaly_tables(rows):
    """Training, test and label table, all different; the last column of a test table is SWaT's label."""
    test = np.random.default_rng(rows).normal(5, 2, size=(rows + 10, 3))
    test[:, 2] = np.arange(rows + 10) % 3 == 0
    return [np.random.default_rng(rows + 1).normal(size=(rows, 3)), test, np.repeat(np.arange(rows + 10)[:, None] % 2, 2, axis=1)]


def write_anomaly(folder, files, rows):
    for file, table in zip(files, anomaly_tables(rows)):
        path = folder / file
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, table) if path.suffix == '.npy' else pd.DataFrame(table).to_csv(path, index=False)


def anomaly(root, data, flag='train', seq_len=5):
    args = default_args(task_name='anomaly_detection', data=data, root_path=str(root), seq_len=seq_len, num_workers=0)
    return data_provider(args, flag)[0]


@pytest.mark.parametrize('data, missing', [(data, file) for data, files in ANOMALY.items() for file in files])
def test_one_missing_anomaly_file_is_named_and_the_rest_not_replaced(tmp_path, hub, data, missing):
    root = tmp_path / 'data'
    write_anomaly(root, ANOMALY[data], rows=30), write_anomaly(hub.folder, ON_THE_HUB[data], rows=70)
    (root / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        anomaly(root, data)
    assert hub.asked == []


@pytest.mark.parametrize('data, left', [(data, file) for data, files in ANOMALY.items() if len(files) == 3 for file in files])
def test_one_anomaly_file_alone_is_not_replaced_either(tmp_path, hub, data, left):
    root = tmp_path / 'data'
    write_anomaly(root, ANOMALY[data], rows=30), write_anomaly(hub.folder, ON_THE_HUB[data], rows=70)
    others = [file for file in ANOMALY[data] if file != left]
    for file in others:
        (root / file).unlink()
    with pytest.raises(FileNotFoundError, match='.*'.join(others)):
        anomaly(root, data)
    assert hub.asked == []


@pytest.mark.parametrize('data', ANOMALY)
def test_anomaly_files_are_read_locally_or_all_downloaded(tmp_path, hub, data):
    write_anomaly(tmp_path / 'data', ANOMALY[data], rows=30), write_anomaly(hub.folder, ON_THE_HUB[data], rows=70)
    columns = {'PSM': slice(1, None), 'SWAT': slice(None, -1)}.get(data, slice(None))  # without time stamp or label
    for folder, rows in (('data', 30), ('empty', 70)):
        got = anomaly(tmp_path / folder, data)
        train, test, labels = anomaly_tables(rows)
        mean, deviation = train[:, columns].mean(0), train[:, columns].std(0)
        assert np.allclose(got.train, (train[:, columns] - mean) / deviation)
        assert np.allclose(got.test, (test[:, columns] - mean) / deviation)
        assert np.allclose(got.test_labels, test[:, -1:] if data == 'SWAT' else labels[:, columns])
        assert bool(hub.asked) == (folder == 'empty')


@pytest.mark.parametrize('data', ANOMALY)
def test_the_test_windows_are_scaled_as_the_training_and_reach_the_last_row(tmp_path, data):
    # the Anomaly Transformer's loaders: the scaler knows the training rows only, and rows // step windows and one more
    write_anomaly(tmp_path, ANOMALY[data], rows=290)
    columns = {'PSM': slice(1, None), 'SWAT': slice(None, -1)}.get(data, slice(None))  # without time stamp or label
    train, test, labels = anomaly_tables(290)  # 300 test rows: SMD steps by 100 and has 3 windows, the others 201
    test = (test[:, columns] - train[:, columns].mean(0)) / train[:, columns].std(0)
    windows = anomaly(tmp_path, data, 'test', seq_len=100)
    assert len(windows) == (3 if data == 'SMD' else 201)
    assert np.allclose(windows[0][0], test[:100], atol=1e-5) and np.allclose(windows[len(windows) - 1][0], test[-100:], atol=1e-5)


# --- M4 ---------------------------------------------------------------------------------------------------------------

M4_FILES = ['M4-info.csv', 'training.npz', 'test.npz']


def write_m4(root, level):
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'M4id': ['Y1', 'Y2'], 'SP': 'Yearly', 'Frequency': 1, 'Horizon': 6}).to_csv(root / 'M4-info.csv')
    for name, length in (('training.npz', 30), ('test.npz', 6)):
        with open(root / name, 'wb') as handle:
            np.save(handle, np.full((2, length), float(level)))
    pd.DataFrame(np.full((2, 6), float(level))).to_csv(root / 'submission-Naive2.csv')


def m4_train(root):
    return data_provider(default_args(task_name='short_term_forecast', data='m4', root_path=str(root), num_workers=0,
                                      seasonal_patterns='Yearly', seq_len=12, label_len=6, pred_len=6), 'train')[0]


@pytest.mark.parametrize('root', ['./my-m4', './dataset/m4', './deep/er/m4/'])
def test_m4_is_downloaded_into_root_path(tmp_path, monkeypatch, hub, root):
    # run.py --root_path: "root path of the data file". ./dataset/m4 is the scripts' folder and worked before.
    monkeypatch.chdir(tmp_path)
    write_m4(hub.folder / 'm4', level=7)
    assert m4_train(root).timeseries[0][0] == 7
    assert sorted(hub.asked) == sorted(f'm4/{name}' for name in M4_FILES)
    left = [path.name for path in tmp_path.rglob('*') if path.is_file() and hub.folder not in path.parents]
    assert sorted(left) == sorted(M4_FILES)  # in root_path, once, and nowhere else
    assert sorted(path.name for path in Path(root).iterdir()) == sorted(M4_FILES) and Path('dataset').exists() == ('dataset' in root)
    m4_train(root)
    assert len(hub.asked) == 3  # the second run reads them


def test_local_m4_files_are_kept(tmp_path, hub):
    write_m4(hub.folder / 'm4', level=7), write_m4(tmp_path / 'mine', level=3)
    assert m4_train(tmp_path / 'mine').timeseries[0][0] == 3 and hub.asked == []


def test_m4_scores_fetch_the_naive_forecast_they_compare_with(tmp_path, monkeypatch, hub):
    # OWA compares with the M4 organisers' Naive2 forecast; the summary runs after all six patterns have trained.
    monkeypatch.chdir(tmp_path)
    write_m4(hub.folder / 'm4', level=7)
    m4_train('./my-m4')
    summary = M4Summary('./m4_results/', './my-m4')
    assert Path(summary.naive_path).resolve() == tmp_path / 'my-m4' / 'submission-Naive2.csv'
    assert Path(summary.naive_path).read_bytes() == (hub.folder / 'm4' / 'submission-Naive2.csv').read_bytes()
    assert hub.asked.count('m4/submission-Naive2.csv') == 1
    M4Summary('./m4_results/', './my-m4')
    assert hub.asked.count('m4/submission-Naive2.csv') == 1


def write_scored_m4(root, hub_root):
    """Two series per pattern in root; on the hub only Naive2, twice the truth; six forecasts alike in ./m4_results."""
    rng = np.random.default_rng(0)
    groups = np.repeat(M4Meta.seasonal_patterns, 2)
    ids = [f'{group[0]}{i % 2 + 1}' for i, group in enumerate(groups)]
    test = [rng.random(M4Meta.horizons_map[group]) + 1 for group in groups]
    root.mkdir(), hub_root.mkdir(parents=True), Path('m4_results').mkdir()
    pd.DataFrame({'M4id': ids, 'SP': groups, 'Frequency': [M4Meta.frequency_map[group] for group in groups],
                  'Horizon': [M4Meta.horizons_map[group] for group in groups]}).to_csv(root / 'M4-info.csv')
    for name, series in (('training.npz', [rng.random(60) + 1 for _ in groups]), ('test.npz', test)):
        with open(root / name, 'wb') as handle:
            np.save(handle, pd.DataFrame(series).to_numpy())
    forecast = pd.DataFrame([2 * values for values in test])
    pd.concat([pd.Series(ids, name='id'), forecast], axis=1).to_csv(hub_root / 'submission-Naive2.csv', index=False)
    for group in M4Meta.seasonal_patterns:
        forecast[groups == group].dropna(axis=1).to_csv(f'm4_results/{group}_forecast.csv', index=False)


def test_m4_scores_work_on_a_folder_that_lacks_only_the_naive_forecast(tmp_path, monkeypatch, hub):
    # the state after a download of before; a forecast equal to Naive2 has OWA 1, and sMAPE of 2t against t is 200 / 3
    monkeypatch.chdir(tmp_path)
    write_scored_m4(tmp_path / 'mine', hub.folder / 'm4')
    for _ in range(2):
        smape, owa, _, _ = M4Summary('./m4_results/', './mine').evaluate()
        assert set(owa.values()) == {1.0} and set(smape.values()) == {66.667}
        assert hub.asked == ['m4/submission-Naive2.csv']  # once


# --- masks and time features ------------------------------------------------------------------------------------------

def test_padding_mask_without_a_length_takes_the_longest():
    lengths = torch.tensor([3, 0, 1])  # docstring: "1 means keep element at this position"
    expected = [[True, True, True], [False, False, False], [True, False, False]]
    try:
        assert padding_mask(lengths).tolist() == expected
    except AttributeError as error:
        pytest.fail(f'the documented default stops: {error}')
    assert padding_mask(lengths, max_len=3).tolist() == expected
    assert padding_mask(lengths, max_len=2).tolist() == [row[:2] for row in expected]
    batch = [(torch.ones(n, 1), torch.zeros(1)) for n in lengths]
    assert collate_fn(batch)[2].tolist() == expected
    assert padding_mask(lengths, max_len=0).shape == (3, 0) == collate_fn(batch, max_len=0)[2].shape


def test_a_series_longer_than_two_bytes_count_is_kept():
    x, _, mask = collate_fn([(torch.ones(40000, 1), torch.zeros(1)), (torch.ones(2, 1), torch.zeros(1))])
    assert x.sum(1).flatten().tolist() == [40000, 2] == mask.sum(1).tolist()


YEARLY = ['A', 'Y', 'YE', 'YE-DEC', '2YE', 'YS', 'YS-JUL', 'AS', 'BYE', 'BYS']  # pandas' names for a yearly step


@pytest.mark.parametrize('freq', YEARLY)
def test_every_yearly_name_has_the_one_empty_feature_the_embeddings_take(freq):
    dates = pd.date_range('2000-01-01', periods=5, freq='YS')
    try:
        marks = time_features(dates, freq=freq)
        width = time_feature_dim(freq)
    except (KeyError, RuntimeError, ValueError) as error:
        pytest.fail(f'--freq {freq} stops: {error!r}')
    assert marks.tolist() == [[0.0] * 5] and width == 1 == get_known_len('timeF', freq)
    assert TimeFeatureEmbedding(d_model=8, freq=freq)(torch.tensor(marks.T, dtype=torch.float32)).shape == (5, 8)
    configs = default_args(model='TiDE', seq_len=8, label_len=4, pred_len=4, d_model=8, d_ff=8, freq=freq)
    assert TiDE.Model(configs).feature_dim == 1


@pytest.mark.parametrize('freq', ['h', '15min', 'D', 'B', 'W', 'ME', 'YE', 'YS'])
def test_a_pandas_offset_is_a_frequency_as_its_name_is(freq):
    dates = pd.date_range('2024-01-01', periods=8, freq=freq)
    try:
        marks = time_features(dates, freq=dates.freq)
    except TypeError as error:
        pytest.fail(f'time_features(dates, freq=dates.freq) stops: {error}')
    assert np.array_equal(marks, time_features(dates, freq=dates.freqstr))


@pytest.mark.parametrize('freq', ['YE-FOO', 'YS-ABC', 'A-XYZ', 'AE'])
def test_an_invented_yearly_name_is_refused(freq):
    with pytest.raises(ValueError, match='Invalid frequency'):  # pandas' own words
        time_features(pd.date_range('2000-01-01', periods=5, freq='YS'), freq=freq)
    with pytest.raises(KeyError):
        time_feature_dim(freq)


def test_the_monthly_feature_is_the_month_from_minus_to_plus_a_half():
    dates = pd.date_range('2024-01-31', periods=12, freq='ME')
    assert np.allclose(time_features(dates, freq='M'), [np.arange(12) / 11 - 0.5])


@pytest.mark.parametrize('freq', ['A', 'Y', 'YE', 'YS', 'M'])
def test_a_run_on_yearly_and_monthly_dates(tmp_path, monkeypatch, freq):
    # utils/timefeatures.py lists "Y - yearly, alias: A" and "M - monthly" as supported; --embed timeF is the default
    monkeypatch.chdir(tmp_path)
    dates = [f'{1700 + i}-12-31' for i in range(120)] if freq != 'M' else pd.date_range('1990-01-31', periods=120, freq='ME')
    pd.DataFrame({'date': dates, 'x': np.sin(np.arange(120)), 'OT': np.cos(np.arange(120))}).to_csv('data.csv', index=False)
    args = default_args(task_name='long_term_forecast', model='Transformer', data='custom', root_path='.', data_path='data.csv',
                        freq=freq, features='M', seq_len=8, label_len=4, pred_len=4, enc_in=2, dec_in=2, c_out=2, d_model=8,
                        d_ff=8, n_heads=1, e_layers=1, d_layers=1, train_epochs=1, num_workers=0, use_gpu=False)
    try:
        exp = Exp_Long_Term_Forecast(args)
        marks = exp._get_data('train')[0][0][2]
        exp.train('yearly')
    except (ValueError, KeyError) as error:
        pytest.fail(f'--freq {freq} stops: {error!r}')
    assert marks.shape == (8, 1)  # layers/Embed.py: one time feature for "a" and "m"
    if freq != 'M':
        assert not marks.any()  # the date of a year says nothing about its season: as Forecaster, which passes none
