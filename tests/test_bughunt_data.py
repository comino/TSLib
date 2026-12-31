"""Bug hunt, data loading: each test states a requirement the loaders broke."""
import sys

import numpy as np
import pandas as pd
import pytest

from tslib.data_provider.data_factory import data_provider
from tslib import cli, default_args
from tslib.utils.timefeatures import read_dates

ETT_ROWS = {'ETTh1': 20 * 30 * 24, 'ETTm1': 20 * 30 * 24 * 4, 'custom': 200}
ETT_TRAIN = {'ETTh1': 12 * 30 * 24, 'ETTm1': 12 * 30 * 24 * 4}


def write_csv(root, name, dates):
    values = np.random.default_rng(0).normal(size=(len(dates), 3)).round(3)
    frame = pd.DataFrame(values, columns=['HUFL', 'HULL', 'OT'])
    frame.insert(0, 'date', pd.DatetimeIndex(dates).strftime('%Y-%m-%d %H:%M:%S'))
    frame.to_csv(root / name, index=False)
    return frame


def forecast_args(root, data, **overrides):
    return default_args(task_name='long_term_forecast', data=data, root_path=str(root), data_path='data.csv',
                        seq_len=8, label_len=4, pred_len=4, num_workers=0, **overrides)


def ett_frame(root, data):
    step = '15min' if data == 'ETTm1' else 'h'
    return write_csv(root, 'data.csv', pd.date_range('2024-01-01', periods=ETT_ROWS[data], freq=step))


# --- M4 -------------------------------------------------------------------------------------------------------------

def write_m4(root, train, test):
    pd.DataFrame({'M4id': ['Y1', 'Y2'], 'SP': 'Yearly', 'Frequency': 1, 'Horizon': 6}).to_csv(root / 'M4-info.csv')
    for name, values in (('training.npz', train), ('test.npz', test)):
        with open(root / name, 'wb') as handle:
            np.save(handle, np.array(values, dtype=float))


def m4_args(root):  # the window sizes Exp_Short_Term_Forecast sets for Yearly: horizon 6, input 12, label 6
    return default_args(task_name='short_term_forecast', data='m4', root_path=str(root), seasonal_patterns='Yearly',
                        seq_len=12, label_len=6, pred_len=6, num_workers=0)


def test_m4_training_target_is_what_follows_the_input_window(tmp_path):
    # Forecast step j is the value j steps after the last input (N-BEATS sampling; the loss reads batch_y[:, -pred_len:]).
    series = np.arange(1.0, 14.0)  # 13 points, the shortest M4 yearly series; value = position + 1
    write_m4(tmp_path, [series, series], np.zeros((2, 6)))
    data, _ = data_provider(m4_args(tmp_path), 'train')
    np.random.seed(0)
    for _ in range(50):
        insample, outsample, _, outsample_mask = data[0]
        cut = int(insample[-1, 0])  # the last input value is its position + 1 = the cut point
        future = series[cut:cut + 6]
        expected = np.pad(future, (0, 6 - len(future)))
        target = outsample[-6:, 0].tolist()
        assert target == expected.tolist(), f'input ends at {cut}, target {target}, the series goes on {expected.tolist()}'
        # the decoder's start tokens (exp_short_term_forecasting: batch_y[:, :label_len]) are the last inputs
        assert outsample[:6, 0].tolist() == insample[-6:, 0].tolist(), f'input ends at {cut}'
        # the loss weighs a step by its mask (batch_y_mark[:, -pred_len:]): 1 where the series has a value
        assert outsample_mask[:, 0].tolist() == (outsample[:, 0] > 0).astype(float).tolist(), f'input ends at {cut}'


# --- ETT, custom ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('data', ['ETTh1', 'ETTm1'])
def test_ett_ms_predicts_the_target_column(tmp_path, data):
    # run.py --target: "target feature in S or MS task"; with MS the experiments score the last channel (f_dim = -1).
    frame = ett_frame(tmp_path, data)
    train, _ = data_provider(forecast_args(tmp_path, data, features='MS', target='HUFL'), 'train')
    target = frame['HUFL'].values
    fitted = target[:ETT_TRAIN[data]]
    expected = (target[4:12] - fitted.mean()) / fitted.std()
    scored = train[0][1][:, -1]
    assert np.allclose(scored, expected), f'last channel {scored.round(3).tolist()}, HUFL {expected.round(3).tolist()}'


@pytest.mark.parametrize('data', ['ETTh1', 'ETTm1', 'custom'])
def test_embed_fixed_gets_calendar_marks(tmp_path, data):
    # run.py --embed: "options:[timeF, fixed, learned]"; TemporalEmbedding reads month, day, weekday, hour (, minute // 15).
    ett_frame(tmp_path, data)
    try:
        train, _ = data_provider(forecast_args(tmp_path, data, embed='fixed'), 'train')
    except TypeError as error:
        pytest.fail(f'--embed fixed stops in the loader: {error}')
    expected = [1, 1, 0, 1, 1] if data == 'ETTm1' else [1, 1, 0, 5]  # row 5 of a series starting Monday 2024-01-01
    assert train[0][2][5].tolist() == expected


# --- UEA classification ---------------------------------------------------------------------------------------------

def write_ts(root, name, split, rows, classes='a b'):
    header = f'@problemName {name}\n@timestamps false\n@univariate false\n@classLabel true {classes}\n@data\n'
    lines = [':'.join(','.join(str(v) for v in channel) for channel in channels) + f':{label}'
             for channels, label in rows]
    (root / f'{name}_{split}.ts').write_text(header + '\n'.join(lines) + '\n', encoding='utf-8')


def uea_args(root, name, **overrides):
    return default_args(task_name='classification', data='UEA', model_id=name, root_path=str(root), batch_size=2,
                        num_workers=0, **overrides)


def test_ethanol_instance_norm_standardises_each_channel_over_time(tmp_path):
    # UEAloader.instance_norm removes each channel's mean over time, so its scale is that channel's deviation over time.
    root = tmp_path / 'EthanolConcentration'
    root.mkdir()
    sample = np.array([[0.0, 1.0, 2.0, 4.0, 8.0], [10.0, 40.0, 20.0, 30.0, 50.0], [5.0, 5.1, 5.3, 5.2, 5.0]])
    other = np.array([[3.0, 1.0, 4.0, 1.0, 5.0], [9.0, 2.0, 6.0, 5.0, 3.0], [5.8, 9.7, 9.3, 2.3, 8.4]])
    write_ts(root, 'EthanolConcentration', 'TRAIN', [(sample, 'a'), (other, 'b')])
    data, _ = data_provider(uea_args(root, 'EthanolConcentration'), 'TRAIN')
    expected = ((sample - sample.mean(1, keepdims=True)) / sample.std(1, keepdims=True)).T  # [time, channel]
    got = data[0][0].numpy()
    assert np.allclose(got, expected, atol=1e-2), f'channel deviations over time {got.std(0).round(3).tolist()}, not 1'


def test_uea_jitter_differs_between_samples_and_epochs(tmp_path):
    # Jitter adds random noise to each sample (utils/augmentation.py jitter, arXiv 1706.00527), not one fixed offset.
    rows = [([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], 'a'), ([[6.0, 4.0, 5.0, 1.0, 3.0, 2.0]], 'b')]
    write_ts(tmp_path, 'Synthetic', 'TRAIN', rows)
    data, loader = data_provider(uea_args(tmp_path, 'Synthetic', augmentation_ratio=1, jitter=True, seq_len=6), 'TRAIN')
    noise = []
    for _ in range(2):
        x, labels, _ = next(iter(loader))
        noise += [x[labels.flatten() == i][0].numpy() - data.feature_df.loc[i].values for i in (0, 1)]
    assert np.abs(noise[0]).max() > 0
    assert not np.allclose(noise[0], noise[1]), 'two samples got the same noise'
    assert not np.allclose(noise[0], noise[2]), 'one sample got the same noise in two epochs'


def classification_splits(root):
    """The TRAIN and TEST sets as Exp_Classification loads them."""
    from tslib.exp.exp_classification import Exp_Classification
    exp = Exp_Classification.__new__(Exp_Classification)
    exp.args, exp.normalizer, exp.class_names = uea_args(root, 'Synthetic'), None, None
    return exp._get_data('TRAIN')[0], exp._get_data('TEST')[0]


def test_uea_class_index_is_the_same_in_both_splits(tmp_path):
    # A class has one index: the model learns the training split's, the test split is scored against it.
    series = [[1.0, 2.0, 3.0]]  # class names as EthanolConcentration writes them: E35 E38 E40 E45
    write_ts(tmp_path, 'Synthetic', 'TRAIN', [(series, 'E35'), (series, 'E38'), (series, 'E40')], classes='E35 E38 E40')
    write_ts(tmp_path, 'Synthetic', 'TEST', [(series, 'E38'), (series, 'E40')], classes='E35 E38 E40')
    train, test = classification_splits(tmp_path)
    assert [int(train[i][1]) for i in range(3)] == [0, 1, 2]
    assert [train.class_names[int(test[i][1])].upper() for i in range(len(test))] == ['E38', 'E40']


def test_uea_test_split_with_an_unseen_class_is_refused(tmp_path):
    # A model has no output for a class it was not trained on: scoring it needs a clear error, not a shifted index.
    series = [[1.0, 2.0, 3.0]]
    write_ts(tmp_path, 'Synthetic', 'TRAIN', [(series, 'a'), (series, 'c')], classes='a b c')
    write_ts(tmp_path, 'Synthetic', 'TEST', [(series, 'a'), (series, 'b')], classes='a b c')
    with pytest.raises(ValueError, match='class the training split lacks'):
        classification_splits(tmp_path)


def test_custom_loader_gives_the_minute_for_freq_15min(tmp_path):
    # run.py --freq: "you can also use more detailed freq like 15min"; TemporalEmbedding reads minute // 15 as fifth mark.
    ett_frame(tmp_path, 'ETTm1')
    train, _ = data_provider(forecast_args(tmp_path, 'custom', embed='fixed', freq='15min'), 'train')
    assert train[0][2][5].tolist() == [1, 1, 0, 1, 1]  # 2024-01-01 01:15, a Monday


@pytest.mark.parametrize('data', ['ETTh1', 'ETTm1', 'custom'])
def test_forecasting_augmentation_is_drawn_from_seed(tmp_path, data):
    # run.py --seed: "Randomization seed" of the augmentation: the training set does not depend on earlier draws.
    ett_frame(tmp_path, data)
    plain, _ = data_provider(forecast_args(tmp_path, data), 'train')
    sets = []
    for earlier in (1, 5):
        np.random.seed(earlier)
        sets.append(data_provider(forecast_args(tmp_path, data, augmentation_ratio=1, jitter=True), 'train')[0].data_x)
    assert not np.array_equal(sets[0], plain.data_x), 'nothing was augmented'
    assert np.array_equal(sets[0], sets[1])


# --- windows shorter than the start tokens --------------------------------------------------------------------------------

@pytest.mark.parametrize('task', ['long_term_forecast', 'zero_shot_forecast'])
@pytest.mark.parametrize('flag', ['train', 'val', 'test'])
@pytest.mark.parametrize('data', ['ETTh1', 'ETTm1', 'custom'])
def test_more_start_tokens_than_the_window_has_steps_are_refused(tmp_path, data, flag, task):
    # tslib.forecast refuses the same: the start tokens are the end of the window (Informer, section 3.3)
    ett_frame(tmp_path, data)
    args = forecast_args(tmp_path, data)
    args.task_name, args.label_len = task, 9
    with pytest.raises(ValueError, match='--label_len 9.*--seq_len 8'):
        data_provider(args, flag)
    args.label_len = 8  # the whole window is fine
    data_set, _ = data_provider(args, flag)
    for x, y, x_mark, y_mark in (data_set[0], data_set[len(data_set) - 1]):
        assert np.array_equal(y[:8], x) and np.array_equal(y_mark[:8], x_mark) and len(y) == len(y_mark) == 12


def test_run_py_names_the_way_out_when_its_default_label_len_does_not_fit(tmp_path, monkeypatch):
    ett_frame(tmp_path, 'custom')
    monkeypatch.chdir(tmp_path)
    command = ('run.py --task_name long_term_forecast --is_training 1 --model_id t --model DLinear --data custom --root_path . --data_path data.csv '
               '--seq_len 24 --pred_len 4 --enc_in 3 --dec_in 3 --c_out 3 --train_epochs 1 --no_use_gpu')
    monkeypatch.setattr(sys, 'argv', command.split())
    with pytest.raises(ValueError, match='--label_len 48.*--seq_len 24'):
        cli.main()
    monkeypatch.setattr(sys, 'argv', [*command.split(), '--label_len', '12'])
    cli.main()
    assert len(list(tmp_path.glob('results/*/metrics.npy'))) == 1


# --- SMD: windows side by side --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('window', [100, 96, 64, 50, 200, 7])
def test_smd_reads_every_step_once_whatever_the_window(tmp_path, window):
    # The Anomaly Transformer scores windows that lie side by side (its loader's last branch steps by win_size) and leaves out
    # a rest shorter than a window. The files hold their row number
    rows = np.arange(1030.)[:, None]
    for name in ('train', 'test', 'test_label'):
        np.save(tmp_path / f'SMD_{name}.npy', rows)
    args = default_args(task_name='anomaly_detection', data='SMD', root_path=str(tmp_path), seq_len=window, num_workers=0)
    for flag, first in (('train', 0), ('val', 824), ('test', 0)):  # val: the last fifth of the training rows
        data_set, _ = data_provider(args, flag)
        x, labels = map(np.concatenate, zip(*[data_set[i] for i in range(len(data_set))]))
        read = data_set.scaler.inverse_transform(x).round()
        assert np.array_equal(read, rows[first:][:(1030 - first) // window * window])
        assert flag != 'test' or np.array_equal(labels, read)


# --- dates written as numbers ---------------------------------------------------------------------------------------------

def stamps(root, data, dates, embed, freq):
    pd.DataFrame({'date': dates, 'OT': np.arange(float(len(dates)))}).to_csv(root / 'data.csv', index=False)
    return [data_provider(forecast_args(root, data, features='S', embed=embed, freq=freq), flag)[0].data_stamp for flag in ('train', 'val', 'test')]


@pytest.mark.parametrize('embed', ['timeF', 'fixed'])
@pytest.mark.parametrize('data, step, freq, written', [
    ('custom', 'D', 'd', '%Y%m%d'), ('custom', 'h', 'h', '%Y%m%d%H'), ('custom', '15min', 't', '%Y%m%d%H%M'), ('custom', '3637s', 's', '%Y%m%d%H%M%S'),
    ('ETTh1', 'h', 'h', '%Y%m%d%H'), ('ETTm1', '15min', 't', '%Y%m%d%H%M')])
def test_dates_without_separators_are_read_as_dates(tmp_path, data, step, freq, written, embed):
    # ISO 8601's basic format, common in exports; a CSV reader takes such a column for numbers
    dates = pd.date_range('2023-12-30', periods=ETT_ROWS[data], freq=step)
    expected = stamps(tmp_path, data, dates.strftime('%Y-%m-%d %H:%M:%S'), embed, freq)
    assert len(np.unique(expected[0], axis=0)) > 20, 'precondition: the features tell the rows apart'
    for got, features in zip(stamps(tmp_path, data, dates.strftime(written), embed, freq), expected):
        assert np.array_equal(got, features)


SECONDS = 1704061200  # 2023-12-31 22:20, whose digits also read as 1704-06-12 00:00


@pytest.mark.parametrize('numbers', [
    np.arange(200), np.arange(1901, 2101), np.arange(202401, 202601), np.arange(10000000, 10000200), np.arange(20240101, 20240301),  # counts; the last passes 31
    SECONDS + 3600 * np.arange(200), SECONDS + 86400 * np.arange(200), (SECONDS + 3600 * np.arange(200)) * 1000,  # Unix time
    20240101 + np.arange(200) / 2, 45292 + np.arange(200) / 24, -np.arange(200)],
    ids=['count', 'year', 'month', '8 digits', '8 digits from a date', 'seconds', 'seconds by day', 'milliseconds', 'halves', 'spreadsheet', 'negative'])
@pytest.mark.parametrize('data', ['custom', 'ETTh1'])
def test_other_numbers_are_no_dates(tmp_path, data, numbers):
    numbers = np.concatenate([numbers[:1]] * (ETT_ROWS[data] - 200) + [numbers]) if data == 'ETTh1' else numbers
    with pytest.raises(ValueError, match='column date.*%Y-%m-%d'):
        for flag in ('train', 'val', 'test'):
            pd.DataFrame({'date': numbers, 'OT': np.arange(float(len(numbers)))}).to_csv(tmp_path / 'data.csv', index=False)
            data_provider(forecast_args(tmp_path, data, features='S'), flag)


@pytest.mark.parametrize('stored', ['int64', object, str, 'string'])  # a data set of the hub brings any of them, a long CSV integers as objects
@pytest.mark.parametrize('step, written', [('D', '%Y%m%d'), ('h', '%Y%m%d%H'), ('min', '%Y%m%d%H%M'), ('61s', '%Y%m%d%H%M%S')])
def test_a_date_is_read_by_its_digits_however_it_is_stored(step, written, stored):
    dates = pd.Series(pd.date_range('2024-02-27 22:00' if step != 'D' else '2024-02-27', periods=100, freq=step))
    assert read_dates(dates.dt.strftime(written).astype('int64').astype(stored)).tolist() == dates.tolist()


@pytest.mark.parametrize('values', [
    [20240101, '2024-01-02'], ['2024-01-02', 20240101], ['2024-01-02', '7'], [7, '2024-01-02'],  # a number beside other dates
    [20240101123059, 202401011231], [202401011230, 2024010113], ['20240101', '2024010112'],  # two lengths
    [20240101123459, 20240101123460], ['20240101123461'], [20230228, 20230229], [2024010123, 2024010124]],  # no such time or day
    ids=str)
@pytest.mark.parametrize('stored', [object, 'string'])
def test_digits_that_are_no_date_are_refused_wherever_they_stand(values, stored):
    with pytest.raises(ValueError, match='column date.*%Y-%m-%d'):
        read_dates(pd.Series(values, dtype=object).astype(stored))


@pytest.mark.parametrize('embed', ['timeF', 'fixed'])
@pytest.mark.parametrize('freq', ['YS', 'YE', 'a', 'BYE-MAR'])
def test_a_yearly_table_may_give_the_year_alone(tmp_path, freq, embed):
    years = np.arange(1801, 2001)
    expected = stamps(tmp_path, 'custom', [f'{year}-01-01' for year in years], embed, freq)
    for got, features in zip(stamps(tmp_path, 'custom', years, embed, freq), expected, strict=True):
        assert np.array_equal(got, features)
    with pytest.raises(ValueError, match='column date'):
        stamps(tmp_path, 'custom', np.arange(200), embed, freq)


@pytest.mark.parametrize('data, step, freq', [('custom', 'h', 'h'), ('ETTh1', 'h', 'h'), ('ETTm1', '15min', 't')])
def test_time_stamps_across_a_clock_change_are_read(tmp_path, data, step, freq):
    # the features of dates with one offset are those of UTC; +01:00 and +02:00 in one column are the same instants
    dates = pd.date_range('2024-03-30', periods=ETT_ROWS[data], freq=step, tz='Europe/Berlin')
    expected = stamps(tmp_path, data, dates.tz_convert('UTC').tz_localize(None), 'timeF', freq)
    for got, features in zip(stamps(tmp_path, data, dates, 'timeF', freq), expected, strict=True):
        assert np.array_equal(got, features)


@pytest.mark.parametrize('stored', [object, 'string'])
def test_text_with_a_separator_is_left_to_pandas(stored):
    assert read_dates(pd.Series(['2024.01', '2024.02', '2024.12'], dtype=stored)).tolist() == [pd.Timestamp(2024, month, 1) for month in (1, 2, 12)]


@pytest.mark.parametrize('values', [[2024010100.5, '2024-01-02'], [-5, '2024-01-02'], [2024.01, 2024.02]], ids=str)
def test_a_number_that_is_no_text_is_no_date(values):  # pandas would count nanoseconds from 1970
    with pytest.raises(ValueError, match='column date.*%Y-%m-%d'):
        read_dates(pd.Series(values, dtype=object))


@pytest.mark.parametrize('embed', ['timeF', 'fixed'])
@pytest.mark.parametrize('nothing', [np.nan, 'NaT'])
def test_a_table_without_a_single_date_is_refused(tmp_path, nothing, embed):
    with pytest.raises(ValueError, match='column date.*%Y-%m-%d'):
        stamps(tmp_path, 'custom', [nothing] * 200, embed, 'h')


def daily(root, data, written):  # an imputation table of a row per day, the dates from `written(dates, first row after training)`; its first test row
    rows = ETT_ROWS[data]
    train, test = (rows * 7 // 10, rows * 8 // 10) if data == 'custom' else (rows * 12 // 20, rows * 16 // 20)
    dates = pd.date_range('1900-01-01 23:59:59', periods=rows, freq='D')
    pd.DataFrame({'date': written(dates, train, test), 'OT': np.arange(float(rows))}).to_csv(root / 'data.csv', index=False)
    args = forecast_args(root, data, features='S', embed='fixed')
    args.task_name = 'imputation'
    return args, dates, dict(train=0, val=train, test=test)


@pytest.mark.parametrize('data', ['custom', 'ETTh1', 'ETTm1'])
def test_a_table_may_go_on_in_another_iso_format_after_a_split(tmp_path, data):
    args, dates, first = daily(tmp_path, data, lambda dates, train, _: [*dates[:train].strftime('%Y-%m-%d'), *dates[train:].strftime('%Y-%m-%dT%H:%M:%S')])
    for flag, row in first.items():
        day = dates[row]
        assert data_provider(args, flag)[0].data_stamp[0, :4].tolist() == [day.month, day.day, day.weekday(), 0 if flag == 'train' else 23]


@pytest.mark.parametrize('data', ['custom', 'ETTh1', 'ETTm1'])
def test_a_second_61_at_the_start_of_a_split_is_not_the_next_minute(tmp_path, data):
    def written(dates, _, test):
        dates = dates.strftime('%Y-%m-%d %H:%M:%S').tolist()
        dates[test] = dates[test][:-2] + '61'
        return dates
    args, *_ = daily(tmp_path, data, written)
    with pytest.raises(ValueError, match='second'):
        data_provider(args, 'test')


def test_one_missing_date_leaves_the_others_readable():
    dates = read_dates(pd.Series(['2024-01-01', np.nan, '2024-01-03'], dtype=object))
    assert dates.isna().tolist() == [False, True, False] and dates[2] == pd.Timestamp(2024, 1, 3)
