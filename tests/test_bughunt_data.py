"""Bug hunt, data loading: each test states a requirement the loaders broke."""
import numpy as np
import pandas as pd
import pytest

from tslib.data_provider.data_factory import data_provider
from tslib import default_args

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
