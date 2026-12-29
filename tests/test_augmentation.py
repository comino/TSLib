"""Augmentation: what a training window may contain, what --seed controls, and that each switch does what its name says."""
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_data_files import ANOMALY, write_anomaly, write_m4, write_ts
from tslib import default_args
from tslib import cli
from tslib.data_provider.data_factory import data_provider
from tslib.exp.exp_classification import Exp_Classification
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.utils import augmentation

SCRIPTS = Path(__file__).resolve().parent.parent / 'scripts/long_term_forecast/AugmentSample'


VALUES = ['jitter', 'scaling', 'rotation', 'magwarp']  # change values where they stand
MOVES = ['permutation', 'randompermutation', 'timewarp', 'windowslice', 'windowwarp', 'dtwwarp', 'shapedtwwarp']  # move them in time
CLASSES = ['spawner', 'wdba', 'discdtw', 'discsdtw']  # mix or compare the members of classes
GUIDED = ['dtwwarp', 'shapedtwwarp', *CLASSES]
SEQ, PRED = 24, 4
FLAGS = VALUES + MOVES + CLASSES
TRAIN = {'custom': 140, 'ETTh1': 12 * 30 * 24, 'ETTm1': 12 * 30 * 24 * 4}


# --- forecasting ------------------------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def table():
    rng = np.random.default_rng(0)
    return {data: rng.normal(size=({'custom': 200}.get(data, rows // 12 * 20), 3)) for data, rows in TRAIN.items()}


def forecasting(root, values, *flags, data='custom', flag='train', **given):
    frame = pd.DataFrame(values, columns=['a', 'b', 'OT'])
    frame.insert(0, 'date', pd.date_range('2024-01-01', periods=len(frame), freq='15min' if data == 'ETTm1' else 'h'))
    frame.to_csv(root / 'data.csv', index=False)
    args = dict(task_name='long_term_forecast', data=data, root_path=str(root), data_path='data.csv', features='M',
                seq_len=SEQ, label_len=4, pred_len=PRED, batch_size=16, num_workers=0, augmentation_ratio=1)
    return data_provider(default_args(**{**args, **dict.fromkeys(flags, True), **given}), flag)


def leaks(root, values, flags, data, seed, index):
    """Whether an input window moves when only rows from its first target on change places (mean and deviation stay)."""
    first_target, end = index + SEQ, TRAIN[data]
    other = values.copy()
    other[first_target:end] = values[first_target:end][::-1]
    windows = [forecasting(root, table, *flags, data=data, seed=seed) for table in (values, other)]
    for _ in range(2):  # epochs
        one, two = (data_set[index][0] for data_set, _ in windows)
        assert np.isfinite(one).all() and np.isfinite(two).all()
        if not np.allclose(one, two, rtol=0, atol=1e-9):
            return True
        [next(iter(loader)) for _, loader in windows]
    return False


@pytest.mark.parametrize('flag', VALUES + MOVES)
def test_an_input_window_knows_nothing_from_its_first_target_on(tmp_path, table, flag):
    for seed in (1, 2, 3):
        for index in (0, 5, 60, TRAIN['custom'] - SEQ - PRED):
            assert not leaks(tmp_path, table['custom'], [flag], 'custom', seed, index), f'--seed {seed}, window {index}'


@pytest.mark.parametrize('data, flags', [('ETTh1', ['windowslice']), ('ETTm1', ['windowslice']),
                                         ('custom', ['jitter', 'windowslice', 'dtwwarp', 'permutation'])])
def test_no_loader_and_no_combination_leaks(tmp_path, table, data, flags):
    assert not leaks(tmp_path, table[data], flags, data, seed=2, index=60)


@pytest.mark.parametrize('flag', VALUES + MOVES)
def test_a_switch_changes_the_input_and_leaves_the_targets(tmp_path, table, flag):
    plain, _ = forecasting(tmp_path, table['custom'], augmentation_ratio=0)
    augmented, _ = forecasting(tmp_path, table['custom'], flag)
    changed = 0
    for index in range(len(plain)):
        (x, *rest), (new_x, *new_rest) = plain[index], augmented[index]
        changed += not np.allclose(x, new_x)
        assert new_x.shape == x.shape and np.isfinite(new_x).all() and all(np.array_equal(a, b) for a, b in zip(rest, new_rest))
    assert len(plain) == len(augmented) and changed > len(plain) / 2, f'{changed} of {len(plain)} windows changed'


@pytest.mark.parametrize('flag', ['val', 'test'])
def test_only_the_training_split_is_augmented(tmp_path, table, flag):
    plain = forecasting(tmp_path, table['custom'], augmentation_ratio=0, flag=flag)[0]
    augmented = forecasting(tmp_path, table['custom'], 'windowslice', flag=flag)[0]
    assert all(np.array_equal(plain[i][0], augmented[i][0]) for i in range(len(plain)))


@pytest.mark.parametrize('data', TRAIN)
def test_switches_that_change_values_only_draw_once_per_training_set_as_before(tmp_path, table, data):
    # they leaked nothing, so their numbers stay: one normal draw for the whole table from RandomState(--seed)
    fitted = table[data][:TRAIN[data]]
    scaled = (fitted - fitted.mean(0)) / fitted.std(0)
    noise = np.random.RandomState(5).normal(0, 0.03, size=(1, *fitted.shape))[0]
    got = forecasting(tmp_path, table[data], 'jitter', data=data, seed=5)[0]
    assert np.allclose(got[60][0], (scaled + noise)[60:60 + SEQ], atol=1e-12)


def test_dtwwarp_only_moves_the_windows_own_values(tmp_path, table):
    # guided warping (Iwana & Uchida 2021) stretches a pattern along its DTW path to another one, it mixes in no value
    steps = np.repeat(np.random.default_rng(1).integers(0, 9, size=(100, 1)), 2, axis=0) * np.ones((1, 3))
    plain, _ = forecasting(tmp_path, steps, augmentation_ratio=0)
    warped, _ = forecasting(tmp_path, steps, 'dtwwarp')
    for i in range(len(plain)):
        x, new = plain[i][0], warped[i][0]
        assert np.allclose(new[[0, -1]], x[[0, -1]]) and new.min() >= x.min() - 1e-9 and new.max() <= x.max() + 1e-9


@pytest.mark.parametrize('task_name', ['long_term_forecast', 'imputation'])
@pytest.mark.parametrize('flag', CLASSES)
def test_switches_that_need_classes_are_refused_without_them(tmp_path, table, task_name, flag):
    # SPAWNER and DBA average members of one class, the discriminative warps compare two: a table has no classes
    with pytest.raises(ValueError, match=f'--{flag} .*classification.*--dtwwarp'):
        forecasting(tmp_path, table['custom'], flag, task_name=task_name)
    forecasting(tmp_path, table['custom'], flag, task_name=task_name, augmentation_ratio=0)  # not asked to augment


@pytest.mark.parametrize('data', ['m4', 'PSM'])
@pytest.mark.parametrize('flag', CLASSES)
def test_switches_that_need_classes_are_refused_on_m4_and_anomaly_detection(tmp_path, data, flag):
    if data == 'm4':
        write_m4(tmp_path, level=1)
        args = dict(task_name='short_term_forecast', seasonal_patterns='Yearly', seq_len=12, label_len=6, pred_len=6)
    else:
        write_anomaly(tmp_path, ANOMALY[data], rows=30)
        args = dict(task_name='anomaly_detection', seq_len=5)
    load = lambda ratio, split='train': data_provider(default_args(data=data, root_path=str(tmp_path), num_workers=0, augmentation_ratio=ratio, **{flag: True}, **args), split)
    with pytest.raises(ValueError, match=f'--{flag} .*classification'):
        load(1)
    assert len(load(0)[0]) and len(load(1, 'test')[0])  # not asked to augment; the test split never is
    args['is_training'] = 0  # a test alone reads the training data too: for M4's history, for the anomaly threshold
    assert len(load(1)[0])


def test_anomaly_detection_needs_no_augmentation_arguments(tmp_path):
    write_anomaly(tmp_path, ANOMALY['PSM'], rows=30)
    args = default_args(data='PSM', root_path=str(tmp_path), num_workers=0, task_name='anomaly_detection', seq_len=5)
    del args.augmentation_ratio
    assert len(data_provider(args, 'train')[0])


def test_dtwwarp_follows_the_earlier_window(tmp_path):
    # a ramp: window 1 holds 1 to 24, its only guide, window 0, holds 0 to 23. Their DTW path visits window 1 at steps
    # 0, 0, 1, ..., 23: 25 points shrunk to 24, so output step 1 stands at path step 24 / 23, the value 1 + 1 / 23
    ramp = np.arange(200.0)[:, None] * np.ones((1, 3))
    data, _ = forecasting(tmp_path, ramp, 'dtwwarp')
    got = data.inverse_transform(data[1][0])[:, 0]
    path = np.array([0, *range(24)]) + 1.0
    assert np.allclose(got, np.interp(np.linspace(0, 24, 24), np.arange(25), path)) and got[1] == pytest.approx(1 + 1 / 23)


@pytest.mark.parametrize('length', [10, SEQ])
def test_values_are_drawn_once_per_table_also_next_to_a_moving_switch(tmp_path, table, length):
    # docs/research/training.md: --jitter "draws once for the whole training table". A slice of 10 steps keeps 9 and its
    # first point; with 24 the slice is undone by the plain one on the jittered table
    fitted = table['custom'][:140]
    jittered = (fitted - fitted.mean(0)) / fitted.std(0) + np.random.RandomState(5).normal(0, 0.03, size=(1, *fitted.shape))[0]
    data, loader = forecasting(tmp_path, table['custom'], 'jitter', 'windowslice', seq_len=length, seed=5)
    for _ in range(2):  # epochs
        got = data[0][0]
        if length == 10:
            assert np.allclose(got[0], jittered[0], atol=1e-12)
        keep = int(np.ceil(0.9 * length))
        slices = [np.stack([np.interp(np.linspace(0, keep, length), np.arange(keep), jittered[start:start + keep, c]) for c in range(3)], 1)
                  for start in range(length - keep)]
        assert min(np.abs(got - cut).max() for cut in slices) < 1e-9
        next(iter(loader))


@pytest.mark.parametrize('flag', VALUES + MOVES)
def test_windows_of_every_length_can_be_augmented(tmp_path, table, flag):
    for length in range(1, 8):
        data, loader = forecasting(tmp_path, table['custom'], flag, seq_len=length, label_len=0, pred_len=1)
        for _ in range(3):
            for x, *_ in loader:
                assert x.shape[1:] == (length, 3) and x.isfinite().all()


# --- classification ---------------------------------------------------------------------------------------------------

def pulse(at, height=1.0, length=40):
    return [height * np.exp(-(t - at) ** 2 / 2) for t in range(length)]


def classification(root, series, *flags, **given):
    """The series' classes alternate: a, b, a, b, ..."""
    write_ts(root, 'Pulses', 'TRAIN', series)
    args = dict(task_name='classification', data='UEA', model_id='Pulses', root_path=str(root), seq_len=max(map(len, series)),
                batch_size=4, num_workers=0, augmentation_ratio=1)
    return data_provider(default_args(**{**args, **dict.fromkeys(flags, True), **given}), 'TRAIN')


def augmented_sample(root, flag, sample, other_class, classmate):
    """The first sample, augmented, in the file's units."""
    data, _ = classification(root, [sample, other_class, classmate, other_class], flag)
    x, label = data[0]
    assert int(label) == 0 and x.shape == (40, 1)
    return x[:, 0].numpy() * data.normalizer.std.iloc[0] + data.normalizer.mean.iloc[0]


@pytest.mark.parametrize('flag', ['dtwwarp', 'shapedtwwarp', 'discdtw', 'discsdtw'])
@pytest.mark.parametrize('classmate, moves', [(13, 1), (7, -1)])
def test_a_guided_warp_moves_a_pulse_towards_its_classmates(tmp_path, flag, classmate, moves):
    # a window slice of 90 % alone, all that discdtw did before, puts the pulse between steps 7.8 and 11.1
    x = augmented_sample(tmp_path, flag, pulse(10), pulse(25), pulse(classmate))
    peak = (x * np.arange(40))[x > 0.5].sum() / x[x > 0.5].sum()
    assert (peak > 11.4) if moves > 0 else (peak < 9.6), f'pulse at step {peak:.1f}, was at 10, its classmate at {classmate}'
    assert 0.85 < x.max() < 1.05  # its height stays: stretching can only sample it half a step beside its top, exp(-1/8)


@pytest.mark.parametrize('flag, means', [('wdba', [5 / 3, 7 / 3]), ('spawner', [2])])
def test_an_average_lies_between_the_classmates(tmp_path, flag, means):
    # two classmates that stand at 1 and at 3. SPAWNER: their mean with noise around 0. Weighted DBA: weight 1 for the
    # medoid and 0.5 for its nearest neighbour, so (1 + 0.5 * 3) / 1.5 or (3 + 0.5 * 1) / 1.5
    got = augmented_sample(tmp_path, flag, [1.0] * 40, [9.0] * 40, [3.0] * 40).mean()
    assert min(abs(got - mean) for mean in means) < 0.1, f'mean {got:.2f}'


@pytest.mark.parametrize('flag', ['dtwwarp', 'shapedtwwarp', 'wdba'])
def test_a_class_of_one_has_nobody_to_follow(tmp_path, flag):
    data, _ = classification(tmp_path, [pulse(10), pulse(25)], flag)
    assert np.allclose(data[0][0], data.feature_df.loc[0].values)


@pytest.mark.parametrize('flag', ['discdtw', 'discsdtw'])
@pytest.mark.parametrize('other_class, expected', [(7, 13 * 39 / 42), (13, 10 * 39 / 42)])
def test_a_discriminative_warp_follows_the_classmate_farthest_from_the_other_class(tmp_path, flag, other_class, expected):
    # Iwana & Uchida 2021: the guide is the classmate that is most unlike the other classes. Classmates at 7 and 13:
    # the path waits 3 steps before the pulse and 3 after it, or the reverse, so 43 points shrink to 40 with the pulse at 13 or 10
    b = pulse(other_class)
    data, loader = classification(tmp_path, [pulse(10), b, pulse(7), b, pulse(13), b], flag)
    for _ in range(3):  # whatever is drawn
        x = data[0][0][:, 0].numpy()
        x = x - x.min()
        peak = (x * np.arange(40)).sum() / x.sum()
        assert peak == pytest.approx(expected, abs=0.3), f'the other class at {other_class}'
        next(iter(loader))


def test_shape_dtw_is_not_plain_dtw(tmp_path):
    rng = np.random.default_rng(0)
    series = [rng.normal(size=40).cumsum().round(3).tolist() for _ in range(6)]
    for plain, shape in (('dtwwarp', 'shapedtwwarp'), ('discdtw', 'discsdtw')):
        assert not np.allclose(*(classification(tmp_path, series, flag)[0][0][0] for flag in (plain, shape)))


def test_each_of_several_guided_switches_acts(tmp_path):
    series = [pulse(10), pulse(25), pulse(13, 2.0), pulse(27), pulse(12, 1.5), pulse(28)]
    flags = ['jitter', 'dtwwarp', 'shapedtwwarp', 'wdba', 'spawner', 'discdtw']
    together = classification(tmp_path, series, *flags)[0][0][0]
    for left_out in flags:
        assert not np.allclose(together, classification(tmp_path, series, *(f for f in flags if f != left_out))[0][0][0]), left_out


@pytest.mark.parametrize('guide, expected', [([0, 1, 6, 10], [0.25, 16 / 3, 16 / 3, 10]), ([0, 5, 9, 10], [0, 5, 5, 9.75])])
def test_weighted_dba_adds_up_every_aligned_step(guide, expected):
    # medoid 0 5 5 10 with weight 1, its nearest neighbour with 0.5. Guide 0 1 6 10: path (0,0) (0,1) (1,2) (2,2) (3,3), so
    # step 0 averages 0, 0 and 1: 0.5 / 2; steps 1 and 2: (5 + 3) / 1.5; step 3: 15 / 1.5.
    # Guide 0 5 9 10: path (0,0) (1,1) (2,1) (3,2) (3,3), so step 3 averages 10, 9 and 10: 19.5 / 2
    x = np.array([[0, 5, 5, 10], guide], dtype=float)[:, :, None]
    in_order = SimpleNamespace(choice=lambda choices, k, replace: choices[:k])  # the medoid is the first of two
    np.testing.assert_allclose(augmentation.wdba(x, np.zeros(2), rng=in_order)[0, :, 0], expected, atol=1e-10)


@pytest.mark.parametrize('flag', VALUES + MOVES + CLASSES)
def test_series_of_different_lengths_are_augmented_and_then_padded(tmp_path, flag):
    lengths = [12, 20, 15, 17, 20, 16]
    rng = np.random.default_rng(0)
    data, loader = classification(tmp_path, [rng.normal(size=n).round(3).tolist() for n in lengths], flag, batch_size=6)
    data.labels_df[0] = range(6) if flag not in GUIDED else data.labels_df[0]  # a label that tells the sample
    try:
        batches = [next(iter(loader)) for _ in range(4)]
    except ValueError as error:
        pytest.fail(f'--{flag}: {error}')
    plain = [data.feature_df.loc[i].values for i in range(6)]
    changed = 0
    for x, labels, mask in batches:
        assert x.shape == (6, 20, 1) and sorted(mask.sum(1).tolist()) == sorted(lengths)
        assert not x[~mask].any() and x[mask].isfinite().all()
        for row, label, kept in zip(x, labels.flatten().tolist(), mask):
            own = [i for i in range(6) if (i % 2 if flag in GUIDED else i) == label and lengths[i] == kept.sum()]
            assert own, f'a series of {kept.sum()} steps has the label {label}'
            changed += not any(np.allclose(row[kept], plain[i], atol=1e-6) for i in own)
    assert changed >= 8, f'{changed} of 24 series changed'  # a permutation of 1 to 4 segments leaves 43 % as they are


@pytest.mark.parametrize('flag', FLAGS)
@pytest.mark.parametrize('channels', [1, 2])
def test_series_of_every_length_can_be_augmented(tmp_path, flag, channels):
    lengths = [1, 1, 6, 2, 3, 9, 2, 4, 5, 7, 1, 8]
    rng = np.random.default_rng(0)
    write_ts(tmp_path, 'Short', 'TRAIN', [':'.join(','.join(map(str, rng.normal(size=n).round(3))) for _ in range(channels)) for n in lengths])
    args = default_args(task_name='classification', data='UEA', model_id='Short', root_path=str(tmp_path), seq_len=9, batch_size=12,
                        num_workers=0, augmentation_ratio=1, **{flag: True})
    data, loader = data_provider(args, 'TRAIN')
    for _ in range(4):
        assert [tuple(data[i][0].shape) for i in range(12)] == [(n, channels) for n in lengths]
        x, _, mask = next(iter(loader))
        assert x.shape == (12, 9, channels) and x.isfinite().all() and sorted(mask.sum(1).tolist()) == sorted(lengths)


@pytest.mark.parametrize('flag, length', [('randompermutation', 1), ('timewarp', 1), ('magwarp', 1), ('windowslice', 9),
                                          ('windowwarp', 3), ('spawner', 2)])
def test_a_series_too_short_for_a_transformation_stays_as_it_is(tmp_path, flag, length):
    series = [np.arange(1.0, length + 1).tolist(), [5.0] * length, np.arange(2.0, length + 2).tolist(), [6.0] * length]
    data, _ = classification(tmp_path, series, flag)
    assert np.array_equal(data[0][0], data.feature_df.loc[[0]].values)


@pytest.mark.parametrize('seed', [2, 99])
def test_the_training_split_is_augmented_however_its_flag_is_spelt(tmp_path, seed):
    # both spellings read the TRAIN file
    upper, _ = classification(tmp_path, [pulse(10), pulse(25)], 'jitter', seed=seed)
    lower, _ = data_provider(upper.args, 'train')
    assert not np.allclose(lower[0][0], lower.feature_df.loc[0].values) and torch.equal(lower[0][0], upper[0][0])


# --- the scripts ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('task, Exp, flags, horizons', [
    ('Forecasting', Exp_Long_Term_Forecast, VALUES + MOVES, ['96', '192', '336', '720']),
    ('Classification', Exp_Classification, FLAGS, [None])])
def test_the_scripts_augment_with_one_switch_each_and_keep_every_result(monkeypatch, capsys, task, Exp, flags, horizons):
    shell = 'python() { shift 2; echo "RUN $*"; }; . "$0"'  # bash expands the loops, python only prints its arguments
    script = subprocess.run(['bash', '-c', shell, str(SCRIPTS / task / 'PatchTST.sh')], capture_output=True, text=True, check=True)
    commands = [line.split()[1:] for line in script.stdout.splitlines() if line.startswith('RUN')]
    args = [cli.build_parser().parse_args(command) for command in commands]
    assert all(a.augmentation_ratio == 1 for a in args)
    switches = [[flag for flag in FLAGS if getattr(a, flag)] for a in args]
    names = [(*on, str(a.pred_len) if horizons[0] else None) for on, a in zip(switches, args)]
    assert sorted(names, key=str) == sorted(((flag, h) for flag in flags if flag != 'randompermutation' for h in horizons), key=str)
    settings = []  # the folder a run writes to
    monkeypatch.setattr(Exp, '__init__', lambda self, args: None)
    monkeypatch.setattr(Exp, 'train', lambda self, setting: settings.append(setting))
    monkeypatch.setattr(Exp, 'test', lambda self, setting: None)
    for command in commands:
        monkeypatch.setattr(sys, 'argv', ['run.py', *command])
        cli.main()
    assert len(set(settings)) == len(commands), f'{len(commands)} runs write to {len(set(settings))} folders'


# --- the seed ---------------------------------------------------------------------------------------------------------

@pytest.fixture(params=['forecasting', 'classification'])
def epochs(request, tmp_path, table):
    """Two epochs of training batches: a dictionary per epoch, from what no switch changes (target or class) to the input."""
    def run(run_seed=7, start_method=None, **given):
        if request.param == 'forecasting':
            loader = forecasting(tmp_path, table['custom'], 'windowwarp', **given)[1]
        else:
            loader = classification(tmp_path, [pulse(10 + i, height=1 + i) for i in range(6)], 'jitter', **given)[1]
            loader.dataset.labels_df[0] = range(6)  # so that a label tells the sample
        loader.multiprocessing_context = start_method
        np.random.seed(run_seed), torch.manual_seed(run_seed)
        passes = [{tuple(y.flatten().tolist()): x for batch in loader for x, y in zip(batch[0], batch[1])} for _ in range(2)]
        assert [len(items) for items in passes] == [len(loader.dataset)] * 2
        return passes
    return run


def share_equal(one, other):
    assert one.keys() == other.keys()
    return np.mean([torch.equal(one[key], other[key]) for key in one])


def test_seed_and_nothing_else_controls_the_augmentation(epochs):
    # run.py --seed: "seed of the data augmentation; the run's own seed is --run_seed"
    first = epochs(seed=2)
    for other in (epochs(seed=2), epochs(seed=2, run_seed=8), epochs(seed=2, num_workers=2), epochs(seed=2, num_workers=3)):
        assert [share_equal(*pair) for pair in zip(first, other)] == [1, 1]
    assert max(share_equal(*pair) for pair in zip(first, epochs(seed=99))) < 0.5


@pytest.mark.parametrize('num_workers', [0, 2])
def test_every_epoch_and_every_sample_has_its_own_draw(epochs, num_workers):
    one, two = epochs(num_workers=num_workers)
    assert share_equal(one, two) < 0.5


def test_two_samples_do_not_share_their_noise(tmp_path):
    data, loader = classification(tmp_path, [pulse(10)] * 4, 'jitter')
    noise = np.stack([data[i][0] for i in range(4)])
    assert np.abs(noise[0] - noise[1:]).max(axis=(1, 2)).min() > 0.01
    assert np.array_equal(data[0][0], noise[0])  # the same sample again in the same epoch
    next(iter(loader))
    assert not np.allclose(data[0][0], noise[0])  # and in the next


def saved(tmp_path, monkeypatch, command, **given):
    """The checkpoints of a run.py command."""
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / '_'.join(map(str, given.values()))
    words = [word for key, value in given.items() for word in (f'--{key}', *([] if value is True else [str(value)]))]
    monkeypatch.setattr(sys, 'argv', ['run.py', *command.split(), '--no_use_gpu', '--num_workers', '0', '--checkpoints', str(folder), *words])
    cli.main()
    return [torch.load(path) for path in sorted(folder.glob('*/checkpoint.pth'))]


def equal(one, other):
    return all(torch.equal(one[key], other[key]) for key in one)


@pytest.mark.parametrize('flag', ['jitter', 'dtwwarp'])
def test_seed_changes_the_weights_of_an_augmented_classification_run_only(tmp_path, monkeypatch, capsys, flag):
    rng = np.random.default_rng(0)
    for split in ('TRAIN', 'TEST'):
        write_ts(tmp_path, 'Noise', split, [rng.normal(size=16).round(3).tolist() for _ in range(12)])
    command = ('--task_name classification --is_training 1 --model_id Noise --model DLinear --data UEA --root_path ./ '
               '--batch_size 4 --train_epochs 1 --moving_avg 3 --run_seed 7')
    run = lambda **given: saved(tmp_path, monkeypatch, command, **given)[0]
    assert not equal(run(augmentation_ratio=1, seed=2, **{flag: True}), run(augmentation_ratio=1, seed=99, **{flag: True}))
    assert equal(run(augmentation_ratio=0, seed=2), run(augmentation_ratio=0, seed=99))


def test_seed_leaves_the_frequency_modes_of_a_second_fedformer_run_alone(tmp_path, monkeypatch, capsys, table):
    forecasting(tmp_path, table['custom'])  # writes data.csv
    command = ('--task_name long_term_forecast --is_training 1 --model_id f --model FEDformer --data custom --root_path ./ '
               '--data_path data.csv --features M --seq_len 96 --label_len 8 --pred_len 8 --enc_in 3 --dec_in 3 --c_out 3 --d_model 16 '
               '--d_ff 16 --e_layers 1 --d_layers 1 --train_epochs 1 --run_seed 7 --itr 2 --augmentation_ratio 1')
    modes = [[{key: value.tolist() for key, value in weights.items() if not value.is_floating_point()}
              for weights in saved(tmp_path, monkeypatch, command, seed=seed)] for seed in (2, 99)]
    assert len(modes[0]) == 2 and modes[0][0] and modes[0][0] != modes[0][1]  # the two runs of a call select their own
    assert modes[0] == modes[1]


@pytest.mark.parametrize('data, flags', [(data, flags) for data in ('ETTh1', 'ETTm1') for flags in ([], ['jitter'], ['windowslice'])]
                         + [('custom', [flag]) for flag in VALUES + MOVES] + [('UEA', [flag]) for flag in FLAGS] + [('custom', FLAGS[:11])])
def test_the_augmentation_leaves_the_runs_own_generator_alone(tmp_path, table, data, flags):
    # docs/research/training.md: "--seed is the seed of the data augmentation only". FEDformer draws its modes from NumPy's
    np.random.seed(7), np.random.normal()  # an odd count: half of a pair of normal draws waits in the state
    before = np.random.get_state()
    if data == 'UEA':
        loader = classification(tmp_path, [pulse(10 + i) for i in range(8)], *flags, seed=2)[1]
    else:
        loader = forecasting(tmp_path, table[data], *flags, data=data, seed=2)[1]
    next(iter(loader))
    assert all(np.array_equal(a, b) for a, b in zip(before, np.random.get_state()))


# --- loader processes -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('ratio', [0, 1])
def test_classification_loads_in_spawned_processes(tmp_path, ratio):
    # macOS and Windows start processes by spawn, which pickles the data set and the collate function. No series is as long
    # as --seq_len, the width a model expects
    series = [pulse(10 + i, length=15) for i in range(6)]
    batches = []
    for num_workers in (0, 1):
        loader = classification(tmp_path, series, 'jitter', augmentation_ratio=ratio, num_workers=num_workers, seq_len=20)[1]
        loader.multiprocessing_context = 'spawn' if num_workers else None
        torch.manual_seed(0)
        try:
            batches.append(next(iter(loader)))
        except (AttributeError, TypeError) as error:  # "Can't pickle local object"
            pytest.fail(f'{num_workers} spawned process: {error}')
    x, _, mask = batches[1]
    assert x.shape == (4, 20, 1) and mask.sum(1).tolist() == [15] * 4 and not x[~mask].any()
    clean = torch.tensor(loader.dataset.feature_df.values).reshape(6, 15)
    assert all(bool(torch.isclose(clean, row[:15, 0].double(), atol=1e-6).all(1).any()) == (ratio == 0) for row in x)
    assert all(torch.equal(a, b) for a, b in zip(*batches))
