"""Augmentation: what a training window may contain, what --seed controls, and that each switch does what its name says."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_data_files import write_ts
from tslib import default_args
from tslib.data_provider.data_factory import data_provider

SCRIPTS = Path(__file__).resolve().parent.parent / 'scripts/long_term_forecast/AugmentSample'


def script_flags(task):
    return re.search(r'for aug in (.+)', (SCRIPTS / task / 'PatchTST.sh').read_text())[1].split()


VALUES = ['jitter', 'scaling', 'rotation', 'magwarp']  # change values where they stand
MOVES = ['permutation', 'randompermutation', 'timewarp', 'windowslice', 'windowwarp', 'dtwwarp', 'shapedtwwarp']  # move them in time
CLASSES = ['spawner', 'wdba', 'discdtw', 'discsdtw']  # mix or compare the members of classes
SEQ, PRED = 24, 4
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
    """How far an input window moves when only rows from its first target on change places (mean and deviation stay)."""
    first_target, end = index + SEQ, TRAIN[data]
    other = values.copy()
    other[first_target:end] = values[first_target:end][::-1]
    change = 0
    windows = [forecasting(root, table, *flags, data=data, seed=seed) for table in (values, other)]
    for _ in range(2):  # epochs
        change = max(change, np.abs(windows[0][0][index][0] - windows[1][0][index][0]).max())
        [next(iter(loader)) for _, loader in windows]
    return change


@pytest.mark.parametrize('flag', VALUES + MOVES)
def test_an_input_window_knows_nothing_from_its_first_target_on(tmp_path, table, flag):
    for seed in (1, 2, 3):
        for index in (0, 5, 60, TRAIN['custom'] - SEQ - PRED):
            assert leaks(tmp_path, table['custom'], [flag], 'custom', seed, index) < 1e-9, f'--seed {seed}, window {index}'


@pytest.mark.parametrize('data, flags', [('ETTh1', ['windowslice']), ('ETTm1', ['windowslice']),
                                         ('custom', ['jitter', 'windowslice', 'dtwwarp', 'permutation'])])
def test_no_loader_and_no_combination_leaks(tmp_path, table, data, flags):
    assert leaks(tmp_path, table[data], flags, data, seed=2, index=60) < 1e-9


@pytest.mark.parametrize('flag', VALUES + MOVES)
def test_a_switch_changes_the_input_and_leaves_the_targets(tmp_path, table, flag):
    plain, _ = forecasting(tmp_path, table['custom'], augmentation_ratio=0)
    augmented, _ = forecasting(tmp_path, table['custom'], flag)
    changed = 0
    for index in range(len(plain)):
        (x, *rest), (new_x, *new_rest) = plain[index], augmented[index]
        changed += not np.allclose(x, new_x)
        assert new_x.shape == x.shape and all(np.array_equal(a, b) for a, b in zip(rest, new_rest))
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


def test_the_forecasting_script_names_every_switch_that_works_there():
    assert sorted(script_flags('Forecasting')) == sorted(set(VALUES + MOVES) - {'randompermutation'})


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


def test_guided_switches_do_not_starve_each_other(tmp_path):
    data, _ = classification(tmp_path, [pulse(10), pulse(25), pulse(13), pulse(27)], 'jitter', 'dtwwarp', 'wdba', 'discdtw')
    assert data[0][0].shape == (40, 1) and not np.allclose(data[0][0], data.feature_df.loc[0].values)


@pytest.mark.parametrize('flag', VALUES + MOVES + CLASSES)
def test_series_of_different_lengths_are_augmented_and_then_padded(tmp_path, flag):
    series = [pulse(5, length=n) for n in (12, 20, 15, 17, 20, 16)]
    try:
        x, _, mask = next(iter(classification(tmp_path, series, flag, batch_size=6)[1]))
    except ValueError as error:
        pytest.fail(f'--{flag}: {error}')
    assert x.shape == (6, 20, 1) and sorted(mask.sum(1).tolist()) == [12, 15, 16, 17, 20, 20]
    assert not x[~mask].any() and x[mask].isfinite().all()


def test_the_classification_script_names_every_switch():
    assert sorted(script_flags('Classification')) == sorted(set(VALUES + MOVES + CLASSES) - {'randompermutation'})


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
    data, _ = classification(tmp_path, [pulse(10)] * 4, 'jitter', num_workers=0)
    noise = np.stack([data[i][0] for i in range(4)])
    assert np.abs(noise[0] - noise[1:]).max(axis=(1, 2)).min() > 0.01


@pytest.mark.parametrize('data', [*TRAIN, 'UEA'])
@pytest.mark.parametrize('flags', [(), ('jitter',), ('windowslice',)])
def test_the_augmentation_leaves_the_runs_own_generator_alone(tmp_path, table, data, flags):
    # docs/research/training.md: "--seed is the seed of the data augmentation only". FEDformer draws its modes from NumPy's
    np.random.seed(7)
    if data == 'UEA':
        loader = classification(tmp_path, [pulse(10), pulse(25)], *flags, seed=2)[1]
    else:
        loader = forecasting(tmp_path, table[data], *flags, data=data, seed=2)[1]
    next(iter(loader))
    assert np.random.rand() == np.random.RandomState(7).rand()


# --- loader processes -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('ratio', [0, 1])
def test_classification_loads_in_spawned_processes(tmp_path, ratio):
    # macOS and Windows start processes by spawn, which pickles the data set and the collate function
    series = [pulse(10 + i, length=20) for i in range(6)]
    batches = []
    for num_workers in (0, 1):
        loader = classification(tmp_path, series, 'jitter', augmentation_ratio=ratio, num_workers=num_workers)[1]
        loader.multiprocessing_context = 'spawn' if num_workers else None
        torch.manual_seed(0)
        try:
            batches.append(next(iter(loader)))
        except (AttributeError, TypeError) as error:  # "Can't pickle local object"
            pytest.fail(f'{num_workers} spawned process: {error}')
    assert batches[1][0].shape == (4, 20, 1)
    assert all(torch.equal(a, b) for a, b in zip(*batches))
