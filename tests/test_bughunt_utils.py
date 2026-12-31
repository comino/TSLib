"""Bug hunt: metrics, early stopping and augmentations."""
import numpy as np
import pytest
import torch

from tslib import default_args
from tslib.utils import augmentation
from tslib.utils.dtw import shape_dtw
from tslib.utils.losses import mase_loss
from tslib.utils.metrics import CORR, metric
from tslib.utils.tools import EarlyStopping

RAMP = np.arange(12.).reshape(-1, 1)
STEP = np.where(np.arange(12) < 3, 0., 50.).reshape(-1, 1)


def test_corr_of_a_perfectly_correlated_forecast_is_one():
    # Pearson correlation, LSTNet's CORR: sum(a*b) / sqrt(sum(a^2) * sum(b^2)) per channel; pred = 2*true + 1 gives 1
    true = np.array([[1., 10.], [2., 30.], [3., 20.], [5., 40.]])
    assert CORR(2 * true + 1, true) == pytest.approx(1.0)


def test_the_metrics_of_a_forecast_by_hand():
    # errors 0 and 2 of the values 1 and 4: MAE, MSE, RMSE as the root of the MSE over everything, MAPE, MSPE
    assert metric(np.array([[[1., 6.]]]), np.array([[[1., 4.]]])) == pytest.approx((1, 2, 2 ** 0.5, 0.25, 0.125))


def test_mase_scales_each_series_by_its_own_history():
    # Hyndman and Koehler 2006: the error over the mean absolute error of the naive forecast in the same series, here 1 and 3
    history, ones = torch.tensor([[1., 2., 3.], [1., 4., 7.]]), torch.ones(2, 1)
    assert mase_loss()(history, 1, 4 * ones, ones, ones).item() == pytest.approx((3 / 1 + 3 / 3) / 2)


def test_early_stopping_keeps_the_best_checkpoint_when_the_loss_becomes_nan(tmp_path):
    # EarlyStopping saves when the "validation loss decreased" (utils/tools.py); the experiments test that checkpoint
    stopper = EarlyStopping(patience=3)
    model = torch.nn.Linear(1, 1)
    torch.nn.init.constant_(model.weight, 1.0)
    stopper(0.5, model, str(tmp_path))
    torch.nn.init.constant_(model.weight, float('nan'))  # the next epoch diverges
    stopper(float('nan'), model, str(tmp_path))
    assert torch.load(tmp_path / 'checkpoint.pth')['weight'].item() == 1.0


def test_jitter_draws_new_noise_for_each_training_sample():
    # jitter adds random noise to each sample (Um et al. 2017, cited in utils/augmentation.py); UEAloader calls this per sample
    args = default_args(augmentation_ratio=1, jitter=True)
    window = np.zeros((1, 8, 2))
    first = augmentation.run_augmentation_single(window, None, args)[0]
    second = augmentation.run_augmentation_single(window, None, args)[0]
    assert not np.array_equal(first, second)


def test_permutation_flag_permutes_some_training_samples():
    # run.py --permutation: "Equal Length Permutation preset augmentation"; one segment (no change) has probability 1/4 a sample
    args = default_args(augmentation_ratio=1, permutation=True)
    window = np.arange(12.).reshape(1, 12, 1)
    unchanged = sum(np.array_equal(augmentation.run_augmentation_single(window, None, args)[0], window) for _ in range(20))
    assert unchanged < 20


@pytest.mark.parametrize('seg_mode', ['equal', 'random'])  # run.py --permutation and --randompermutation
def test_permutation_shuffles_segments_of_unequal_length(seg_mode):
    # permutation reorders the segments of a series: 10 steps in 3 or 4 segments (np.array_split) are a normal input
    np.random.seed(0)
    x = np.arange(40.).reshape(4, 10, 1)
    try:
        out = augmentation.permutation(x, seg_mode=seg_mode)
    except ValueError as error:
        pytest.fail(f'permutation raised ValueError: {error}')
    assert np.array_equal(np.sort(out, axis=1), x)


@pytest.mark.parametrize('augment', [
    lambda x, labels: augmentation.spawner(x, labels, sigma=0.),
    augmentation.random_guided_warp,
    lambda x, labels: augmentation.discriminative_guided_warp(x, labels, use_variable_slice=False),
], ids=['spawner', 'random_guided_warp', 'discriminative_guided_warp'])
def test_guided_augmentation_pairs_a_sample_with_its_own_class(augment):
    # "guarentees that same one isnt selected", "remove ones of different classes" (utils/augmentation.py):
    # sample 0's only classmate is its twin, sample 2; averaging with it or warping along it leaves the ramp as it is
    x, labels = np.stack([RAMP, STEP, RAMP]), np.array([0, 1, 0])
    np.random.seed(0)
    assert np.abs(augment(x, labels)[0] - RAMP).max() == pytest.approx(0)


def test_shape_dtw_is_symmetric_within_its_window():
    # DTW with the symmetric step pattern and the band |i - j| <= window is symmetric: d(a, b) == d(b, a), as dtw() is
    a = np.sin(np.arange(20) / 2.).reshape(-1, 1)
    b = np.roll(a, 2, axis=0)
    there = shape_dtw(a, b, slope_constraint='symmetric', window=2)
    assert shape_dtw(b, a, slope_constraint='symmetric', window=2) == pytest.approx(there)


def test_early_stopping_saves_the_first_finite_loss_after_nan(tmp_path):
    # a NaN loss is no best score: the first finite one after it is the "validation loss decreased" case
    stopper = EarlyStopping(patience=3)
    model = torch.nn.Linear(1, 1)
    for loss, weight in [(float('nan'), 1.0), (0.5, 2.0), (float('nan'), 3.0)]:
        torch.nn.init.constant_(model.weight, weight)
        stopper(loss, model, str(tmp_path))
    assert torch.load(tmp_path / 'checkpoint.pth')['weight'].item() == 2.0


@pytest.mark.parametrize('losses', [[float('nan')] * 4, [float('inf')] * 4, [float('inf'), float('nan')] * 2])
def test_early_stopping_stops_when_no_loss_is_finite(tmp_path, losses):  # --patience: epochs without a better loss
    stopper = EarlyStopping(patience=3)
    model = torch.nn.Linear(1, 1)
    stopped = []
    for epoch, loss in enumerate(losses):
        torch.nn.init.constant_(model.weight, epoch)
        stopper(loss, model, str(tmp_path))
        stopped.append(stopper.early_stop)
    assert stopped == [False, False, False, True]
    assert torch.load(tmp_path / 'checkpoint.pth')['weight'].item() == 0.0, 'a loss that is no better was saved'


def test_early_stopping_takes_no_loss_of_minus_infinity_as_the_best(tmp_path):
    stopper = EarlyStopping(patience=2)
    model = torch.nn.Linear(1, 1)
    for epoch, loss in enumerate([0.5, float('-inf'), 0.6]):
        assert not stopper.early_stop
        torch.nn.init.constant_(model.weight, epoch)
        stopper(loss, model, str(tmp_path))
    assert stopper.early_stop and torch.load(tmp_path / 'checkpoint.pth')['weight'].item() == 0.0


def test_early_stopping_counts_anew_from_the_first_finite_loss(tmp_path):
    stopper = EarlyStopping(patience=2)
    model = torch.nn.Linear(1, 1)
    for loss in (float('nan'), float('nan'), 0.5, 0.6):
        stopper(loss, model, str(tmp_path))
        assert not stopper.early_stop
    stopper(0.7, model, str(tmp_path))
    assert stopper.early_stop


def test_discriminative_guided_warp_draws_prototypes_by_class(monkeypatch):
    # guided warping (Iwana & Uchida 2021): positives are the sample's classmates, negatives the other classes
    drawn, choice = [], np.random.choice
    monkeypatch.setattr(np.random, 'choice', lambda a, *args, **kwargs: drawn.append(set(np.atleast_1d(a).tolist()))
                        or choice(a, *args, **kwargs))
    x, labels = np.stack([RAMP, STEP, RAMP, STEP + 1]), np.array([0, 1, 0, 1])
    augmentation.discriminative_guided_warp(x, labels, use_variable_slice=False)
    assert drawn[:2] == [{2}, {1, 3}]  # sample 0: its classmate, then the two of the other class
