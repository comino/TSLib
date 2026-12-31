"""The losses of the M4 experiment, against their definitions worked out by hand."""
import numpy as np
import pytest
import torch

from tests.test_run_folder import experiment, work  # noqa: F401  (work is a fixture)
from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast

LOSSES = ['MSE', 'MAPE', 'MASE', 'SMAPE']


def loss_of(name, forecast, target, insample=(1., 2., 4.), mask=None):
    row = lambda values: torch.as_tensor(values, dtype=torch.float32)[None]
    return Exp_Short_Term_Forecast._select_criterion(None, name)(
        row(insample), 1, row(forecast), row(target), torch.ones(1, len(target)) if mask is None else row(mask))


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
@pytest.mark.parametrize('target', [2., 0.])
@pytest.mark.parametrize('loss', LOSSES)
def test_a_forecast_that_is_no_number_has_no_finite_loss(loss, target, bad):
    assert not loss_of(loss, [bad, 3.], [target, 2.]).isfinite()


@pytest.mark.parametrize('loss, expected', [
    ('MSE', (0 + 4) / 2), ('MAPE', (0 + 2 / 2) / 2),
    ('MASE', (0 + 2 / 1.5) / 2),  # the series 1, 2, 4 moves by 1.5 per step
    ('SMAPE', 200 * (0 + 2 / 6) / 2)])  # 0 against 0: numerator and denominator are 0, which counts as no error
def test_zero_against_zero_is_no_error_and_leaves_the_gradient_finite(loss, expected):
    forecast = torch.tensor([0., 4.], requires_grad=True)
    value = loss_of(loss, forecast, [0., 2.])
    value.backward()
    assert value.item() == pytest.approx(expected) and forecast.grad.isfinite().all() and forecast.grad[1] > 0


def test_a_step_without_a_scale_does_not_count():
    assert loss_of('MAPE', [5., 3.], [0., 2.]).item() == pytest.approx(0.5 / 2)  # no percentage of 0
    assert loss_of('MASE', [5., 3.], [0., 2.], insample=(3., 3., 3.)).item() == 0  # a series that never moves
    assert loss_of('SMAPE', [5., 3.], [0., 2.], mask=[0., 1.]).item() == pytest.approx(200 * (1 / 5) / 2)  # 0 fills a short series


@pytest.mark.parametrize('loss', LOSSES)
def test_a_model_that_has_turned_nan_replaces_no_good_one(work, capsys, loss):  # noqa: F811
    exp, batches = experiment('short_term_forecast', loss=loss, train_epochs=4, patience=1, learning_rate=0.), []

    def break_down(model, _):
        batches.extend([1] * model.training)
        if len(batches) == 3:  # two batches an epoch: in the second one
            with torch.no_grad():
                [weight.fill_(float('nan')) for weight in model.parameters()]
    exp.model.register_forward_pre_hook(break_down)
    kept = exp.train('run').state_dict()
    told = [float(line.split('Vali Loss: ')[1].split()[0]) for line in capsys.readouterr().out.splitlines() if 'Vali Loss' in line]
    assert np.isfinite(told[0]) and len(told) == 2 and np.isnan(told[1])  # patience 1: the first epoch without a better loss ends it
    assert all(weight.isfinite().all() for weight in kept.values())


@pytest.mark.parametrize('loss, far', [('MAPE', (0 + 1 / 2) / 2), ('MASE', 0), ('SMAPE', 200 * (2 / 4 + 1 / 5) / 2)])
def test_a_scale_near_0_gives_no_loss_that_is_no_number(loss, far):
    # 1 / 1e-40 is beyond a float32. No error over it is still none; one over it counts as over 0, but SMAPE's quotient is an ordinary number
    tiny = 1e-40
    for forecast, expected in ([tiny, 2.], 0), ([3 * tiny, 3.], far):
        forecast = torch.tensor(forecast, requires_grad=True)
        value = loss_of(loss, forecast, [tiny, 2.], insample=(0., tiny))
        value.backward()
        assert value.item() == pytest.approx(expected, rel=1e-4) and (loss == 'SMAPE' or forecast.grad.isfinite().all())
