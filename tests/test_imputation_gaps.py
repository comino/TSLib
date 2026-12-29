"""Imputation: what a mask hides has no value, so nothing it holds may reach the output; a series may be hidden altogether."""
import pytest
import torch

from tests.test_registry import RUNNABLE, SMALL, offered, sizes
from tslib import build_model
from tslib.layers.StandardNorm import masked_standardize

IMPUTERS = [name for name in RUNNABLE if "imputation" in offered(name)]


def imputer(name):
    torch.manual_seed(0)
    return build_model(name, task_name="imputation", **{**SMALL, "enc_in": 3, "dec_in": 3, "c_out": 3},
                       **sizes("imputation", name)).eval()


def windows():
    g = torch.Generator().manual_seed(1)
    x, marks = 3 * torch.randn(2, 96, 3, generator=g) + 5, torch.rand(2, 96, 4, generator=g) - 0.5
    return x, marks, (torch.rand(2, 96, 3, generator=g) > 0.25).float()  # 1: observed


def impute(model, x, marks, mask):
    torch.manual_seed(2)  # Informer and Reformer sample inside the forward pass
    return model(x, marks, None, None, mask)


@pytest.mark.parametrize("name", IMPUTERS)
def test_what_a_masked_step_holds_does_not_reach_the_output(name):
    # exp_imputation fills a masked step with 0; a caller's own table has NaN there
    model, (x, marks, mask) = imputer(name), windows()
    with torch.no_grad():
        expected = impute(model, x.masked_fill(mask == 0, 0), marks, mask)
        got = [impute(model, x.masked_fill(mask == 0, hidden), marks, mask) for hidden in (float("nan"), 1e6)]
    assert expected.isfinite().all()
    assert torch.equal(got[0], expected) and torch.equal(got[1], expected)


@pytest.mark.parametrize("name", IMPUTERS)
def test_a_series_without_an_observed_step_leaves_loss_and_gradients_finite(name):
    model, (x, marks, mask) = imputer(name), windows()
    mask[0, :, 1] = 0
    out = impute(model, x.masked_fill(mask == 0, 0), marks, mask)
    assert out.isfinite().all()
    (out - x)[mask == 0].pow(2).mean().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("name", IMPUTERS)
def test_the_callers_window_stays_as_it_was(name):
    model, (x, marks, mask) = imputer(name), windows()
    given = x.masked_fill(mask == 0, float("nan"))
    before = given.clone()
    with torch.no_grad():
        impute(model, given, marks, mask)
    torch.testing.assert_close(given, before, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("name", IMPUTERS)
def test_no_mask_means_every_step_is_observed(name):  # forward(..., mask=None) is the signature's default
    model, (x, marks, _) = imputer(name), windows()
    with torch.no_grad():
        torch.testing.assert_close(impute(model, x, marks, None), impute(model, x, marks, torch.ones_like(x)))


def test_masked_standardize_ignores_a_nan_in_the_gap():
    # by hand: 1 and 3 are observed, mean 2, deviation 1
    x, mask = torch.tensor([[[1.0], [float("nan")], [3.0]]]), torch.tensor([[[1.0], [0.0], [1.0]]])
    out, means, stdev = masked_standardize(x, mask)
    torch.testing.assert_close(means.flatten(), torch.tensor([2.0]))
    torch.testing.assert_close(stdev.flatten(), torch.tensor([1.0]), atol=1e-4, rtol=0)
    torch.testing.assert_close(out.flatten(), torch.tensor([-1.0, 0.0, 1.0]), atol=1e-4, rtol=0)
