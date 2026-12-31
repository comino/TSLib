"""Imputation: what a mask hides has no value, so nothing it holds may reach the output; a series may be hidden altogether."""
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_bughunt_exp import bare
from tests.test_registry import RUNNABLE, SMALL, offered, sizes
from tslib import build_model, cli, default_args
from tslib.data_provider.data_factory import data_provider
from tslib.exp.exp_imputation import Exp_Imputation
from tslib.layers.StandardNorm import masked_standardize

IMPUTERS = [name for name in RUNNABLE if "imputation" in offered(name)]


def imputer(name, channels=3):
    torch.manual_seed(0)
    return build_model(name, task_name="imputation", **{**SMALL, **dict.fromkeys(("enc_in", "dec_in", "c_out"), channels)},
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


@pytest.mark.parametrize("hidden", [0.0, float("nan")])
@pytest.mark.parametrize("channels", [3, 1])  # one series of three hidden in one window; the only series hidden in both
@pytest.mark.parametrize("name", IMPUTERS)
def test_a_model_trains_on_a_series_without_an_observed_step(name, channels, hidden):
    model, (x, marks, mask) = imputer(name, channels).train(), windows()
    x, mask = x[..., :channels], mask[..., :channels]
    mask[0, :, 1 % channels] = 0
    if channels == 1:
        mask[:] = 0
    out = impute(model, x.masked_fill(mask == 0, hidden), marks, mask)
    loss = (out - x)[mask == 0].pow(2).mean()
    assert out.isfinite().all() and loss.isfinite()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(gradient.isfinite().all() for gradient in gradients)
    assert any(gradient.count_nonzero() for gradient in gradients)


def test_dlinear_rebuilds_from_the_observed_steps():
    # by hand: its first weights are 1 / 4 each and trend + season is the window, so every step is the mean of 1, 0, 3, 0
    model = build_model("DLinear", task_name="imputation", seq_len=4, pred_len=0, label_len=0, enc_in=1)
    for layer in (model.Linear_Seasonal, model.Linear_Trend):
        layer.bias.data.zero_()
    x, mask = torch.tensor([1.0, float("nan"), 3.0, 0.0])[None, :, None], torch.tensor([1.0, 0.0, 1.0, 1.0])[None, :, None]
    torch.testing.assert_close(model(x, None, None, None, mask), torch.ones(1, 4, 1))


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


# --- gaps of the file, in the experiment --------------------------------------------------------------------------------

class Guess(torch.nn.Module):
    """Answers 0, or `level`, everywhere and keeps what it was given."""

    def __init__(self):
        super().__init__()
        self.level, self.given = torch.nn.Parameter(torch.zeros(1)), []

    def forward(self, x, marks, _, __, mask):
        self.given.append((x.clone(), mask.clone()))
        return x * 0 + self.level


@pytest.fixture
def holes(tmp_path, monkeypatch):
    """A table with 200 rows of which a tenth is missing in each of two series; the values scaled as the loaders scale."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    values = rng.normal(size=(200, 2)) * [1, 10] + [5, -50]
    values[rng.random((200, 2)) < 0.1] = np.nan
    pd.DataFrame({"date": pd.date_range("2024-01-01", periods=200, freq="h"), "a": values[:, 0], "OT": values[:, 1]}).to_csv("data.csv", index=False)
    train = values[:140]  # the first 70 %
    return (values - np.nanmean(train, 0)) / np.nanstd(train, 0)


def imputation(features, **more):
    return bare(Exp_Imputation, Guess(), **{**dict(task_name="imputation", data="custom", root_path=".", data_path="data.csv", features=features, seq_len=8,
                                                   label_len=0, pred_len=0, enc_in=2, c_out=2, batch_size=16, train_epochs=1, learning_rate=0.), **more})


def drawn(monkeypatch):  # the random numbers a run draws per batch: a value is hidden where they are at most --mask_rate
    kept, rand = [], torch.rand
    torch.manual_seed(0)
    monkeypatch.setattr(torch, "rand", lambda *shape, **more: kept.append(rand(*shape, **more)) or kept[-1].clone())
    return kept


def errors(scaled, first, end, draws, rate, columns):
    """Per batch the squared errors of the answer 0 on what was hidden and has a value, and what the model may see of the batch."""
    windows = np.stack([scaled[start:start + 8] for start in range(first, end - 7)])
    for draw, batch in zip(draws, np.split(windows, range(16, len(windows), 16)), strict=True):
        hidden, missing = draw.numpy() <= rate, np.isnan(batch)
        yield batch[..., columns][(hidden & ~missing)[..., columns]] ** 2, ~hidden & ~missing, batch


@pytest.mark.parametrize("rate", [0.25, 0.05])
@pytest.mark.parametrize("features, columns", [("M", [0, 1]), ("MS", [1])])
def test_a_gap_of_the_file_is_neither_scored_nor_shown_as_a_value(holes, monkeypatch, features, columns, rate):
    # docs, use/tasks.md: the mask is 0 where a value is missing; train with the error on known values that you hide yourself
    exp, draws = imputation(features, mask_rate=rate), drawn(monkeypatch)
    data_set, loader = exp._get_data("test")
    loss = exp.vali(data_set, loader, torch.nn.MSELoss())
    expected = list(errors(holes, 160, 200, draws, rate, columns))
    assert loss == pytest.approx(np.mean([squared.mean() for squared, *_ in expected if len(squared)]), rel=1e-5)
    draws.clear(), exp.model.given.clear()
    exp.test("run")
    expected = list(errors(holes, 160, 200, draws, rate, columns))
    assert np.load("results/run/metrics.npy")[1] == pytest.approx(np.concatenate([squared for squared, *_ in expected]).mean(), rel=1e-5)
    for (x, mask), (_, seen, batch) in zip(exp.model.given, expected, strict=True):
        assert np.array_equal(mask.numpy(), seen)
        np.testing.assert_allclose(x.numpy(), np.where(seen, batch, 0), rtol=1e-5)


def test_the_training_loss_leaves_the_gaps_out(holes, monkeypatch, capsys):
    exp, draws = imputation("M"), drawn(monkeypatch)
    get = exp._get_data

    def in_order(flag):  # a loader that does not shuffle, so that the test knows the windows
        data_set, _ = get(flag)
        return data_set, torch.utils.data.DataLoader(data_set, batch_size=16)
    exp._get_data = in_order
    exp.train("run")
    expected = list(errors(holes, 0, 140, draws[:9], 0.25, [0, 1]))  # 133 windows
    told = float(capsys.readouterr().out.split("Train Loss: ")[1].split()[0])
    assert told == pytest.approx(np.mean([squared.mean() for squared, *_ in expected]), rel=1e-5)
    assert exp.model.level.isfinite().all()


def test_a_batch_that_hides_nothing_but_gaps_does_not_count(holes, monkeypatch):
    exp = imputation("S", batch_size=1)
    gap = torch.tensor([[[1.], [float("nan")], [2.]]])
    monkeypatch.setattr(torch, "rand", lambda *_, **__: torch.tensor([[[1.], [0.], [1.]]]))
    whole = torch.tensor([[[1.], [3.], [2.]]])
    batches = [(x, None, torch.zeros(1, 3, 1), None) for x in (gap, whole)]
    assert exp.vali(None, batches, torch.nn.MSELoss()) == pytest.approx(9)


@pytest.mark.parametrize("name", ["DLinear", "TimesNet"])  # the second scales a window by what it sees of it
def test_run_py_imputes_a_table_with_gaps(holes, monkeypatch, tmp_path, name):
    monkeypatch.setattr(sys, "argv", ("run.py --task_name imputation --is_training 1 --model_id t --data custom --root_path . --data_path data.csv --features M "
                                      "--enc_in 2 --dec_in 2 --c_out 2 --seq_len 8 --label_len 0 --pred_len 0 --d_model 8 --d_ff 8 --e_layers 1 --top_k 2 "
                                      f"--num_kernels 2 --train_epochs 1 --no_use_gpu --model {name}").split())
    cli.main()
    assert np.isfinite(np.load(next(tmp_path.glob("results/*/metrics.npy")))[:3]).all()
    weights = torch.load(next(tmp_path.glob("checkpoints/*/checkpoint.pth")), weights_only=True)
    assert all(weight.isfinite().all() for weight in weights.values())


@pytest.mark.parametrize("flag", ["train", "val", "test"])
@pytest.mark.parametrize("data, rows, train", [("custom", 100, 70), ("ETTh1", 14400, 8640), ("ETTm1", 57600, 34560)])
def test_a_series_that_starts_after_the_training_part_is_refused_by_name(tmp_path, data, rows, train, flag):
    # nothing gives its scale: its real values would turn into gaps, and the score would leave them out without a word
    late, whole = np.arange(float(rows)), np.arange(float(rows))
    late[:train] = np.nan
    pd.DataFrame({"date": pd.date_range("2024-01-01", periods=rows, freq="15min" if data == "ETTm1" else "h"), "late": late, "OT": whole}
                 ).to_csv(tmp_path / "data.csv", index=False)
    args = dict(task_name="imputation", data=data, root_path=str(tmp_path), data_path="data.csv", seq_len=8, label_len=0, pred_len=0, num_workers=0)
    for features, target in ("M", "OT"), ("MS", "OT"), ("S", "late"):
        with pytest.raises(ValueError, match=f"late .*{train} rows"):
            data_provider(default_args(**args, features=features, target=target), flag)
    for missing in ("NAN", "NaN ") if data == "custom" else ():  # text to pandas, no number to the scaler
        table = pd.read_csv(tmp_path / "data.csv").assign(late=[missing] * train + list(range(train, rows)))
        table.to_csv(tmp_path / "text.csv", index=False)
        for features, target in ("M", "OT"), ("MS", "OT"), ("S", "late"):
            with pytest.raises(ValueError, match=f"late .*{train} rows"):
                data_provider(default_args(**{**args, "data_path": "text.csv"}, features=features, target=target), flag)
    data_set, _ = data_provider(default_args(**args, features="S"), flag)  # the other series alone
    assert np.isfinite(data_set.data_x).all()
    late[train - 1] = 1  # one value is enough to go on
    pd.DataFrame({"date": pd.date_range("2024-01-01", periods=rows, freq="h"), "late": late, "OT": whole}).to_csv(tmp_path / "data.csv", index=False)
    assert np.isfinite(data_provider(default_args(**args, features="M"), "test")[0].data_x).all()
