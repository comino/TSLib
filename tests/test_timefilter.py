"""TimeFilter: its router learns in every training loop, and an edge the router or the KNN step excludes carries nothing."""
import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tests.test_bughunt_data import write_ts
from tslib import Forecaster, build_model, default_args, forecast
from tslib.data_provider import data_loader
from tslib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
from tslib.exp.exp_classification import Exp_Classification
from tslib.exp.exp_imputation import Exp_Imputation
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast

SMALL = dict(model="TimeFilter", seq_len=16, label_len=4, pred_len=4, patch_len=4, enc_in=3, dec_in=3, c_out=3, d_model=16, d_ff=16,
             n_heads=2, e_layers=2, batch_size=16, train_epochs=1, num_workers=0)
ROUTER = [f"backbone.blocks.{block}.gnn.graph_learner.mask_moe.{layer}.weight" for block in (0, 1) for layer in ("gate", "noise")]


def write_data(folder):
    """One small table for each kind of experiment."""
    values = np.random.default_rng(0).normal(size=(100, 3)).cumsum(0)
    frame = pd.DataFrame(values, columns=list("abc"))
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=100, freq="h"))
    for name in ("table", "train", "test"):
        frame.to_csv(folder / f"{name}.csv", index=False)
    pd.DataFrame({"t": range(100), "label": np.arange(100) % 7 == 0}).astype(int).to_csv(folder / "test_label.csv", index=False)
    rng = np.random.default_rng(0)
    for split in ("TRAIN", "TEST"):
        write_ts(folder, "Tiny", split, [(rng.normal(size=(3, 16)) + i % 2, "ab"[i % 2]) for i in range(16)])


def experiment(task, folder, monkeypatch, **overrides):
    def m4(training=True, dataset_file=None):  # stands in for the M4 files, which are a download
        values = np.random.default_rng(0).normal(size=(20, 30 if training else 6)) + 50
        return SimpleNamespace(ids=np.array([f"Y{i}" for i in range(20)]), groups=np.array(["Yearly"] * 20), values=values)

    monkeypatch.setattr(data_loader.M4Dataset, "load", staticmethod(m4))
    monkeypatch.chdir(folder)
    write_data(folder)
    table = dict(data="custom", data_path="table.csv", target="c")
    Exp, settings = {
        "long_term_forecast": (Exp_Long_Term_Forecast, table),
        "short_term_forecast": (Exp_Short_Term_Forecast, dict(data="m4", seasonal_patterns="Yearly", enc_in=1, dec_in=1, c_out=1)),
        "imputation": (Exp_Imputation, {**table, "label_len": 0, "pred_len": 0}),
        "anomaly_detection": (Exp_Anomaly_Detection, dict(data="PSM")),
        "classification": (Exp_Classification, dict(data="UEA", model_id="Tiny")),
    }[task]
    torch.manual_seed(0)
    return Exp(default_args(**{**SMALL, "task_name": task, "root_path": str(folder), "checkpoints": str(folder / "checkpoints"),
                               **settings, **overrides}))


class Watch:
    """What a training sends back to each parameter, and what the authors' loss, criterion + 0.05 * routing loss, owes the router."""

    def __init__(self, model):
        self.got = {name: [] for name, _ in model.named_parameters()}
        self.owed = {name: [] for name in ROUTER}
        self.asking = False  # hooks also fire for the gradients computed below
        for name, weight in model.named_parameters():
            weight.register_hook(lambda gradient, name=name: None if self.asking else self.got[name].append(gradient.clone()))
        router = [model.get_parameter(name) for name in ROUTER]

        def forward(module, inputs, output):
            if module.training:  # only the routing loss reaches the router: its choice of edges is a step function
                self.asking = True
                for name, gradient in zip(ROUTER, torch.autograd.grad(output[1], router, retain_graph=True)):
                    self.owed[name].append(0.05 * gradient)
                self.asking = False
        model.backbone.register_forward_hook(forward)

    def check(self, scale=1):
        idle = [name for name, gradients in self.got.items() if not any(gradient.any() for gradient in gradients)]
        assert not idle, f"these parameters never learn: {idle}"
        for name in ROUTER:
            assert len(self.got[name]) == len(self.owed[name]) > 0
            torch.testing.assert_close(self.got[name], [scale * gradient for gradient in self.owed[name]])


@pytest.mark.parametrize("task", ["long_term_forecast", "short_term_forecast", "imputation", "anomaly_detection", "classification"])
def test_every_experiment_trains_the_router(task, tmp_path, monkeypatch):
    # TimeFilter's training minimises criterion + 0.05 * routing loss (exp/exp_long_term_forecasting.py of its authors).
    exp = experiment(task, tmp_path, monkeypatch)
    watch = Watch(exp.model)
    exp.train("run")
    watch.check()


def test_mixed_precision_scales_the_routing_loss_with_the_rest(tmp_path, monkeypatch):
    # The scaler divides every gradient by its scale, so what backward sends must carry it. CUDA's scaler is off here: the CPU's.
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", lambda: torch.amp.GradScaler("cpu", init_scale=1024.))
    exp = experiment("long_term_forecast", tmp_path, monkeypatch, use_amp=True)
    watch = Watch(exp.model)
    exp.train("run")
    watch.check(scale=1024)


class Replicas(nn.DataParallel):
    """nn.DataParallel needs GPUs; this runs its forward pass on the copy it makes of a module for each of them."""

    def forward(self, *inputs):
        return self.module._replicate_for_data_parallel()(*inputs)


def test_several_gpus_train_the_router(tmp_path, monkeypatch):
    exp = experiment("long_term_forecast", tmp_path, monkeypatch)
    watch = Watch(exp.model)
    exp.model = Replicas(exp.model)
    exp.train("run")
    watch.check()


def test_a_forecaster_trains_the_router(monkeypatch):
    watches = []

    def watched(*args, **kwargs):
        model = build_model(*args, **kwargs)
        watches.append(Watch(model))
        return model

    monkeypatch.setattr("tslib.forecaster.build_model", watched)
    torch.manual_seed(0)
    settings = {name: SMALL[name] for name in ("seq_len", "patch_len", "d_model", "d_ff", "n_heads", "e_layers", "batch_size", "train_epochs")}
    Forecaster("TimeFilter", pred_len=4, verbose=False, **settings).fit(
        pd.DataFrame(np.random.default_rng(0).normal(size=(100, 3)), columns=list("abc")))
    watches[0].check()


def test_the_reported_losses_are_the_criterion_alone(tmp_path, monkeypatch):
    exp = experiment("long_term_forecast", tmp_path, monkeypatch)
    values, criterion = [], nn.MSELoss()

    def recorded(forecasts, targets):
        loss = criterion(forecasts, targets)
        values.append(loss.item())
        return loss

    monkeypatch.setattr(exp, "_select_criterion", lambda: recorded)
    exp.train("run")
    batches = [len(exp._get_data(flag)[1]) for flag in ("train", "val", "test")]
    train, val, test = map(np.mean, np.split(values, np.cumsum(batches)[:2]))
    assert exp.history == [dict(epoch=1, train=pytest.approx(train), val=pytest.approx(val), test=pytest.approx(test))]


def test_a_model_in_a_loop_of_ones_own_can_be_copied():  # copy.deepcopy(model) keeps the best epoch; a graph cannot be copied
    model = build_model("TimeFilter", **{key: value for key, value in SMALL.items() if key != "model"})
    x = torch.randn(4, 16, 3)
    forecast(model, x).sum().backward()
    torch.testing.assert_close(forecast(copy.deepcopy(model).eval(), x), forecast(model.eval(), x))


def edges(model, x):
    """Per block, the weights [batch, head, node, node] a forward pass gives the edges, and which of them were excluded."""
    found = []
    for block in model.backbone.blocks:
        kept = {}
        # the KNN step hands the router an edge it drops as exactly 0; the router returns 0 for an edge it drops
        block.gnn.graph_learner.mask_moe.register_forward_hook(
            lambda _, inputs, output, kept=kept: kept.update(excluded=(inputs[0] == 0) | (output[0] == 0)))
        block.gnn.graph_conv.register_forward_pre_hook(
            lambda _, inputs, kept=kept: found.append((inputs[0].detach(), kept["excluded"].expand_as(inputs[0]))))
    forecast(model, x)
    return found


def timefilter(**overrides):
    torch.manual_seed(0)
    return build_model("TimeFilter", **{**{key: value for key, value in SMALL.items() if key != "model"}, "dropout": 0., **overrides})


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_excluded_edges_carry_no_weight(alpha, training):
    # TimeFilter paper: the filtered graph holds the kept dependencies only; softmax spreads each node's weight over them.
    for weights, excluded in edges(timefilter(alpha=alpha).train(training), torch.randn(8, 16, 3)):
        some = ~excluded.all(-1)  # nodes with an edge left
        assert excluded[some].any() and some.any()
        assert not weights[some][excluded[some]].any()
        assert (weights[~excluded] > 0).all()
        torch.testing.assert_close(weights.sum(-1), torch.ones(8, 2, 12))


def test_a_node_without_edges_keeps_itself():  # alpha 1: the KNN step drops every edge
    for weights, _ in edges(timefilter(alpha=1.), torch.randn(8, 16, 3)):
        torch.testing.assert_close(weights, torch.eye(12).expand(8, 2, 12, 12))


@pytest.mark.parametrize("training", [True, False])
def test_top_p_0_keeps_the_edges_of_one_filter(training):
    # Paper, equation 9: the smallest set of filters whose confidence reaches top_p. No set is empty, so at 0 it is the best filter:
    # the edges to the patches of the same series, or those of the same time, or all others; and the self-loop of figure 3.
    model, masks = timefilter(top_p=0.).train(training), []
    for block in model.backbone.blocks:
        block.gnn.graph_learner.mask_moe.register_forward_hook(lambda _, inputs, output: masks.append(output[0].expand_as(inputs[0])))
    forecast(model, torch.randn(8, 16, 3))
    series, time = torch.arange(12) // 4, torch.arange(12) % 4  # 3 series of 4 patches
    same_series, same_time, itself = series[:, None] == series, time[:, None] == time, torch.eye(12, dtype=torch.bool)
    filters = torch.stack([same_series, same_time, ~same_series & ~same_time | itself])  # [filter, node, node]
    for mask in masks:
        assert (mask[:, :, None] == filters).all(-1).sum(2).eq(1).all()


def test_the_routing_losses_of_several_gpus_are_averaged_and_used_once():
    from tslib.utils.auxiliary import with_auxiliary
    model, loss = timefilter(), torch.tensor(1.)
    model.auxiliary.update({"cuda:0": torch.tensor(2.), "cuda:1": torch.tensor(4.)})
    assert with_auxiliary(nn.DataParallel(model), loss) == 4
    assert with_auxiliary(model, loss) is loss
    assert with_auxiliary(nn.Linear(1, 1), loss) is loss  # a model without one
    model.eval()
    forecast(model, torch.randn(8, 16, 3))
    assert with_auxiliary(model, loss) is loss  # an evaluation leaves none
