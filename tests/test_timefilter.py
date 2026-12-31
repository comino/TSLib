"""TimeFilter: its router learns in every training loop, and an edge the router or the KNN step excludes carries nothing."""
import copy
import importlib.util
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tests.test_bughunt_data import write_ts
from tslib import Forecaster, build_model, default_args, forecast, load_model
from tslib.data_provider import data_loader
from tslib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
from tslib.exp.exp_classification import Exp_Classification
from tslib.exp.exp_imputation import Exp_Imputation
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast

ROOT = Path(__file__).resolve().parent.parent
SMALL = dict(model="TimeFilter", seq_len=16, label_len=4, pred_len=4, patch_len=4, enc_in=3, dec_in=3, c_out=3, d_model=16, d_ff=16,
             n_heads=2, e_layers=2, batch_size=16, train_epochs=1, num_workers=0)
ROUTER = [f"backbone.blocks.{block}.gnn.graph_learner.mask_moe.{layer}.weight" for block in (0, 1) for layer in ("gate", "noise")]


def write_data(folder):
    """One small table for each kind of experiment."""
    values = np.random.default_rng(0).normal(size=(200, 3)).cumsum(0)
    frame = pd.DataFrame(values, columns=list("abc"))
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=200, freq="h"))
    for name in ("table", "train", "test"):
        frame.to_csv(folder / f"{name}.csv", index=False)
    pd.DataFrame({"t": range(200), "label": np.arange(200) % 7 == 0}).astype(int).to_csv(folder / "test_label.csv", index=False)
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
    before, watch = copy.deepcopy(exp.model.state_dict()), Watch(exp.model)
    trained = exp.train("run").state_dict()
    watch.check()
    for name in ROUTER:  # and the optimizer moves it
        assert trained[name].isfinite().all() and not torch.equal(trained[name], before[name])


def by_hand(logits):
    """The routing loss of the authors' code (layers/TimeFilter_layers.py) for logits [graph][node][filter] at top_p 0.5: the squared
    variation of the kept confidences, summed over the graphs in order of rank, + 0.1 * the entropy, summed over the nodes."""
    confidence = [[[math.exp(x) / sum(map(math.exp, node)) for x in node] for node in graph] for graph in logits]
    entropy = [-sum(node[k] * math.log(node[k]) for node in graph) for graph in confidence for k in range(3)]
    kept = [[0.] * 3 for _ in logits[0]]
    for graph in confidence:
        for number, node in enumerate(graph):
            reached = 0.
            for rank, share in enumerate(sorted(node, reverse=True)):
                if reached <= 0.5:  # filters are added until they pass top_p
                    kept[number][rank] += share
                reached += share
    kept = [share for node in kept for share in node]
    return statistics.variance(kept) / statistics.mean(kept) ** 2 + 0.1 * statistics.mean(entropy)


def test_the_routing_loss_is_the_authors():
    from tslib.layers.TimeFilter_layers import mask_moe
    logits = [[[2., 0., -1.], [0.3, 0.1, 0.2], [0., 3., 1.]], [[0.5, 0.9, -2.], [1., 1.5, 0.], [-1., 0., 0.4]]]
    router = mask_moe(n_vars=1, in_dim=3).double().eval()  # eval: no noise
    router.gate.weight.data = torch.eye(3, dtype=torch.float64)  # so the logits are the input
    x = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    _, loss = router(x[:, None], torch.zeros(3, 3, 3))
    assert loss.item() == pytest.approx(by_hand(logits), rel=1e-6)
    gradient, = torch.autograd.grad(loss, x)
    for place in [(0, 0, 0), (0, 1, 2), (1, 1, 1)]:
        moved = [copy.deepcopy(logits) for _ in range(2)]
        for step, case in zip((1e-5, -1e-5), moved):
            case[place[0]][place[1]][place[2]] += step
        assert gradient[place].item() == pytest.approx((by_hand(moved[0]) - by_hand(moved[1])) / 2e-5, rel=1e-4)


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

    monkeypatch.setattr(exp, "_select_criterion", lambda *_: recorded)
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
    assert len(found) == len(model.backbone.blocks)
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


def test_the_kept_edges_share_the_weight_by_their_logits():
    from tslib.layers.TimeFilter_layers import GraphFilter

    class Router(nn.Module):
        def forward(self, adj, masks):
            return torch.tensor([[1., 1., 0.], [0., 0., 0.], [0., 1., 1.]]), 0.

    layer, seen = GraphFilter(3, n_vars=1, n_heads=1, in_dim=3), []
    learner = layer.graph_learner
    learner.mask_moe = Router()
    with torch.no_grad():  # patches e1, e2, e3 and the projections 1 and W: edge i-j has the distance W[i, j]
        learner.proj_1.weight.copy_(torch.eye(3)), learner.proj_1.bias.zero_(), learner.proj_2.bias.zero_()
        learner.proj_2.weight.copy_(torch.tensor([[0., 2., 7.], [1., 2., 3.], [9., 2., 0.]]))
    layer.graph_conv.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    layer(torch.eye(3)[None], alpha=0.)
    two = 2 * statistics.NormalDist().cdf(2)  # GELU(2); GELU(0) = 0, which is a kept edge like others
    small, large = 1 / (1 + math.exp(two)), math.exp(two) / (1 + math.exp(two))
    assert len(seen) == 1
    torch.testing.assert_close(seen[0][0, 0], torch.tensor([[small, large, 0.], [0., 1., 0.], [0., large, small]]))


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
    assert len(masks) == 2
    for mask in masks:
        assert (mask[:, :, None] == filters).all(-1).sum(2).eq(1).all()


@pytest.mark.parametrize("best, partners", [
    (0, {2, 10}),  # spatial: node 6 is patch 2 of series 1; the same time in series 0 and 2
    (1, {4, 5, 7}),  # temporal: the other patches of its series
    (2, {0, 1, 3, 8, 9, 11})])  # all others
def test_top_p_0_takes_the_filter_of_the_highest_confidence(best, partners):
    model = timefilter(top_p=0.).eval()
    router = model.backbone.blocks[0].gnn.graph_learner.mask_moe
    with torch.no_grad():
        router.gate.weight.zero_()[best] = 1.
        mask, _ = router(torch.ones(1, 1, 12, 12), model._get_mask("cpu"))
    assert set(mask[0, 0, 6].nonzero().flatten().tolist()) == partners | {6}


def test_the_routing_losses_of_the_blocks_are_averaged():  # authors: moe_loss /= n_blocks, then 0.05 of it joins the loss
    from tslib.utils.auxiliary import with_auxiliary
    model, losses = timefilter().train(), torch.tensor([2., 4.], requires_grad=True)
    for block, loss in zip(model.backbone.blocks, losses, strict=True):
        block.register_forward_hook(lambda _, inputs, output, loss=loss: (output[0], loss))
    forecast(model, torch.randn(4, 16, 3))
    total = with_auxiliary(model, torch.tensor(1.))
    total.backward()
    torch.testing.assert_close(total.detach(), torch.tensor(1.15))
    torch.testing.assert_close(losses.grad, torch.tensor([0.025, 0.025]))


def test_an_evaluation_drops_a_routing_loss_nobody_used():
    from tslib.utils.auxiliary import with_auxiliary
    model, x, loss = timefilter(), torch.randn(4, 16, 3), torch.tensor(1.)
    forecast(model.train(), x)
    assert model.auxiliary
    forecast(model.eval(), x)
    assert with_auxiliary(model, loss) is loss and not model.auxiliary


def test_the_speed_benchmark_times_the_training_of_the_router(monkeypatch):
    spec = importlib.util.spec_from_file_location("speed", ROOT / "benchmarks" / "speed.py")
    speed, models = importlib.util.module_from_spec(spec), []
    spec.loader.exec_module(speed)
    monkeypatch.setattr(speed, "build_model", lambda *args, **settings: models.append(build_model(*args, **settings)) or models[-1])
    speed.step_times("TimeFilter", 1, d_model=16, d_ff=16)
    idle = [name for name, weight in models[0].named_parameters() if weight.grad is None or not weight.grad.any()]
    assert not idle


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


# --- classification: patches of one series --------------------------------------------------------------------------------

def classifier(steps, series, patch=16):
    return timefilter(task_name="classification", seq_len=steps, enc_in=series, dec_in=series, c_out=series, patch_len=patch, num_class=2,
                      label_len=0, pred_len=0, e_layers=1).eval()


@pytest.mark.parametrize("series", [1, 2, 3])
@pytest.mark.parametrize("steps", [10, 24, 32, 45])
def test_a_classified_series_is_cut_into_patches_of_its_own(steps, series):
    # Paper, section 4.1: each channel is divided into N = ceil(L / P) patches, and the graph has C * N nodes. A series ends with
    # zeros, as the shorter samples of a batch do; TimeFilter's zero is the mean of the series
    model, seen = classifier(steps, series), {}
    model.patch_embed.patch_proj.register_forward_pre_hook(lambda _, inputs: seen.update(patches=inputs[0]))
    model.backbone.register_forward_pre_hook(lambda _, inputs: seen.update(filters=inputs[1]))
    x = 5 * torch.randn(4, steps, series) + 3
    logits = model(x, torch.ones(4, steps), None, None)
    assert logits.shape == (4, 2) and logits.isfinite().all()
    scaled = (x - x.mean(1, keepdim=True)) / (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    per_series = math.ceil(steps / 16)
    expected = torch.zeros(4, series, per_series, 16)
    for channel in range(series):
        for step in range(steps):
            expected[:, channel, step // 16, step % 16] = scaled[:, step, channel]
    torch.testing.assert_close(seen["patches"], expected.flatten(1, 2))
    nodes = [(channel, patch) for channel in range(series) for patch in range(per_series)]
    for one, filters in zip(nodes, seen["filters"], strict=True):
        spatial = [other != one and other[1] == one[1] for other in nodes]
        temporal = [other != one and other[0] == one[0] for other in nodes]
        rest = [other[0] != one[0] and other[1] != one[1] for other in nodes]
        assert filters.bool().tolist() == [spatial, temporal, rest]


def test_the_last_steps_of_a_series_reach_the_class():
    model, x = classifier(24, 2), torch.randn(4, 24, 2)
    moved = x.clone()
    moved[:, -1, -1] += 1
    assert not torch.allclose(model(x, None, None, None), model(moved, None, None, None))


def test_a_classification_whose_length_no_patch_divides_trains_and_loads(tmp_path, monkeypatch):
    exp = experiment("classification", tmp_path, monkeypatch, patch_len=5)  # series of 16 steps
    trained = exp.train("run").eval()
    x = torch.randn(4, 16, 3)
    loaded = load_model(tmp_path / "checkpoints" / "run")
    torch.testing.assert_close(loaded(x, None, None, None), trained(x, None, None, None))


def test_weights_from_before_load_only_where_the_patches_are_the_same():
    older = lambda model: {name: weights for name, weights in model.state_dict().items() if name != "revision"}
    for same in (lambda: classifier(32, 2), lambda: timefilter(), lambda: timefilter(seq_len=18, patch_len=6)):
        same().load_state_dict(older(same()))
    with pytest.raises(RuntimeError, match="before a correction of the model .*patch.*train it again"):
        classifier(24, 2).load_state_dict(older(classifier(24, 2)))
