"""PatchTST, PAttn, Informer and Crossformer compute what their papers and their authors' code compute."""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tslib import build_model, forecast
from tslib.layers.Embed import PatchEmbedding, PositionalEmbedding
from tslib.models import PatchTST
from tslib.utils.tools import dotdict, load_weights

SMALL = dict(enc_in=3, d_model=16, d_ff=32, n_heads=2, dropout=0.0)
FORECASTS = ["long_term_forecast", "short_term_forecast"]
REBUILDS = ["imputation", "anomaly_detection"]
TASKS = [*FORECASTS, *REBUILDS, "classification"]


def build(name, task="long_term_forecast", seed=0, **given):
    torch.manual_seed(seed)
    return build_model(name, task_name=task, **{**SMALL, **({"num_class": 4} if task == "classification" else {}), **given})


def windows(length, seed=1, channels=3):
    return 5 + 3 * torch.randn(8, length, channels, generator=torch.Generator().manual_seed(seed)).cumsum(1)


def run(model, x, mask=None):
    """The model called as the experiment of its task calls it, without time features."""
    if model.args.task_name in FORECASTS:
        return forecast(model, x.clone())
    marks = torch.ones(x.shape[:2]) if model.args.task_name == "classification" else None  # there: the padding mask
    return model(x.clone(), marks, None, None, *([torch.ones_like(x) if mask is None else mask] if model.args.task_name == "imputation" else []))


@pytest.fixture
def seen_dropout(monkeypatch):
    """Every dropout in training bends its input by a known curve instead of drawing: a missing, additional or misplaced
    one, or another rate, then shows in the values. Returns the shapes it was called with at a rate above 0."""
    shapes = []

    def bend(t, p=0.5, training=True, inplace=False):
        if not training or p == 0:
            return t
        shapes.append(tuple(t.shape))
        return t + p * t.abs()
    monkeypatch.setattr(F, "dropout", bend)
    return shapes


def dropout_of(model):
    return lambda t: F.dropout(t, model.args.dropout, model.training)


def attend(layer, queries, values, biased=True, drop=lambda weights: weights, carried=None):
    """Multi-head attention with the weights of a layer: softmax(QK' / sqrt(d_k)) V for every query. With `carried`, a
    list, the scores of the layer before are added to QK' / sqrt(d_k), and the sum is left there for the next one."""
    project = lambda part, t: F.linear(t, part.weight, part.bias if biased else None)
    heads = lambda part, t: project(part, t).unflatten(-1, (SMALL["n_heads"], -1)).transpose(1, 2)
    q, k, v = heads(layer.query_projection, queries), heads(layer.key_projection, values), heads(layer.value_projection, values)
    scores = q @ k.transpose(2, 3) / q.shape[-1] ** 0.5
    if carried is not None:
        scores = scores + (carried.pop() if carried else 0)
        carried.append(scores)
    out = drop(scores.softmax(-1)) @ v
    return project(layer.out_projection, out.transpose(1, 2).flatten(2))


def patches(x):
    """[B, C, N, 16]: each series normalised, its last value repeated 8 times, cut into patches of 16 every 8 steps; with
    mean and deviation, through which no gradient runs."""
    mean, std = x.mean(1, keepdim=True).detach(), (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
    series = ((x - mean) / std).transpose(1, 2)
    return torch.cat([series, series[..., -1:].expand(-1, -1, 8)], -1).unfold(-1, 16, 8), mean, std


# --- PatchTST: paper section 3.1; yuqinie98/PatchTST 204c21e, PatchTST_supervised/layers/PatchTST_backbone.py

def patchtst(model, x, running):
    """The authors' model: W_p x + b + W_pos, then in every layer BatchNorm after each residual; a layer adds the attention
    scores of the one before to its own (res_attention=True in models/PatchTST.py; the paper does not mention it). Dropout falls on the embedding,
    twice on the projected output of the attention (never on its weights) and on both steps of the feed-forward part. In training it notes the
    statistics each BatchNorm keeps of its first batch (momentum 0.1, from mean 0 and variance 1), in evaluation it uses them."""
    def norm(h, given):
        flat = h.flatten(0, 1)
        if model.training:
            running.append((0.1 * flat.mean(0), 0.9 + 0.1 * flat.var(0)))
            return F.batch_norm(flat, None, None, *given.parameters(), training=True).view_as(h)
        return F.batch_norm(flat, *running.pop(0), *given.parameters()).view_as(h)

    drop, (cut, mean, std) = dropout_of(model), patches(x)
    h = drop(model.patch_embedding.value_embedding(cut) + model.patch_embedding.position_embedding.weight).flatten(0, 1)
    carried = []
    for layer in model.encoder.attn_layers:
        h = norm(h + drop(drop(attend(layer.attention, h, h, carried=carried))), layer.norm1)
        grown = F.linear(h, layer.conv1.weight.squeeze(-1), layer.conv1.bias)
        h = norm(h + drop(F.linear(drop(F.gelu(grown)), layer.conv2.weight.squeeze(-1), layer.conv2.bias)), layer.norm2)
    h = h.unflatten(0, (len(x), 3)).transpose(2, 3).flatten(2)
    if model.args.task_name == "classification":
        return model.projection(drop(h.flatten(1)))  # the library's own head
    return model.head.linear(h).transpose(1, 2) * std + mean


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("seq_len, e_layers", [(96, 1), (96, 3), (101, 2), (36, 4), (128, 2)])  # 128: as many patches as d_model
def test_patchtst_is_the_authors_encoder(task, seq_len, e_layers, seen_dropout):
    model, running = build("PatchTST", task, seq_len=seq_len, pred_len=24, e_layers=e_layers, dropout=0.3), []
    positions = model.patch_embedding.position_embedding.weight
    assert len(model.encoder.attn_layers) == e_layers and positions.shape == ((seq_len - 16) // 8 + 2, 16)
    with torch.no_grad():
        for weight in (positions, *(p for p in model.parameters() if p.ndim == 1)):
            weight.normal_(1, 0.5)  # positions, scales and shifts that show
        for x in (windows(seq_len), windows(seq_len, seed=2)):  # one batch in training, another in evaluation
            torch.testing.assert_close(run(model, x), patchtst(model, x, running), atol=1e-4, rtol=1e-4)
            model.eval()


@pytest.mark.parametrize("task", TASKS)
def test_patchtst_s_projection_learns_an_offset(task):  # self.W_P = nn.Linear(patch_len, d_model)
    embedding = build("PatchTST", task, seq_len=96, pred_len=24).patch_embedding
    offset = embedding.value_embedding.bias
    assert offset is not None and offset.requires_grad and offset.abs().sum() > 0
    torch.testing.assert_close(embedding(torch.zeros(2, 3, 96))[0], (offset + embedding.position_embedding.weight).expand(6, -1, -1))


def test_patchtst_learns_its_positions_from_a_small_start():
    model = build("PatchTST", seq_len=96, pred_len=24)
    learned = model.patch_embedding.position_embedding.weight
    assert learned.requires_grad and 0.01 < learned.std() < 0.013 and learned.abs().max() <= 0.02  # uniform in +-0.02, as the authors draw it
    run(model, windows(96)).square().mean().backward()
    assert (learned.grad.abs().sum(1) > 0).all()


@pytest.mark.parametrize("task", TASKS)
def test_patchtst_refuses_a_window_shorter_than_its_own(task):
    given = dict(label_len=8, pred_len=24)
    model = build("PatchTST", task, seq_len=96, **given).eval()
    for length in (8, 12, 15):  # one patch, where the model has twelve
        with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
            run(model, windows(length))
    assert run(build("PatchTST", task, seq_len=12, **given).eval(), windows(12)).isfinite().all()


@pytest.mark.parametrize("d_model", [16, 12])  # 12: as many features as patches, so a wrong axis would fit
def test_patchtst_survives_the_conversion_to_synchronised_batch_norm(d_model):
    model = build("PatchTST", seq_len=96, pred_len=24, d_model=d_model)
    with torch.no_grad():
        run(model, windows(96))  # running statistics that differ between the features
        synchronised = nn.SyncBatchNorm.convert_sync_batchnorm(copy.deepcopy(model))
        assert sum(isinstance(m, nn.SyncBatchNorm) for m in synchronised.modules()) == 4
        torch.testing.assert_close(run(synchronised.eval(), windows(96)), run(model.eval(), windows(96)))


@pytest.mark.parametrize("task", FORECASTS + REBUILDS)
def test_dropout_spares_patchtst_s_finished_output_unless_asked(task):
    x = windows(96)
    seen = (torch.rand(x.shape, generator=torch.Generator().manual_seed(3)) > 0.3).float() if task == "imputation" else torch.ones_like(x)
    mean = (x * seen).sum(1, keepdim=True) / seen.sum(1, keepdim=True)
    std = (((x - mean) ** 2 * seen).sum(1, keepdim=True) / seen.sum(1, keepdim=True) + 1e-5).sqrt()

    def normalised(training, **given):
        model = build("PatchTST", task, seq_len=96, pred_len=24, dropout=0.3, **given).train(training)
        nn.init.zeros_(model.head.linear.weight)
        nn.init.constant_(model.head.linear.bias, 2)
        with torch.no_grad():
            return (run(model, x * seen, seen) - mean) / std

    close = lambda out, value: torch.isclose(out, torch.tensor(value), atol=1e-3)
    assert close(normalised(True), 2.0).all()  # the authors' scripts pass --head_dropout 0
    assert close(normalised(False, head_dropout=0.5), 2.0).all()
    dropped = normalised(True, head_dropout=0.5)
    assert (close(dropped, 0.0) | close(dropped, 4.0)).all() and 0.4 < close(dropped, 0.0).float().mean() < 0.6


@pytest.mark.parametrize("task", FORECASTS + REBUILDS)
@pytest.mark.parametrize("kind", [SimpleNamespace, dotdict])
def test_patchtst_builds_from_arguments_without_a_head_dropout(task, kind):
    given = dict(task_name=task, seq_len=96, pred_len=24, factor=1, e_layers=1, activation="gelu", **{**SMALL, "dropout": 0.1})
    assert PatchTST.Model(kind(**given)).head.dropout.p == 0
    assert PatchTST.Model(kind(**given, head_dropout=0.4)).head.dropout.p == 0.4


# --- PAttn: paper appendix D.3, "replacing the Transformer Encoder with a simple single-layer Attention structure";
# --- BennyTMT/LLMsForTimeSeries 23bb8d5, PAttn/models/PAttn.py and Attention.py

def pattn(model, x):
    """The authors' projections have no bias, their norm has eps 1e-6; dropout falls on the attention's weights and its output."""
    drop, (cut, mean, std) = dropout_of(model), patches(x)
    h = model.in_layer(cut).flatten(0, 1)
    h = F.layer_norm(h + drop(attend(model.attention, h, h, biased=False, drop=drop)), (16,), model.norm.weight, model.norm.bias, eps=1e-6)
    return model.out_layer(h.unflatten(0, (len(x), 3)).flatten(2)).transpose(1, 2) * std + mean


@pytest.mark.parametrize("task, seq_len, pred_len", [("long_term_forecast", 96, 24), ("short_term_forecast", 101, 7), ("anomaly_detection", 96, 96)])
@pytest.mark.parametrize("size", [1, 1e-3])  # small patches: the eps of the norm shows
def test_pattn_is_one_attention_with_residual_and_norm(task, seq_len, pred_len, size, seen_dropout):
    model, x = build("PAttn", task, seq_len=seq_len, pred_len=pred_len, dropout=0.3), windows(seq_len)
    with torch.no_grad():
        model.norm.weight.normal_(1, 0.5)
        model.norm.bias.normal_(1, 0.5)
        model.in_layer.weight.mul_(size)
        model.in_layer.bias.mul_(size)
        for training in (True, False):
            model.train(training)
            torch.testing.assert_close(run(model, x), pattn(model, x), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("d_ff", [32, 2048])
def test_pattn_has_the_authors_weights_and_no_others(d_ff):
    model, d, count = build("PAttn", seq_len=96, pred_len=24, d_ff=d_ff), 16, 12
    encoder = 4 * d * d + 2 * d  # query, key, value and output projection without bias; one norm
    assert sum(p.numel() for p in model.parameters()) == (16 * d + d) + encoder + (count * d * 24 + 24)


def test_pattn_s_defaults_are_the_authors():  # MultiHeadAttention(d_model): n_head=8, dropout=0.1, attn_dropout=0.1
    model = build_model("PAttn", seq_len=96, pred_len=24, enc_in=3)
    assert model.attention.n_heads == 8 and [m.p for m in model.modules() if isinstance(m, nn.Dropout)] == [0.1, 0.1]


@pytest.mark.parametrize("name, task", [*[("PatchTST", task) for task in TASKS], ("PAttn", "long_term_forecast"), ("PAttn", "anomaly_detection")])
def test_the_gradient_reaches_the_input_past_its_mean_and_deviation(name, task):
    # both repositories detach the two (RevIN.py; PAttn.py, norm)
    model = build(name, task, seq_len=96, pred_len=96)
    gradients = []
    for call in (run, lambda model, x: patchtst(model, x, []) if name == "PatchTST" else pattn(model, x)):
        x = windows(96).requires_grad_()
        call(model, x).sin().sum().backward()
        gradients.append(x.grad)
    assert gradients[1].abs().sum() > 0
    torch.testing.assert_close(*gradients, atol=1e-4, rtol=1e-3)


# --- Informer: paper table 7, "Multi-head Attention" between decoder and encoder;
# --- zhouhaoyi/Informer2020 29f2a73, models/model.py: the decoder's second AttentionLayer holds FullAttention

@pytest.mark.parametrize("task", FORECASTS)
@pytest.mark.parametrize("d_layers", [1, 2])
def test_every_step_of_informer_s_decoder_reads_the_encoder_in_full(task, d_layers):
    model, seen, encoded = build("Informer", task, seq_len=96, label_len=48, pred_len=96, factor=3, d_layers=d_layers).eval(), [], []
    model.encoder.register_forward_hook(lambda _, given, out: encoded.append(out[0]))
    for layer in model.decoder.layers:
        layer.cross_attention.register_forward_hook(lambda module, given, out: seen.append((module, *given[:3], out[0])))
    with torch.no_grad():
        run(model, windows(96))
        assert len(seen) == d_layers
        for layer, queries, keys, values, out in seen:
            assert queries.shape[1] == 144 and torch.equal(keys, encoded[0]) and torch.equal(values, encoded[0])
            torch.testing.assert_close(out, attend(layer, queries, encoded[0]), atol=1e-5, rtol=1e-5)


def test_informer_drops_out_where_the_authors_do(seen_dropout):
    run(build("Informer", seq_len=96, label_len=48, pred_len=24, dropout=0.3), windows(96))
    layer = lambda steps: [(8, steps, 16), (8, 32, steps), (8, steps, 16)]  # attention's output, both steps of the feed-forward part
    full = (8, 2, 72, 48)  # the weights of the full attention; ProbSparse drops none
    assert seen_dropout == [(8, 96, 16), (8, 72, 16), *layer(96), *layer(48), (8, 72, 16), full, *layer(72)]


@pytest.mark.parametrize("task", TASKS)
def test_informer_s_embeddings_learn_an_offset(task):  # models/embed.py: Conv1d and Linear with their default bias
    model = build("Informer", task, seq_len=96, pred_len=24, dec_in=3).eval()
    values, marks = torch.zeros(2, 12, 3), torch.zeros(2, 12, 4)
    for embedding in (model.enc_embedding, model.dec_embedding):
        offsets = [embedding.value_embedding.tokenConv.bias, embedding.temporal_embedding.embed.bias]
        assert None not in offsets
        torch.testing.assert_close(embedding(values, marks), (embedding.position_embedding(values) + sum(offsets)).expand(2, -1, -1))


def test_the_embeddings_of_other_models_stay_as_they_were():
    embedding = build("Transformer", seq_len=96, pred_len=24).enc_embedding
    assert embedding.value_embedding.tokenConv.bias is None and embedding.temporal_embedding.embed.bias is None
    assert PatchEmbedding(16, 12, 12, 0, 0).value_embedding.bias is None


# --- Crossformer: Thinklab-SJTU/Crossformer c10c8ea, cross_models/cross_former.py: segments of 12, the window filled up
# --- in front with its first step (x_seq[:, :1].expand), the forecast read from the first slot (predict_y[:, :out_len])

def filled(t):
    return torch.cat([t[:, :1].expand(-1, -t.shape[1] % 12, -1), t], 1)


def pair(task, seq_len, pred_len, **given):
    """A model, and one with its weights whose window and horizon are whole segments: nothing to fill or cut."""
    whole = lambda steps: steps + -steps % 12
    model = build("Crossformer", task, seq_len=seq_len, pred_len=pred_len, **given)
    filled_up = build("Crossformer", task, seed=1, seq_len=whole(seq_len), pred_len=whole(pred_len), **given)
    if task in REBUILDS:
        filled_up.head = model.head  # as many steps as the window has
    filled_up.load_state_dict(model.state_dict())
    return model, filled_up


@pytest.mark.parametrize("task", REBUILDS + ["classification"])
@pytest.mark.parametrize("seq_len, pred_len", [(26, 24), (35, 0), (36, 24), (100, 0)])
def test_crossformer_fills_a_window_in_front_with_its_first_step(task, seq_len, pred_len):
    model, whole = pair(task, seq_len, pred_len)
    x = windows(seq_len)
    mask = (torch.rand(x.shape, generator=torch.Generator().manual_seed(2)) > 0.3).float()
    with torch.no_grad():
        torch.testing.assert_close(run(model, x, mask), run(whole, filled(x), filled(mask)), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("task", FORECASTS)
@pytest.mark.parametrize("seq_len, pred_len", [(12, 6), (16, 8), (26, 13), (28, 14), (36, 18), (26, 24), (36, 24)])  # the M4 groups first
@pytest.mark.parametrize("channels", [1, 3])
def test_crossformer_forecasts_the_first_steps_from_a_window_filled_in_front(task, seq_len, pred_len, channels):
    model, whole = pair(task, seq_len, pred_len, enc_in=channels)
    x = windows(seq_len, channels=channels)
    with torch.no_grad():
        torch.testing.assert_close(run(model, x), run(whole, filled(x))[:, :pred_len], atol=1e-5, rtol=1e-5)


def embedded(state, x):
    """cross_embed.py and cross_former.py: a linear map of each segment and the learned positions, nothing else."""
    project = (state.get(f"enc_value_embedding.value_embedding.{part}") for part in ("weight", "bias"))
    return F.linear(filled(x).transpose(1, 2).unfold(-1, 12, 12), *project) + state["enc_pos_embedding"]


def before_norm(model, x):
    """What the model embeds x as: the input of its first norm."""
    seen = []
    model.pre_norm.register_forward_pre_hook(lambda _, given: seen.append(given[0].clone()))
    with torch.no_grad():
        run(model, x)
    return seen[0]


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("seq_len", [26, 96])
def test_crossformer_s_only_positions_are_the_learned_ones(task, seq_len):
    model, x = build("Crossformer", task, seq_len=seq_len, pred_len=24), windows(seq_len)
    torch.testing.assert_close(before_norm(model, x), embedded(model.state_dict(), x))


@pytest.mark.parametrize("task", TASKS)
def test_crossformer_s_projection_learns_an_offset(task):  # self.linear = nn.Linear(seg_len, d_model)
    model = build("Crossformer", task, seq_len=26, pred_len=24)
    offset = model.enc_value_embedding.value_embedding.bias
    assert offset is not None and offset.requires_grad and offset.abs().sum() > 0
    torch.testing.assert_close(model.enc_value_embedding(torch.zeros(2, 3, 36)), offset.expand(2, 3, 3, -1))


def test_crossformer_drops_out_where_the_authors_do(seen_dropout):
    run(build("Crossformer", seq_len=24, pred_len=36, factor=5, e_layers=1, dropout=0.3), windows(24))

    def two_stages(segments):  # cross_models/attn.py: time attention, MLP; to the 5 routers and back, MLP
        series, steps = (8 * 3, segments, 16), (8 * segments, 3, 16)
        return [(24, 2, segments, segments), series, series, (8 * segments, 2, 5, 3), (8 * segments, 2, 3, 5), steps, steps]
    decoder = [*two_stages(3), (24, 2, 3, 2), (24, 3, 16)]  # cross_decoder.py: then the attention to the encoder; its MLP drops none
    assert seen_dropout == [*two_stages(2), *decoder, *decoder]


# --- weights from before: refused where they would forecast something else, loaded where nothing changed

def before(model, file):
    """The checkpoint without the mark that every checkpoint has since the correction."""
    torch.save({name: value for name, value in model.state_dict().items() if name != "revision"}, file)
    return file


@pytest.mark.parametrize("name, task, given", [
    *[("PatchTST", task, {}) for task in TASKS], ("PAttn", "long_term_forecast", {}), *[("Informer", task, {}) for task in TASKS],
    *[("Crossformer", task, dict(seq_len=100)) for task in TASKS], *[("Crossformer", task, dict(pred_len=20)) for task in FORECASTS]])
def test_weights_that_would_forecast_something_else_are_refused(name, task, given, tmp_path):
    given = {**dict(seq_len=96, pred_len=24), **given}
    file = before(build(name, task, **given), tmp_path / "checkpoint.pth")
    with pytest.raises(RuntimeError, match="trained before a correction of the model"):
        load_weights(build(name, task, seed=1, **given), file)


def without_bias(state):
    """The state as Crossformer had it when it added a fixed sinusoid to the learned positions and its projection had no bias."""
    older = {name: value for name, value in state.items() if name not in ("revision", "enc_value_embedding.value_embedding.bias")}
    return {**older, "enc_value_embedding.position_embedding.pe": PositionalEmbedding(16).pe}


@pytest.mark.parametrize("prefix", ["", "module."])
@pytest.mark.parametrize("task, pred_len", [*[(task, 24) for task in TASKS], *[(task, 20) for task in TASKS[2:]]])  # only a forecast has a horizon to cut
def test_older_weights_of_whole_segments_forecast_as_before(task, pred_len, prefix, tmp_path):
    older, x = without_bias(build("Crossformer", task, seq_len=96, pred_len=pred_len).state_dict()), windows(96)
    torch.save({prefix + name: value for name, value in older.items()}, tmp_path / "checkpoint.pth")
    model = build("Crossformer", task, seed=1, seq_len=96, pred_len=pred_len)
    load_weights(model, tmp_path / "checkpoint.pth")
    torch.testing.assert_close(before_norm(model, x), embedded(older, x) + PositionalEmbedding(16).pe[:, :8])
    older["enc_value_embedding.value_embedding.bias"] = torch.zeros(16)
    assert all(torch.equal(value, older[name]) for name, value in model.state_dict().items() if name not in ("revision", "enc_pos_embedding"))


def test_older_weights_load_into_a_model_inside_another():
    older, model = without_bias(build("Crossformer", seq_len=96, pred_len=24).state_dict()), build("Crossformer", seed=1, seq_len=96, pred_len=24)
    nn.ModuleDict({"inner": model}).load_state_dict({"inner." + name: value for name, value in older.items()})
    torch.testing.assert_close(before_norm(model, windows(96)), embedded(older, windows(96)) + PositionalEmbedding(16).pe[:, :8])


def test_weights_without_a_bias_are_not_taken_for_older_ones():
    state = build("Crossformer", seq_len=96, pred_len=24).state_dict()
    state.pop("enc_value_embedding.value_embedding.bias", None)
    with pytest.raises(RuntimeError, match="Missing key.*value_embedding.bias"):  # they hold no sinusoid: damaged, not old
        build("Crossformer", seq_len=96, pred_len=24).load_state_dict(state)
