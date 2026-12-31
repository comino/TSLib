"""TSMixer, TiDE, MultiPatchFormer, MICN, WPMixer and KANAD compute what their authors published, in the parts named here: each
reference is written from the paper's equations or the authors' forward pass and runs on the weights of the model."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import pywt
import torch
import torch.nn.functional as F

from tests.test_model_options import run_folder
from tslib import build_model, default_args, forecast, load_model
from tslib.cli import build_parser
from tslib.models import WPMixer
from tslib.utils.tools import dotdict

SMALL = dict(seq_len=96, pred_len=24, enc_in=3, d_model=16, d_ff=16, n_heads=2, dropout=0.0)


def build(name, **settings):
    torch.manual_seed(0)
    return build_model(name, **{**SMALL, **settings})


def fixed_dropout(x, p=0.5, training=True, inplace=False):
    """In place of every dropout: one that is missing, misplaced, extra or of another rate shows in the values."""
    return (1 - p) * x + p * torch.sin(3 * x + 1) if training else x


def windows(count=8, steps=96, channels=3):
    return torch.randn(count, steps, channels, generator=torch.Generator().manual_seed(1)).cumsum(1) + 5


def close(a, b, rtol=1e-4, atol=1e-5):
    torch.testing.assert_close(a, b, rtol=rtol, atol=atol)


# --- weights from before a correction

@pytest.mark.parametrize("name", ["TSMixer", "MultiPatchFormer", "MICN", "WPMixer"])
def test_a_checkpoint_from_before_the_correction_is_refused_and_a_new_one_loads(name, tmp_path):
    model, x = build(name).eval(), windows()
    folder = run_folder(tmp_path / "run", model)
    with torch.no_grad():
        assert torch.equal(forecast(load_model(folder), x), forecast(model, x))
    old = {key: value for key, value in model.state_dict().items() if key != "revision"}
    torch.save(old, folder / "checkpoint.pth")
    with pytest.raises(RuntimeError, match="before a correction of the model"):
        load_model(folder)


@pytest.mark.parametrize("name, settings, added", [
    ("MICN", {}, ["dec_embedding.value_embedding.tokenConv.bias", "dec_embedding.temporal_embedding.embed.bias"]),
    ("MICN", dict(embed="fixed"), ["dec_embedding.value_embedding.tokenConv.bias"]),
    ("MultiPatchFormer", {}, ["revin.affine_weight", "revin.affine_bias"]),
    ("MultiPatchFormer", dict(enc_in=1), ["revin.affine_weight", "revin.affine_bias"])])
@pytest.mark.parametrize("marked", [False, True])  # with the mark of an earlier correction, and without
def test_weights_that_lack_the_added_parameters_are_refused(name, settings, added, marked, tmp_path):
    model = build(name, **settings)
    folder, state = run_folder(tmp_path / "run", model), model.state_dict()
    assert set(added) < set(state)
    torch.save({key: value for key, value in state.items() if key not in added and (marked or key != "revision")}, folder / "checkpoint.pth")
    with pytest.raises(RuntimeError, match=added[0] if marked else "before a correction of the model"):
        load_model(folder)


# --- TSMixer: paper, section 4.1 and appendix B.3.2; google-research tsmixer/tsmixer_basic/models/tsmixer.py at b58316b

def tsmixer(model, x, seen, training):
    """The authors' blocks with batch normalisation, their default, over (step, channel), as Keras computes it: a batch by its own
    mean and population variance; `seen` holds the running ones of each layer (from 0 and 1, momentum 0.99) for evaluation."""
    def norm(layer, x):
        if training:
            mean, var = now = x.mean(0), x.var(0, unbiased=False)
            seen[layer] = [0.99 * old + 0.01 * new for old, new in zip(seen.get(layer, (0, 1)), now)]
        else:
            mean, var = seen[layer]
        return (x - mean) / (var + 1e-3).sqrt() * layer.weight.reshape(x.shape[1:]) + layer.bias.reshape(x.shape[1:])

    drop = lambda x: F.dropout(x, model.args.dropout, training)
    for block in model.model:
        layers = [layer for layer in block.modules() if isinstance(layer, torch.nn.Linear)]
        assert [(layer.in_features, layer.out_features) for layer in layers] == [(96, 96), (3, 16), (16, 3)]  # one layer over time
        time, wide, narrow = layers
        x = x + drop(F.relu(F.linear(norm(block.norm1, x).transpose(1, 2), time.weight, time.bias))).transpose(1, 2)
        hidden = drop(F.relu(F.linear(norm(block.norm2, x), wide.weight, wide.bias)))
        x = x + drop(F.linear(hidden, narrow.weight, narrow.bias))
    return F.linear(x.transpose(1, 2), model.projection.weight, model.projection.bias).transpose(1, 2)


@pytest.mark.parametrize("dropout", [0.0, 0.5])
def test_tsmixer_mixes_time_and_channels_as_the_authors_blocks(dropout):
    model, seen, x = build("TSMixer", dropout=dropout).train(), {}, windows(20)
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "norm" in name:
                weight.uniform_(0.5, 1.5)  # another scale and shift for every step and channel
        for batch in (x[:8], 3 * x[8:11], x[11:12] - 9):  # the last batch of a run may hold one window
            torch.manual_seed(1)  # the same dropout draws
            out = forecast(model, batch)
            torch.manual_seed(1)
            close(out, tsmixer(model, batch, seen, training=True))
        close(forecast(model.eval(), x[12:]), tsmixer(model, x[12:], seen, training=False))
    assert len(seen) == 4
    for layer, (mean, var) in seen.items():
        close(layer.running_mean.reshape(96, 3), mean)
        close(layer.running_var.reshape(96, 3), var)


def test_tsmixer_normalises_a_batch_of_one_window_by_itself():
    # by hand: 5 everywhere has mean 5 and variance 0, so only the shift is left; 0.99 * 0 + 0.01 * 5 and 0.99 * 1 + 0.01 * 0
    model = build("TSMixer").train()
    layer = model.model[0].norm1
    with torch.no_grad():
        layer.bias.fill_(0.25)
    close(layer(torch.full((1, 96, 3), 5.0)), torch.full((1, 96, 3), 0.25))
    close(layer.running_mean, torch.full_like(layer.running_mean, 0.05))
    close(layer.running_var, torch.full_like(layer.running_var, 0.99))
    forecast(model, windows(1)).square().sum().backward()
    assert all(weight.grad.isfinite().all() for weight in model.parameters())


def test_tsmixer_has_the_weights_of_the_authors_model():
    model = build("TSMixer", e_layers=2)  # width of the feature MLP: --d_model, 16
    norm, time, feature = 2 * 96 * 3, 96 * 96 + 96, (3 * 16 + 16) + (16 * 3 + 3)
    assert sum(p.numel() for p in model.parameters()) == 2 * (2 * norm + time + feature) + 96 * 24 + 24
    assert all(p.ndim == 1 for name, p in model.named_parameters() if "norm" in name)  # how --no_decay_norm_bias tells them


def test_tsmixer_starts_as_keras_dense_layers():  # Glorot uniform: up to sqrt(6 / (inputs + outputs)); the bias is 0
    for layer in (layer for layer in build("TSMixer", d_model=64).modules() if isinstance(layer, torch.nn.Linear)):
        bound = math.sqrt(6 / (layer.in_features + layer.out_features))
        assert 0.95 * bound < layer.weight.abs().max() <= bound and not layer.bias.any()
        assert layer.weight.std().item() == pytest.approx(bound / math.sqrt(3), rel=0.1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tsmixer_trains_in_mixed_and_in_double_precision(dtype):
    model = build("TSMixer").to(dtype).train()
    with torch.autocast("cpu", torch.bfloat16, enabled=dtype == torch.float32):
        forecast(model, windows().to(dtype)).sum().backward()
    assert {value.dtype for name, value in model.named_buffers() if "running" in name} == {dtype}
    assert all(weight.grad.isfinite().all() for weight in model.parameters())


# --- TiDE: google-research tide/models.py at b58316b, MLPResidual and TideModel (Keras' Dense and LayerNormalization)

TIDE = pytest.mark.parametrize("task, pred_len", [("long_term_forecast", 24), ("imputation", 0)])


@TIDE
def test_every_block_of_tide_normalises_as_keras(task, pred_len):
    model, seen = build("TiDE", task_name=task, pred_len=pred_len, e_layers=2, d_layers=2).eval(), []
    blocks = [model.feature_encoder, *model.encoders, *model.decoders, model.temporalDecoder]
    with torch.no_grad():
        for block in blocks:
            block.ln.weight.uniform_(0.5, 1.5), block.ln.bias.uniform_(-1, 1)
            block.register_forward_hook(lambda block, inputs, out: seen.append((block, inputs[0], out)))
        marks = torch.rand(8, 120, 4) / 10
        model(windows(), marks[:, :96], None, marks[:, 72:], *([torch.ones(8, 96, 3)] if task == "imputation" else []))
        assert {block for block, *_ in seen} == set(blocks)
        for block, x, out in seen:
            y = block.fc2(F.relu(block.fc1(x))) + block.fc3(x)
            spread = (y.var(-1, unbiased=False, keepdim=True) + 1e-3).sqrt()
            close(out, (y - y.mean(-1, keepdim=True)) / spread * block.ln.weight + block.ln.bias)


@TIDE
def test_every_layer_of_tide_starts_as_keras_dense(task, pred_len):  # Glorot uniform and a bias of 0, as TSMixer's
    drawn = {}
    for seed in range(40):  # the smallest layer has 8 weights
        torch.manual_seed(seed)
        for name, layer in build_model("TiDE", **{**SMALL, "pred_len": pred_len}, task_name=task, e_layers=2, d_layers=2).named_modules():
            if isinstance(layer, torch.nn.Linear):
                assert not layer.bias.any(), name
                drawn.setdefault(name, []).append(layer.weight.flatten() / math.sqrt(6 / (layer.in_features + layer.out_features)))
    assert len(drawn) == 6 * 3 + 1
    for name, values in drawn.items():
        values = torch.cat(values)
        assert 0.95 < values.abs().max() <= 1.00001, name
        assert values.std().item() == pytest.approx(1 / math.sqrt(3), rel=0.15), name


# --- MultiPatchFormer: paper, equation 4; bioinfoUQAM/MultiPatchFormer model/MultiPatchFormer_Encoder.py at 965e6bd

# the heads lie side by side here and are interleaved there: the same up to the order of the output projection's weights

@pytest.mark.parametrize("training", [False, True])
def test_multipatchformer_attends_from_every_channel_to_every_channel(training, monkeypatch):
    monkeypatch.setattr(F, "dropout", fixed_dropout)  # after the attention and after the feed-forward, none on the attention weights
    layer = build("MultiPatchFormer", dropout=0.3).train(training).encoder_list_ch[0]
    x, attention, drop = torch.randn(4, 3, 16), layer.MHA, lambda x: fixed_dropout(x, 0.3, training)
    heads = lambda t: t.reshape(4, 3, 2, 8).transpose(1, 2)
    with torch.no_grad():
        reduced = layer.conv(x.transpose(1, 2)).transpose(1, 2)
        q, k, v = heads(attention.query_projection(x)), heads(attention.key_projection(reduced)), heads(attention.value_projection(reduced))
        mixed = (torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(8), -1) @ v).transpose(1, 2).reshape(4, 3, 16)
        y = layer.layerNormal_1(x + drop(attention.out_projection(mixed)))
        close(layer(x)[0], layer.layerNormal_2(y + drop(layer.feedforward(y))))


def test_the_order_of_the_channels_does_not_matter_to_multipatchformer():
    model, x, order = build("MultiPatchFormer").eval(), windows(), [2, 0, 1]
    changed = x.clone()
    changed[..., -1] = windows(channels=4)[..., -1]
    with torch.no_grad():
        close(forecast(model, x[..., order]), forecast(model, x)[..., order], atol=1e-4)
        assert ((forecast(model, changed) - forecast(model, x)).abs().amax((0, 1)) > 1e-4).all()  # every channel hears the last one


@pytest.mark.parametrize("training", [False, True])
def test_multipatchformer_stays_causal_in_time(training):  # as the authors' code: a patch attends to itself and all earlier ones
    layers, x = build("MultiPatchFormer", e_layers=3).train(training).encoder_list, torch.randn(2, 12, 16)
    assert len(layers) == 3
    for layer in layers:
        for patch in range(12):
            changed = x.clone()
            changed[:, patch] += 1
            with torch.no_grad():
                moved = (layer(changed)[0] - layer(x)[0]).abs().amax((0, 2))
            assert (moved[:patch] == 0).all() and (moved[patch:] > 1e-5).all()


def test_multipatchformer_learns_a_scale_and_a_shift_per_channel_around_the_window():  # its RevIN, affine=True
    model, x, seen = build("MultiPatchFormer").eval(), windows(), {}
    learned = {name: value for name, value in model.named_parameters() if "affine" in name}
    assert {name: tuple(value.shape) for name, value in learned.items()} == {"revin.affine_weight": (3,), "revin.affine_bias": (3,)}
    for name in ("embedding_patch_1", *(f"out_linear_{i}" for i in range(1, 9))):
        getattr(model, name).register_forward_hook(lambda _, inputs, out, name=name: seen.update({name: (inputs[0], out)}))

    def network(z):  # between the two: what the patches are cut from, and the eight segments of the forecast
        close(seen["embedding_patch_1"][0].reshape(z.shape), z)
        return torch.cat([seen[f"out_linear_{i}"][1] for i in range(1, 9)], -1)

    with torch.no_grad():
        for value in learned.values():
            value.uniform_(0.5, 1.5)
        close(forecast(model, x), revin(x.transpose(1, 2), model, "revin", network).transpose(1, 2))
    forecast(model, x).square().sum().backward()
    assert all(value.grad.abs().min() > 0 for value in learned.values())


# --- MICN: wanghq21/MICN models/embed.py and models/local_global.py at 370c69b

@pytest.mark.parametrize("task, steps", [("long_term_forecast", 120), ("short_term_forecast", 120), ("imputation", 96)])  # with the horizon or without
@pytest.mark.parametrize("embed", ["timeF", "fixed", "learned"])
def test_micn_embeds_values_and_time_features_with_a_bias(embed, task, steps, monkeypatch):
    monkeypatch.setattr(F, "dropout", fixed_dropout)
    model, seen = build("MICN", task_name=task, pred_len=steps - 96, embed=embed, dropout=0.3).train(), []
    parts = model.dec_embedding
    value, time = parts.value_embedding.tokenConv, parts.temporal_embedding
    layers = [value, time.embed] if embed == "timeF" else [value]  # a table of the hours and days has none
    assert all(layer.bias is not None for layer in layers)
    parts.register_forward_hook(lambda _, inputs, out: seen.append((*inputs, out)))
    marks = torch.rand(8, steps, 4) if embed == "timeF" else torch.randint(1, 7, (8, steps, 4)).float()
    with torch.no_grad():
        for layer in layers:
            layer.bias.uniform_(-1, 1)
        if task == "imputation":
            model(windows(), marks, None, None, torch.ones(8, 96, 3))  # as the experiment calls it
        else:
            forecast(model, windows(), marks[:, :96], marks)
        (x, mark, out), = seen
        assert mark is not None and torch.equal(mark, marks)
        angle = torch.arange(float(steps))[:, None] / 10000 ** (torch.arange(0, 16, 2) / 16)
        position = torch.stack([angle.sin(), angle.cos()], -1).flatten(1)
        values = F.conv1d(F.pad(x.transpose(1, 2), (1, 1), mode="circular"), value.weight, value.bias).transpose(1, 2)
        times = F.linear(mark, time.embed.weight, time.embed.bias) if embed == "timeF" else time(mark)
        close(out, fixed_dropout(values + position + times, 0.3))


def test_the_feed_forward_of_micn_starts_as_the_authors():  # Glorot uniform: up to sqrt(6 / (inputs + outputs)); the bias is 0
    bound = math.sqrt(6 / (64 + 256))
    for layer in (part for mic in build("MICN", d_model=64, d_layers=2).conv_trans.mic for part in (mic.conv1, mic.conv2)):
        assert 0.95 * bound < layer.weight.abs().max() <= bound and not layer.bias.any()
        assert layer.weight.std().item() == pytest.approx(bound / math.sqrt(3), rel=0.1)


@pytest.mark.parametrize("steps", [48, 49, 96, 97, 100])
@pytest.mark.parametrize("task", ["imputation", "anomaly_detection", "classification"])
def test_the_global_convolution_of_micn_spans_the_steps_that_come_in(task, steps):
    # no horizon is appended in these tasks, so --pred_len, 96 by default, changes nothing
    def run(pred_len):
        model, seen = build("MICN", task_name=task, seq_len=steps, pred_len=pred_len, num_class=2).eval(), []
        for down, local in zip(model.conv_trans.mic[0].conv, model.conv_trans.mic[0].isometric_conv, strict=True):
            for layer in (down, local):
                layer.register_forward_hook(lambda *call: seen.append(call[2].shape[-1]))
        mark = torch.ones(8, steps) if task == "classification" else None
        with torch.no_grad():
            out = model(windows(steps=steps), mark, None, None, torch.ones(8, steps, 3))
        assert seen == [steps // 12 + 1] * 2 + [steps // 16 + 1] * 2  # one value for each downsampled step
        return out

    assert torch.equal(run(96), run(0))


def test_micn_drops_out_after_each_tanh_and_in_the_feed_forward(monkeypatch):
    # the authors' rate in these layers is 0.05, whatever --dropout is
    monkeypatch.setattr(F, "dropout", fixed_dropout)
    drop, x = lambda x: fixed_dropout(x, 0.05), torch.randn(4, 120, 16)

    def norm(x, layer):
        return F.layer_norm(x.transpose(1, 2), (16,), layer.weight, layer.bias).transpose(1, 2)

    for layer in build("MICN", d_layers=2, dropout=0.3).train().conv_trans.mic:
        parts = []
        for size, down, local, up in zip((12, 16), layer.conv, layer.isometric_conv, layer.conv_trans, strict=True):
            width = size + 1  # of the moving average
            season = (x - F.pad(x.transpose(1, 2), (width // 2,) * 2, mode="replicate").unfold(-1, width, 1).mean(-1).transpose(1, 2)).transpose(1, 2)
            short = drop(torch.tanh(F.conv1d(season, down.weight, down.bias, stride=size, padding=size // 2)))
            mixed = drop(torch.tanh(F.conv1d(F.pad(short, (short.shape[-1] - 1, 0)), local.weight, local.bias)))
            long = drop(torch.tanh(F.conv_transpose1d(norm(mixed + short, layer.norm), up.weight, up.bias, stride=size)))[..., :120]
            parts.append(norm(long + season, layer.norm))
        merged = F.conv2d(torch.stack(parts, 2), layer.merge.weight, layer.merge.bias).squeeze(2)
        hidden = drop(F.relu(F.conv1d(merged, layer.conv1.weight, layer.conv1.bias)))
        with torch.no_grad():
            close(layer(x), norm(merged + F.conv1d(hidden, layer.conv2.weight, layer.conv2.bias), layer.norm2).transpose(1, 2))


def run_micn(training):
    """What goes into and comes out of the parts of each MIC layer during a forecast."""
    model, seen = build("MICN", d_layers=2).train(training), []
    for layer in model.conv_trans.mic:
        with torch.no_grad():
            layer.norm2.weight.uniform_(0.5, 1.5), layer.norm2.bias.uniform_(-1, 1)
        for name, module in dict(merge=layer.merge, first=layer.conv1, second=layer.conv2, mic=layer).items():
            module.register_forward_hook(lambda _, inputs, out, name=name, layer=layer: seen.append((name, layer, inputs[0], out)))
    with torch.no_grad():
        forecast(model, windows(), torch.zeros(8, 96, 4), torch.zeros(8, 120, 4))
    assert [name for name, *_ in seen] == ["merge", "first", "second", "mic"] * 2  # --d_layers 2, each layer once
    return [(seen[i][1], {name: (into, out) for name, _, into, out in seen[i:i + 4]}) for i in (0, 4)]


@pytest.mark.parametrize("training", [False, True])
def test_the_feed_forward_of_micn_has_a_relu_and_one_norm_after_the_residual(training):
    for layer, seen in run_micn(training):
        merged = seen["merge"][1].squeeze(-2).transpose(1, 2)
        hidden = F.relu(F.linear(merged, layer.conv1.weight[..., 0], layer.conv1.bias))
        if training:  # which units dropped out is the next test's; nothing drops out after the second layer
            hidden = seen["second"][0].transpose(1, 2)
        out = merged + F.linear(hidden, layer.conv2.weight[..., 0], layer.conv2.bias)
        close(seen["mic"][1], F.layer_norm(out, (16,), layer.norm2.weight, layer.norm2.bias, 1e-5))


def test_the_feed_forward_of_micn_drops_out_after_the_relu():
    masks = []
    for _, seen in run_micn(training=True):  # the authors' rate there is 0.05, whatever --dropout is
        hidden, entered = F.relu(seen["first"][1]), seen["second"][0]
        kept = entered != 0
        close(entered[kept], hidden[kept] / 0.95)
        dropped = (hidden > 0) & ~kept
        assert 0.03 < dropped.sum() / (hidden > 0).sum() < 0.07
        assert (dropped.any(0) & (kept & (hidden > 0)).any(0)).any()  # drawn for each window
        masks.append(dropped)
    assert not torch.equal(*masks)


# --- WPMixer: paper, "Instance Normalization" and equations 1 to 10;
# --- Secure-and-Intelligent-Systems-Lab/WPMixer models/wavelet_patch_mixer.py at 74104c9

def revin(w, module, prefix, then):
    """RevIN over the last axis of [B, C, L], its own statistics and the learned scale and shift around `then`."""
    learned = dict(module.named_parameters())
    scale, shift = learned.get(prefix + ".affine_weight", torch.ones(1))[:, None], learned.get(prefix + ".affine_bias", torch.zeros(1))[:, None]
    mean, std = w.mean(-1, keepdim=True), (w.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
    return (then((w - mean) / std * scale + shift) - shift) / (scale + 1e-10) * std + mean


def wpmixer_branch(branch, patch_len, stride):
    """One normalised wavelet series [B, C, L] through its branch: patches, embedding, two mixers, head."""
    def network(z):
        z = torch.cat([z, z[..., -1:].expand(-1, -1, stride)], -1).unfold(-1, patch_len, stride)
        first = branch.mixer1(branch.patch_embedding_layer(branch.patch_norm(z)))
        return branch.head(branch.norm(first + branch.mixer2(first)))
    return network


@pytest.mark.parametrize("sizes, wavelet, level, stride", [
    (dict(), "db2", 1, 8),
    (dict(seq_len=512, pred_len=336, tfactor=5, dfactor=3), "db2", 5, 8),                # the scripts' ETTh2 at 336
    (dict(seq_len=512, pred_len=720, patch_len=48, tfactor=3, dfactor=8), "db5", 4, 24),  # ETTm1 at 720
    (dict(seq_len=512, pred_len=96, patch_len=48, tfactor=3, dfactor=8), "bior3.1", 1, 24)])  # ETTm2 at 96
def test_wpmixer_normalises_the_window_and_each_wavelet_series(sizes, wavelet, level, stride):
    model = build("WPMixer", **sizes, wavelet=wavelet, level=level, stride=[stride]).eval()
    x, branches = windows(4, model.args.seq_len), model.wpmixerCore.resolutionBranch
    assert len(branches) == level + 1

    def network(z):
        smooth, *details = pywt.wavedec(z.numpy(), wavelet, mode="zero", level=level)  # an own transform
        smooth, *details = [revin(torch.tensor(w), branch, "revin", wpmixer_branch(branch, model.args.patch_len, stride)).numpy()
                            for branch, w in zip(branches, [smooth, *details[::-1]])]  # the finest detail has the first branch
        return torch.tensor(pywt.waverec([smooth, *details[::-1]], wavelet, mode="zero"))[..., -model.args.pred_len:]

    with torch.no_grad():
        for name, value in model.named_parameters():
            if "affine" in name:
                value.uniform_(0.5, 1.5)
        close(forecast(model, x), revin(x.transpose(1, 2), model.wpmixerCore, "revin", network).transpose(1, 2), atol=1e-4)


def test_wpmixer_drops_out_where_the_authors_mixers_do(monkeypatch):
    monkeypatch.setattr(F, "dropout", fixed_dropout)
    drop = lambda x: fixed_dropout(x, 0.3)

    def expand(layers, x):  # a linear layer, GELU, dropout, a linear layer
        first, last = (layer for layer in layers if isinstance(layer, torch.nn.Linear))
        return drop(last(drop(F.gelu(first(x)))))

    def mix(mixer, x):
        x = mixer.norm2(expand(mixer.tMixer.layers, mixer.norm1(x).transpose(-1, -2)).transpose(-1, -2))
        return x + expand(mixer.embeddingMixer, x)

    for branch in build("WPMixer", level=2, dropout=0.3, embedding_dropout=0.2).train().wpmixerCore.resolutionBranch:
        def network(z):
            first = mix(branch.mixer1, fixed_dropout(branch.patch_embedding_layer(branch.patch_norm(branch.do_patching(z))), 0.2))
            return branch.head(branch.norm(first + mix(branch.mixer2, first)))
        x = torch.randn(4, 3, branch.input_seq)
        with torch.no_grad():
            close(branch(x), revin(x, branch, "revin", network))


def test_a_branch_of_wpmixer_follows_the_level_and_the_spread_of_its_series():
    for branch in build("WPMixer", level=3, patch_len=8).eval().wpmixerCore.resolutionBranch:
        z = torch.randn(4, 3, branch.input_seq)
        with torch.no_grad():
            close(branch(3 * z + 7), 3 * branch(z) + 7, rtol=1e-3, atol=1e-3)


def test_wpmixer_learns_a_scale_and_a_shift_per_channel_around_the_window_and_each_branch():
    model = build("WPMixer", level=2)
    learned = {name: tuple(p.shape) for name, p in model.named_parameters() if "affine" in name}
    places = ["wpmixerCore", *(f"wpmixerCore.resolutionBranch.{i}" for i in range(3))]
    assert learned == {f"{place}.revin.affine_{part}": (3,) for place in places for part in ("weight", "bias")}
    forecast(model, windows()).square().sum().backward()
    assert all(p.grad.abs().sum() > 0 for name, p in model.named_parameters() if name in learned)


def check_wpmixer(model, wavelet="db2", level=1, tfactor=5, dfactor=5, stride=8, dropout=0.0, embedding_dropout=0.0):
    """Every branch and mixer is built from these settings (the defaults: the authors' run_LTF.py), and the wavelet is PyWavelets'."""
    core = model.wpmixerCore
    x = torch.randn(1, 2, core.input_length)
    smooth, details = core.Decomposition_model.transform(x)
    expected = pywt.wavedec(x.numpy(), wavelet, mode="zero", level=level)
    assert len(details) == level == len(core.resolutionBranch) - 1
    for got, want in zip([smooth, *details[::-1]], expected, strict=True):
        close(got, torch.tensor(want))
    series = [torch.randn(1, 2, steps) for steps in core.pred_w_dim]
    back = pywt.waverec([part.numpy() for part in [series[0], *series[:0:-1]]], wavelet, mode="zero")
    close(core.Decomposition_model.inv_transform(series[0], series[1:]), torch.tensor(back))
    for branch in core.resolutionBranch:
        length, patch_len = branch.input_seq, model.args.patch_len
        starts = branch.do_patching(torch.arange(float(length)).expand(1, 1, -1))[0, 0, :, 0].tolist()
        assert starts == [min(i * stride, length - 1) for i in range((length - patch_len) // stride + 2)]
        assert branch.dropoutLayer.p == embedding_dropout
        for mixer in (branch.mixer1, branch.mixer2):
            assert mixer.tMixer.layers[0].out_features == len(starts) * tfactor
            assert mixer.embeddingMixer[0].out_features == branch.d_model * dfactor
            assert {module.p for module in mixer.modules() if isinstance(module, torch.nn.Dropout)} == {dropout}


@pytest.mark.parametrize("flags, settings", [
    ("", {}), ("--stride 24", dict(stride=24)), ("--wavelet db5", dict(wavelet="db5")), ("--level 3", dict(level=3)), ("--level 0", dict(level=0)),
    ("--tfactor 7", dict(tfactor=7)), ("--dfactor 8", dict(dfactor=8)),
    ("--dropout 0.2", dict(dropout=0.2, embedding_dropout=0.2)), ("--embedding_dropout 0.3", dict(embedding_dropout=0.3)),
    ("--dropout 0.4 --embedding_dropout 0", dict(dropout=0.4, embedding_dropout=0.0)),
    ("--wavelet bior3.1 --level 2 --tfactor 3 --dfactor 7 --stride 4", dict(wavelet="bior3.1", level=2, tfactor=3, dfactor=7, stride=4))])
def test_the_settings_of_wpmixer_reach_it_from_the_command_line(flags, settings):
    need = "--task_name long_term_forecast --is_training 1 --model_id t --model WPMixer --data custom --dropout 0"
    args, unknown = build_parser().parse_known_args([*need.split(), *flags.split()])
    assert not unknown
    options = {name: value for name, value in vars(args).items() if name in (*TUNABLE, "dropout")}
    model = build("WPMixer", **options).eval()
    check_wpmixer(model, **settings)
    assert forecast(model, windows()).isfinite().all()


TUNABLE = ("wavelet", "level", "tfactor", "dfactor", "stride", "embedding_dropout")


def test_wpmixer_takes_its_settings_from_python_too():
    check_wpmixer(build("WPMixer", stride=24), stride=24)  # a number as well as run.py's list
    settings = dict(wavelet="db5", level=2, tfactor=3, dfactor=8, stride=4, embedding_dropout=0.3)
    check_wpmixer(WPMixer.Model(default_args(**SMALL), **settings), **settings)


@pytest.mark.parametrize("arguments", [SimpleNamespace, dotdict])
def test_wpmixer_takes_arguments_that_lack_its_settings(arguments):  # built by hand, or saved before the options existed
    former = dict(task_name="long_term_forecast", seq_len=96, pred_len=24, batch_size=2, enc_in=3, c_out=3, d_model=16,
                  dropout=0.2, patch_len=16, use_amp=False)
    check_wpmixer(WPMixer.Model(arguments(**former)), dropout=0.2, embedding_dropout=0.2)


@pytest.mark.parametrize("settings, message", [
    (dict(stride=[8, 4]), "one --stride"), (dict(level=5, patch_len=48), "--patch_len 48 .*--level"),  # the coarsest of five levels has 5 values
    (dict(stride=[0]), "--stride .* 1 or more"), (dict(stride=-8), "--stride .* 1 or more"), (dict(level=-1), "--level .* 0 or more"),
    (dict(tfactor=0), "--tfactor .* 1 or more"), (dict(dfactor=0), "--dfactor .* 1 or more"), (dict(wavelet="morl"), "discrete")])
def test_wpmixer_refuses_settings_that_cannot_work(settings, message):
    with pytest.raises(ValueError, match=message):
        build("WPMixer", **settings)


# --- KANAD: paper, equation 5 (cos(2 pi n i / T)); CSTCloudOps/KAN-AD kanad/kanad.py at 7c3a0d9

def kanad(model, x, basis):
    """The network of the paper on this time basis [order, window], with the weights of the model."""
    state, order, window = model.enc.state_dict(), *basis.shape
    weight = lambda name: state[name + ".weight"]
    norm = lambda h, name: F.gelu(F.batch_norm(h, *(state[f"{name}.{part}"] for part in ("running_mean", "running_var", "weight", "bias"))))
    series = x.transpose(1, 2).reshape(-1, 1, window)
    features = torch.cat([torch.tensor(basis, dtype=torch.float32).expand(len(series), -1, -1),
                          *(torch.cos(n * series) for n in range(1, order + 1)), series], 1)
    h = norm(F.conv1d(features, weight("init_conv"), padding=1), "bn1")
    h = norm(F.conv1d(h, weight("inner_conv"), padding=1) + features, "bn2")
    h = norm(F.conv1d(h, weight("out_conv")) + series, "bn3")
    return F.linear(h, weight("final_conv"), state["final_conv.bias"]).reshape(-1, x.shape[2], window).transpose(1, 2)


def harmonics(window, order):
    return np.stack([np.cos(2 * np.pi * n * np.arange(window) / window) for n in range(1, order + 1)])


@pytest.mark.parametrize("window, order", [(96, 4), (64, 6), (25, 3), (100, 1), (49, 2)])  # 64 and 6: the script for PSM
def test_the_time_basis_of_kanad_is_the_harmonics_of_the_window(window, order):
    model, x, basis = build("KANAD", seq_len=window, d_model=order).eval(), windows(steps=window), harmonics(window, order)
    with torch.no_grad():
        close(model(x, None, None, None), kanad(model, x, basis))
    np.testing.assert_allclose(model.enc.orders[0].numpy(), basis, atol=1e-5)


def test_a_checkpoint_of_kanad_keeps_the_basis_it_was_trained_with(tmp_path):
    model, x = build("KANAD", d_model=3).eval(), windows()  # it is saved with the weights, so older runs reconstruct as trained
    former = np.stack([np.cos(2 * np.pi * np.arange(96) / 96 / n) for n in (1, 2, 3)])
    model.enc.orders.copy_(torch.tensor(former))
    loaded = load_model(run_folder(tmp_path / "run", model))
    assert torch.equal(loaded.enc.orders[0], torch.tensor(former, dtype=torch.float32))
    with torch.no_grad():
        out = loaded(x, None, None, None)
        close(out, kanad(loaded, x, former))
        assert (out - kanad(loaded, x, harmonics(96, 3))).abs().max() > 0.01
