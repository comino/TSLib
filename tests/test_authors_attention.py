"""PatchTST, PAttn, Informer and Crossformer compute what their papers and their authors' code compute."""
import pytest
import torch
import torch.nn.functional as F

from tslib import build_model, forecast
from tslib.layers.SelfAttention_Family import AttentionLayer
from tslib.utils.tools import load_weights

SMALL = dict(enc_in=3, d_model=16, d_ff=32, n_heads=2, dropout=0.0)
FORECASTS = ["long_term_forecast", "short_term_forecast"]
REBUILDS = ["imputation", "anomaly_detection"]
TASKS = [*FORECASTS, *REBUILDS, "classification"]


def build(name, task="long_term_forecast", seed=0, **given):
    torch.manual_seed(seed)
    return build_model(name, task_name=task, **{**SMALL, **({"num_class": 4} if task == "classification" else {}), **given})


def windows(length, count=8):
    return 5 + 3 * torch.randn(count, length, 3, generator=torch.Generator().manual_seed(1)).cumsum(1)


def run(model, x, mask=None):
    """The model called as the experiment of its task calls it, without time features."""
    if model.args.task_name in FORECASTS:
        return forecast(model, x.clone())
    marks = torch.ones(x.shape[:2]) if model.args.task_name == "classification" else None  # there: the padding mask
    return model(x.clone(), marks, None, None, *([torch.ones_like(x) if mask is None else mask] if model.args.task_name == "imputation" else []))


def attend(layer, queries, values):
    """Multi-head attention with the weights of a layer: softmax(QK' / sqrt(d_k)) V for every query."""
    heads = lambda t: t.unflatten(-1, (layer.n_heads, -1)).transpose(1, 2)
    out = F.scaled_dot_product_attention(heads(layer.query_projection(queries)), heads(layer.key_projection(values)), heads(layer.value_projection(values)))
    return layer.out_projection(out.transpose(1, 2).flatten(2))


def patches(x):
    """[B, C, N, 16]: each series normalised, its last value repeated 8 times, cut into patches of 16 every 8 steps; with mean and deviation."""
    mean, std = x.mean(1, keepdim=True), (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    series = ((x - mean) / std).transpose(1, 2)
    return torch.cat([series, series[..., -1:].expand(-1, -1, 8)], -1).unfold(-1, 16, 8), mean, std


# --- PatchTST: paper section 3.1; yuqinie98/PatchTST 204c21e, PatchTST_supervised/layers/PatchTST_backbone.py

def positions(model):
    """The learned position matrix W_pos, or zeros where the model learns none."""
    count = (model.seq_len - 16) // 8 + 2
    return next((p for p in model.parameters() if p.shape == (count, 16)), torch.zeros(count, 16))


def patchtst(model, x):
    """The paper's model in training: W_p x + W_pos, then in every layer BatchNorm after each residual."""
    cut, mean, std = patches(x)
    h = (model.patch_embedding.value_embedding(cut) + positions(model)).flatten(0, 1)
    norm = lambda h, given: F.batch_norm(h.flatten(0, 1), None, None, given.weight, given.bias, training=True).view_as(h)
    for layer in model.encoder.attn_layers:
        h = norm(h + attend(layer.attention, h, h), layer.norm1)
        grown = F.linear(h, layer.conv1.weight.squeeze(-1), layer.conv1.bias)
        h = norm(h + F.linear(F.gelu(grown), layer.conv2.weight.squeeze(-1), layer.conv2.bias), layer.norm2)
    h = h.unflatten(0, (len(x), 3)).transpose(2, 3).flatten(2)
    if model.args.task_name == "classification":
        return model.projection(h.flatten(1))
    return model.head.linear(h).transpose(1, 2) * std + mean


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("seq_len, e_layers", [(96, 1), (96, 3), (101, 2)])
def test_patchtst_is_the_paper_s_encoder(task, seq_len, e_layers):
    model, x = build("PatchTST", task, seq_len=seq_len, pred_len=24, e_layers=e_layers).train(), windows(seq_len)
    with torch.no_grad():
        for weight in model.parameters():
            if weight.ndim == 1 or weight.shape == positions(model).shape:
                weight.normal_(1, 0.5)  # scales, shifts and positions that show
        torch.testing.assert_close(run(model, x), patchtst(model, x), atol=1e-4, rtol=1e-4)


def test_patchtst_learns_its_positions_from_a_small_start():
    model = build("PatchTST", seq_len=96, pred_len=24)
    learned = positions(model)
    assert learned.requires_grad and 0.01 < learned.std() < 0.013 and learned.abs().max() <= 0.02  # uniform in +-0.02, as the authors draw it
    run(model, windows(96)).square().mean().backward()
    assert (learned.grad.abs().sum(1) > 0).all()


def test_a_trained_patchtst_forecasts_a_window_alone_as_in_a_batch():
    model, x = build("PatchTST", seq_len=96, pred_len=24), windows(96)
    with torch.no_grad():
        run(model.train(), x)  # moves the running statistics
        torch.testing.assert_close(run(model.eval(), x)[:1], run(model, x[:1]), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("task", FORECASTS + REBUILDS)
@pytest.mark.parametrize("given, share", [({}, 0), (dict(head_dropout=0.5), 0.5)])
def test_dropout_spares_patchtst_s_finished_output_unless_asked(task, given, share):
    # a dropped value of the normalised output is 0: the window's mean. The authors' scripts pass --head_dropout 0
    model, x = build("PatchTST", task, seq_len=96, pred_len=96, dropout=0.3, **given).train(), windows(96)
    with torch.no_grad():
        dropped = torch.isclose(run(model, x), x.mean(1, keepdim=True), atol=1e-6, rtol=1e-6).float().mean().item()
    assert dropped == pytest.approx(share, abs=0.05)


# --- PAttn: paper appendix D.3, "replacing the Transformer Encoder with a simple single-layer Attention structure";
# --- BennyTMT/LLMsForTimeSeries 23bb8d5, PAttn/models/PAttn.py and Attention.py

def pattn(model, x, attention=attend):
    cut, mean, std = patches(x)
    h = model.in_layer(cut).flatten(0, 1)
    layer = next(m for m in model.modules() if isinstance(m, AttentionLayer))
    h = F.layer_norm(h + attention(layer, h, h), h.shape[-1:])  # a new norm: scale 1, shift 0
    return model.out_layer(h.unflatten(0, (len(x), 3)).flatten(2)).transpose(1, 2) * std + mean


@pytest.mark.parametrize("seq_len, pred_len", [(96, 24), (101, 7)])
def test_pattn_is_one_attention_with_residual_and_norm(seq_len, pred_len):
    model, x = build("PAttn", seq_len=seq_len, pred_len=pred_len), windows(seq_len)
    with torch.no_grad():
        torch.testing.assert_close(run(model, x), pattn(model, x), atol=1e-4, rtol=1e-4)


def test_pattn_drops_out_the_attention_s_output():
    model, x = build("PAttn", seq_len=96, pred_len=24, dropout=1.0).train(), windows(96)
    with torch.no_grad():
        torch.testing.assert_close(run(model, x), pattn(model, x, attention=lambda layer, h, _: 0 * h), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("d_ff", [32, 2048])
def test_pattn_has_no_feed_forward_weights(d_ff):
    model, d, count = build("PAttn", seq_len=96, pred_len=24, d_ff=d_ff), 16, 12
    encoder = 4 * (d * d + d) + 2 * d  # query, key, value and output projection; one norm
    assert sum(p.numel() for p in model.parameters()) == (16 * d + d) + encoder + (count * d * 24 + 24)


# --- Informer: paper table 7, "Multi-head Attention" between decoder and encoder;
# --- zhouhaoyi/Informer2020 29f2a73, models/model.py: the decoder's second AttentionLayer holds FullAttention

@pytest.mark.parametrize("task", FORECASTS)
def test_every_step_of_informer_s_decoder_reads_the_encoder_in_full(task):
    model, seen = build("Informer", task, seq_len=96, label_len=48, pred_len=24, d_layers=2).eval(), []
    for layer in model.decoder.layers:
        layer.cross_attention.register_forward_hook(lambda module, given, out: seen.append((module, *given[:2], out[0])))
    with torch.no_grad():
        run(model, windows(96))
        assert len(seen) == 2
        for layer, queries, encoded, out in seen:
            torch.testing.assert_close(out, attend(layer, queries, encoded), atol=1e-5, rtol=1e-5)


# --- Crossformer: Thinklab-SJTU/Crossformer c10c8ea, cross_models/cross_former.py: segments of 12, the window filled up
# --- in front with its first step (x_seq[:, :1].expand), the forecast read from the first slot (predict_y[:, :out_len])

def filled(t):
    return torch.cat([t[:, :1].expand(-1, -t.shape[1] % 12, -1), t], 1)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("seq_len", [26, 35, 36])
def test_crossformer_fills_a_window_in_front_with_its_first_step(task, seq_len):
    model = build("Crossformer", task, seq_len=seq_len, pred_len=24).eval()
    whole = build("Crossformer", task, seed=1, seq_len=36, pred_len=24).eval()  # the same segments, nothing to fill
    if task in REBUILDS:
        whole.head = model.head  # as many steps as the window has
    whole.load_state_dict(model.state_dict())
    x = windows(seq_len)
    mask = (torch.rand(x.shape, generator=torch.Generator().manual_seed(2)) > 0.3).float()
    with torch.no_grad():
        torch.testing.assert_close(run(model, x, mask), run(whole, filled(x), filled(mask)), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("task", FORECASTS)
@pytest.mark.parametrize("pred_len", [13, 18, 24])
def test_crossformer_forecasts_from_the_first_step_of_its_segments(task, pred_len):
    model = build("Crossformer", task, seq_len=36, pred_len=pred_len).eval()
    whole = build("Crossformer", task, seed=1, seq_len=36, pred_len=24).eval()
    whole.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(run(model, windows(36)), run(whole, windows(36))[:, :pred_len], atol=1e-5, rtol=1e-5)


# --- weights from before: refused where they would forecast something else, loaded where nothing changed

def before(model, file):
    """The checkpoint without the mark that every checkpoint has since the correction."""
    torch.save({name: value for name, value in model.state_dict().items() if name != "revision"}, file)
    return file


@pytest.mark.parametrize("name, task, given", [
    *[("PatchTST", task, {}) for task in TASKS], ("PAttn", "long_term_forecast", {}), *[("Informer", task, {}) for task in FORECASTS],
    *[("Crossformer", task, dict(seq_len=100)) for task in TASKS], *[("Crossformer", task, dict(pred_len=20)) for task in FORECASTS]])
def test_weights_that_would_forecast_something_else_are_refused(name, task, given, tmp_path):
    given = {**dict(seq_len=96, pred_len=24), **given}
    file = before(build(name, task, **given), tmp_path / "checkpoint.pth")
    with pytest.raises(RuntimeError, match="trained before a correction of the model"):
        load_weights(build(name, task, seed=1, **given), file)


@pytest.mark.parametrize("name, task, pred_len", [
    *[("Informer", task, 24) for task in TASKS[2:]], *[("Crossformer", task, 24) for task in TASKS],
    *[("Crossformer", task, 20) for task in TASKS[2:]]])  # only a forecast has a horizon to cut
def test_weights_of_an_unchanged_configuration_still_load(name, task, pred_len, tmp_path):
    trained, x = build(name, task, seq_len=96, pred_len=pred_len).eval(), windows(96)
    fresh = build(name, task, seed=1, seq_len=96, pred_len=pred_len).eval()
    load_weights(fresh, before(trained, tmp_path / "checkpoint.pth"))
    torch.manual_seed(2)  # Informer samples
    expected = run(trained, x)
    torch.manual_seed(2)
    assert torch.equal(run(fresh, x), expected)
