"""Pyraformer, ETSformer, FEDformer and TemporalFusionTransformer compute what their papers and authors' code state."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tslib import build_model, default_args, forecast
from tslib.layers.FourierCorrelation import FourierCrossAttention
from tslib.layers.MultiWaveletCorrelation import FourierCrossAttentionW
from tslib.layers.Pyraformer_EncDec import EncoderLayer
from tslib.models import FEDformer, TemporalFusionTransformer
from tslib.utils.tools import load_weights

SMALL = dict(seq_len=24, label_len=12, pred_len=8, enc_in=3, d_model=16, d_ff=16, n_heads=2)
TASKS = ["long_term_forecast", "short_term_forecast", "imputation", "anomaly_detection", "classification"]


def build(name, task="long_term_forecast", **settings):
    torch.manual_seed(0)
    np.random.seed(0)
    horizon = {} if "forecast" in task else dict(label_len=0, pred_len=0)
    classes = dict(num_class=4) if task == "classification" else {}
    return build_model(name, task_name=task, **{**SMALL, **horizon, **classes, **settings}).eval()


def run(model, x, x_mark=None, y_mark=None):
    """The model called as the experiment of its task does."""
    if "forecast" in model.args.task_name:
        return forecast(model, x, x_mark, y_mark)
    marks = torch.ones(x.shape[:2]) if model.args.task_name == "classification" else x_mark
    return model(x, marks, None, None, torch.ones_like(x))


def windows(model, seed=1):
    """x, x_mark, y_mark: a batch of two windows with time features."""
    a, noise = model.args, torch.Generator().manual_seed(seed)
    return (torch.randn(2, a.seq_len, a.enc_in, generator=noise), torch.rand(2, a.seq_len, 4, generator=noise) - 0.5,
            torch.rand(2, a.label_len + a.pred_len, 4, generator=noise) - 0.5)


def record(module, seen, inputs=False):
    module.register_forward_hook(lambda _, given, out: seen.append(given if inputs else out))
    return seen


@pytest.mark.parametrize("name", ["Pyraformer", "ETSformer", "FEDformer", "TemporalFusionTransformer"])
def test_weights_trained_before_the_correction_are_refused(name, tmp_path):
    settings = dict(enc_in=7) if name == "TemporalFusionTransformer" else {}
    model = build(name, **settings)
    torch.save(model.state_dict(), tmp_path / "new.pth")
    load_weights(build(name, **settings), tmp_path / "new.pth")
    torch.save({key: value for key, value in model.state_dict().items() if key != "revision"}, tmp_path / "old.pth")
    with pytest.raises(RuntimeError, match="trained before a correction of the model"):
        load_weights(model, tmp_path / "old.pth")


# ---- Pyraformer: ant-research/Pyraformer 84af4db ----

def authors_layer(state, x, blocked, normalize_before=False):
    """pyraformer/SubLayers.py in eval mode, with two heads: MultiHeadAttention, whose normalize_before norms the queries alone,
    and PositionwiseFeedForward."""
    linear = lambda name, values: F.linear(values, state[name + ".weight"], state[name + ".bias"])
    norm = lambda name, values: F.layer_norm(values, values.shape[-1:], state[name + ".weight"], state[name + ".bias"], eps=1e-6)
    split = lambda name, values: (values @ state[f"slf_attn.{name}_projection.weight"].T).unflatten(-1, (2, -1)).transpose(1, 2)
    q, k, v = split("query", norm("layer_norm", x) if normalize_before else x), split("key", x), split("value", x)
    weights = (q @ k.transpose(2, 3) / q.shape[-1] ** 0.5).masked_fill(blocked, float("-inf")).softmax(-1)
    x = linear("slf_attn.out_projection", (weights @ v).transpose(1, 2).flatten(2)) + x
    x = x if normalize_before else norm("layer_norm", x)
    hidden = norm("pos_ffn.layer_norm", x) if normalize_before else x
    x = linear("pos_ffn.w_2", F.gelu(linear("pos_ffn.w_1", hidden))) + x
    return x if normalize_before else norm("pos_ffn.layer_norm", x)


def as_trained(module):
    """Norms start as one and zero; training moves them."""
    for norm in (layer for layer in module.modules() if isinstance(layer, (nn.LayerNorm, nn.BatchNorm1d))):
        nn.init.uniform_(norm.weight, 0.5, 2), nn.init.normal_(norm.bias)


@pytest.mark.parametrize("normalize_before", [False, True])
def test_pyraformer_attention_has_its_residual_and_norm(normalize_before):
    torch.manual_seed(0)
    layer = EncoderLayer(8, 8, 2, dropout=0.1, normalize_before=normalize_before).eval()
    as_trained(layer)
    x, blocked = torch.randn(3, 6, 8), torch.ones(6, 6).triu(2).bool()
    out = layer(x, blocked.repeat(3, 1, 1))
    torch.testing.assert_close(out, authors_layer(layer.state_dict(), x, blocked, normalize_before))
    out.pow(3).sum().backward()
    for norm in (layer.layer_norm, layer.pos_ffn.layer_norm):
        assert norm.eps == 1e-6 and norm.weight.grad.all() and norm.bias.grad.all()


def test_pyraformer_drops_the_output_of_its_attention():
    # SubLayers.py: output = self.dropout(self.fc(output)); output += residual. With dropout 1 only the residuals are left.
    torch.manual_seed(0)
    layer, x = EncoderLayer(8, 8, 2, dropout=1.0, normalize_before=False).train(), torch.randn(3, 6, 8)
    norm = lambda values: F.layer_norm(values, (8,), eps=1e-6)  # both norms are new
    torch.testing.assert_close(layer(x, torch.zeros(3, 6, 6).bool()), norm(norm(x)))


@pytest.mark.parametrize("task", TASKS)
def test_pyraformer_reads_the_window_past_a_silent_attention(task):
    model = build("Pyraformer", task)
    for layer in model.encoder.layers:
        nn.init.zeros_(layer.slf_attn.out_projection.weight), nn.init.zeros_(layer.slf_attn.out_projection.bias)
    x = torch.randn(1, 24, 3)
    with torch.no_grad():
        assert (run(model, x) - run(model, x.flip(1))).abs().max() > 1e-3


def pyramid(sizes, window):
    """pyraformer/Layers.py, get_mask: what a node does not see. It sees two neighbours on each side, its parent and its
    children; the last parent of a scale also takes the steps that are left over."""
    first = [sum(sizes[:scale]) for scale in range(len(sizes))]
    blocked = torch.ones(sum(sizes), sum(sizes), dtype=torch.bool)
    for scale, size in enumerate(sizes):
        for i in range(size):
            blocked[first[scale] + i, first[scale] + max(0, i - 2):first[scale] + min(size, i + 3)] = False
            if scale + 1 < len(sizes):
                parent = first[scale + 1] + min(i // window, sizes[scale + 1] - 1)
                blocked[first[scale] + i, parent] = blocked[parent, first[scale] + i] = False
    return blocked


def authors_embedding(state, x, x_mark):
    """pyraformer/embed.py, DataEmbedding: a circular convolution, positions and a linear map of the time features, with biases."""
    weight = lambda name: state.get("encoder.enc_embedding." + name)
    out = F.conv1d(F.pad(x.mT, (1, 1), mode="circular"), weight("value_embedding.tokenConv.weight"), weight("value_embedding.tokenConv.bias")).mT
    angle = torch.arange(x.shape[1])[:, None] / 10000 ** (torch.arange(0, out.shape[-1], 2) / out.shape[-1])
    out = out + torch.stack([angle.sin(), angle.cos()], -1).flatten(1)
    return out if x_mark is None else out + F.linear(x_mark, weight("temporal_embedding.embed.weight"), weight("temporal_embedding.embed.bias"))


def authors_scales(state, x, window):
    """pyraformer/Layers.py, Bottleneck_Construct in eval mode: every scale a convolution of the finer one, behind the steps."""
    layer = lambda name: (state[f"encoder.conv_layers.{name}.weight"], state[f"encoder.conv_layers.{name}.bias"])
    scale, scales = F.linear(x, *layer("down")).mT, []
    for i in range(2):
        means = (state[f"encoder.conv_layers.conv_layers.{i}.norm.running_{moment}"] for moment in ("mean", "var"))
        scale = F.elu(F.batch_norm(F.conv1d(scale, *layer(f"conv_layers.{i}.downConv"), stride=window), *means, *layer(f"conv_layers.{i}.norm")))
        scales.append(scale)
    return F.layer_norm(torch.cat([x, F.linear(torch.cat(scales, 2).mT, *layer("up"))], 1), x.shape[-1:], *layer("norm"))


def authors_forecast(model, x, x_mark, first_mark, sizes, window):
    """Their model from the weights alone. long_range_main.py, train_epoch: a zero step with the first future time features goes
    behind the window. pyraformer/Pyraformer_LR.py: the forecast is read from that step and the last node of every coarser scale."""
    state = model.state_dict()
    x = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
    nodes = authors_scales(state, authors_embedding(state, x, None if x_mark is None else torch.cat([x_mark, first_mark], 1)), window)
    for i in range(model.args.e_layers):
        prefix = f"encoder.layers.{i}."
        nodes = authors_layer({key.removeprefix(prefix): value for key, value in state.items()}, nodes, pyramid(sizes, window))
    last = nodes[:, np.cumsum(sizes) - 1].flatten(1)
    return (last @ state["projection.weight"].T).view(len(x), model.pred_len, -1)


@pytest.mark.parametrize("embed", ["timeF", "fixed"])
@pytest.mark.parametrize("task", TASKS)
def test_pyraformer_has_biases_where_the_authors_have_them(task, embed):
    # SubLayers.py: w_qs, w_ks and w_vs have none; Layers.py, Predictor: neither; embed.py: both maps have one, unlike the
    # library's shared embedding. The authors have no heads for the other tasks.
    model = build("Pyraformer", task, embed=embed, e_layers=2)
    without = {name for name, layer in model.named_modules() if isinstance(layer, (nn.Linear, nn.Conv1d)) and layer.bias is None}
    assert without == {f"encoder.layers.{i}.slf_attn.{name}_projection" for i in (0, 1) for name in ("query", "key", "value")} | (
        {"projection"} if "forecast" in task else set())
    other = build("Informer", embed=embed).enc_embedding  # the shared embedding stays as it is
    assert other.value_embedding.tokenConv.bias is None and (embed == "fixed" or other.temporal_embedding.embed.bias is None)


def test_pyraformer_starts_from_the_authors_values():
    # SubLayers.py: xavier_uniform_ for all four projections; Layers.py, Predictor: xavier_normal_. A bias starts as in
    # PyTorch's layers, uniform within 1 / sqrt(inputs of an output): 3 * 3 values for the convolution, 4 time features.
    model = build("Pyraformer", d_model=128, d_ff=16, pred_len=16)
    attention, embedding = model.encoder.layers[0].slf_attn, model.encoder.enc_embedding
    for projection in (attention.query_projection, attention.key_projection, attention.value_projection, attention.out_projection):
        bound = (6 / (128 + 128)) ** 0.5
        assert 0.99 * bound < projection.weight.abs().max() <= bound
        assert projection.weight.std().item() == pytest.approx(bound / 3 ** 0.5, rel=0.03)
    head, deviation = model.projection.weight, (2 / (3 * 128 + 16 * 3)) ** 0.5
    assert head.std().item() == pytest.approx(deviation, rel=0.03) and head.abs().max() > 3 * deviation  # no uniform values
    for bias, bound in ((embedding.value_embedding.tokenConv.bias, 1 / 3), (embedding.temporal_embedding.embed.bias, 1 / 2)):
        assert 0.9 * bound < bias.abs().max() <= bound and bias.std().item() == pytest.approx(bound / 3 ** 0.5, rel=0.2)


@pytest.mark.parametrize("label_len", [0, 12])
@pytest.mark.parametrize("seq_len, sizes", [(24, [25, 6, 1]), (27, [28, 7, 1])])
def test_pyraformer_forecasts_as_the_authors(seq_len, sizes, label_len):
    model = build("Pyraformer", seq_len=seq_len, label_len=label_len, e_layers=2)
    as_trained(model)
    x, x_mark, y_mark = windows(model)
    with torch.no_grad():
        expected = authors_forecast(model, x, x_mark, y_mark[:, label_len:label_len + 1], sizes, 4)
        torch.testing.assert_close(forecast(model, x, x_mark, y_mark), expected)


def test_pyraformer_short_forecast_reads_the_same_step():  # sizes of M4 Yearly; the library scales each window first
    model = build("Pyraformer", "short_term_forecast", seq_len=12, label_len=6, pred_len=6, enc_in=1)
    as_trained(model)
    x = 5 + 3 * torch.randn(2, 12, 1)
    mean, deviation = x.mean(1, keepdim=True), (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    with torch.no_grad():
        expected = authors_forecast(model, (x - mean) / deviation, None, None, [13, 6, 3], 2) * deviation + mean
        torch.testing.assert_close(forecast(model, x), expected)


def test_pyraformer_hangs_the_added_step_under_the_last_parent():
    # By hand: 24 steps and the added one, 25 // 4 = 6 parents, 6 // 4 = 1 on top: nodes 0 to 24, 25 to 30, 31.
    encoder = build("Pyraformer").encoder
    assert encoder.all_size == [25, 6, 1] and encoder.indexes[0, 24].flatten().tolist() == [24, 30, 31]
    blocked = encoder.mask
    assert not blocked[24, 30] and not blocked[30, 24] and blocked[24, 29] and blocked[24, 31]
    assert (~blocked[30]).nonzero().flatten().tolist() == [20, 21, 22, 23, 24, 28, 29, 30, 31]


@pytest.mark.parametrize("task", TASKS)
def test_pyraformer_adds_the_step_in_forecasting_only(task):
    model = build("Pyraformer", task)
    seen, x = record(model.encoder.enc_embedding, [], inputs=True), torch.randn(2, 24, 3)
    with torch.no_grad():
        run(model, x)  # without time features, as on M4
    values, marks = seen[0]
    assert values.shape[1] == (25 if "forecast" in task else 24) and marks is None
    assert "forecast" not in task or not values[:, -1].any()


def test_pyraformer_reads_the_first_future_time_features_alone():
    model = build("Pyraformer")
    x, x_mark, y_mark = windows(model)
    with torch.no_grad():
        plain = forecast(model, x, x_mark, y_mark)
        for step in range(12 + 8):
            other = y_mark.clone()
            other[:, step] += 0.5
            moved = not torch.equal(forecast(model, x, x_mark, other), plain)
            assert moved == (step == 12), step


@pytest.mark.parametrize("task", TASKS[:2])
@pytest.mark.parametrize("missing", ["x_mark", "y_mark"])
def test_pyraformer_takes_the_time_features_of_window_and_horizon_or_none(missing, task):
    model = build("Pyraformer", task)
    x, x_mark, y_mark = windows(model)
    with pytest.raises(ValueError, match="time features.*horizon.*y_mark"):
        forecast(model, x, None if missing == "x_mark" else x_mark, None if missing == "y_mark" else y_mark)


# ---- ETSformer: salesforce/ETSformer 082555c ----

@pytest.mark.parametrize("task", TASKS)
def test_etsformer_embeds_a_step_from_itself_and_the_two_before(task):
    # models/etsformer/modules.py, ETSEmbedding: a convolution of width 3 behind two zeros, nothing else (paper, 4.1.1).
    # By hand: with the weights 100, 10, 1 the third of 1, 2, 3, 4 becomes 100 * 1 + 10 * 2 + 3.
    model = build("ETSformer", task, seq_len=4, label_len=0, pred_len=2 if "forecast" in task else 0, enc_in=1, top_k=1)
    convolution, = [module for module in model.enc_embedding.modules() if isinstance(module, nn.Conv1d)]
    convolution.weight.data[:] = torch.tensor([100., 10., 1.])
    seen, read = record(model.enc_embedding, []), record(model.encoder, [], inputs=True)
    with torch.no_grad():
        run(model, torch.tensor([1., 2., 3., 4.]).view(1, 4, 1))
    torch.testing.assert_close(seen[0], torch.tensor([1., 12., 123., 234.]).view(1, 4, 1).expand(1, 4, 16))
    assert read[0][0] is seen[0]


@pytest.mark.parametrize("task", ["long_term_forecast", "imputation"])
def test_etsformer_reads_no_calendar(task):
    # Paper, 4.1.1: the inputs "do not rely on any other manually designed dynamic time-dependent covariates"
    model = build("ETSformer", task)
    x, x_mark, y_mark = windows(model)
    with torch.no_grad():
        plain = run(model, x)
        torch.testing.assert_close(run(model, x, x_mark, y_mark), plain, rtol=0, atol=0)


def test_etsformer_drops_values_of_its_embedding():
    # Paper, C.3: dropout "on the outputs of the Input Embedding", here of two series, each with a kernel of its own
    embedding, x = build("ETSformer", enc_in=2, dropout=0.5).enc_embedding, torch.randn(3, 6, 2)
    kernel, = embedding.parameters()  # [out, series, lag 2 to 0]
    expected = torch.zeros(3, 6, 16)
    for step in range(6):
        for lag in range(min(step, 2) + 1):
            expected[:, step] += x[:, step - lag] @ kernel[:, :, 2 - lag].T
    torch.testing.assert_close(embedding(x), expected)
    out = embedding.train()(x)
    kept = out != 0
    assert 0.3 < kept.float().mean() < 0.7
    torch.testing.assert_close(out, kept * 2 * expected)


# ---- FEDformer: MAZiqing/FEDformer c0f6b97 ----

@pytest.mark.parametrize("task", TASKS)
def test_fedformer_embeds_no_positions(task):
    # models/FEDformer.py: DataEmbedding_wo_pos, "we can discard the position embedding of transformers"
    model = build("FEDformer", task)
    seen = record(model.dec_embedding, record(model.enc_embedding, []))
    x, x_mark, y_mark = (torch.zeros_like(tensor) for tensor in windows(model))
    with torch.no_grad():
        run(model, x, x_mark, y_mark)
    assert len(seen) == (2 if "forecast" in task else 1)
    assert not any(embedded.any() for embedded in seen)


@pytest.mark.parametrize("embed", ["timeF", "fixed"])
def test_fedformer_embeds_the_calendar(embed):
    model = build("FEDformer", embed=embed)
    seen = record(model.dec_embedding, record(model.enc_embedding, []))
    x, *marks = windows(model)
    marks = marks if embed == "timeF" else [(10 * mark.abs()).long() for mark in marks]
    with torch.no_grad():
        forecast(model, 0 * x, *marks)
        for embedding, embedded, mark in zip((model.enc_embedding, model.dec_embedding), sorted(seen, key=lambda out: -out.shape[1]), marks):
            calendar = embedding.temporal_embedding
            expected = mark @ calendar.embed.weight.T if embed == "timeF" else sum(
                getattr(calendar, f"{unit}_embed")(mark[..., i]) for i, unit in enumerate(["month", "day", "weekday", "hour"]))
            torch.testing.assert_close(embedded, expected)
            assert expected.any()


def cross_attention(wavelets, steps, **options):
    """The layer, and the authors' axes: from its input to batch, heads, channels, steps."""
    np.random.seed(0)
    options = dict(seq_len_q=steps, seq_len_kv=24, modes=6, **options)
    layer = FourierCrossAttentionW(8, 8, **options) if wavelets else FourierCrossAttention(8, 8, num_heads=2, **options)
    if not wavelets:
        layer.weights1.data, layer.weights2.data = torch.randn(2, *layer.weights1.shape)
    return layer, (0, 3, 2, 1) if wavelets else (0, 2, 3, 1)


@pytest.mark.parametrize("activation", ["tanh", "softmax"])
@pytest.mark.parametrize("scale, steps", [(1, 20), (100, 20), (0.1, 11)])
@pytest.mark.parametrize("wavelets", [False, True])
def test_fedformer_cross_attention_scores_with_the_complex_tanh(wavelets, scale, steps, activation):
    # layers/FourierCorrelation.py and MultiWaveletCorrelation.py: xqk_ft.tanh() of the complex scores, as numpy's
    torch.manual_seed(0)
    layer, order = cross_attention(wavelets, steps, activation=activation)
    q, k, v = (scale * torch.randn(3, length, 2, 4).double() for length in (steps, 24, 24))
    with torch.no_grad():
        out = layer.double()(q, k, v, None)[0].numpy()
    modes_q, modes_kv = (range(min(6, steps // 2)), range(6)) if wavelets else (layer.index_q, layer.index_kv)
    Q, K = np.fft.rfft(q.numpy().transpose(order))[..., modes_q], np.fft.rfft(k.numpy().transpose(order))[..., modes_kv]
    scores = np.einsum("bhex,bhey->bhxy", Q, K)
    scores = np.tanh(scores) if activation == "tanh" else torch.tensor(abs(scores)).softmax(-1).numpy()
    values = np.einsum("bhxy,bhey->bhex", scores, K)  # the authors weigh the keys; the paper's equation 7 has the values here
    if not wavelets:
        values = np.einsum("bhex,heox->bhox", values, torch.complex(layer.weights1, layer.weights2).detach().numpy())
    spectrum = np.zeros((*values.shape[:3], steps // 2 + 1), complex)
    spectrum[..., modes_q] = values
    expected = np.fft.irfft(spectrum / 64, n=steps)
    np.testing.assert_allclose(out.transpose(order) if wavelets else out, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("wavelets", [False, True])
def test_fedformer_cross_attention_trains_through_its_scores(wavelets):
    torch.manual_seed(0)
    layer, _ = cross_attention(wavelets, 6)
    q, k = (0.2 * torch.randn(1, length, 2, 4, dtype=torch.float64) for length in (6, 24))
    layer.double()
    assert torch.autograd.gradcheck(lambda q, k: 64 * layer(q, k, k, None)[0], (q.requires_grad_(), k.requires_grad_()))


@pytest.mark.parametrize("version", ["fourier", "Wavelets"])
def test_fedformer_uses_the_tanh_in_every_cross_attention(version):  # run.py --cross_activation of the authors: tanh
    model = FEDformer.Model(default_args(model="FEDformer", **{**SMALL, "d_layers": 2}), version=version)
    layers = [layer for layer in model.modules() if isinstance(layer, (FourierCrossAttention, FourierCrossAttentionW))]
    assert layers and {layer.activation for layer in layers} == {"tanh"}


@pytest.mark.parametrize("half_inputs", [False, True])
@pytest.mark.parametrize("wavelets", [False, True])
def test_fedformer_scores_in_full_precision_under_mixed_precision(wavelets, half_inputs):
    # By hand: frequencies 0 and 1 of four steps. The score 0.02453613 * 64j = 1.5703125j has the tanh j tan(1.5703125) = 2066.9j,
    # and times the key's 64j that is 132279, more than 16 bits hold (65504). The authors' products of complex numbers stay in 32.
    q, k = torch.zeros(2, 1, 4, 1, 2)
    q[0, 0, 0, 0], k[0, 1, 0, 0] = 0.0245361328125, -64
    options = dict(seq_len_q=4, seq_len_kv=4, modes=2, mode_select_method="low")
    if wavelets:
        layer = FourierCrossAttentionW(2, 1, **options)
        q, k = q.transpose(2, 3), k.transpose(2, 3)
    else:
        layer = FourierCrossAttention(2, 2, num_heads=1, **options)
        layer.weights1.data[:], layer.weights2.data[:] = torch.eye(2)[None, :, :, None], 0
    # a small loss, for the slope at such a score is itself beyond 16 bits; weighted, for MKL's inverse FFT takes no gradient of a bare sum
    slope = lambda out, q: torch.autograd.grad((1e-6 * out * torch.arange(1., 9).view(out.shape)).sum(), q)[0]
    plain = layer(q.requires_grad_(), k, k, None)[0]
    expected = slope(plain, q)
    assert 1e4 < plain.abs().max() < 65504 and expected.any()
    if half_inputs:  # as the projections before it leave them
        q, k = q.detach().half().requires_grad_(), k.half()
    for autocast in (True, False):  # stands in for CUDA's, which unlike this one leaves a Fourier transform in 16 bits
        with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
            out = layer(q, k, k, None)[0]
        torch.testing.assert_close(out, plain, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(slope(out, q).float(), expected, rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("version", ["fourier", "Wavelets"])
def test_fedformer_trains_in_mixed_precision(version):
    torch.manual_seed(0)
    np.random.seed(0)
    model = FEDformer.Model(default_args(model="FEDformer", dropout=0., **SMALL, dec_in=3, c_out=3), version=version)
    x, decoder_input = torch.randn(2, 24, 3), torch.zeros(2, 20, 3)
    with torch.autocast("cpu", dtype=torch.float16):  # stands in for CUDA's
        out = model(x, None, decoder_input, None)
    out.float().pow(2).sum().backward()
    assert all(weight.grad.isfinite().all() for weight in model.parameters() if weight.grad is not None)
    torch.testing.assert_close(out.float(), model(x, None, decoder_input, None), rtol=0, atol=0.05)


# ---- TemporalFusionTransformer: google-research/tft, libs/tft_model.py ----

@pytest.fixture
def tft(monkeypatch):
    """Two static and three observed series; the benchmark tables have no static ones."""
    monkeypatch.setitem(TemporalFusionTransformer.datatype_dict, "mixed", TemporalFusionTransformer.TypePos([3, 0], [4, 1, 2]))
    return build("TemporalFusionTransformer", data="mixed", enc_in=5, dropout=0.25)


@pytest.mark.parametrize("data", ["mixed", "ETTh1"])
def test_tft_embeds_every_value_by_its_own_linear_map(tft, data):
    # get_tft_embeddings: a Dense(hidden_layer_size), bias included, for each variable; static ones from the first step; no
    # dropout (paper, 4.2)
    model, positions = (tft, ([3, 0], [4, 1, 2])) if data == "mixed" else (build("TemporalFusionTransformer", enc_in=7), ([], range(7)))
    x, x_mark, y_mark = windows(model)
    embedded = model.embedding.train()
    maps = [[(torch.randn(16), torch.randn(16)) for _ in columns] for columns in positions]
    for layers, given in zip((embedded.static_embedding or [], embedded.observed_embedding), maps):
        for layer, (slope, offset) in zip(layers, given):
            layer.weight.data[:, 0], layer.bias.data[:] = slope, offset
    static, observed, _ = embedded(x, x_mark, None, y_mark)
    assert (static is None) == (data == "ETTh1")
    for i, (slope, offset) in enumerate(maps[0]):
        torch.testing.assert_close(static[:, i], x[:, 0, positions[0][i], None] * slope + offset)
    for i, (slope, offset) in enumerate(maps[1]):
        torch.testing.assert_close(observed[:, :, i], x[:, :, positions[1][i], None] * slope + offset)


def test_tft_drops_before_every_gate_of_its_residual_networks(tft):
    # gated_residual_network, dropout_rate=self.dropout_rate, for the static, past and known future inputs, each jointly and
    # one by one, and for the static contexts (static_combine_and_mask, lstm_combine_and_mask); paper, 4.1: "dropout is applied
    # before the gating layer", to eta_1, the output of the second linear map.
    networks = {name: module for name, module in tft.named_modules() if isinstance(module, TemporalFusionTransformer.GRN)}
    before, gated = {}, {}
    for name, network in networks.items():
        network.lin_i.register_forward_hook(lambda *given, name=name: before.update({name: given[2]}))
        network.gate.register_forward_pre_hook(lambda _, given, name=name: gated.update({name: given[0]}))
    inputs = windows(tft)
    forecast(tft.train(), *inputs)
    # jointly: 3; one by one: 2 static, 3 + 4 past, 4 future; 4 static contexts; 2 in the decoder
    assert len(networks) == 3 + 2 + 7 + 4 + 4 + 2 and set(before) == set(gated) == set(networks)
    for name in networks:
        kept = gated[name] != 0
        assert 0 < kept.float().mean() < 1, name
        torch.testing.assert_close(gated[name], kept * before[name] / 0.75)
    forecast(tft.eval(), *inputs)
    assert all(torch.equal(gated[name], before[name]) for name in networks)
