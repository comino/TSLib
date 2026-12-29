"""Pyraformer, ETSformer, FEDformer and TemporalFusionTransformer compute what their papers and authors' code state."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tslib import build_model, forecast
from tslib.layers.FourierCorrelation import FourierCrossAttention
from tslib.layers.MultiWaveletCorrelation import FourierCrossAttentionW
from tslib.layers.Pyraformer_EncDec import EncoderLayer, get_mask
from tslib.models import TemporalFusionTransformer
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

def authors_attention(layer, x, mask, norm, normalize_before=False):
    """pyraformer/SubLayers.py, MultiHeadAttention.forward in eval mode; its normalize_before norms the queries alone."""
    attention, queries = layer.slf_attn, norm(x) if normalize_before else x
    q = attention.query_projection(queries).unflatten(-1, (2, -1)).transpose(1, 2)
    k, v = (project(x).unflatten(-1, (2, -1)).transpose(1, 2) for project in (attention.key_projection, attention.value_projection))
    weights = (q @ k.transpose(2, 3) / q.shape[-1] ** 0.5).masked_fill(mask, float("-inf")).softmax(-1)
    out = attention.out_projection((weights @ v).transpose(1, 2).flatten(2)) + x
    return out if normalize_before else norm(out)


def new_norm(x):
    return F.layer_norm(x, x.shape[-1:], eps=1e-6)  # as the authors' LayerNorm before any training


@pytest.mark.parametrize("normalize_before", [False, True])
def test_pyraformer_attention_has_its_residual_and_norm(normalize_before):
    torch.manual_seed(0)
    layer = EncoderLayer(8, 8, 2, dropout=0.1, normalize_before=normalize_before).eval()
    x, mask = torch.randn(3, 6, 8), torch.ones(6, 6).triu(2).bool()
    expected = layer.pos_ffn(authors_attention(layer, x, mask, new_norm, normalize_before))
    torch.testing.assert_close(layer(x, mask.repeat(3, 1, 1)), expected)
    assert [norm.eps for norm in layer.modules() if isinstance(norm, nn.LayerNorm)] == [1e-6, 1e-6]  # one each, both trained


def test_pyraformer_drops_the_output_of_its_attention():
    # SubLayers.py: output = self.dropout(self.fc(output)); output += residual. With dropout 1 only the residuals are left.
    torch.manual_seed(0)
    layer, x = EncoderLayer(8, 8, 2, dropout=1.0, normalize_before=False).train(), torch.randn(3, 6, 8)
    torch.testing.assert_close(layer(x, torch.zeros(3, 6, 6).bool()), new_norm(new_norm(x)))


@pytest.mark.parametrize("task", TASKS)
def test_pyraformer_reads_the_window_past_a_silent_attention(task):
    model = build("Pyraformer", task)
    for layer in model.encoder.layers:
        nn.init.zeros_(layer.slf_attn.out_projection.weight), nn.init.zeros_(layer.slf_attn.out_projection.bias)
    x = torch.randn(1, 24, 3)
    with torch.no_grad():
        assert (run(model, x) - run(model, x.flip(1))).abs().max() > 1e-3


@pytest.mark.parametrize("label_len", [0, 12])
@pytest.mark.parametrize("seq_len", [24, 27])
def test_pyraformer_forecasts_as_the_authors(seq_len, label_len):
    # long_range_main.py, train_epoch: a zero step with the first future time features goes behind the window.
    # pyraformer/Pyraformer_LR.py: the forecast is read from that step and the last node of every coarser scale.
    model = build("Pyraformer", seq_len=seq_len, label_len=label_len, e_layers=2)
    x, x_mark, y_mark = windows(model)
    encoder, windowed = model.encoder, torch.cat([x, torch.zeros(2, 1, 3)], 1)
    mask, sizes = get_mask(seq_len + 1, [4, 4], 5)
    with torch.no_grad():
        nodes = encoder.conv_layers(encoder.enc_embedding(windowed, torch.cat([x_mark, y_mark[:, label_len:label_len + 1]], 1)))
        for layer in encoder.layers:
            nodes = layer.pos_ffn(authors_attention(layer, nodes, mask, new_norm))
        last = nodes[:, np.cumsum(sizes) - 1].flatten(1)
        torch.testing.assert_close(forecast(model, x, x_mark, y_mark), model.projection(last).view(2, 8, 3))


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


def test_pyraformer_says_that_it_needs_the_future_time_features():
    model = build("Pyraformer")
    x, x_mark, _ = windows(model)
    with pytest.raises(ValueError, match="time features.*horizon.*y_mark"):
        forecast(model, x, x_mark)


# ---- ETSformer: salesforce/ETSformer 082555c ----

@pytest.mark.parametrize("task", TASKS)
def test_etsformer_embeds_a_step_from_itself_and_the_two_before(task):
    # models/etsformer/modules.py, ETSEmbedding: a convolution of width 3 behind two zeros, nothing else (paper, 4.1.1).
    # By hand: with the weights 100, 10, 1 the third of 1, 2, 3, 4 becomes 100 * 1 + 10 * 2 + 3.
    model = build("ETSformer", task, seq_len=4, label_len=0, pred_len=2 if "forecast" in task else 0, enc_in=1, top_k=1)
    convolution, = [module for module in model.enc_embedding.modules() if isinstance(module, nn.Conv1d)]
    convolution.weight.data[:] = torch.tensor([100., 10., 1.])
    seen = record(model.enc_embedding, [])
    with torch.no_grad():
        run(model, torch.tensor([1., 2., 3., 4.]).view(1, 4, 1))
    torch.testing.assert_close(seen[0], torch.tensor([1., 12., 123., 234.]).view(1, 4, 1).expand(1, 4, 16))


@pytest.mark.parametrize("task", ["long_term_forecast", "imputation"])
def test_etsformer_reads_no_calendar(task):
    # Paper, 4.1.1: the inputs "do not rely on any other manually designed dynamic time-dependent covariates"
    model = build("ETSformer", task)
    x, x_mark, y_mark = windows(model)
    with torch.no_grad():
        plain = run(model, x)
        torch.testing.assert_close(run(model, x, x_mark, y_mark), plain, rtol=0, atol=0)


def test_etsformer_drops_its_embedding():  # paper, C.3: dropout "on the outputs of the Input Embedding"
    model = build("ETSformer", dropout=1.0)
    seen = record(model.enc_embedding, [])
    forecast(model.train(), torch.randn(2, 24, 3))
    assert not seen[0].any()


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


@pytest.mark.parametrize("activation", ["tanh", "softmax"])
@pytest.mark.parametrize("scale", [1, 100])
@pytest.mark.parametrize("wavelets", [False, True])
def test_fedformer_cross_attention_scores_with_the_complex_tanh(wavelets, scale, activation):
    # layers/FourierCorrelation.py and MultiWaveletCorrelation.py: xqk_ft.tanh() of the complex scores, as numpy's
    torch.manual_seed(0)
    np.random.seed(0)
    options = dict(seq_len_q=20, seq_len_kv=24, modes=6, activation=activation)
    layer = FourierCrossAttentionW(8, 8, **options) if wavelets else FourierCrossAttention(8, 8, num_heads=2, **options)
    q, k = scale * torch.randn(3, 20, 2, 4).double(), scale * torch.randn(3, 24, 2, 4).double()
    with torch.no_grad():
        out = layer.double()(q, k, k, None)[0].numpy()
    order = (0, 3, 2, 1) if wavelets else (0, 2, 3, 1)  # both to batch, heads, channels, steps
    modes_q, modes_kv = (range(6), range(6)) if wavelets else (layer.index_q, layer.index_kv)
    Q, K = np.fft.rfft(q.numpy().transpose(order))[..., modes_q], np.fft.rfft(k.numpy().transpose(order))[..., modes_kv]
    scores = np.einsum("bhex,bhey->bhxy", Q, K)
    scores = np.tanh(scores) if activation == "tanh" else torch.tensor(abs(scores)).softmax(-1).numpy()
    values = np.einsum("bhxy,bhey->bhex", scores, K)
    if not wavelets:
        values = np.einsum("bhex,heox->bhox", values, torch.complex(layer.weights1, layer.weights2).detach().numpy())
    spectrum = np.zeros((*values.shape[:3], 11), complex)
    spectrum[..., modes_q] = values
    expected = np.fft.irfft(spectrum / 64, n=20)
    np.testing.assert_allclose(out.transpose(order) if wavelets else out, expected, rtol=1e-9, atol=1e-12)


# ---- TemporalFusionTransformer: google-research/tft, libs/tft_model.py ----

@pytest.fixture
def tft(monkeypatch):
    """Two static and three observed series; the benchmark tables have no static ones."""
    monkeypatch.setitem(TemporalFusionTransformer.datatype_dict, "mixed", TemporalFusionTransformer.TypePos([3, 0], [4, 1, 2]))
    return build("TemporalFusionTransformer", data="mixed", enc_in=5, dropout=0.5)


def test_tft_embeds_every_value_by_one_linear_map(tft):
    # get_tft_embeddings: Dense(hidden_layer_size) on each value, static ones from the first step; no dropout (paper, 4.2)
    x, x_mark, y_mark = windows(tft)
    embed = lambda series: tft.train().embedding(series, x_mark, None, y_mark)[:2]
    one, zero = embed(torch.ones_like(x)), embed(torch.zeros_like(x))
    given = x[:, 0, [3, 0], None], x[:, :, [4, 1, 2], None]
    for embedded, values, a, b in zip(embed(x), given, one, zero):
        assert embedded.shape == (*values.shape[:-1], 16)
        torch.testing.assert_close(embedded, b + values * (a - b))
        assert not torch.allclose(a, b)
    assert torch.equal(zero[1], zero[1][:1, :1].expand_as(zero[1]))  # the same at every step


def test_tft_variable_selection_gets_the_dropout(tft):
    # get_tft_embeddings' output runs through GRNs with dropout_rate=self.dropout_rate, for static, past and known future
    # inputs and the static contexts (static_combine_and_mask, lstm_combine_and_mask); paper, 4.1
    x, contexts = torch.randn(2, 24, 7, 16), torch.randn(2, 16)
    for selection, inputs in [(tft.history_vsn, x), (tft.future_vsn, x[:, :, :4]), (tft.static_encoder.static_vsn, x[:, 0, :2])]:
        given = (inputs,) if inputs.ndim == 3 else (inputs, contexts)
        assert not torch.equal(selection.train()(*given), selection(*given))
        assert torch.equal(selection.eval()(*given), selection(*given))
    rates = {name: module.p for name, module in tft.named_modules() if isinstance(module, nn.Dropout)}
    assert set(rates.values()) == {0.5}, rates
