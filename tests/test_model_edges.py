"""Sizes and types at the edge of what a model takes: each test states a requirement from outside the code."""
import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_bughunt_data import write_ts
from tests.test_model_options import SCRIPTS, commands
from tests.test_registry import RUNNABLE, offered
from tslib import build_model, forecast
from tslib.cli import build_parser
from tslib.exp.exp_classification import Exp_Classification
from tslib.layers.MultiWaveletCorrelation import MultiWaveletCross, MultiWaveletTransform
from tslib.layers.SelfAttention_Family import ProbAttention
from tslib.models import FiLM
from tslib.utils.timefeatures import time_features

SMALL = dict(enc_in=3, dec_in=3, c_out=3, d_model=16, d_ff=16, n_heads=2)


# --- Informer: the distilling layers halve the window; a short one ends at a single step

@pytest.mark.parametrize("seq_len, e_layers, lengths", [
    (4, 3, [4, 2, 1]), (4, 4, [4, 2, 1, 1]), (8, 4, [8, 4, 2, 1]), (1, 1, [1]), (96, 3, [96, 48, 24]), (7, 2, [7, 4])])
def test_informer_forecasts_when_distilling_leaves_one_step(seq_len, e_layers, lengths):
    model, seen = build_model("Informer", seq_len=seq_len, label_len=seq_len // 2, pred_len=2, e_layers=e_layers, **SMALL), []
    for layer in model.encoder.attn_layers:
        layer.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0].shape[1]))
    out = forecast(model, torch.randn(2, seq_len, 3))  # in training mode: a run fails there first
    assert out.shape == (2, 2, 3) and out.isfinite().all()
    assert seen == lengths


@pytest.mark.parametrize("dtype, rounding", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("queries, keys", [(6, 3), (3, 6), (6, 6), (5, 1)])
def test_prob_attention_returns_the_weights_of_its_output(queries, keys, dtype, rounding):
    # an attention matrix has a row per query and a column per key, each row sums to 1, and matrix x values is the output
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, steps, 2, 4, dtype=dtype) for steps in (queries, keys, keys))
    for factor in (1, 8):  # some queries, every query
        out, weights = ProbAttention(mask_flag=False, factor=factor, output_attention=True).eval()(q, k, v, None)
        assert weights.shape == (2, 2, queries, keys)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, queries, dtype=dtype), atol=rounding, rtol=0)
        torch.testing.assert_close(torch.einsum("bhqk,bkhd->bqhd", weights, v), out, atol=rounding, rtol=0)


# --- MultiPatchFormer: --pred_len is any number of steps

@pytest.mark.parametrize("pred_len", [*range(1, 34), 49, 96, 100])
def test_multipatchformer_forecasts_any_horizon(pred_len):
    model = build_model("MultiPatchFormer", seq_len=96, pred_len=pred_len, **SMALL).eval()
    with torch.no_grad():
        out = forecast(model, torch.randn(2, 96, 3))
    assert out.shape == (2, pred_len, 3) and out.isfinite().all()


def test_each_segment_of_multipatchformer_reads_the_one_before():
    # the paper's decoder: a segment is predicted from the encoding and all earlier segments. Here each head but the first
    # doubles the first step of the segment before it; the window has mean 0 and deviation 1, so nothing else scales
    model = build_model("MultiPatchFormer", seq_len=96, pred_len=11, **SMALL).eval()  # seven segments of 1 step, one of 4
    heads = [getattr(model, f"out_linear_{i}") for i in range(1, 9)]
    x = torch.tensor([1.0, -1.0]).repeat(48)[None, :, None].repeat(2, 1, 3)
    with torch.no_grad():
        for i, head in enumerate(heads):
            head.weight.zero_(), head.bias.zero_()
            if i:
                head.weight[0, 16 + i - 1] = 2  # after the 16 values of the encoding
        for first in (1.0, 3.0):
            heads[0].bias.fill_(first)
            expected = torch.tensor([first * 2 ** i for i in range(8)] + [0.0] * 3)[None, :, None].expand(2, 11, 3)
            torch.testing.assert_close(forecast(model, x), expected, rtol=1e-4, atol=1e-4)


# --- double precision: model.double() is any PyTorch module's

def computes_in_double(function, x):
    """A step of 1e-8 moves the output in proportion to one of 1e-6; a single-precision part would drown it in rounding."""
    direction, start = torch.randn_like(x), function(x)
    slopes = [(function(x + step * direction) - start) / step for step in (1e-6, 1e-8)]
    torch.testing.assert_close(slopes[1], slopes[0], atol=1e-2 * slopes[0].abs().max().item(), rtol=0)


@pytest.mark.parametrize("name", [name for name in RUNNABLE if "long_term_forecast" in offered(name)])
def test_a_model_forecasts_in_double_precision(name):
    torch.manual_seed(0)
    np.random.seed(0)  # FEDformer draws its modes there
    data = dict(enc_in=7, dec_in=7, c_out=7) if name == "TemporalFusionTransformer" else {}  # wired to ETTh1
    model = build_model(name, seq_len=96, pred_len=24, **{**SMALL, **data}).eval()
    args = model.args
    inputs = (torch.randn(2, 96, args.enc_in), torch.rand(2, 96, 4) - 0.5, torch.rand(2, args.label_len + 24, 4) - 0.5)

    def run(*tensors):
        torch.manual_seed(1)  # Informer and Reformer sample
        with torch.no_grad():
            return forecast(model, *tensors)

    single = run(*inputs)
    model.double()
    double = run(*(tensor.double() for tensor in inputs))
    assert double.dtype == torch.float64
    computes_in_double(lambda x: run(x, *(tensor.double() for tensor in inputs[1:])), inputs[0].double())
    if name != "Reformer":  # its hashing draws other numbers in double precision
        torch.testing.assert_close(double.float(), single, atol=1e-3, rtol=1e-3)


def test_the_wavelet_layers_of_fedformer_run_in_double_precision():  # its version "Wavelets", chosen in the constructor only
    torch.manual_seed(0)
    np.random.seed(0)
    x = torch.randn(2, 32, 2, 4)
    for layer in (MultiWaveletTransform(ich=8, k=2, c=4, L=1), MultiWaveletCross(8, 8, 32, 32, modes=8, c=4, k=2, ich=8)):
        with torch.no_grad():
            single = layer.eval()(x, x, x, None)[0]
            double = layer.double()(x.double(), x.double(), x.double(), None)[0]
            computes_in_double(lambda y: layer(y, y, y, None)[0], x.double())
        assert double.dtype == torch.float64
        torch.testing.assert_close(double.float(), single, atol=1e-4, rtol=1e-3)


def test_the_memory_of_film_keeps_a_double():
    # by hand: c1 = x1 = 1, c2 = c1 / 2 + x2; single precision has no 1 + 2^-30
    legt = FiLM.HiPPO_LegT(N=1).double()
    legt.A.fill_(0.5), legt.B.fill_(1.0)
    states = legt(torch.tensor([[[1.0, 1 + 2 ** -30]]], dtype=torch.float64))
    torch.testing.assert_close(states.flatten(), torch.tensor([1.0, 1.5 + 2 ** -30], dtype=torch.float64), atol=1e-13, rtol=0)


@pytest.mark.parametrize("length", [7, 8])
def test_the_spectral_layer_of_film_keeps_length_and_low_frequencies_in_double(length):
    # with weight 1 it is a low pass: numpy's transform without the frequencies from length // 2 on
    layer, x = FiLM.SpectralConv1d(1, 1, seq_len=length).double(), np.random.default_rng(0).normal(size=length)
    layer.weights_real.data.fill_(1.0), layer.weights_imag.data.zero_()
    spectrum = np.fft.rfft(x)
    spectrum[length // 2:] = 0
    out = layer(torch.tensor(x)[None, None, None]).flatten()
    torch.testing.assert_close(out, torch.tensor(np.fft.irfft(spectrum, n=length)), atol=1e-13, rtol=0)


# --- TemporalFusionTransformer

def test_temporal_fusion_transformer_says_that_it_needs_time_features():
    # its decoder reads the known future, and the time features are all it knows of it
    model = build_model("TemporalFusionTransformer", seq_len=96, pred_len=24, d_model=16, n_heads=2).eval()
    x, x_mark, y_mark = torch.randn(2, 96, 7), torch.zeros(2, 96, 4), torch.zeros(2, 72, 4)
    for marks in ((), (x_mark, None), (None, y_mark)):
        with pytest.raises(ValueError, match="time features.*x_mark.*y_mark"):
            forecast(model, x, *marks)
    assert forecast(model, x, x_mark, y_mark).shape == (2, 24, 7)


def test_temporal_fusion_transformer_reads_the_calendar_of_window_and_horizon():
    model, seen = build_model("TemporalFusionTransformer", seq_len=96, pred_len=24, d_model=16, n_heads=2).eval(), []
    model.embedding.known_embedding.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    hours = pd.date_range("2024-01-01", periods=120, freq="h")
    marks = torch.tensor(time_features(hours, freq="h").T, dtype=torch.float32)[None].repeat(2, 1, 1)
    x, y_mark = torch.randn(2, 96, 7), marks[:, 48:]  # the decoder's calendar: 48 known steps, then the horizon
    with torch.no_grad():
        out = forecast(model, x, marks[:, :96], y_mark)
        assert torch.equal(seen[0], marks) and marks[..., 0].std() > 0
        later = y_mark.clone()
        later[:, -24:, 0] += 0.25
        assert not torch.allclose(forecast(model, x, marks[:, :96], later), out)


# --- classification: the experiment takes the number of channels from the data

CHANNELS = {"EthanolConcentration": 3, "FaceDetection": 144, "Handwriting": 3, "Heartbeat": 61, "JapaneseVowels": 12,
            "PEMS-SF": 963, "SelfRegulationSCP1": 6, "SelfRegulationSCP2": 7, "SpokenArabicDigits": 13,
            "UWaveGestureLibrary": 3}  # the UEA archive


def classifier(tmp_path, name, words, channels):
    """The experiment these arguments build, on random series of so many channels."""
    rows = [(torch.randn(channels, 48).numpy(), "ab"[i % 2]) for i in range(4)]
    for split in ("TRAIN", "TEST"):
        write_ts(tmp_path, name, split, rows)  # the loader reads <--model_id>_TRAIN.ts
    args = build_parser().parse_args([*words, "--root_path", str(tmp_path), "--no_use_gpu"])
    args.device = torch.device("cpu")  # run.py sets it
    return Exp_Classification(args)


def classify(*what):
    """The logits of that experiment's model for its test set."""
    experiment = classifier(*what)
    x, _, padding = next(iter(experiment._get_data("TEST")[1]))
    with torch.no_grad():
        return experiment.model.eval()(x.float(), padding.float(), None, None), len(x)


@pytest.mark.parametrize("dataset", CHANNELS)
def test_the_classification_script_of_micn_runs_on_each_of_its_datasets(dataset, tmp_path):
    [words] = [words for words in commands(SCRIPTS / "classification" / "MICN.sh") if dataset in words]
    logits, batch = classify(tmp_path, dataset, words, CHANNELS[dataset])
    assert logits.shape == (batch, 2) and logits.isfinite().all()


@pytest.mark.parametrize("channels", [1, 3, 7])
@pytest.mark.parametrize("name", ["MICN", "TimeFilter"])
def test_a_classifier_follows_the_channels_of_the_data(name, channels, tmp_path):
    words = f"--task_name classification --is_training 1 --model_id Tiny --model {name} --data UEA --d_model 16 --d_ff 16"
    logits, batch = classify(tmp_path, "Tiny", words.split(), channels)
    assert logits.shape == (batch, 2) and logits.isfinite().all()


def test_a_micn_checkpoint_on_one_channel_keeps_its_width():
    # the one mismatch that ran: a single channel spreads over --c_out, 7 by default. A checkpoint has these widths
    model = build_model("MICN", task_name="classification", seq_len=48, pred_len=0, enc_in=1, c_out=7, d_model=16, num_class=2).eval()
    biases = ["dec_embedding.value_embedding.tokenConv.bias", "dec_embedding.temporal_embedding.embed.bias"]
    saved = {name: 0.3 * torch.cos(0.7 * torch.arange(tensor.numel(), dtype=torch.float64) + i).reshape(tensor.shape)
             for i, (name, tensor) in enumerate(item for item in model.named_parameters() if item[0] not in biases)}
    saved |= {name: torch.full((16,), 0.5) for name in biases}  # the same at every step: the decomposition takes them out again
    shapes = {name: tuple(tensor.shape) for name, tensor in saved.items() if "projection" in name}
    assert shapes == {"conv_trans.projection.weight": (7, 16), "conv_trans.projection.bias": (7,),
                      "projection.weight": (2, 7 * 48), "projection.bias": (2,)}
    saved["dec_embedding.position_embedding.pe"] = model.dec_embedding.position_embedding.pe
    model.load_state_dict({**saved, "revision": torch.tensor(1)})
    x = torch.sin(torch.arange(96.0) / 5).reshape(2, 48, 1)
    with torch.no_grad():
        logits = model(x, torch.ones(2, 48), None, None)
    # with the authors' seasonal block (wanghq21/MICN models/local_global.py at 370c69b) on these weights and this input;
    # the feed-forward layer without ReLU, as it was, gives 0.229, -0.715 and 0.073, -0.441
    torch.testing.assert_close(logits, torch.tensor([[0.236632, -0.720513], [0.079344, -0.449556]]), atol=1e-4, rtol=0)
    former = {**saved, "conv_trans.mic.0.norm1.weight": torch.ones(16), "conv_trans.mic.0.norm1.bias": torch.zeros(16)}
    with pytest.raises(RuntimeError, match="before a correction of the model"):
        model.load_state_dict(former)
