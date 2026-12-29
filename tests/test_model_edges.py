"""Sizes and types at the edge of what a model takes: each test states a requirement from outside the code."""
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


@pytest.mark.parametrize("queries, keys", [(6, 3), (3, 6), (6, 6), (5, 1)])
def test_prob_attention_returns_the_weights_of_its_output(queries, keys):
    # an attention matrix has a row per query and a column per key, each row sums to 1, and matrix x values is the output
    torch.manual_seed(0)
    q, k, v = torch.randn(2, queries, 2, 4), torch.randn(2, keys, 2, 4), torch.randn(2, keys, 2, 4)
    for factor in (1, 8):  # some queries, every query
        out, weights = ProbAttention(mask_flag=False, factor=factor, output_attention=True).eval()(q, k, v, None)
        assert weights.shape == (2, 2, queries, keys)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, queries))
        torch.testing.assert_close(torch.einsum("bhqk,bkhd->bqhd", weights, v), out)


# --- MultiPatchFormer: --pred_len is any number of steps

@pytest.mark.parametrize("pred_len", [1, 2, 7, 8, 9, 10, 12, 15, 20, 24, 30, 36, 49, 96, 100])
def test_multipatchformer_forecasts_any_horizon(pred_len):
    model = build_model("MultiPatchFormer", seq_len=96, pred_len=pred_len, **SMALL).eval()
    with torch.no_grad():
        out = forecast(model, torch.randn(2, 96, 3))
    assert out.shape == (2, pred_len, 3) and out.isfinite().all()


# --- double precision: model.double() is any PyTorch module's

def computes_in_double(function, x):
    """A step of 1e-8 moves the output in proportion to one of 1e-6; a single-precision part would drown it in rounding."""
    direction, start = torch.randn_like(x), function(x)
    slopes = [(function(x + step * direction) - start) / step for step in (1e-6, 1e-8)]
    torch.testing.assert_close(slopes[1], slopes[0], atol=1e-2 * slopes[0].abs().max().item(), rtol=0)


@pytest.mark.parametrize("name", [name for name in RUNNABLE if "long_term_forecast" in offered(name)])
def test_a_model_forecasts_in_double_precision(name):
    torch.manual_seed(0)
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
    x = torch.randn(2, 32, 2, 4)
    for layer in (MultiWaveletTransform(ich=8, k=2, c=4, L=1), MultiWaveletCross(8, 8, 32, 32, modes=8, c=4, k=2, ich=8)):
        with torch.no_grad():
            single = layer.eval()(x, x, x, None)[0]
            double = layer.double()(x.double(), x.double(), x.double(), None)[0]
            computes_in_double(lambda y: layer(y, y, y, None)[0], x.double())
        assert double.dtype == torch.float64
        torch.testing.assert_close(double.float(), single, atol=1e-4, rtol=1e-3)


# --- TemporalFusionTransformer

def test_temporal_fusion_transformer_says_that_it_needs_time_features():
    # its decoder reads the known future, and the time features are all it knows of it
    model = build_model("TemporalFusionTransformer", seq_len=96, pred_len=24, d_model=16, n_heads=2).eval()
    x, x_mark, y_mark = torch.randn(2, 96, 7), torch.zeros(2, 96, 4), torch.zeros(2, 72, 4)
    for marks in ((), (x_mark, None), (None, y_mark)):
        with pytest.raises(ValueError, match="time features.*x_mark.*y_mark"):
            forecast(model, x, *marks)
    assert forecast(model, x, x_mark, y_mark).shape == (2, 24, 7)


# --- classification: the experiment takes the number of channels from the data

CHANNELS = {"EthanolConcentration": 3, "FaceDetection": 144, "Handwriting": 3, "Heartbeat": 61, "JapaneseVowels": 12,
            "PEMS-SF": 963, "SelfRegulationSCP1": 6, "SelfRegulationSCP2": 7, "SpokenArabicDigits": 13,
            "UWaveGestureLibrary": 3}  # the UEA archive


def classify(tmp_path, name, words, channels):
    """The logits of the model the experiment builds for these arguments, on random series of so many channels."""
    rows = [(torch.randn(channels, 48).numpy(), "ab"[i % 2]) for i in range(4)]
    for split in ("TRAIN", "TEST"):
        write_ts(tmp_path, name, split, rows)  # the loader reads <--model_id>_TRAIN.ts
    args = build_parser().parse_args([*words, "--root_path", str(tmp_path), "--no_use_gpu"])
    experiment = Exp_Classification(args)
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
    # the one mismatch that ran: a single channel spreads over --c_out, 7 by default. Such checkpoints must load
    model = build_model("MICN", task_name="classification", seq_len=48, pred_len=0, enc_in=1, c_out=7, d_model=16, num_class=2)
    assert model.projection.in_features == 7 * 48
