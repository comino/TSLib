"""Bug hunt, models Autoformer to MultiPatchFormer: each test states a requirement from outside the code."""
import math

import numpy as np
import pytest
import torch

from tslib import build_model, forecast
from tests.known import known_deviation

SMALL = dict(seq_len=96, label_len=48, pred_len=24, enc_in=3, dec_in=3, c_out=3, d_model=32, d_ff=32, n_heads=2)
IMPUTATION = {**SMALL, "task_name": "imputation", "label_len": 0, "pred_len": 0}


def test_informer_short_term_forecast_shifts_with_the_window():
    # Informer.short_forecast normalises each window by its mean and std and de-normalises the output (as the
    # Non-stationary Transformer does): a window scaled and moved must scale and move the forecast alike.
    torch.manual_seed(0)
    model = build_model("Informer", task_name="short_term_forecast", seq_len=24, label_len=12, pred_len=12,
                        enc_in=1, dec_in=1, c_out=1, d_model=32, d_ff=32, n_heads=2).eval()
    x = torch.randn(4, 24, 1)

    def run(window, decoder_window):  # exp_short_term_forecasting: model(batch_x, None, dec_inp, None)
        decoder_input = torch.cat([decoder_window[:, -12:], torch.zeros(4, 12, 1)], dim=1)
        torch.manual_seed(1)  # ProbSparse attention samples its keys at random
        with torch.no_grad():
            return model(window, None, decoder_input, None)

    torch.testing.assert_close(run(3 * x + 100.0, 3 * x + 100.0), 3 * run(x, x) + 100.0, atol=1e-2, rtol=0)


def test_informer_mixes_only_its_decoder_self_attention():
    # Informer2020 models/model.py: decoder self-attention mix=mix (on by default), cross attention and encoder mix=False
    model = build_model("Informer", **SMALL)
    decoder_layer = model.decoder.layers[0]
    assert (decoder_layer.self_attention.mix, decoder_layer.cross_attention.mix) == (True, False)
    assert not model.encoder.attn_layers[0].attention.mix


def level_smoothing(growth_reaches_it):
    """The level as ETSformer computes it and as the paper's equation does: E_t = a (x_t - s_t) + (1 - a) (E_{t-1} + b_{t-1}),
    with v0 before the first step; without growth, b = 0."""
    from tslib.layers.ETSformer_EncDec import ExponentialSmoothing
    torch.manual_seed(0)
    smoothing = ExponentialSmoothing(1, 2, dropout=0.0, aux=True).eval()  # as LevelLayer builds it: one head per channel
    deseasoned, growth = torch.randn(1, 6, 2, 1), torch.randn(1, 6, 2, 1) * growth_reaches_it
    keep, level, levels = smoothing.weight, smoothing.v0[0, 0], []  # keep: 1 - a, per head
    for t in range(6):
        level = (1 - keep) * deseasoned[0, t] + keep * (level + growth[0, t])
        levels.append(level)
    return smoothing(deseasoned, aux_values=growth if growth_reaches_it else None), torch.stack(levels)[None]


def test_etsformer_level_smooths_the_series_over_time():
    torch.testing.assert_close(*level_smoothing(growth_reaches_it=False), atol=1e-5, rtol=0)


@known_deviation("ETSformer level does not accumulate the growth, as in the authors' code")
def test_etsformer_level_smooths_the_growth_over_time():
    torch.testing.assert_close(*level_smoothing(growth_reaches_it=True), atol=1e-5, rtol=0)


def test_frets_channel_independence_0_lets_channels_see_each_other():
    # run.py --channel_independence: "0: channel dependence 1: channel independence for FreTS model"
    # (0 switches on the paper's frequency channel learner).
    torch.manual_seed(0)
    model = build_model("FreTS", **SMALL, channel_independence=0).eval()
    x = 5 * torch.randn(2, 96, 3)
    other = x.clone()
    other[:, :, 1:] = 5 * torch.randn(2, 96, 2)
    with torch.no_grad():
        moved = (forecast(model, other) - forecast(model, x))[:, :, 0].abs().max().item()
    assert moved > 1e-5, "the forecast of channel 0 ignores channels 1 and 2"


@known_deviation("FreTS frequency MLP uses only the diagonal of its weight, as in the authors' code")
def test_frets_frequency_mlp_multiplies_by_the_weight_matrix():
    # FreTS paper, frequency-domain MLP: Y = ReLU(X W + B) with a complex d x d weight matrix W = r + j i.
    model = build_model("FreTS", **SMALL).eval()
    d = model.embed_size
    x = torch.zeros(1, 1, 2, d, dtype=torch.cfloat)
    x[..., 0] = 1.0  # only feature 0 is set
    weight = torch.zeros(d, d)
    weight[0, 1] = weight[1, 0] = 1.0  # W connects features 0 and 1
    with torch.no_grad():
        y = model.FreMLP(1, 1, 2, x, weight, torch.zeros(d, d), torch.zeros(d), torch.zeros(d))
    assert y.real[0, 0, 0, 1].item() == pytest.approx(1.0, abs=0.02)  # 1, less the model's sparsity threshold of 0.01


@pytest.mark.parametrize("name", ["iTransformer", "FISformer", "FiLM", "MSGNet", "TiDE", "TimeFilter"])
def test_imputation_shifts_with_the_observed_values(name):
    # These models normalise each window by its mean and std and de-normalise the output. A masked step has no value
    # (exp_imputation fills it with 0 and passes the mask), so moving the observed values by a constant must move the
    # imputation by it; TimesNet and PatchTST take mean and std over the observed steps and pass this test.
    torch.manual_seed(0)
    model = build_model(name, **IMPUTATION).eval()
    x = torch.randn(2, 96, 3)
    mask, marks = (torch.rand(2, 96, 3) > 0.25).float(), torch.zeros(2, 96, 4)  # 1: observed

    def impute(series):
        with torch.no_grad():
            return model(series.masked_fill(mask == 0, 0), marks, None, None, mask)

    torch.testing.assert_close(impute(x + 10.0), impute(x) + 10.0, atol=1e-2, rtol=0)


@pytest.mark.parametrize("name", ["iTransformer", "FISformer", "FiLM", "MSGNet", "TiDE", "TimeFilter"])
def test_imputation_without_a_mask_takes_every_step_as_observed(name):
    # forward(..., mask=None) is the signature's default: nothing is masked, so the result is that of a mask of ones.
    torch.manual_seed(0)
    model = build_model(name, **IMPUTATION).eval()
    x, marks = torch.randn(2, 96, 3), torch.zeros(2, 96, 4)
    with torch.no_grad():
        torch.testing.assert_close(model(x, marks, None, None), model(x, marks, None, None, torch.ones(2, 96, 3)))


def test_fedformer_state_dict_carries_the_selected_frequency_modes():
    # A loaded checkpoint must forecast as the saved model did; FEDformer's randomly selected modes are part of the model.
    np.random.seed(0)
    saved = build_model("FEDformer", **SMALL).eval()
    np.random.seed(1)
    loaded = build_model("FEDformer", **SMALL).eval()
    loaded.load_state_dict(saved.state_dict())
    torch.manual_seed(0)
    x = torch.randn(2, 96, 3)
    with torch.no_grad():
        torch.testing.assert_close(forecast(loaded, x), forecast(saved, x), atol=1e-5, rtol=0)


@known_deviation("LMSAutoTSF low-pass filter passes all negative frequencies, as in the authors' code")
def test_lmsautotsf_low_pass_filter_damps_the_fastest_oscillation():
    # A low-pass filter damps what lies above its cutoff. LMS-AutoTSF: mask = sigmoid(-(f - cutoff) * steepness), f the frequency.
    from tslib.models.LMSAutoTSF import Model
    n, cutoff, steepness = 96, torch.tensor([0.2]), torch.tensor([10.0])  # the model's initial values
    fastest = torch.tensor([1.0, -1.0]).repeat(n // 2).reshape(1, n, 1)  # period 2: frequency 0.5
    low = torch.fft.ifft(Model.low_pass_filter(None, torch.fft.fft(fastest, dim=1), n, cutoff, steepness), dim=1).real
    gain = (low.norm() / fastest.norm()).item()
    assert gain == pytest.approx(1 / (1 + math.exp((0.5 - 0.2) * 10)), abs=1e-3)


def test_lightts_samples_the_window_in_pieces_and_at_intervals():
    # LightTS paper, equations 1 and 2: the columns are consecutive pieces of C steps, or C steps that lie T / C apart
    model, seen = build_model("LightTS", seq_len=6, pred_len=2, enc_in=1, d_model=16).eval(), []  # C = 2
    for layer in (model.layer_1, model.layer_2):
        layer.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0][0].tolist()))
    forecast(model, torch.arange(1., 7.).reshape(1, 6, 1))
    assert seen == [[[1, 3, 5], [2, 4, 6]], [[1, 2, 3], [4, 5, 6]]]


def test_mamba_simple_decays_the_state_and_not_the_input():
    # state-spaces/mamba, selective_scan_ref: x = deltaA * x + deltaB_u, y = C x; an impulse of 2 and deltaA = 1/2 give 2, 1, 1/2
    from tslib.models.MambaSimple import MambaBlock
    impulse, ones = torch.tensor([2., 0., 0.]).reshape(1, 3, 1), torch.ones(1, 3, 1)
    out = MambaBlock.selective_scan(None, impulse, ones, torch.tensor([[-math.log(2)]]), ones, ones, torch.zeros(1))
    torch.testing.assert_close(out.flatten(), torch.tensor([2., 1., 0.5]))
