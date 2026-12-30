"""Bug hunt, shared layers: each test states a requirement a layer broke or, marked, still breaks."""
import numpy as np
import torch

from tslib.layers.AutoCorrelation import AutoCorrelationLayer
from tslib.layers.Embed import TemporalEmbedding
from tslib.layers.ETSformer_EncDec import LevelLayer
from tslib.layers.FourierCorrelation import FourierBlock
from tslib.layers.Pyraformer_EncDec import Encoder as PyraformerEncoder
from tslib.layers.SelfAttention_Family import AttentionLayer, DSAttention, ProbAttention
from tslib.layers.StandardNorm import masked_standardize
from tslib.layers.Transformer_EncDec import ConvLayer
from tslib import default_args
from tests.known import known_deviation


def test_pyraformer_encoder_uses_the_time_features():
    # run.py --embed timeF (the default) feeds time features in [-0.5, 0.5]; a forecast must depend on them
    torch.manual_seed(0)
    args = default_args(seq_len=16, enc_in=2, d_model=16, d_ff=16, n_heads=2, e_layers=1)
    encoder = PyraformerEncoder(args, window_size=[2, 2], inner_size=3).eval()
    x, marks = torch.randn(1, 16, 2), torch.rand(2, 1, 16, 4) - 0.5
    with torch.no_grad():
        first, second = encoder(x, marks[0]), encoder(x, marks[1])
    assert not torch.equal(first, second), "other time features, same output"


def test_pyraformer_encoder_passes_freq_and_dropout_to_its_embedding():
    # --freq t: five time features, the first is the minute of the hour; --dropout is the model's dropout
    torch.manual_seed(0)
    args = default_args(seq_len=16, enc_in=2, d_model=16, d_ff=16, n_heads=2, e_layers=1, freq='t', dropout=0.3)
    encoder = PyraformerEncoder(args, window_size=[2, 2], inner_size=3).eval()
    x, marks = torch.randn(1, 16, 2), torch.zeros(2, 1, 16, 5)
    marks[1, ..., 0] = 0.4
    with torch.no_grad():
        assert not torch.equal(encoder(x, marks[0]), encoder(x, marks[1])), "another minute of the hour, same output"
    assert encoder.enc_embedding.dropout.p == 0.3


def test_prob_attention_with_every_query_active_is_canonical_attention():
    # Informer paper, eq. 3: the u = c ln L dominant queries get canonical attention; with u >= L that is every query
    torch.manual_seed(0)
    layer = AttentionLayer(ProbAttention(mask_flag=False, factor=8), d_model=8, n_heads=2).eval()
    x = torch.randn(1, 6, 8)
    with torch.no_grad():
        projections = layer.query_projection, layer.key_projection, layer.value_projection
        q, k, v = (projection(x).view(1, 6, 2, 4) for projection in projections)
        weights = torch.softmax(torch.einsum('blhe,bshe->bhls', q, k) / 4 ** 0.5, dim=-1)
        expected = layer.out_projection(torch.einsum('bhls,bshd->blhd', weights, v).reshape(1, 6, 8))
        torch.testing.assert_close(layer(x, x, x, None)[0], expected)


def test_attention_layer_mix_reads_the_heads_as_the_authors_decoder_does():
    # Informer2020 models/attn.py, AttentionLayer: `if self.mix: out = out.transpose(2, 1).contiguous()` before
    # `out.view(B, L, -1)`; the authors run their decoder's self-attention with it (main_informer.py --mix, on by default)
    torch.manual_seed(0)
    layer = AttentionLayer(ProbAttention(mask_flag=False, factor=8), d_model=8, n_heads=2, mix=True).eval()
    x = torch.randn(1, 6, 8)
    with torch.no_grad():
        projections = layer.query_projection, layer.key_projection, layer.value_projection
        q, k, v = (projection(x).view(1, 6, 2, 4) for projection in projections)
        weights = torch.softmax(torch.einsum('blhe,bshe->bhls', q, k) / 4 ** 0.5, dim=-1)
        context = torch.einsum('bhls,bshd->bhld', weights, v)  # [batch, head, time, d], read as [batch, time, -1]
        torch.testing.assert_close(layer(x, x, x, None)[0], layer.out_projection(context.reshape(1, 6, 8)))


@known_deviation("FEDformer Fourier block returns its axes permuted, as the authors' code does")
def test_fourier_block_commutes_with_a_circular_shift():
    # FEDformer paper, FEB-f: FFT, a linear map on the kept modes, inverse FFT: a circular convolution in time
    torch.manual_seed(0)
    block = FourierBlock(8, 8, n_heads=2, seq_len=16, modes=4, mode_select_method='low')
    layer = AutoCorrelationLayer(block, d_model=8, n_heads=2).eval()
    x = torch.randn(1, 16, 8)
    moved = x.roll(3, dims=1)
    with torch.no_grad():
        out, out_moved = layer(x, x, x, None)[0], layer(moved, moved, moved, None)[0]
    torch.testing.assert_close(out_moved, out.roll(3, dims=1), rtol=1e-3, atol=1e-7)


def etsformer_level(growth_weight):
    """LevelLayer's output and the paper's level equation: E_t = a (x_t - S_t) + (1 - a) (E_{t-1} + B_{t-1}), E_0 = v0."""
    torch.manual_seed(0)
    layer = LevelLayer(d_model=1, c_out=1, dropout=0.0).eval()
    level, growth, season = torch.randn(3, 1, 6, 1)
    with torch.no_grad():
        for head, weight in ((layer.growth_pred, growth_weight), (layer.season_pred, 1.0)):
            head.weight.fill_(weight), head.bias.zero_()
        out = layer(level, growth, season)
        keep, e, expected = layer.es.weight.item(), layer.es.v0.item(), []  # keep = 1 - a
        for t in range(6):
            e = (1 - keep) * (level[0, t, 0] - season[0, t, 0]) + keep * (e + growth_weight * growth[0, t, 0])
            expected.append(e)
    return out[0, :, 0], torch.stack(expected)


def test_etsformer_level_without_growth_smooths_the_deseasoned_series():
    torch.testing.assert_close(*etsformer_level(growth_weight=0.0))


@known_deviation("ETSformer level does not accumulate the growth, as in the authors' code")
def test_etsformer_level_accumulates_the_growth():
    torch.testing.assert_close(*etsformer_level(growth_weight=1.0))


def test_fourier_block_state_dict_restores_the_frequency_modes():
    # a checkpoint must reproduce the trained model: README, "a model trained through run.py" used from Python
    def block(seed):
        np.random.seed(seed)  # the modes are drawn from numpy's global generator
        torch.manual_seed(0)
        return FourierBlock(8, 8, n_heads=2, seq_len=32, modes=4, mode_select_method='random').eval()

    trained, reloaded = block(0), block(1)
    reloaded.load_state_dict(trained.state_dict())
    q = torch.randn(1, 32, 2, 4)
    with torch.no_grad():
        torch.testing.assert_close(reloaded(q, None, None, None)[0], trained(q, None, None, None)[0])


def test_distilling_layer_halves_the_sequence():
    # Informer paper, eq. 5: the stride-2 max pooling "down-samples X into its half slice"
    out = ConvLayer(4).eval()(torch.randn(1, 96, 4))
    assert out.shape == (1, 48, 4)


def test_prob_attention_keeps_batch_entries_apart_with_one_head():
    # in eval mode the output for a window must not depend on the other windows of its batch (--n_heads 1)
    torch.manual_seed(0)
    x, attention = torch.randn(3, 32, 1, 8), ProbAttention(mask_flag=False, factor=1).eval()

    def first_window(batch):
        torch.manual_seed(1)  # the same sampled keys in every call
        return attention(batch, batch, batch, None)[0][0]

    torch.testing.assert_close(first_window(x[[0, 1]]), first_window(x[[0, 2]]))


def test_temporal_embedding_uses_the_minute_for_freq_15min():
    # run.py --freq: "you can also use more detailed freq like 15min"; Embed.time_feature_dim: "15min" counts as "t"
    marks = torch.tensor([[[1, 1, 0, 0, 0], [1, 1, 0, 0, 3]]])  # month, day, weekday, hour, minute // 15 (ETTm)
    out = TemporalEmbedding(8, 'fixed', '15min')(marks)
    assert not torch.equal(out[0, 0], out[0, 1]), "00:00 and 00:45 get the same embedding"


def test_masked_standardize_takes_mean_and_deviation_over_the_observed_steps():
    # imputation: a masked step has no value (exp_imputation passes 0 and the mask), so it counts in neither statistic
    x = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [3.0, 0.0], [0.0, 0.0]]])  # the second series has no observed step
    mask = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]])
    out, means, stdev = masked_standardize(x, mask)
    torch.testing.assert_close(means, torch.tensor([[[2.0, 0.0]]]))  # of 1 and 3
    torch.testing.assert_close(stdev[0, 0, 0], torch.tensor(1.0), atol=1e-4, rtol=0)  # of 1 and 3 around 2
    torch.testing.assert_close(out[0, :, 0], torch.tensor([-1.0, 0.0, 1.0, 0.0]), atol=1e-4, rtol=0)  # masked: the mean
    assert out.isfinite().all() and (out[0, :, 1] == 0).all()
    for got, expected in zip(masked_standardize(x, None), masked_standardize(x, torch.ones_like(x))):
        torch.testing.assert_close(got, expected)  # no mask: every step is observed


def test_destationary_attention_scales_the_products_and_then_shifts_them():
    # Non-stationary Transformers, equation 6: softmax((tau Q K' + delta) / sqrt(d)); tau 2, products and delta (0, ln 2)
    keys = torch.tensor([0., np.log(2)], dtype=torch.float32).reshape(1, 2, 1, 1)
    out, _ = DSAttention(mask_flag=False).eval()(torch.ones(1, 1, 1, 1), keys, torch.tensor([0., 1.]).reshape(1, 2, 1, 1), None,
                                                 tau=torch.full((1, 1), 2.), delta=keys.reshape(1, 2))
    torch.testing.assert_close(out.flatten(), torch.tensor([8 / 9]))  # the scores are 0 and ln 8
