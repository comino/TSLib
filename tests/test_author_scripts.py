"""The scripts of eight models train with the settings of the models' authors: the values here are those of the scripts and argument
defaults in the authors' repositories, and of TSMixer's paper where its repository refers to it."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.test_fidelity_mixers import tsmixer
from tests.test_scripts import PARSER, commands, parsed  # noqa: F401  (commands is a fixture)
from tslib import build_model, default_args
from tslib.models import MICN, SegRNN, Koopa, Nonstationary_Transformer, TimeMixer, Times2D, TSMixer
from tslib.utils import recipe
from tslib.utils.tools import dotdict

LONG = (96, 192, 336, 720)


def runs(model, data, horizons=LONG, **settings):
    """{(model, data, horizon): settings}; a tuple holds one value per horizon."""
    return {(model, data, horizon): {name: value[i] if isinstance(value, tuple) else value for name, value in settings.items()}
            for i, horizon in enumerate(horizons)}


# github.com/kwuking/TimeMixer at e246105: scripts/long_term_forecast/*/TimeMixer*_unify.sh, scripts/short_term_forecast/M4/TimeMixer.sh
# and the defaults of run.py (train_epochs 100, patience 15, batch_size 16, lradj TST, pct_start 0.2)
def timemixer(data, e_layers, d_model, d_ff, batch_size, train_epochs, patience, horizons=LONG, **more):
    return runs("TimeMixer", data, horizons, **{**dict(
        seq_len=96, label_len=0, e_layers=e_layers, d_model=d_model, d_ff=d_ff, batch_size=batch_size, train_epochs=train_epochs,
        patience=patience, learning_rate=0.01, lradj="TST", pct_start=0.2, dropout=0.1, down_sampling_layers=3, down_sampling_window=2,
        down_sampling_method="avg", channel_independence=1, decomp_method="moving_avg", moving_avg=25, use_norm=1, loss="MSE"), **more})


TIMEMIXER = {
    **timemixer("ETTh1.csv", 2, 16, 32, 128, 10, 10), **timemixer("ETTh2.csv", 2, 16, 32, 16, 100, 15),
    **timemixer("ETTm1.csv", 2, 16, 32, 16, 100, 15), **timemixer("ETTm2.csv", 2, 32, 32, 128, 100, 15),
    **timemixer("weather.csv", 3, 16, 32, 128, 20, 10), **timemixer("electricity.csv", 3, 16, 32, 32, 20, 10),
    **timemixer("traffic.csv", 3, 32, 64, 8, 100, 15)}
for pattern, d_ff in dict(Yearly=32, Quarterly=64, Monthly=32, Weekly=32, Daily=16, Hourly=32).items():  # M4 sets the window itself
    TIMEMIXER |= timemixer(pattern, 4, 32, d_ff, 128, 50, 20, ["m4"], label_len=48, down_sampling_layers=1, loss="SMAPE")


# github.com/Tims2D/Times2D at ab819a0: scripts/times2D/longTerm/Times2D_*.sh and the default pct_start of run.py. Its `patch_len` is
# --patch_length here (a sixth value for ETTh2 at 192 is not read), its traffic script names the horizon 338 where ours has 336
def times2d(data, horizons=LONG, **more):
    return runs("Times2D", data, horizons, **{**dict(
        seq_len=720, label_len=48, e_layers=3, n_heads=16, d_model=64, d_ff=64, dropout=0.5, patch_length=[48, 32, 16, 6, 3], batch_size=128,
        learning_rate=0.0001, lradj="TST", pct_start=0.3, train_epochs=50, patience=5, attn_dropout=0.05, head_dropout=0.0, affine=0,
        subtract_last=0, loss="MSE"), **more})


TIMES2D = {
    **times2d("ETTh1.csv", train_epochs=100, patience=10), **times2d("ETTm1.csv"), **times2d("ETTm2.csv"), **times2d("weather.csv"),
    **times2d("ETTh2.csv", d_model=(64, 32, 64, 32), d_ff=(64, 128, 64, 32), dropout=(0.6, 0.6, 0.5, 0.6), label_len=(48, 48, 48, 96)),
    **times2d("exchange_rate.csv", seq_len=96, n_heads=4, batch_size=64),
    **times2d("national_illness.csv", (24, 36, 48, 60), seq_len=60, label_len=36, e_layers=2, n_heads=4, batch_size=32),
    **times2d("traffic.csv", seq_len=96, n_heads=4, d_model=1024, d_ff=2024, batch_size=16)}


# github.com/lss-1138/SegRNN at 8e869ec: scripts/SegRNN/Lookback_96/*.sh and the defaults of run_longExp.py; its lradj is type3 with a
# decay of 0.8 (utils/tools.py; paper, section 5.1), which is --lradj segrnn here
def segrnn(data, seg_len, dropout, batch_size, learning_rate, channel_id=1, revin=0):
    return runs("SegRNN", data, seq_len=96, label_len=0, d_model=512, seg_len=seg_len, dropout=dropout, batch_size=batch_size,
                learning_rate=learning_rate, channel_id=channel_id, revin=revin, lradj="segrnn", train_epochs=30, patience=10, loss="MSE")


SEGRNN = {
    **segrnn("ETTh1.csv", 24, 0.5, 256, 0.001), **segrnn("ETTh2.csv", 24, 0.5, 256, 0.0002), **segrnn("ETTm1.csv", 48, 0.5, 256, 0.0002),
    **segrnn("ETTm2.csv", 48, 0.5, 256, 0.0001), **segrnn("weather.csv", 24, 0.5, 64, 0.0001),
    **segrnn("electricity.csv", 24, 0.0, 16, 0.0005), **segrnn("traffic.csv", 24, 0.0, 8, 0.003, channel_id=0, revin=1)}


# github.com/thuml/Koopa at a2e0bb7: scripts/*/Koopa.sh and the defaults of run.py. Its `seg_len` is --koopa_seg_len here
def koopa(data, dynamic_dim, hidden_dim, hidden_layers, num_blocks, horizons=(48, 96, 144, 192)):
    return runs("Koopa", data, horizons, seq_len=tuple(2 * horizon for horizon in horizons), koopa_seg_len=horizons, dynamic_dim=dynamic_dim,
                hidden_dim=hidden_dim, hidden_layers=hidden_layers, num_blocks=num_blocks, multistep=False, batch_size=32,
                learning_rate=0.001, lradj="type1", train_epochs=10, patience=3, loss="MSE")


KOOPA = {
    **koopa("electricity.csv", (256, 128, 512, 64), 512, (3, 3, 3, 2), (3, 1, 1, 1)),
    **koopa("ETTh2.csv", 64, (512, 64, 64, 64), (2, 2, 3, 2), (4, 1, 4, 1)),
    **koopa("exchange_rate.csv", (128, 64, 512, 64), (256, 64, 64, 128), (3, 3, 2, 3), (4, 4, 2, 2)),
    **koopa("traffic.csv", (512, 64, 128, 128), (256, 128, 128, 128), (3, 2, 2, 2), (1, 3, 1, 1)),
    **koopa("national_illness.csv", (128, 512, 256, 64), (512, 512, 512, 256), (2, 3, 2, 4), (4, 3, 2, 3), (24, 36, 48, 60))}


# github.com/thuml/Nonstationary_Transformers at c4ec406: scripts/*/ns_Transformer.sh and the defaults of run.py
def nonstationary(data, p_hidden_dims, p_hidden_layers=2, horizons=LONG, seq_len=96, label_len=48, factor=3):
    return runs("Nonstationary_Transformer", data, horizons, p_hidden_dims=p_hidden_dims, p_hidden_layers=p_hidden_layers, seq_len=seq_len,
                label_len=label_len, e_layers=2, d_layers=1, d_model=512, d_ff=2048, n_heads=8, factor=factor, dropout=0.05, batch_size=32,
                learning_rate=0.0001, lradj="type1", train_epochs=10, patience=3, loss="MSE")


NONSTATIONARY = {
    **nonstationary("exchange_rate.csv", ([16, 16], [16, 16], [64], [64, 64]), (2, 2, 1, 2)),
    **nonstationary("electricity.csv", ([256, 256], [256, 256], [128, 128], [128, 128])),
    **nonstationary("ETTh2.csv", ([256, 256], [64, 64], [256, 256], [256, 256]), factor=1),
    **nonstationary("traffic.csv", ([128, 128], [128, 128], [256, 256], [128, 128])),
    **nonstationary("weather.csv", ([256, 256], [128, 128], [128, 128], [128, 128])),
    **nonstationary("national_illness.csv", ([32, 32], [32, 32], [16, 16], [8, 8]), 2, (24, 36, 48, 60), 36, 18)}


# github.com/wanghq21/MICN at 370c69b: scripts/*.sh and the defaults of run.py, which derives the other kernels from conv_kernel as
# the model here does. Its lradj is type1 with a decay of 0.75 (utils/tools.py), which is --lradj micn here; --mode regre is the model's
def micn(data, freq, horizons=LONG, seq_len=96, d_model=512, conv_kernel=[12, 16]):
    return runs("MICN", data, horizons, freq=freq, seq_len=seq_len, label_len=seq_len, d_model=d_model, conv_kernel=conv_kernel, d_layers=1,
                dropout=0.05, embed="timeF", batch_size=32, learning_rate=0.001, lradj="micn", train_epochs=15, patience=3, loss="MSE")


MICNS = {
    **micn("ETTh1.csv", "h"), **micn("ETTh2.csv", "h"), **micn("ETTm1.csv", "t"), **micn("ETTm2.csv", "t"), **micn("weather.csv", "t"),
    **micn("electricity.csv", "h"), **micn("traffic.csv", "h"), **micn("exchange_rate.csv", "d"),
    **micn("national_illness.csv", "d", (24, 36, 48, 60), 36, 64, [18, 12])}


# github.com/google-research/google-research, tsmixer/tsmixer_basic: run_tuned_hparam.sh (horizon 96 of ETTm2, weather, electricity and
# traffic) and the defaults of run.py, which has no learning rate schedule. For all other runs its README refers to the paper
# (arxiv.org/abs/2303.06053), table 8. n_block and ff_dim are --e_layers and --d_model here
def tsmixer_runs(data, learning_rate, e_layers, dropout, d_model):
    return runs("TSMixer", data, learning_rate=learning_rate, e_layers=e_layers, dropout=dropout, d_model=d_model, seq_len=512, revin=1,
                batch_size=32, lradj="constant", train_epochs=100, patience=5, loss="MSE")


TSMIXER = {
    **tsmixer_runs("ETTh1.csv", (0.0001, 0.001, 0.001, 0.001), (6, 4, 4, 2), 0.9, (512, 256, 256, 64)),
    **tsmixer_runs("ETTh2.csv", (0.0001, 0.001, 0.0001, 0.0001), (4, 1, 1, 2), 0.9, (8, 8, 16, 64)),
    **tsmixer_runs("ETTm1.csv", 0.0001, (6, 4, 4, 4), 0.9, (16, 32, 64, 16)),
    **tsmixer_runs("ETTm2.csv", (0.001, 0.0001, 0.0001, 0.0001), (2, 1, 8, 8), (0.9, 0.9, 0.9, 0.1), (64, 256, 512, 256)),
    **tsmixer_runs("weather.csv", 0.0001, (4, 8, 2, 8), (0.3, 0.7, 0.7, 0.7), (32, 32, 8, 16)),
    **tsmixer_runs("electricity.csv", (0.0001, 0.0001, 0.0001, 0.001), (4, 8, 6, 6), 0.7, (64, 16, 64, 64)),
    **tsmixer_runs("traffic.csv", 0.0001, (8, 8, 6, 2), (0.7, 0.7, 0.7, 0.9), (64, 256, 512, 256))}


# github.com/Secure-and-Intelligent-Systems-Lab/WPMixer at 74104c9: scripts/Full_HyperSearch/*.sh and the defaults of run_LTF.py. The
# wavelet, the expansion factors, the stride and the two dropouts are in tests/test_scripts.py; only the weather script has no --use_amp
def wpmixer(data, learning_rate, d_model, train_epochs, batch_size=256, seq_len=512, patch_len=16, use_amp=True):
    return runs("WPMixer", data, learning_rate=learning_rate, d_model=d_model, train_epochs=train_epochs, batch_size=batch_size,
                seq_len=seq_len, label_len=0, patch_len=patch_len, use_amp=use_amp, lradj="type3", patience=12, loss="smoothL1")


WPMIXER = {
    **wpmixer("ETTh1.csv", (0.000242438, 0.000201437, 0.000132929, 0.000239762), (256, 256, 256, 128), 30),
    **wpmixer("ETTh2.csv", (0.000466278, 0.000294929, 0.000617476, 0.000810205), (256, 256, 128, 128), 30),
    **wpmixer("ETTm1.csv", (0.001277976, 0.002415901, 0.001594735, 0.002011441), (256, 128, 256, 128), 80, patch_len=48),
    **wpmixer("ETTm2.csv", (0.00076587, 0.000275775, 0.000234608, 0.001039536), 256, 80, patch_len=48),
    **wpmixer("weather.csv", (0.000913333, 0.001379042, 0.000607991, 0.001470479), (256, 128, 128, 128), 60, (32, 64, 32, 128), use_amp=False),
    **wpmixer("electricity.csv", (0.00328086, 0.000493286, 0.002505375, 0.001977516), 32, 100, 32),
    **wpmixer("traffic.csv", (0.0010385, 0.000567053, 0.001026715, 0.001496217), (16, 32, 32, 32), (60, 60, 50, 60), 16, 1200)}

AUTHORS = dict(TimeMixer=TIMEMIXER, Times2D=TIMES2D, SegRNN=SEGRNN, Koopa=KOOPA, Nonstationary_Transformer=NONSTATIONARY, WPMixer=WPMIXER,
               MICN=MICNS, TSMixer=TSMIXER)
# without a script of the authors: they keep the settings they came with
OWN = {("Times2D", "electricity.csv"), *((model, f"{name}.csv") for model in ("Koopa", "Nonstationary_Transformer") for name in ("ETTh1", "ETTm1", "ETTm2"))}


def shipped(commands, model):  # noqa: F811
    found = [args for _, args in parsed(commands) if args.model == model and args.task_name in ("long_term_forecast", "short_term_forecast")]
    named = [((model, args.seasonal_patterns, "m4") if args.data == "m4" else (model, args.data_path, args.pred_len), args) for args in found]
    named = [(run, args) for run, args in named if run[:2] not in OWN and not (model != "TimeMixer" and args.data == "m4")]
    assert len(dict(named)) == len(named)  # no command twice
    return dict(named)


@pytest.mark.parametrize("model", AUTHORS)
def test_the_scripts_train_with_the_authors_settings(commands, model):  # noqa: F811
    found = shipped(commands, model)
    assert found.keys() == AUTHORS[model].keys()
    wrong = {run: {name: (getattr(args, name, "no such option"), value) for name, value in AUTHORS[model][run].items()
                   if getattr(args, name, "no such option") != value} for run, args in found.items()}
    assert not {run: differs for run, differs in wrong.items() if differs}
    assert {(args.is_training, args.itr) for args in found.values()} == {(1, 1)}


@pytest.mark.parametrize("model", AUTHORS)
def test_the_scripts_pass_the_checks_of_their_experiment(commands, model):  # noqa: F811
    for args in shipped(commands, model).values():
        for training in (1, 0):  # the same command also tests a trained model
            recipe.check(SimpleNamespace(**{**vars(args), "is_training": training}), "TST" if args.data == "m4" else True)


def sizes(model, args):
    """What the built model has of the settings that shape it."""
    if args.model == "SegRNN":
        half = args.d_model // 2
        assert ("channel_emb" in model.state_dict()) == (args.data_path != "traffic.csv")
        assert model.pos_emb.shape == (args.pred_len // args.seg_len, args.d_model if args.channel_id == 0 else half)
    elif args.model == "Koopa":
        kernels = [layer.weight.shape for layer in model.time_inv_encoder.modules() if isinstance(layer, torch.nn.Linear)]
        inner = [(args.hidden_dim, args.hidden_dim)] * (args.hidden_layers - 2)
        assert kernels == [(args.hidden_dim, args.seq_len), *inner, (args.dynamic_dim, args.hidden_dim)]
        assert len(model.time_inv_kps) == len(model.time_var_kps) == args.num_blocks
        assert model.time_var_encoder.layers[0].in_features == args.koopa_seg_len * args.enc_in
    elif args.model == "Nonstationary_Transformer":
        widths = [layer.out_features for layer in model.tau_learner.backbone if isinstance(layer, torch.nn.Linear)]
        assert widths == [*args.p_hidden_dims, 1]
    elif args.model == "MICN":  # its run.py: (seq_len + pred_len + kernel) // kernel steps, and the next odd length to decompose
        steps, layer = args.seq_len + args.pred_len, model.conv_trans.mic[0]
        assert [conv.kernel_size[0] for conv in layer.conv] == [conv.kernel_size[0] for conv in layer.conv_trans] == args.conv_kernel
        assert [conv.kernel_size[0] for conv in layer.isometric_conv] == [(steps + kernel) // kernel for kernel in args.conv_kernel]
        assert [part.moving_avg.kernel_size for part in layer.decomp] == [kernel + 1 for kernel in args.conv_kernel]
        assert model.dec_embedding.temporal_embedding.embed.in_features == dict(h=4, t=5, d=3)[args.freq]
    elif args.model == "TSMixer":
        assert len(model.model) == args.e_layers and model.model[0].channel[0].out_features == args.d_model
        assert "norm.affine_weight" in model.state_dict()


@pytest.mark.parametrize("Model", [TimeMixer, Times2D, SegRNN, Koopa, Nonstationary_Transformer, MICN, TSMixer], ids=lambda module: module.__name__.split(".")[-1])
def test_the_model_of_every_script_is_built(commands, monkeypatch, Model):  # noqa: F811  (WPMixer's: tests/test_scripts.py)
    monkeypatch.setattr(Koopa.Model, "_get_mask_spectrum", lambda *_: torch.tensor([0, 1]))  # it reads the data set
    for args in shipped(commands, Model.__name__.split(".")[-1]).values():
        with torch.device("meta"):  # shapes without memory: the traffic models are large
            sizes(Model.Model(args), args)


# --- the options that came with the scripts

SMALL = dict(seq_len=24, pred_len=12, enc_in=3, seg_len=6, d_model=8, dropout=0.0)


def windows():
    return torch.randn(4, 24, 3, generator=torch.Generator().manual_seed(1)).cumsum(1) * torch.tensor([1.0, 10.0, 0.1]) + 5


@pytest.mark.parametrize("revin", [0, 1])
@pytest.mark.parametrize("channel_id", [0, 1])
def test_segrnn_reads_the_position_code_and_the_normalisation(channel_id, revin):
    # SegRNN repository, models/SegRNN.py at 8e869ec, for one window and one series at a time
    torch.manual_seed(0)
    model, x = build_model("SegRNN", channel_id=channel_id, revin=revin, **SMALL).eval(), windows()
    want = torch.empty(4, 12, 3)
    with torch.no_grad():
        for window in range(4):
            for series in range(3):
                line = x[window, :, series]
                shift, scale = (line.mean(), (line.var(unbiased=False) + 1e-5).sqrt()) if revin else (line[-1], 1.0)
                segments = F.relu(F.linear(((line - shift) / scale).reshape(1, 4, 6), *model.valueEmbedding[0].parameters()))
                state = model.rnn(segments)[1]
                for step in range(2):
                    code = torch.cat([model.pos_emb[step], model.channel_emb[series]]) if channel_id else model.pos_emb[step]
                    want[window, 6 * step:6 * step + 6, series] = model.predict(model.rnn(code.reshape(1, 1, -1), state)[1]).flatten() * scale + shift
        torch.testing.assert_close(model(x, None, None, None), want, rtol=1e-4, atol=1e-4)


def test_segrnn_normalises_a_series_with_gaps_by_its_observed_steps():
    # the rule of tslib/layers/StandardNorm.py, masked_standardize: a missing value counts neither for the mean nor for the variance
    settings = dict(task_name="imputation", seq_len=4, pred_len=0, seg_len=2, enc_in=1, d_model=8, revin=1)
    model, mask = build_model("SegRNN", **settings).eval(), torch.tensor([1.0, 0.0, 1.0, 0.0]).reshape(1, 4, 1)
    with torch.no_grad():
        for hidden in (0.0, float("nan"), 99.0):  # what stands in the place of a missing value must not matter
            x = torch.tensor([10.0, hidden, 14.0, hidden]).reshape(1, 4, 1)
            before = model(x, None, None, None, mask)
            weights = {name: weight.clone() for name, weight in model.named_parameters()}
            for weight in model.parameters():
                weight.zero_()
            torch.testing.assert_close(model(x, None, None, None, mask), torch.full((1, 4, 1), 12.0))  # by hand: (10 + 14) / 2
            for name, weight in model.named_parameters():
                weight.copy_(weights[name])
            torch.testing.assert_close(model(3 * x - 5, None, None, None, mask), 3 * before - 5, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("seq_len, tokens", [(720, [15, 12, 7, 16, 16]), (96, [15, 12, 7, 16, 16])])
def test_times2d_starts_with_small_random_positions(seq_len, tokens):
    # Times2D at ab819a0, layers/All_layers.py, positional_encoding: 'zeros' is torch.empty((q_len, d_model)) filled uniformly over +-0.02
    torch.manual_seed(0)
    model = build_model("Times2D", seq_len=seq_len, pred_len=96, enc_in=2, d_model=64, d_ff=8, n_heads=4, patch_length=[48, 32, 16, 6, 3])
    positions = [backbone[0].W_pos for backbone in model.model.backbone]
    assert [tuple(position.shape) for position in positions] == [(count, 64) for count in tokens]
    model(torch.randn(2, seq_len, 2)).square().mean().backward()
    for position in positions:
        assert position.grad.abs().max() > 0  # they reach the forecast and are trained
        assert 0.019 < position.abs().max() <= 0.02
        assert abs(position.mean()) < 0.002 and position.std().item() == pytest.approx(0.02 / 3 ** 0.5, rel=0.1)  # of a uniform draw


KOOPA_DEFAULTS = dict(dynamic_dim=128, hidden_dim=64, hidden_layers=2, num_blocks=3, multistep=False)  # what the model was fixed to


def small_koopa(args, **given):
    torch.manual_seed(0)
    return Koopa.Model(args, **given).eval()


@pytest.mark.parametrize("pred_len, seg_len", [(12, 12), (24, 12), (30, 12)])  # the horizon, or half the window where that is one segment
def test_koopas_defaults_are_the_sizes_it_had(monkeypatch, pred_len, seg_len):
    monkeypatch.setattr(Koopa.Model, "_get_mask_spectrum", lambda *_: torch.tensor([0, 1]))
    args = default_args(seq_len=24, pred_len=pred_len, enc_in=3)
    models = [small_koopa(args), small_koopa(args, **KOOPA_DEFAULTS),
              *(small_koopa(kind({name: value for name, value in vars(args).items() if name not in (*KOOPA_DEFAULTS, "koopa_seg_len")}))
                for kind in (dotdict, lambda fields: SimpleNamespace(**fields)))]  # arguments made by hand, without the options
    x = windows()
    for model in models:
        assert {name: getattr(model, name) for name in KOOPA_DEFAULTS} == KOOPA_DEFAULTS and model.seg_len == seg_len
        assert all(torch.equal(*pair) for pair in zip(model.state_dict().values(), models[0].state_dict().values(), strict=True))
        with torch.no_grad():  # the least-squares solver rounds by where its input lies in memory
            torch.testing.assert_close(model(x, None, None, None), models[0](x, None, None, None), rtol=1e-4, atol=1e-4)


def test_koopa_reads_multistep_and_the_segment_length(monkeypatch):
    # Koopa repository, models/Koopa.py at a2e0bb7: with multistep one operator K ** steps moves the last segments, KPLayer steps one by one
    monkeypatch.setattr(Koopa.Model, "_get_mask_spectrum", lambda *_: torch.tensor([0, 1]))
    args = PARSER.parse_args("--task_name long_term_forecast --is_training 1 --model_id k --model Koopa --data custom --seq_len 24 --pred_len 12 "
                             "--enc_in 3 --koopa_seg_len 4 --multistep --num_blocks 1 --dynamic_dim 8".split())
    model = small_koopa(args)
    layer, codes = model.time_var_kps[0], torch.randn(2, 6, 3, generator=torch.Generator().manual_seed(2))
    assert (layer.freq, layer.step) == (6, 3) and model.time_var_encoder.layers[0].in_features == 4 * 3
    operator = torch.linalg.lstsq(codes[:, :-1], codes[:, 1:]).solution
    torch.testing.assert_close(layer.dynamics(codes, 3)[1], codes[:, -3:] @ torch.linalg.matrix_power(operator, 3), rtol=1e-4, atol=1e-4)
    assert model(windows(), None, None, None).shape == (4, 12, 3)


@pytest.mark.parametrize("seg_len", [0, 24, 25])
def test_koopa_refuses_a_window_of_a_single_segment(seg_len):  # its operator is fitted on pairs of segments
    with pytest.raises(ValueError, match="koopa_seg_len"):
        Koopa.Model(default_args(seq_len=24, pred_len=12, enc_in=3, koopa_seg_len=seg_len))


def test_tsmixer_normalises_each_window_around_the_whole_model():
    # tsmixer/tsmixer_basic/models: tsmixer_rev_in.py and rev_in.py; the statistics take no gradient, their epsilon is 1e-5
    settings = dict(seq_len=96, pred_len=24, enc_in=3, d_model=16, dropout=0.0)
    torch.manual_seed(0)
    model, seen = build_model("TSMixer", revin=1, **settings).train(), {}
    x = torch.randn(8, 96, 3, generator=torch.Generator().manual_seed(1)).cumsum(1) * torch.tensor([1.0, 10.0, 0.1]) + 5
    scale, shift = model.norm.affine_weight, model.norm.affine_bias
    assert torch.equal(scale, torch.ones(3)) and torch.equal(shift, torch.zeros(3))
    with torch.no_grad():
        scale.copy_(torch.tensor([0.5, 1.5, 2.0])), shift.copy_(torch.tensor([1.0, -1.0, 0.5]))
    x.requires_grad_()
    mean, std = x.detach().mean(1, keepdim=True), (x.detach().var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()

    def authors():
        return (tsmixer(model, (x - mean) / std * scale + shift, seen, True) - shift) / scale * std + mean
    out, want = model(x, None, None, None), authors()
    torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-4)
    wrt = [x, scale, shift]
    for got, expected in zip(torch.autograd.grad(out.square().mean(), wrt), torch.autograd.grad(want.square().mean(), wrt)):
        torch.testing.assert_close(got, expected, rtol=1e-3, atol=1e-4)


def test_tsmixer_without_the_option_has_the_weights_it_had():
    models = []
    for given in ({}, dict(revin=0), dict(revin=1)):
        torch.manual_seed(0)
        models.append(build_model("TSMixer", **SMALL, **given))
    plain, off, on = (model.state_dict() for model in models)
    assert plain.keys() == off.keys() and on.keys() - plain.keys() == {"norm.affine_weight", "norm.affine_bias"}
    assert all(torch.equal(plain[name], off[name]) and torch.equal(plain[name], on[name]) for name in plain)


def test_micns_default_kernels_are_the_ones_it_had():
    args = default_args(seq_len=24, pred_len=12, enc_in=3, dec_in=3, c_out=3, d_model=8)
    models, older = [], {name: value for name, value in vars(args).items() if name != "conv_kernel"}  # arguments made by hand
    for given in (args, SimpleNamespace(**older), SimpleNamespace(**{**vars(args), "conv_kernel": [12, 16]})):
        torch.manual_seed(0)
        models.append(MICN.Model(given))
    for model in models:
        assert [conv.kernel_size[0] for conv in model.conv_trans.mic[0].conv] == [12, 16]
        assert all(torch.equal(*pair) for pair in zip(model.state_dict().values(), models[0].state_dict().values(), strict=True))


@pytest.mark.parametrize("kernels", [[0, 12], [12, -4]])
def test_micn_refuses_a_kernel_of_no_step(kernels):
    with pytest.raises(ValueError, match="conv_kernel"):
        MICN.Model(default_args(seq_len=24, pred_len=12, conv_kernel=kernels))


@pytest.mark.parametrize("layers", [1, 0, -1])
def test_koopa_refuses_less_than_an_input_and_an_output_layer(monkeypatch, layers):  # its encoder and decoder always have both
    monkeypatch.setattr(Koopa.Model, "_get_mask_spectrum", lambda *_: torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="hidden_layers.*2"):
        Koopa.Model(default_args(seq_len=24, pred_len=12, enc_in=3, hidden_layers=layers))
