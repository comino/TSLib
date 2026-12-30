"""TSMixer, MultiPatchFormer, MICN, WPMixer and KANAD compute what their authors published: each reference is written here from
the paper's equations or the authors' forward pass and runs on the weights of the model."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.test_model_options import run_folder
from tslib import build_model, default_args, forecast, load_model
from tslib.cli import build_parser

SMALL = dict(seq_len=96, pred_len=24, enc_in=3, d_model=16, d_ff=16, n_heads=2, dropout=0.0)


def build(name, **settings):
    torch.manual_seed(0)
    return build_model(name, **{**SMALL, **settings})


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


def test_a_multipatchformer_of_one_channel_keeps_its_old_checkpoints(tmp_path):
    # with one channel there was nothing to mask: its forecast is the same with and without
    model, x = build("MultiPatchFormer", enc_in=1).eval(), windows(channels=1)
    folder = run_folder(tmp_path / "run", model)
    torch.save({key: value for key, value in model.state_dict().items() if key != "revision"}, folder / "checkpoint.pth")
    with torch.no_grad():
        assert torch.equal(forecast(load_model(folder), x), forecast(model, x))


# --- TSMixer: paper, section 4.1 and appendix B.3.2; google-research tsmixer/tsmixer_basic/models/tsmixer.py at b58316b

def tsmixer(model, x, seen=None):
    """The authors' blocks with batch normalisation, their default, over (step, channel). Without `seen` as in training: returns
    the running statistics too (from mean 0 and variance 1) with Keras's constants, momentum 0.99 and epsilon 0.001. The running
    variance is PyTorch's, over n - 1; Keras's is over n."""
    kept = []

    def norm(x):
        if seen is None:
            mean, var = x.mean(0), x.var(0, unbiased=False)
            kept.append((0.01 * mean, 0.99 + 0.01 * x.var(0)))
        else:
            mean, var = seen[len(kept)]
            kept.append(None)
        return (x - mean) / (var + 1e-3).sqrt()

    for block in model.model:
        x = x + block.temporal(norm(x).transpose(1, 2)).transpose(1, 2)
        x = x + block.channel(norm(x))
    return model.projection(x.transpose(1, 2)).transpose(1, 2), kept


def test_tsmixer_normalises_each_step_of_each_channel_before_both_mlps():
    model, x = build("TSMixer").train(), windows()
    with torch.no_grad():
        expected, seen = tsmixer(model, x)
        close(forecast(model, x), expected)
        close(forecast(model.eval(), x), tsmixer(model, x, seen)[0])


def test_tsmixer_learns_a_scale_and_a_shift_per_step_and_channel():
    linear = lambda n, m: n * m + m
    block = linear(96, 16) + linear(16, 96) + linear(3, 16) + linear(16, 3) + 2 * (2 * 96 * 3)
    assert sum(p.numel() for p in build("TSMixer", e_layers=2).parameters()) == 2 * block + linear(96, 24)


def test_tsmixer_trains_on_a_last_batch_of_one_window():
    # a run keeps the rest of its windows as a smaller batch; one window has no batch statistics, so the running ones serve
    model, x = build("TSMixer").train(), windows()
    forecast(model, x)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    out = forecast(model, x[:1])
    out.sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    close(out, forecast(model.eval(), x[:1]))


# --- MultiPatchFormer: paper, equation 4; bioinfoUQAM/MultiPatchFormer model/MultiPatchFormer_Encoder.py at 965e6bd

def test_multipatchformer_attends_from_every_channel_to_every_channel():
    layer = build("MultiPatchFormer").eval().encoder_list_ch[0]
    x, attention = torch.randn(4, 3, 16), layer.MHA
    heads = lambda t: t.reshape(4, 3, 2, 8).transpose(1, 2)
    with torch.no_grad():
        reduced = layer.conv(x.transpose(1, 2)).transpose(1, 2)
        q, k, v = heads(attention.query_projection(x)), heads(attention.key_projection(reduced)), heads(attention.value_projection(reduced))
        mixed = (torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(8), -1) @ v).transpose(1, 2).reshape(4, 3, 16)
        y = layer.layerNormal_1(x + attention.out_projection(mixed))
        close(layer(x)[0], layer.layerNormal_2(y + layer.feedforward(y)))


def test_the_order_of_the_channels_does_not_matter_to_multipatchformer():
    model, x, order = build("MultiPatchFormer").eval(), windows(), [2, 0, 1]
    changed = x.clone()
    changed[..., -1] = windows(channels=4)[..., -1]
    with torch.no_grad():
        close(forecast(model, x[..., order]), forecast(model, x)[..., order], atol=1e-4)
        assert ((forecast(model, changed) - forecast(model, x)).abs().amax((0, 1)) > 1e-4).all()  # every channel hears the last one


def test_multipatchformer_stays_causal_in_time():  # as the authors' code: a patch attends to itself and earlier ones
    layer, x = build("MultiPatchFormer").eval().encoder_list[0], torch.randn(2, 12, 16)
    changed = x.clone()
    changed[:, -1] += 1
    with torch.no_grad():
        assert torch.equal(layer(changed)[0][:, :-1], layer(x)[0][:, :-1])


# --- MICN: wanghq21/MICN models/local_global.py at 370c69b, FeedForwardNetwork and MIC.forward

def run_micn(training):
    """What goes into and comes out of the parts of each MIC layer during a forecast."""
    model, seen = build("MICN", d_layers=2).train(training), []
    for layer in model.conv_trans.mic:
        record = {"layer": layer}
        seen.append(record)
        for name, module in dict(merge=layer.merge, first=layer.conv1, second=layer.conv2, mic=layer).items():
            module.register_forward_hook(lambda _, inputs, out, name=name, record=record: record.update({name: (inputs[0], out)}))
    with torch.no_grad():
        forecast(model, windows(), torch.zeros(8, 96, 4), torch.zeros(8, 120, 4))
    return seen


def test_the_feed_forward_of_micn_has_a_relu_and_one_norm_after_the_residual():
    for seen in run_micn(training=False):
        layer, merged = seen["layer"], seen["merge"][1].squeeze(-2).transpose(1, 2)
        hidden = F.relu(F.linear(merged, layer.conv1.weight[..., 0], layer.conv1.bias))
        close(seen["mic"][1], layer.norm2(merged + F.linear(hidden, layer.conv2.weight[..., 0], layer.conv2.bias)))


def test_the_feed_forward_of_micn_drops_out_after_the_relu():
    for seen in run_micn(training=True):  # the authors' rate there is 0.05, whatever --dropout is
        hidden, entered = F.relu(seen["first"][1]), seen["second"][0]
        kept = entered != 0
        close(entered[kept], hidden[kept] / 0.95)
        assert 0.03 < 1 - kept.sum() / (hidden > 0).sum() < 0.07


# --- WPMixer: paper, "Instance Normalization" and equations 1 to 10;
# --- Secure-and-Intelligent-Systems-Lab/WPMixer models/wavelet_patch_mixer.py at 74104c9

def wpmixer_branch(branch, w):
    """One wavelet series [B, C, L] through its branch: RevIN, patches, embedding, two mixers, head, RevIN back."""
    learned = {name.rsplit(".", 1)[-1]: value[:, None] for name, value in branch.named_parameters() if "affine" in name}
    scale, shift = learned.get("affine_weight", 1), learned.get("affine_bias", 0)
    mean, std = w.mean(-1, keepdim=True), (w.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
    z = (w - mean) / std * scale + shift
    z = torch.cat([z, z[..., -1:].expand(-1, -1, branch.patch_stride)], -1)
    first = branch.mixer1(branch.patch_embedding_layer(branch.patch_norm(z.unfold(-1, branch.patch_len, branch.patch_stride))))
    return (branch.head(branch.norm(first + branch.mixer2(first))) - shift) / (scale + 1e-10) * std + mean


def test_wpmixer_normalises_the_window_and_each_wavelet_series():
    pywt = pytest.importorskip("pywt")  # an own transform, not the model's
    model, x = build("WPMixer").eval(), windows()
    branches = model.wpmixerCore.resolutionBranch
    with torch.no_grad():
        for branch in branches:
            for name, value in branch.named_parameters():
                if "affine" in name:
                    value.uniform_(0.5, 1.5)
        mean, std = x.mean(1, keepdim=True), (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        coefficients = pywt.dwt(((x - mean) / std).transpose(1, 2).numpy(), "db2", mode="zero")
        out = [wpmixer_branch(branch, torch.tensor(w)).numpy() for branch, w in zip(branches, coefficients)]
        expected = torch.tensor(pywt.idwt(*out, "db2", mode="zero"))[..., -24:].transpose(1, 2) * std + mean
        close(forecast(model, x), expected)


def test_a_branch_of_wpmixer_follows_the_level_and_the_spread_of_its_series():
    for branch in build("WPMixer").eval().wpmixerCore.resolutionBranch:
        z = torch.randn(4, 3, branch.input_seq)
        with torch.no_grad():
            close(branch(3 * z + 7), 3 * branch(z) + 7, rtol=1e-3, atol=1e-3)


def test_each_branch_of_wpmixer_learns_a_scale_and_a_shift_per_channel():
    model = build("WPMixer")
    learned = {name: tuple(p.shape) for name, p in model.named_parameters() if "affine" in name}
    assert learned == {f"wpmixerCore.resolutionBranch.{i}.revin.affine_{part}": (3,) for i in (0, 1) for part in ("weight", "bias")}
    forecast(model, windows()).square().sum().backward()
    assert all(p.grad.abs().sum() > 0 for name, p in model.named_parameters() if "affine" in name)


def wavelet_settings(model):
    """What the network was built from, read off its layers."""
    core = model.wpmixerCore
    branch = core.resolutionBranch[0]
    return dict(taps=core.Decomposition_model.dwt.h0.numel(), level=len(core.resolutionBranch) - 1, stride=branch.patch_stride,
                tfactor=branch.mixer1.tMixer.layers[0].out_features / branch.patch_num,
                dfactor=branch.mixer1.embeddingMixer[0].out_features / branch.d_model)


USUAL = dict(taps=4, level=1, stride=8, tfactor=5, dfactor=5)  # db2 has 4 taps; the defaults of the authors' run_LTF.py


@pytest.mark.parametrize("flags, changed", [
    ("", {}), ("--stride 24", dict(stride=24)), ("--wavelet db5", dict(taps=10)), ("--level 3", dict(level=3)),
    ("--tfactor 7", dict(tfactor=7)), ("--dfactor 8", dict(dfactor=8)),
    ("--wavelet bior3.1 --level 2 --tfactor 3 --dfactor 7 --stride 4", dict(level=2, tfactor=3, dfactor=7, stride=4))])
def test_the_settings_of_wpmixer_reach_it_from_the_command_line(flags, changed):
    need = "--task_name long_term_forecast --is_training 1 --model_id t --model WPMixer --data custom"
    args, unknown = build_parser().parse_known_args([*need.split(), *flags.split()])
    assert not unknown
    options = {name: value for name, value in vars(args).items() if name in ("wavelet", "level", "tfactor", "dfactor", "stride")}
    model = build("WPMixer", **options).eval()
    assert wavelet_settings(model) == {**USUAL, **changed}
    assert forecast(model, windows()).isfinite().all()


def test_wpmixer_takes_its_settings_from_python_too():
    from tslib.models.WPMixer import Model
    assert wavelet_settings(build("WPMixer", stride=24)) == {**USUAL, "stride": 24}  # a number as well as run.py's list
    model = Model(default_args(**SMALL), wavelet="db5", level=2, tfactor=3, dfactor=8, stride=4)
    assert wavelet_settings(model) == dict(taps=10, level=2, stride=4, tfactor=3, dfactor=8)


def test_wpmixer_refuses_settings_that_cannot_work():
    with pytest.raises(ValueError, match="one --stride"):
        build("WPMixer", stride=[8, 4])
    with pytest.raises(ValueError, match="--patch_len 48 .*--level"):  # the coarsest of five levels has 5 values
        build("WPMixer", level=5, patch_len=48)


# --- KANAD: paper, equation 5 (cos(2 pi n i / T)); CSTCloudOps/KAN-AD kanad/kanad.py at 7c3a0d9

@pytest.mark.parametrize("window, order", [(96, 4), (25, 3), (100, 1), (49, 2)])
def test_the_time_basis_of_kanad_is_the_harmonics_of_the_window(window, order):
    model = build("KANAD", seq_len=window, d_model=order).eval()
    steps = np.arange(window)
    basis = np.stack([np.cos(2 * np.pi * n * steps / window) for n in range(1, order + 1)])
    state, x = model.enc.state_dict(), windows(steps=window)
    weight = lambda name: state[name + ".weight"]
    norm = lambda h, name: F.gelu(F.batch_norm(h, *(state[f"{name}.{part}"] for part in ("running_mean", "running_var", "weight", "bias"))))
    with torch.no_grad():
        series = x.transpose(1, 2).reshape(-1, 1, window)
        features = torch.cat([torch.tensor(basis, dtype=torch.float32).expand(len(series), -1, -1),
                              *(torch.cos(n * series) for n in range(1, order + 1)), series], 1)
        h = norm(F.conv1d(features, weight("init_conv"), padding=1), "bn1")
        h = norm(F.conv1d(h, weight("inner_conv"), padding=1) + features, "bn2")
        h = norm(F.conv1d(h, weight("out_conv")) + series, "bn3")
        expected = F.linear(h, weight("final_conv"), state["final_conv.bias"]).reshape(-1, 3, window).transpose(1, 2)
        close(model(x, None, None, None), expected)
    np.testing.assert_allclose(state["orders"][0].numpy(), basis, atol=1e-5)


def test_a_checkpoint_of_kanad_keeps_the_basis_it_was_trained_with(tmp_path):
    model, x = build("KANAD", d_model=3).eval(), windows()  # it is saved with the weights, so older runs reconstruct as trained
    steps = torch.arange(96) / 96
    model.enc.orders.copy_(torch.stack([torch.cos(2 * math.pi * steps / n) for n in (1, 2, 3)]))  # the former basis
    loaded = load_model(run_folder(tmp_path / "run", model))
    with torch.no_grad():
        assert torch.equal(loaded(x, None, None, None), model(x, None, None, None))
