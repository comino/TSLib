"""WPMixer's wavelet filters live where the model lives, and a run hands a model the device its experiment uses."""
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from tslib import build_model, cli, forecast
from tslib.exp import exp_long_term_forecasting
from tslib.exp.exp_basic import Exp_Basic
from tslib.layers.DWT_Decomposition import Decomposition, DWT1DForward
from tslib.models.WPMixer import WPMixerCore

SMALL = dict(seq_len=96, pred_len=24, enc_in=3, d_model=16, d_ff=32)


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "cuda:1", "mps"])
def test_wpmixer_builds_on_the_cpu_whatever_device_it_will_move_to(device):
    # like every model: the caller moves it. This machine has no GPU, so touching one while building raises
    torch.manual_seed(0)
    model = build_model("WPMixer", device=torch.device(device), **SMALL).eval()
    torch.manual_seed(0)
    expected = build_model("WPMixer", **SMALL).eval()
    x = torch.randn(2, 96, 3)
    with torch.no_grad():
        assert torch.equal(forecast(model, x), forecast(expected, x))


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_the_constructor_probes_the_filters_where_they_are_and_moves_nothing(device, monkeypatch):
    # with cuda:1 as the default device, filters on one GPU met a probe on another; the meta device stands in for it
    seen, forward = [], DWT1DForward.forward

    def staying(move):
        def call(self, *args, **kwargs):  # torch itself calls .to(memory_format=...)
            assert move.__name__ != "cuda" and not any(isinstance(a, (str, torch.device)) for a in (*args, *kwargs.values()))
            return move(self, *args, **kwargs)
        return call

    monkeypatch.setattr(DWT1DForward, "forward", lambda self, x: seen.append(
        {x.device.type, *(buffer.device.type for buffer in self.buffers())}) or forward(self, x))
    for owner in (torch.Tensor, torch.nn.Module):
        for move in ("to", "cuda"):
            monkeypatch.setattr(owner, move, staying(getattr(owner, move)))
    with torch.device(device):
        layer = Decomposition(96, 24, "db2", 1, 2, 3, 16, 5, 5, no_decomposition=False, use_amp=False)
    assert seen == [{device}] * 2  # the window and the horizon
    assert {buffer.device.type for buffer in layer.idwt.buffers()} == {device}
    assert (layer.input_w_dim, layer.pred_w_dim) == ([49, 49], [13, 13])  # db2 has 4 taps: (n + 3) // 2


@pytest.mark.parametrize("build, before, after", [
    (Decomposition, (96, 24, "db2", 1, 2, 3, 16, 5, 5), (False, False)),
    (WPMixerCore, (96, 24, "db2", 1, 2, 3, 16, 0.0, 0.0, 5, 5), (16, 8, False, False))])
def test_a_call_with_the_former_device_argument_fails(build, before, after):
    # both took a device in this place; what followed must not slip into it: a device as no_decomposition is true
    for call in (after, after[:1], ()):
        with pytest.raises(TypeError, match="positional"):
            build(*before, torch.device("cpu"), *call)


def test_the_filters_move_with_the_model():  # the meta device stands in for a GPU: a filter left behind raises
    model = build_model("WPMixer", **SMALL).eval().to("meta")
    assert {tensor.device.type for tensor in [*model.parameters(), *model.buffers()]} == {"meta"}
    assert forecast(model, torch.empty(2, 96, 3, device="meta")).device.type == "meta"


def test_a_wpmixer_checkpoint_keeps_its_names():
    names = [name for name in build_model("WPMixer", **SMALL).state_dict() if "Decomposition_model" in name]
    assert names == [f"wpmixerCore.Decomposition_model.{part}" for part in ("dwt.h0", "dwt.h1", "idwt.g0", "idwt.g1")]


COMMAND = ("--task_name long_term_forecast --is_training 1 --model_id t --model WPMixer --data custom --root_path . "
           "--data_path tiny.csv --target b --enc_in 2 --dec_in 2 --c_out 2 --d_model 8 --d_ff 8 --batch_size 16 "
           "--seq_len 24 --label_len 12 --pred_len 12 --train_epochs 1").split()


def machine(monkeypatch, cuda, mps):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize("flags", [[], ["--no_use_gpu"]])
def test_wpmixer_runs_from_the_command_line_on_a_mac(tmp_path, monkeypatch, flags):
    # a Mac is mocked: MPS says it is there, and using it raises here. Neither command asks for it (--gpu_type mps does)
    hours = np.arange(300)
    pd.DataFrame({"date": pd.date_range("2024-01-01", periods=300, freq="h"), "a": np.sin(hours / 4),
                  "b": np.cos(hours / 4)}).to_csv(tmp_path / "tiny.csv", index=False)
    machine(monkeypatch, cuda=False, mps=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", *COMMAND, *flags])
    cli.main()
    assert list(tmp_path.glob("checkpoints/*/checkpoint.pth"))


class Stop(Exception):
    pass


@pytest.mark.parametrize("cuda, mps, flags, expected", [
    (False, True, [], "cpu"), (False, True, ["--no_use_gpu"], "cpu"), (False, True, ["--gpu_type", "mps"], "mps"),
    (False, True, ["--gpu_type", "mps", "--no_use_gpu"], "cpu"), (False, False, [], "cpu"),
    (True, False, [], "cuda:0"), (True, False, ["--gpu", "1"], "cuda:1"), (True, False, ["--no_use_gpu"], "cpu"),
    (True, False, ["--use_multi_gpu", "--devices", "2,3"], "cuda:2")])
def test_the_device_of_the_arguments_is_the_experiments(monkeypatch, cuda, mps, flags, expected):
    seen = []

    def experiment(args):  # stands in for the experiment: no GPU here to build it on
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # _acquire_device sets it; undone after the test
        fake = Exp_Basic.__new__(Exp_Basic)
        fake.args = args
        seen.extend([args.device, fake._acquire_device()])
        raise Stop

    machine(monkeypatch, cuda, mps)
    monkeypatch.setattr(exp_long_term_forecasting, "Exp_Long_Term_Forecast", experiment)
    monkeypatch.setattr(sys, "argv", ["run.py", *COMMAND, *flags])
    with pytest.raises(Stop):
        cli.main()
    assert seen == [torch.device(expected)] * 2
