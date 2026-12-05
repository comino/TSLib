"""PointwiseConv1d is nn.Conv1d(kernel_size=1) computed as a linear map: same weights, names, output and gradients."""
import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
CONFIG = dict(task_name="long_term_forecast", features="M", seq_len=48, label_len=48, pred_len=24, enc_in=4, dec_in=4,
              c_out=4, d_model=16, d_ff=32, n_heads=2, e_layers=1, d_layers=1, factor=1, dropout=0.1, embed="timeF",
              freq="h", activation="gelu", moving_avg=25, patch_len=16, use_norm=1, conv_kernel=[12, 16])


def pointwise():  # imported in the test body, so a missing class is a failure and not a collection error
    return importlib.import_module("tslib.layers.Conv_Blocks").PointwiseConv1d


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("shape", [(3, 4, 10), (4, 10)], ids=["batched", "unbatched"])
def test_same_output_and_gradients_from_a_convolution_state_dict(bias, shape):
    conv, fast = nn.Conv1d(4, 8, 1, bias=bias), pointwise()(4, 8, kernel_size=1, bias=bias)
    fast.load_state_dict(conv.state_dict())  # strict: an old checkpoint loads
    x = torch.randn(*shape, requires_grad=True)
    torch.testing.assert_close(fast(x), conv(x), atol=1e-6, rtol=1e-5)
    assert fast(x).is_contiguous()  # a view makes dropout draw another mask on Apple Silicon
    grads = [torch.autograd.grad(m(x).pow(2).sum(), [x, *m.parameters()]) for m in (fast, conv)]
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kwargs", [dict(kernel_size=3), dict(stride=2), dict(padding=1), dict(groups=2), dict(dilation=2)])
def test_anything_but_a_plain_kernel_1_convolution_is_refused(kwargs):
    with pytest.raises(ValueError):
        pointwise()(4, 8, **kwargs)


@pytest.mark.parametrize("name", ["Transformer", "iTransformer", "Autoformer", "TimeXer", "MICN", "SCINet"])
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train with dropout"])
def test_model_forecasts_the_same_as_with_the_convolution(name, training, monkeypatch):
    torch.manual_seed(0)
    model = importlib.import_module(f"tslib.models.{name}").Model(SimpleNamespace(**CONFIG)).train(training)
    assert any(isinstance(m, pointwise()) for m in model.modules())
    x, marks = torch.randn(2, 48, 4), torch.randn(2, 48, 4)
    dec, dec_marks = torch.randn(2, 72, 4), torch.randn(2, 72, 4)  # label_len + pred_len

    def forecast():
        torch.manual_seed(1)  # the same dropout draws
        return model(x, marks, dec, dec_marks)

    fast = forecast()
    monkeypatch.setattr(pointwise(), "forward", nn.Conv1d.forward)  # the same modules and weights, as a convolution
    torch.testing.assert_close(fast, forecast(), atol=1e-5, rtol=1e-5)


def kernel_1_convolutions(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("nn.Conv1d"):
            size = next((k.value for k in node.keywords if k.arg == "kernel_size"), node.args[2] if len(node.args) > 2 else None)
            if isinstance(size, ast.Constant) and size.value == 1:
                yield f"{path.relative_to(ROOT)}:{node.lineno}"


def test_no_plain_kernel_1_convolution_is_left():
    found = [site for folder in ("layers", "models") for path in sorted((ROOT / "tslib" / folder).glob("*.py"))
             for site in kernel_1_convolutions(path)]
    assert not found, f"use layers.Conv_Blocks.PointwiseConv1d: {found}"
