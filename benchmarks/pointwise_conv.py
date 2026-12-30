"""Time of a forward and backward pass per model with PointwiseConv1d as a linear map and as the convolution it replaces.

The optimizer step is not in it: it is the same for both.

python benchmarks/pointwise_conv.py <threads> <steps> Transformer iTransformer Autoformer TimeXer
"""
import importlib
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tslib.layers.Conv_Blocks import PointwiseConv1d  # noqa: E402

threads, steps = int(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(threads)
print(platform.system(), platform.machine(), "torch", torch.__version__, "threads", threads, "steps", steps)
L, H, C, B = 96, 96, 7, 32
config = SimpleNamespace(task_name="long_term_forecast", features="M", seq_len=L, label_len=48, pred_len=H, enc_in=C,
                         dec_in=C, c_out=C, d_model=128, d_ff=256, n_heads=8, e_layers=2, d_layers=1, factor=3,
                         dropout=0.1, embed="timeF", freq="h", activation="gelu", moving_avg=25, patch_len=16, use_norm=1)
batch = torch.randn(B, L, C), torch.randn(B, L, 4), torch.randn(B, 48 + H, C), torch.randn(B, 48 + H, 4)
FORWARD = {"linear": PointwiseConv1d.forward, "convolution": nn.Conv1d.forward}

for name in sys.argv[3:]:
    model = importlib.import_module(f"tslib.models.{name}").Model(config)
    times = {kind: [] for kind in FORWARD}
    for step in range(steps + 1):  # interleaved, so load on the machine hits both alike; step 0 warms up
        for kind in sorted(FORWARD, reverse=step % 2):
            PointwiseConv1d.forward = FORWARD[kind]
            start = time.perf_counter()
            model.zero_grad()
            model(*batch).pow(2).mean().backward()
            if step:
                times[kind].append((time.perf_counter() - start) * 1e3)
    conv, linear = (statistics.median(times[kind]) for kind in ("convolution", "linear"))
    print(f"{name:<13} convolution {conv:8.1f} ms  linear {linear:8.1f} ms  x{conv / linear:5.2f}")
