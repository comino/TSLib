# Save and load

A model is a PyTorch module. Save its weights, and keep the arguments you built it with.

```python
import torch
from tslib import build_model

settings = dict(seq_len=96, pred_len=24, enc_in=3)
model = build_model("DLinear", **settings)
torch.save(model.state_dict(), "dlinear.pth")

again = build_model("DLinear", **settings)
again.load_state_dict(torch.load("dlinear.pth"))
```

Save the mean and standard deviation you scaled your data with next to the weights: a forecast is in scaled units until you turn it back.

## A model trained by the command line

A [run of the command line](csv.md) writes its arguments and the scaling of its data next to the weights. `load_model` rebuilds the model from that folder:

```text
model = tslib.load_model("checkpoints/<run name>")           # in eval mode
mean, std = model.scaling["mean"], model.scaling["std"]      # per series, as the run scaled them

window = ...                                                 # your last seq_len rows: [seq_len, series]
with torch.no_grad():
    future = tslib.forecast(model, ((window - mean) / std)[None])[0] * std + mean
```

The series are in the order of the file, with the `--target` column last. A run with `--features MS` forecasts the target only: turn its forecast back with `mean[-1:]` and `std[-1:]`. DLinear and PatchTST read the values only. Most other models also read calendar features, as the run gave them. Without them the call still runs, and gives a different forecast than the run would:

```text
from tslib.utils.timefeatures import time_features

stamps = ...                                                 # pandas DatetimeIndex: the window's rows, then pred_len future ones
marks = torch.tensor(time_features(stamps, freq=model.args.freq).T, dtype=torch.float32)[None]
seq_len, label_len = model.args.seq_len, model.args.label_len
future = tslib.forecast(model, x, marks[:, :seq_len], marks[:, seq_len - label_len:])
```

A classification run stores the mean and standard deviation it standardised its series with in the same place.
