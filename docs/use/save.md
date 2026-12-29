# Save and load

A [`Forecaster`](forecast.md#later-with-newer-data) saves and loads itself. This page is for a model you built with `build_model` or trained with the command line.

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

`config.json` records the hash of its `checkpoint.pth`. If the two do not belong together, because a save was interrupted or something else wrote into the folder, `load_model` refuses them instead of scaling with the numbers of another model. Runs from before this check load as they did.

The series are in the order of the file, with the `--target` column last. A run with `--features MS` forecasts the target only: turn its forecast back with `mean[-1:]` and `std[-1:]`. DLinear and PatchTST read the values only. Most other models also read calendar features, as the run gave them. Without them the call still runs, and gives a different forecast than the run would (TemporalFusionTransformer cannot do without them and says so):

```text
from tslib.utils.timefeatures import time_features

stamps = ...                                                 # pandas DatetimeIndex: the window's rows, then pred_len future ones
marks = torch.tensor(time_features(stamps, freq=model.args.freq).T, dtype=torch.float32)[None]
seq_len, label_len = model.args.seq_len, model.args.label_len
future = tslib.forecast(model, x, marks[:, :seq_len], marks[:, seq_len - label_len:])
```

This is for a run with `--embed timeF`, the default. A run with `--embed fixed` or `learned` read whole numbers instead (month, day, weekday, hour, and for data by the minute the quarter of the hour), as `Dataset_Custom` in `tslib/data_provider/data_loader.py` builds them: with the features above it gives a wrong forecast or an error.

A classification run stores the mean and standard deviation it standardised its series with in the same place. Scale a series with them first, then fill it with zeros up to `model.args.seq_len` and pass a mask with ones over its real steps. A run on EthanolConcentration standardised each scaled series over time as well.
