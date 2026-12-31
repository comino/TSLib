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

A [run of the command line](csv.md) writes its arguments and the scaling of its data next to the weights. `load_model` rebuilds the model from that folder. This forecasts the steps after the end of a file like the one of the run, as the run would:

```text
import pandas as pd
import torch
import tslib
from tslib.utils.timefeatures import base_freq, read_dates, time_features

model = tslib.load_model("checkpoints/<run name>")           # in eval mode
args = model.args
frame = pd.read_csv("my_data.csv")                           # the columns of the run's file, up to your newest row

series = [name for name in frame.columns if name != "date"]  # in the order the run read them
if args.features == "S":
    series = [args.target]
elif args.features == "MS" or args.data == "custom":         # these runs move the target to the end
    series = [name for name in series if name != args.target] + [args.target]

mean, std = model.scaling["mean"], model.scaling["std"]      # per series, as the run scaled them
window = torch.tensor(frame[series].to_numpy()[-args.seq_len:])
x = ((window - mean) / std)[None]                            # [1, seq_len, series]

written = read_dates(frame["date"], args.freq)               # as the run read them
dates = pd.to_datetime(written.values, utc=True)
step = args.freq if base_freq(args.freq) == "b" else pd.infer_freq(dates)  # business days as the run was told, else from the whole file
assert step and not step.lower().endswith("bh"), "irregular dates or business hours: write the future ones down yourself"
same = [day.date() for day in written] == list(dates.date)   # a Monday 00:00+02:00 is a Sunday in UTC
assert base_freq(step) != "b" or same, "business days that are others in UTC: write the future ones down yourself"
ahead = pd.date_range(dates[-1], periods=args.pred_len + 1, freq=step)[1:]
stamps = dates[-args.seq_len:].append(ahead)
marks = torch.tensor(time_features(stamps, freq=args.freq).T, dtype=torch.float32)[None]

with torch.no_grad():
    future = tslib.forecast(model, x, marks[:, :args.seq_len], marks[:, args.seq_len - args.label_len:])[0]
count = 1 if args.features == "MS" else len(series)          # MS: the target alone, the last series
future = future * std[-count:] + mean[-count:]               # [pred_len, count], in the units of the file
```

- **Precision.** The mean and standard deviation are in double precision, as the run used them. `tslib.forecast` takes a window scaled with them; if you call the model itself, turn it into single precision first: `model(x.float(), ...)`.
- **Weights and scaling belong together.** `config.json` records the hash of its `checkpoint.pth`. If the two do not match, because a save was interrupted or something else wrote into the folder, `load_model` refuses them instead of scaling with the numbers of another model. Runs from before this check load as they did, except those of a model whose computation was corrected since: `load_model` refuses their weights and says what changed. Train such a model again, or load them with the version of TSLib that trained them.
- **On a GPU**, give `load_model` the device and move `window` and `marks` there. An Apple GPU has no double precision: `load_model(folder, "mps")` gives the scaling in single precision, too coarse for a series with a large mean and a small spread (100,000,000 ± 4). Scale such a series on the CPU with the scaling of `load_model(folder)`, move `x.float()` to the GPU, and turn the forecast back on the CPU.
- **Calendar features** (`marks`) are what the run gave its model. DLinear, ETSformer and PatchTST do not read them. Without them most other models still run but give a different forecast than the run would, and TemporalFusionTransformer stops with an error.
- **`--embed`.** The features above are those of `--embed timeF`, the default. A run with `--embed fixed` or `learned` read whole numbers instead (month, day, weekday, hour, and for data by the minute the quarter of the hour), as `Dataset_Custom` in `tslib/data_provider/data_loader.py` builds them: with the features above it gives a wrong forecast or an error.

A classification run stores the mean and standard deviation it standardised its series with in the same place. Scale a series with them first and turn it into single precision with `.float()`, then fill it with zeros up to `model.args.seq_len` and pass a mask with ones over its real steps. A run on EthanolConcentration standardised each scaled series over time as well.
