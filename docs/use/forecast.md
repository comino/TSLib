# Your first forecast

Your data is a table: one row per time step, one column per series. A `Forecaster` trains a model on it and forecasts the steps after its end.

```python
import numpy as np
import pandas as pd
from tslib import Forecaster

hours = pd.date_range("2024-01-01", periods=1000, freq="h")           # this example makes its data up
frame = pd.DataFrame({"load": 500 + 100 * np.sin(np.arange(1000) * 2 * np.pi / 24) + np.random.randn(1000),
                      "price": 40 + np.random.randn(1000).cumsum()}, index=hours)

model = Forecaster("DLinear", pred_len=24).fit(frame)                 # trains on the frame
future = model.predict()                                              # [24, 2]: the 24 hours after its end
```

`future` is a DataFrame with the columns of `frame`, in its units, and the 24 hours after its last row as index.

## What fit does

- **It scales** each series, and turns the forecast back into your units.
- **It holds back the newest fifth** of the steps and does not train on them. Training stops when the error there has not improved for three epochs, and the best weights are kept. `fit(frame, validation=0.1)` holds back less.
- **It tells you how good the model is.** `model.validation_error` holds, for each series, the error on the held-back steps relative to repeating the last known value (not a number for a series that this repeats without an error). Below 1 the model beats that; near or above 1 it has learned little. Here `load` is far below 1, and `price` is near 1: it is a random walk, and nothing forecasts that better than its last value.
- **It passes the calendar on.** With dates as index, a model that reads calendar features gets the hour, weekday and so on of every step. DLinear, ETSformer and PatchTST read the values only.

## Your data

- **Numbers only, no gaps.** Every column is a series that is forecast. Fill missing values first, for example with `frame.interpolate()`, and drop the rows before every series has started with `frame.dropna()`. A table with one row per date and shop needs one column per shop first: `table.pivot(index="date", columns="shop", values="sales")`.
- **Dates go into the index** and must be regular: `pd.read_csv("data.csv", index_col="date", parse_dates=True)`. Fill missing steps with `frame.asfreq("h")`. If the index carries a frequency (`frame.index.freq`), that is the step; else it is read from the dates. Five rows from Monday to Friday can be days or business days: without a frequency `fit` refuses them; `frame.asfreq("B")` or `frame.asfreq("D")` says which. A calendar with holidays is refused too, as no frequency name says which days it leaves out. A frame without dates works too: its index is a count in equal steps, as after `frame.reset_index(drop=True)`, and the forecast counts on.
- **Enough rows.** A model reads `seq_len` steps (96 unless you pass another) to forecast `pred_len`. For short data pass a smaller `seq_len`.

## Later, with newer data

```python
later = model.predict(frame.iloc[:-48])    # [24, 2]: continues the frame you pass, here one that ends two days earlier
```

Save the fitted model to a folder and load it in another program. A loaded one holds no data, so pass the frame to continue:

```python
model.save("my-forecaster")
again = Forecaster.load("my-forecaster").predict(frame)    # [24, 2]
```

## Settings

- **Another model.** Replace `"DLinear"` by a forecasting model of the [model table](../reference/models.md), except Koopa and TemporalFusionTransformer, which a `Forecaster` refuses with the reason. Its arguments are those of the [command line](../reference/cli.md) by name: `Forecaster("iTransformer", pred_len=24, d_model=64, e_layers=2)`. Most models are far larger than DLinear: at their default width a fit of 10,000 rows takes a machine without a GPU from half an hour to several hours. Start with a small `d_model`: the [step times of 30 models](../reference/speed.md) show what it saves. `fit` prints the number of weights before it starts, after its first three batches how long an epoch will take, and one line per epoch.
- **Training.** `train_epochs=30`, `learning_rate=0.001`, `batch_size=32` and `patience=3` unless you pass others. The learning rate stays constant. The command line halves it with every epoch from the third on, which is the benchmark's protocol and learns little on a small table.
- **GPU.** `Forecaster("DLinear", pred_len=24, device="cuda")`.
- **The same result twice.** Call `torch.manual_seed(0)` before `fit`. FEDformer also draws with NumPy: `np.random.seed(0)`. Informer and Reformer draw at every forecast.

## Train it yourself

A `Forecaster` is a thin layer. Underneath, a model is a PyTorch module that you can train with your own loop. This example makes its data up as a tensor of `[time steps, series]`.

```python
import torch
from tslib import build_model, forecast

series = torch.randn(1000, 3).cumsum(0)                    # your data: [time steps, series]
mean, std = series.mean(0), series.std(0)
scaled = (series - mean) / std                             # models expect scaled data

windows = scaled.unfold(0, 96 + 24, 1).transpose(1, 2)     # every stretch of 120 steps
x, y = windows[:, :96], windows[:, 96:]                    # 96 steps in, the next 24 out

network = build_model("DLinear", seq_len=96, pred_len=24, enc_in=3)
optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
for epoch in range(5):
    for start in range(0, len(x), 32):
        loss = torch.nn.functional.mse_loss(forecast(network, x[start:start + 32]), y[start:start + 32])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

TimeFilter has a part, its router, that learns from a loss of its own. In a loop for it, minimise both: `from tslib.utils.auxiliary import with_auxiliary` and `with_auxiliary(network, loss).backward()`. Call it after each forecast in training: the model keeps the router's loss of the last one only. `run.py` and `Forecaster` do this.

Give the model the last 96 steps you have. It returns the 24 steps after them.

```python
network.eval()
with torch.no_grad():
    prediction = forecast(network, scaled[-96:][None])     # [1, 24, 3]
ahead = prediction[0] * std + mean                         # [24, 3], back in your units
```

Some models can use calendar features of each step. Pass them as `forecast(model, x, x_mark, y_mark)`; without them the call above is enough. The exception is TemporalFusionTransformer: it needs both.
Pyraformer takes both or none: it reads the first step of the horizon next to the window.

Next: [choose a model](choose.md).
