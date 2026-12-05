# Your first forecast

A model needs three numbers: how many past steps it sees (`seq_len`), how many future steps it predicts (`pred_len`) and how many series you have (`enc_in`).

## Train on your data

Your data is a table of numbers: one row per time step, one column per series. This example makes one up; replace `series` with your own tensor.

```python
import torch
from tslib import build_model, forecast

series = torch.randn(1000, 3).cumsum(0)                    # your data: [time steps, series]
mean, std = series.mean(0), series.std(0)
scaled = (series - mean) / std                             # models expect scaled data

windows = scaled.unfold(0, 96 + 24, 1).transpose(1, 2)     # every stretch of 120 steps
x, y = windows[:, :96], windows[:, 96:]                    # 96 steps in, the next 24 out

model = build_model("DLinear", seq_len=96, pred_len=24, enc_in=3)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(5):
    for start in range(0, len(x), 32):
        loss = torch.nn.functional.mse_loss(forecast(model, x[start:start + 32]), y[start:start + 32])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## Forecast what comes next

Give the model the last 96 steps you have. It returns the 24 steps after them.

```python
model.eval()
with torch.no_grad():
    prediction = forecast(model, scaled[-96:][None])       # [1, 24, 3]
future = prediction[0] * std + mean                        # [24, 3], back in your units
```

## Things to know

- **Hold data back.** To learn how good the forecast is, train on the first part of your data and compare the forecast with the end you kept.
- **Other models, same call.** Replace `"DLinear"` by a name from the [model table](../reference/models.md). The [notes under it](../reference/models.md#notes) name the models that need more than this call, or a smaller width than the default.
- **More settings.** `build_model` takes every argument of the [command line](../reference/cli.md) by name, for example `d_model=128` or `e_layers=3`.
- **GPU.** Move the model and your data as with any PyTorch model: `model.to("cuda")`.
- **Calendar features.** Some models can use the time of day or the weekday of each step. Pass them as `forecast(model, x, x_mark, y_mark)`; without them the call above is enough.

Next: [choose a model](choose.md).
