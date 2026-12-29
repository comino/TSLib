# Other tasks

Forecasting has the helper `forecast`. For the other tasks you call the model itself. Build it with `task_name` and a horizon of zero; the model then returns one value per input step, or one score per class. A few models need one more setting for a task: the [notes under the model table](../reference/models.md#notes) name them.

## Fill gaps (imputation)

`mask` is 1 where a value is known and 0 where it is missing. The model returns its own version of the whole window; keep your known values and take the model's where one is missing. What the window holds at a missing value does not matter, so NaN may stay there.

```python
import torch
from tslib import build_model

x = torch.randn(8, 96, 3)                                  # [windows, steps, series]
mask = (torch.rand_like(x) > 0.25).float()                 # a quarter of the values is missing
gaps = x.masked_fill(mask == 0, float("nan"))              # a table with holes

model = build_model("DLinear", task_name="imputation", seq_len=96, pred_len=0, label_len=0, enc_in=3)
rebuilt = model(gaps, None, None, None, mask)              # [8, 96, 3]
filled = torch.where(mask == 1, gaps, rebuilt)             # [8, 96, 3]
```

Train it on windows where you hide known values yourself, with the error on the hidden values as the loss.

## Find anomalies

The model rebuilds each window. Where the rebuilt series is far from the real one, the window is unusual.

```python
model = build_model("DLinear", task_name="anomaly_detection", seq_len=96, pred_len=0, label_len=0, enc_in=3)
rebuilt = model(x, None, None, None)                       # [8, 96, 3]
score = (rebuilt - x).pow(2).mean(dim=-1)                  # [8, 96]: one score per step
```

Train it on normal data with the rebuilding error as the loss; a step counts as an anomaly when its score is above a threshold you choose.

## Classify a series

The model returns one score per class. The second argument marks the real steps of each series with 1 and padding with 0.

```python
model = build_model("DLinear", task_name="classification", seq_len=96, pred_len=0, label_len=0, enc_in=3, num_class=4)
scores = model(x, torch.ones(8, 96), None, None)           # [8, 4]
label = scores.argmax(dim=-1)
```

Train it with `torch.nn.functional.cross_entropy(scores, labels)`.
