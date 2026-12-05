# TSLib

Deep learning models for time series: more than 40 architectures behind one interface, for forecasting, imputation, anomaly detection and classification. The implementations are those of the Time-Series-Library benchmark. Tests build and run every model that needs no GPU, no download and no dataset.

```python
import torch
from tslib import build_model, forecast

model = build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7).eval()
with torch.no_grad():
    y = forecast(model, torch.randn(32, 96, 7))   # [32, 24, 7]
```

## Two ways in

<div class="grid cards" markdown>

-   **I want to use the models**

    ---

    You have data and want a forecast, a filled gap, an anomaly score or a class. Install the package and call a model from Python.

    [Use the models](use/index.md)

-   **I want to do research**

    ---

    You want to reproduce a paper's table, compare models under one protocol, or add a model of your own. Work in a clone with the experiment scripts.

    [Do research](research/index.md)

</div>

## What this library is

This is a maintained fork of [Time-Series-Library](https://github.com/thuml/Time-Series-Library) by the THUML group at Tsinghua University. The models and the benchmark are their work and that of the papers' authors; see [Credits](about/credits.md). The fork adds tests, fixes, an installable package and a Python interface. Everything that differs from the original is listed in the [changelog](reference/changelog.md).
