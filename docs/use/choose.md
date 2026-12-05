# Choose a model

```python
import tslib

tslib.list_models()                       # every model
tslib.list_models("anomaly_detection")    # the models that offer a task
```

The tasks are `long_term_forecast`, `short_term_forecast`, `imputation`, `anomaly_detection`, `classification` and `zero_shot_forecast`. The [model table](../reference/models.md) shows all of it on one page, with each model's paper.

## Where to start

No model wins everywhere. A sensible first round:

- **DLinear**: a linear model. It trains in seconds and is the baseline every other model has to beat.
- **PatchTST** or **iTransformer**: transformers that do well on many forecasting benchmarks.
- **TimesNet**: one architecture for all five tasks. Build it small, as its experiment scripts do: at the default width it has more than a billion parameters.

```python
model = tslib.build_model("TimesNet", seq_len=96, pred_len=24, enc_in=3, d_model=32, d_ff=32)
```

Train two or three on your data and compare them on a part you held back.

## When a model refuses

A model that does not offer a task says so, with the tasks it does offer:

```python
try:
    tslib.build_model("TimeXer", task_name="classification", seq_len=96, enc_in=3)
except ValueError as error:
    print(error)   # TimeXer does not offer 'classification'; it offers: long_term_forecast, short_term_forecast
```

Next: [other tasks](tasks.md).
