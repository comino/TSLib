# Reproduce a paper number

`./scripts` holds one script per model and dataset, with the settings of the published tables.

```bash
bash ./scripts/long_term_forecast/ETT_script/TimesNet_ETTh1.sh   # long-term forecasting
bash ./scripts/short_term_forecast/TimesNet_M4.sh                # short-term forecasting (M4)
bash ./scripts/imputation/ETT_script/TimesNet_ETTh1.sh           # imputation
bash ./scripts/anomaly_detection/PSM/TimesNet.sh                 # anomaly detection
bash ./scripts/classification/TimesNet.sh                        # classification
```

Some scripts set `CUDA_VISIBLE_DEVICES`; change or remove that line for your machine.

## Where the numbers land

The weights of every run are in `./checkpoints/<run name>/checkpoint.pth`. The numbers:

| Task | Where |
|---|---|
| Long-term forecasting, imputation | a line in `result_long_term_forecast.txt` or `result_imputation.txt`; `metrics.npy`, `pred.npy`, `true.npy` in `./results/<run name>/` |
| Anomaly detection | a line in `result_anomaly_detection.txt` |
| Classification | `./results/<run name>/result_classification.txt` |
| Short-term forecasting (M4) | forecasts in `./m4_results/<model>/`; the scores are printed once all six seasonal patterns have run |

## Before you quote a number

- **Read [what the numbers mean](protocol.md).** The evaluation protocol is the original library's, so numbers are comparable with published ones. Six of its choices are unusual, for example the classification accuracy is an upper bound.
- **Check the [changelog](../reference/changelog.md)** for the models you use. It names every fix that changes a model's results, and the known deviations: bugs that are left in on purpose, because the published numbers were measured with them.
- **Runs are seeded** with a fixed seed, so a rerun on the same machine gives the same number. Across machines and PyTorch versions small differences are normal.

## Your own experiment

A script is a list of `python run.py ...` commands. Copy one and change its arguments; all of them are in the [command line reference](../reference/cli.md). For your own dataset use `--data custom` with a CSV file as described in [train on a CSV file](../use/csv.md).
