# Train on a CSV file

Without writing Python, the command line trains and evaluates a model on a file of yours.

## The file

A CSV file with a column `date` and one column per series:

```
date,temperature,pressure,load
2024-01-01 00:00:00,3.1,1012.4,0.52
2024-01-01 01:00:00,2.9,1012.1,0.49
```

## The command

Install the package with the `plot` extra, then:

```bash
python -m tslib.cli --task_name long_term_forecast --is_training 1 --model_id my_data --model DLinear --data custom --root_path ./ --data_path my_data.csv --features M --target load --freq h --seq_len 96 --label_len 48 --pred_len 24 --enc_in 3 --dec_in 3 --c_out 3 --train_epochs 10
```

- `date`: any format that pandas reads, as text. Dates without separators are read by their digits: `20240101`, `2024010112`, also with minutes and seconds, one length for the whole column; with a yearly `--freq` also `2024`. Other numbers, such as a count or Unix time, are refused.
- `--features`: `M` forecasts all series from all series, `S` one series from itself, `MS` one series from all.
- `--enc_in`, `--dec_in`, `--c_out`: the number of series the model sees: all of the file with `M` (here 3), 1 with `S`.
- `--freq`: the step of your data: `h` hourly, `t` minutely, `d` daily, `w` weekly, `m` monthly, `A` or `YE` yearly. Yearly dates carry no calendar feature: the models get one column of zeros for it, which iTransformer and others that treat a feature as a series read as an extra series of zeros.
- `--label_len`: the last steps of the window that the decoder starts from, at most `--seq_len`. The default is 48: pass a smaller one with a shorter window.
- `--target`: must name one of your columns. With `S` and `MS` it is the series that is forecast. The command moves this column to the end: in `pred.npy` and `true.npy` it is the last series.

The command uses the first 70 % of the rows for training, the next 10 % to pick the best epoch and the last 20 % as the test. It scales every series with the mean and standard deviation of the first 70 %, and prints the test error (`mse`, `mae`) on scaled data.

The 10 % have to hold one forecast: the file needs about ten times `--pred_len` rows, for this command at least 231 rows.

## What it writes

| Path | Content |
|---|---|
| `checkpoints/<run name>/checkpoint.pth`, `config.json` | the trained weights; the run's arguments and scaling |
| `results/<run name>/pred.npy`, `true.npy` | forecasts and truth on the test part |
| `test_results/<run name>/` | plots of some test windows |
| `result_long_term_forecast.txt` | one line per run with its errors |

The command line tests on the end of your file; it does not forecast beyond it. For the steps after your last row, use a `Forecaster` in [Python](forecast.md).

To use the trained model from Python, with the scaling of the run: [`load_model`](save.md).

Two runs whose `<run name>` is the same share these folders, for example two that differ in `--run_seed` or `--learning_rate` only. Each tests and prints the errors of its own weights, but the folders keep the files of the one that wrote last: give each its own `--des`.

All arguments: [command line reference](../reference/cli.md).
