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

- `--enc_in`, `--dec_in`, `--c_out`: the number of series in the file (here 3).
- `--freq`: the step of your data: `h` hourly, `t` minutely, `d` daily, `w` weekly, `m` monthly.
- `--target`: one of your columns; it only matters with `--features S` or `MS` (forecast one series).

The command uses the first 70 % of the rows for training, the next 10 % to pick the best epoch and the last 20 % as the test. It prints the test error (`mse`, `mae`) on scaled data.

## What it writes

| Path | Content |
|---|---|
| `checkpoints/<run name>/checkpoint.pth` | the trained weights |
| `results/<run name>/pred.npy`, `true.npy` | forecasts and truth on the test part |
| `test_results/<run name>/` | plots of some test windows |
| `result_long_term_forecast.txt` | one line per run with its errors |

The command line tests on the end of your file; it does not forecast beyond it. For the steps after your last row, use [Python](forecast.md).

All arguments: [command line reference](../reference/cli.md).
