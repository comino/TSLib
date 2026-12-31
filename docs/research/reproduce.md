# Reproduce a paper number

`./scripts` holds one script per model and dataset, with the settings upstream ships. They are not always those of the paper: compare them with the paper's table before you quote a number (the TimesNet scripts for ETTh1, for example, use a smaller width). The authors' code of MultiPatchFormer fixes `--d_model 256 --d_ff 512 --n_heads 16 --e_layers 1 --dropout 0.2`; the scripts here set 8 heads or leave them at the default, set no dropout, and take two layers for three horizons of ECL.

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
| Short-term forecasting (M4) | forecasts in `./m4_results/<model>/`, one row per series with its `id`; the scores are printed once all six seasonal patterns have run |

## One epoch of every task

A quick run through all five experiments, with the datasets `ETT-small`, `m4`, `PSM` and `Heartbeat` in `./dataset`. The second command writes `m4_results/TimesNet/Hourly_forecast.csv` over that of an earlier TimesNet run, and the printed scores then mix the two. To keep the earlier forecasts, first `mv m4_results/TimesNet m4_results/TimesNet_paper`.

```bash
# 1. Long-term forecasting
python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id test_long --model DLinear --data ETTh1 --features M --seq_len 96 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --train_epochs 1 --num_workers 2

# 2. Short-term forecasting (the hourly series of M4)
python -u run.py --task_name short_term_forecast --is_training 1 --root_path ./dataset/m4 --seasonal_patterns Hourly --model_id m4_Hourly --model TimesNet --data m4 --features M --e_layers 2 --d_layers 1 --d_model 16 --d_ff 32 --enc_in 1 --dec_in 1 --c_out 1 --top_k 5 --train_epochs 1 --batch_size 16 --learning_rate 0.001 --loss SMAPE --num_workers 2

# 3. Imputation
python -u run.py --task_name imputation --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id test_imp --model TimesNet --data ETTh1 --features M --seq_len 96 --e_layers 2 --d_layers 1 --d_model 16 --d_ff 32 --enc_in 7 --dec_in 7 --c_out 7 --top_k 3 --train_epochs 1 --num_workers 2 --label_len 0 --pred_len 0 --mask_rate 0.125 --learning_rate 0.001

# 4. Anomaly detection
python -u run.py --task_name anomaly_detection --is_training 1 --root_path ./dataset/PSM --model_id test_ad --model TimesNet --data PSM --features M --seq_len 100 --pred_len 0 --d_model 64 --d_ff 64 --e_layers 2 --enc_in 25 --c_out 25 --anomaly_ratio 1.0 --top_k 3 --train_epochs 1 --batch_size 128 --num_workers 2

# 5. Classification
python -u run.py --task_name classification --is_training 1 --root_path ./dataset/Heartbeat/ --model_id Heartbeat --model TimesNet --data UEA --e_layers 2 --d_layers 1 --factor 3 --d_model 64 --d_ff 128 --top_k 3 --train_epochs 1 --batch_size 16 --learning_rate 0.001 --num_workers 0
```

## Before you quote a number

- **Read [what the numbers mean](protocol.md).** The evaluation protocol is the original library's, so numbers are comparable with published ones. Seven of its choices are unusual, for example the classification accuracy is an upper bound.
- **Check the [changelog](../reference/changelog.md)** for the models you use. It names every fix that changes a model's results, and the known deviations: bugs that are left in on purpose, because the published numbers were measured with them.
- **Runs are seeded** with a fixed seed, so a rerun on the same machine gives the same number. Across machines and PyTorch versions small differences are normal.

## Your own experiment

A script is a list of `python run.py ...` commands. Copy one and change its arguments; all of them are in the [command line reference](../reference/cli.md). For your own dataset use `--data custom` with a CSV file as described in [train on a CSV file](../use/csv.md).
