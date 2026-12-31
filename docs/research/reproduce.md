# Reproduce a paper number

`./scripts` holds one script per model and dataset. Those of eight models follow [the settings of the models' authors](#scripts-with-the-authors-settings); the others have the settings upstream ships. These are not always those of the paper: compare them with the paper's table before you quote a number (the TimesNet scripts for ETTh1, for example, use a smaller width). The authors' code of MultiPatchFormer fixes `--d_model 256 --d_ff 512 --n_heads 16 --e_layers 1 --dropout 0.2`; the scripts here set 8 heads or leave them at the default, set no dropout, and take two layers for three horizons of ECL.

```bash
bash ./scripts/long_term_forecast/ETT_script/TimesNet_ETTh1.sh   # long-term forecasting
bash ./scripts/short_term_forecast/TimesNet_M4.sh                # short-term forecasting (M4)
bash ./scripts/imputation/ETT_script/TimesNet_ETTh1.sh           # imputation
bash ./scripts/anomaly_detection/PSM/TimesNet.sh                 # anomaly detection
bash ./scripts/classification/TimesNet.sh                        # classification
```

Some scripts set `CUDA_VISIBLE_DEVICES`; change or remove that line for your machine.

## Scripts with the authors' settings

These scripts train as the scripts in the authors' own repositories do, with the defaults of the authors' command line where a script leaves something out. TSMixer's repository has a script for horizon 96 of ETTm2, Weather, ECL and Traffic only and refers to its paper for the rest: those runs have the values of the paper's table 8. Their numbers differ from upstream's.

| Model | Scripts | Still with upstream's settings |
|---|---|---|
| WPMixer | all seven datasets | |
| TimeMixer | all seven datasets, M4 | |
| TSMixer | all seven datasets, window of 512, `--revin 1` | M4 |
| MICN | all nine datasets | M4 and the other tasks |
| Times2D | ETT, Exchange, ILI, Traffic, Weather | M4 (below); ECL, for which the authors publish no script |
| SegRNN | all seven datasets, window of 96 | |
| Koopa | ECL, ETTh2, Exchange, ILI, Traffic | ETTh1, ETTm1, ETTm2, for which the authors publish no script |
| Nonstationary Transformer | ECL, ETTh2, Exchange, ILI, Traffic, Weather | ETTh1, ETTm1, ETTm2, for which the authors publish no script; M4 and imputation |

Where a paper and its repository disagree, the scripts follow the repository:

- **TimeMixer, SegRNN, Koopa and Nonstationary Transformer:** the papers average three or five runs, the repositories' scripts start one.
- **TimeMixer:** the paper trains 10 epochs on ETT and 20 on Traffic, the repository up to 100 on ETTh2, ETTm1, ETTm2 and Traffic, and with 16 windows per batch instead of 128 on ETTh2 and ETTm1. The paper names Adam's default betas; the repository's one cycle moves the first one. The paper has two mixing layers for long-term forecasting, the repository three on Weather, ECL and Traffic.
- **SegRNN:** the paper's loss is the MAE, that of the repository's scripts for a window of 96 is the MSE. The paper keeps the rate for the first three epochs; the repository trains the first epoch at a 25th of it and the next three at the full rate.
- **WPMixer:** level, dropouts, learning rate and width for Weather at 720 differ between the two.
- **Koopa:** the paper has three blocks everywhere, the repository one to four.
- **Nonstationary Transformer:** the paper searches projectors of two layers with 64 to 256 units, the repository's scripts for Exchange and ILI also have 8, 16 and 32, one of them with one layer.
- **TSMixer:** at horizon 96 the repository has other sizes than table 8: two blocks of width 64 for ETTm2 (the table: 8 and 256), width 32 for Weather (64), four blocks of 64 for ECL (6 and 32), width 64 for Traffic (256).
- **Times2D:** the repository's traffic script forecasts 338 steps where the paper has 336; ours has 336. On M4 the repository's script trains one epoch at a rate that never moves. That is left out on purpose: ours keeps 100 epochs and `--lradj type1`.

What still differs from the authors' runs:

- **Incomplete batches:** the loaders of all but TSMixer's authors drop the last, incomplete batch in training and validation, some also in the test. Here every window counts, and the validation loss is the mean of the batch losses: a last batch of one window weighs as much as a full one. TSMixer's authors weigh every window equally. Another epoch can therefore be chosen as the best. This is about long-term forecasting: on M4 TimeMixer's authors keep every series too, and both validate on all of them together.
- **Times2D on Exchange, ILI and Traffic:** the authors' loader goes through all windows once per series in one epoch (8, 7 and 862 times), here once. Their one cycle has about as many times more steps.
- **TSMixer:** the authors train with the Adam of Keras, whose epsilon is 1e-7 and added before the bias correction; PyTorch's is 1e-8 and added after it.
- **Random numbers:** all draw others.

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
