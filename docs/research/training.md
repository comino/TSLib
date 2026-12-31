# Train with your own recipe

`run.py` trains the forecasting models the way the published tables were made: Adam without weight decay, a learning rate
that halves with every epoch from the third on, no warmup, no gradient clipping. That keeps the paper numbers reproducible. For your
own experiments, long-term forecasting takes another recipe, flag by flag. Without these flags a run is unchanged.

```bash
python -u run.py --task_name long_term_forecast --is_training 1 --model_id mine --model TSMixer \
  --data custom --root_path ./data/ --data_path mine.csv --features M --enc_in 7 --dec_in 7 --c_out 7 \
  --seq_len 96 --pred_len 96 --learning_rate 1e-3 --train_epochs 50 --patience 10 \
  --optim adamw --weight_decay 0.05 --no_decay_norm_bias \
  --lradj warmup_cosine --warmup_steps 500 --lr_min 1e-6 \
  --clip_grad 1.0
```

| Flag | What it does |
|---|---|
| `--optim adamw` | AdamW: the weight decay is decoupled from the gradient, each step shrinks a weight by rate × decay. |
| `--weight_decay 0.05` | The decay of AdamW. Left out, it is PyTorch's default, 0.01. |
| `--no_decay_norm_bias` | No decay on parameters with one dimension: biases and normalisation weights. |
| `--lradj constant` | The learning rate stays at `--learning_rate`. |
| `--lradj warmup_cosine` | The rate follows half a cosine from `--learning_rate` down to `--lr_min` (default 0) at the last step. |
| `--lradj TST` | One cycle, as the code of PatchTST, TimeMixer and Times2D trains: PyTorch's `OneCycleLR`, from a 25th of `--learning_rate` up to it and down to almost nothing. Adam's first beta moves against it, from 0.95 to 0.85 and back. Also for M4. |
| `--pct_start 0.2` | With `TST`: the share of the steps over which the rate rises. Left out, it is PyTorch's default, 0.3. |
| `--lradj segrnn` | The schedule of SegRNN's code: a 25th of the rate in the first epoch, the rate in the next three, then a fifth less with every epoch. |
| `--lradj micn` | The schedule of MICN's code: the rate for two epochs, then a quarter less with every epoch. |
| `--loss smoothL1` | Trains with the smooth L1 loss (squared below an error of 1, linear above), as the code of WPMixer does. Validation, and with it the choice of the epoch, keeps the MSE. |
| `--warmup_steps 500` | With `constant` or `warmup_cosine`: the rate first rises linearly, reaching `--learning_rate` at step 500. |
| `--clip_grad 1.0` | Scales a gradient whose norm is above 1.0 down to that norm, before every step. |
| `--init path/checkpoint.pth` | Starts from the weights of a checkpoint; the optimizer starts fresh. |

These schedules count optimizer steps, not epochs: a run has `--train_epochs` × batches-per-epoch steps, and the
cosine and the one cycle end at the last of them. Early stopping (`--patience`) can end a run before that; raise `--patience` if the
schedule should run to its end. With `--use_amp`, a step that mixed precision skips because its gradients overflow does
not count: the warmup keeps its length, and the run ends that many steps before the end of the schedule.

## Start from a checkpoint

`--init` reads a `checkpoint.pth` as a run writes it and loads every tensor whose name the model has. It prints one
line with what it loaded, which of the model's tensors the file did not have (they keep their fresh initialisation)
and which of the file's tensors the model has no place for. A tensor of the same name but another shape is an
error: a model built for 7 series does not take the input layer of one built for 3. Weights that a model was trained
with before a correction of its computation are refused as a whole, with the reason: they would forecast something else.

## What refuses these flags

- The other five tasks: their experiments do not have this recipe, and a flag that changed nothing would be worse
  than an error. M4 is the exception for `--lradj TST` with `--pct_start`.
- Combinations that would change nothing: `--weight_decay` without `--optim adamw`, `--warmup_steps` with a
  schedule per epoch, `--lr_min` without `--lradj warmup_cosine`, `--pct_start` without `--lradj TST`, any training flag with `--is_training 0`
  (except the schedule: the shipped scripts name one, and the same command tests the model), and a `--warmup_steps`
  that leaves the schedule no room (for `warmup_cosine` at least two steps after it). `--init` must name a file.

Mixed precision (`--use_amp`) with `--clip_grad` is written but was never run: it needs a CUDA device.

## What a run reports

`--report` writes `run.json` into `./results/<run name>/`, next to `pred.npy` and `true.npy`:

| Field | What it holds |
|---|---|
| `args` | every argument of the run |
| `revision` | the commit of the code: of a checkout (with `-dirty` if a tracked file differs from it), or the one `pip` installed from; `null` if neither is known |
| `seed`, `torch`, `threads` | the seed of the run, the PyTorch version and its number of threads |
| `history` | per epoch: `train`, `val` and `test` loss, as `run.py` prints them |
| `best_epoch` | the epoch whose weights were saved and tested |
| `val`, `test` | the errors of the saved weights on every window of the split: `mse` and `mae`, each also `_per_channel` and `_per_step`, and the number of `windows` |

The errors are in the units the test step uses: of the scaled data, or of the data itself with `--inverse`. With
`--features MS` they cover the target only. `history` holds the mean of the batch losses, as upstream computes it,
so its `val` can differ slightly from `val.mse`, which weighs every window equally. `history` is always in the
units of the scaled data, also with `--inverse`. With `--is_training 0` there
is no training: `history` and `best_epoch` are `null`.

A later run or test with the same run name replaces `run.json` and the results beside it, and without `--report` it
removes the old `run.json`. Copy a report you want to keep. If two runs of one name overlap, the folder can hold files of
both: give each its own `--des`. That does not help on M4, whose forecasts and scores go through
`./m4_results/<model>/` whatever the name: start overlapping M4 runs of one model in different working directories.

No window is left out of the test: the loaders keep an incomplete last batch.

## Seeds

`run.py` seeds Python, NumPy and PyTorch with 2021 before every call, as upstream does; `--seed` is the seed of the
data augmentation only. `--run_seed 7` seeds the run with another number, for every task. A call with `--itr 3`
seeds once and trains three runs one after the other, so the second run of a call is not the first run of another.
All three see the same augmentation, which starts again from `--seed`.

`--jitter`, `--scaling`, `--rotation` and `--magwarp` draw once for the whole training table of a forecast or an
imputation, also next to other switches. The switches that move values in time work on each input window alone, as every
switch does on each sample in classification: a window never sees its own targets, and every epoch draws anew. A window or
sample too short for a transformation stays as it is. `--dtwwarp` and `--shapedtwwarp` warp
a window towards a random earlier one, or a sample towards one of its class. `--spawner`, `--wdba`, `--discdtw` and
`--discsdtw` need classes and are refused outside classification. The last two practically never slice, unlike the
authors' code: that sets the length of a slice by the largest warp of a batch, and here a sample is augmented alone. Warps along a DTW
path are slow on long series: for one sample of 1751 steps (EthanolConcentration), `--dtwwarp` takes 0.4 s and
`--wdba` 15 s on one core, in every epoch.

With the same seed, on the same machine and with the same number of threads, two runs end with the same weights;
the tests check that for DLinear, iTransformer, PatchTST, TSMixer and Informer on the CPU. What still changes a result:

- **The number of threads.** Seeded runs with 1, 4 and 8 threads gave the same weights for DLinear and slightly
  different ones for iTransformer, TSMixer and PatchTST (after two epochs at most 4e-4 apart, PatchTST). `run.json`
  records the number; set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to fix it (where both are set, PyTorch
  follows `MKL_NUM_THREADS`).
- **Loader processes** for M4, which draws its samples inside them (`--num_workers`).
- **Another machine or PyTorch version.** Not compared.

`--deterministic` turns on `torch.use_deterministic_algorithms`: an operation that has no deterministic form
raises an error instead of running.
