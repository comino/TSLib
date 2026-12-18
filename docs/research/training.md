# Train with your own recipe

`run.py` trains every model the way the published tables were made: Adam without weight decay, a learning rate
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
| `--warmup_steps 500` | With either of the two: the rate first rises linearly, reaching `--learning_rate` at step 500. |
| `--clip_grad 1.0` | Scales a gradient whose norm is above 1.0 down to that norm, before every step. |
| `--init path/checkpoint.pth` | Starts from the weights of a checkpoint; the optimizer starts fresh. |

The two schedules count optimizer steps, not epochs: a run has `--train_epochs` × batches-per-epoch steps, and the
cosine ends at the last of them. Early stopping (`--patience`) can end a run before that; raise `--patience` if the
schedule should run to its end.

## Start from a checkpoint

`--init` reads a `checkpoint.pth` as a run writes it and loads every tensor whose name the model has. It prints one
line with what it loaded, which of the model's tensors the file did not have (they keep their fresh initialisation)
and which of the file's tensors the model has no place for. A tensor of the same name but another shape is an
error: a model built for 7 series does not take the input layer of one built for 3.

## What refuses these flags

- The other four tasks: their experiments do not have this recipe, and a flag that changed nothing would be worse
  than an error.
- Combinations that would change nothing: `--weight_decay` without `--optim adamw`, `--warmup_steps` with a
  schedule per epoch, `--lr_min` without `--lradj warmup_cosine`, `--init` with `--is_training 0`.

Mixed precision (`--use_amp`) with `--clip_grad` is written but was never run: it needs a CUDA device.
