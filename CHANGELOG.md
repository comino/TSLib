# Changelog

What this fork changes against [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library),
newest first. The fork started from upstream `4e938a1` (2026-04-18).

## Unreleased

Tools:

- `--report` writes `run.json` next to a long-term forecasting run's results: its arguments, the commit of the code, the losses of every epoch, the epoch of the saved weights, and the errors on every validation and test window overall, per channel and per step. `--run_seed` seeds a run with another number than upstream's 2021, for every task, and `--deterministic` turns on PyTorch's deterministic algorithms.
- Long-term forecasting takes a training recipe of your own, flag by flag: `--optim adamw` with `--weight_decay` and `--no_decay_norm_bias`, the schedules per optimizer step `--lradj constant` and `--lradj warmup_cosine` with `--warmup_steps` and `--lr_min`, `--clip_grad`, and `--init` to start from a checkpoint's weights. Without these flags a run trains as before. The other tasks refuse them, and an unknown `--lradj` is refused at the start of a long-term forecasting training instead of failing after its first epoch.
- `Forecaster.fit` prints after its first steps how long an epoch will take, and for a long one that a smaller `d_model` is faster.
- A run starts no loader processes unless `--num_workers` is given (upstream: 10): the data of every dataset lies in memory, and extra loader processes are started again on every pass. One epoch of DLinear on a table of ETTh1's size took 0.4 s without them and 2.2 s with 10; where processes are started by spawn, as on macOS and Windows, 41.9 s (measured on Linux with that start method). No result changes: M4 and classification with augmentation, which draw random numbers per sample inside the loader processes, keep upstream's 10; everywhere else the count does not reach the result.
- `benchmarks/speed.py` measures a training step and a forecast of 30 of the 35 forecasting models at two widths (TimesNet and MambaSimple at one), and loading with several numbers of processes; the documentation has a page with its numbers.
- The plots of the test step close their figure.
- `tslib.Forecaster(name, pred_len).fit(frame).predict()` trains a forecasting model on a pandas DataFrame (one column per series) and returns the steps after its end as a DataFrame in the units of the data. It scales, builds the calendar features from a date index, holds back the newest fifth of the steps for early stopping, and saves and loads itself in the format of a run. Its training is not `run.py`'s: the learning rate is constant at 0.001; with `run.py`'s defaults a forecast on a table of 700 rows was worse than repeating the last value. `run.py` and the experiments are unchanged.
- `tslib.load_model(folder)` rebuilds the trained model of a `run.py` run from its folder under `./checkpoints`, with the run's arguments and the mean and standard deviation the run scaled or standardised its data with (none for M4). Every run that trains writes them as `config.json` next to `checkpoint.pth`, whose format is unchanged. The experiments load a checkpoint onto the device of the run, so one trained on a GPU loads on a machine without one.
- FiLM, LMSAutoTSF, MICN and MSGNet no longer choose a device themselves. FiLM and LMSAutoTSF put tensors on a GPU whenever the machine had one, also in a model built or run for the CPU, which then failed on its first call. Results do not change. Still open: the pretrained models Chronos, Chronos2, Moirai and TimesFM name `cuda` themselves.
- Model registry (`tslib/registry.py`): for every model its tasks, the package it needs and the arguments it cannot run without. `tslib.list_models(task)` reads it. `build_model` and the experiments behind `run.py` refuse a task a model does not offer and name the tasks it offers: 35 combinations among the 34 models the tests can build, each of which raised, returned `None` or gave a wrong shape with every setting tried. The entries of Koopa, Mamba, MambaSingleLayer and the seven pretrained models come from reading their code. A `--model` without a model file and a `--task_name` that is no task are refused the same way (an unknown task name used to start the long-term experiment). A model file without an entry runs as before. `run.py`'s defaults and the results of its runs stay as they were. One kind of run that finished is refused on purpose: zero-shot evaluation of a model without pretrained weights (PAttn, LMSAutoTSF, Times2D), whose number came from an untrained model.
- `build_model(name, seq_len=..., pred_len=..., enc_in=...)` builds a model that forecasts from those three arguments. Where the caller passes nothing, `dec_in` and `c_out` follow `enc_in` when the caller names neither and the task is not classification (they stayed at 7; TiDE keeps 7 for `c_out`, its decoder width; MICN and TimeFilter need `c_out` in classification too and get it), a `label_len` longer than the window is half the window (it stayed at 48), a model that fails on `run.py`'s default takes the registry's value (TimeMixer, ETSformer, SegRNN, Times2D, MICN), and a model without `run.py`'s default task (KANAD, MambaSingleLayer, the pretrained models) is built for its own. Limits of single models remain, for example MultiPatchFormer forecasts only from a window of 96 steps.
- Package: the code is one installable package, `tslib`. `pip install "git+https://github.com/comino/TSLib.git"` installs it with its core dependencies, and `from tslib import build_model, forecast` then works from any folder; packages single models need are extras (`pyproject.toml`); it requires pandas 2, since the data loaders do not run on pandas 3 yet. For this `models/`, `layers/`, `utils/`, `data_provider/` and `exp/` moved under `tslib/` and the code of `run.py` to `tslib/cli.py`: an import `from models.X` becomes `from tslib.models.X`, and `from run import build_parser` becomes `from tslib.cli import build_parser`. `run.py` stays as the entry of the scripts, which run unchanged; without a clone the same command line is `python -m tslib.cli`. No model's numbers change.
- `tslib.build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7)` returns the model that `run.py --model iTransformer` trains, with the command line's defaults; `tslib.default_args()` returns those defaults. The arguments are defined in `tslib.cli.build_parser()`.
- `tslib.forecast(model, x)` returns the forecast for a batch of windows: it builds the decoder input as the experiments do and cuts the output to the horizon. Tested on 33 forecasting models: all but those that download weights, Koopa (reads data when built) and Mamba (needs `mamba_ssm`).
- Light core: the package's dependencies (numpy, pandas, scikit-learn, scipy, einops, plus PyTorch) are enough to build the models, forecast and load local files. reformer-pytorch, matplotlib, sktime, datasets and huggingface_hub are imported when used; unused imports of matplotlib, patool and tqdm are gone. Before, every attention model needed reformer-pytorch and every data loader sktime and the Hugging Face packages.

Speed:

- Kernel-1 convolutions run as linear maps (`PointwiseConv1d`, 21 places: the feed-forward layers of the Transformer and Autoformer families, TimeXer, MSGNet, MICN, SCINet, Times2D, KANAD, MultiPatchFormer). Same weights and parameter names, so checkpoints stay valid; outputs differ in the last bits (1e-7), and a run with the same seed draws the same dropout masks. Forward and backward pass on CPU, without the optimizer step, median of 15 (`benchmarks/pointwise_conv.py`: batch 32, window 96, `d_model` 128, torch 2.5.1), times faster:

  | Model | Apple Silicon, 1 thread | x86 Linux, 1 thread | x86 Linux, 4 threads |
  | -- | -- | -- | -- |
  | Transformer | 2.9 | 1.06 | 1.12 |
  | iTransformer | 5.5 | 1.05 | 1.09 |
  | Autoformer | 2.9 | 0.99 | 0.99 |
  | TimeXer | 4.4 | 1.04 | 1.03 |

  The gain is on Apple Silicon; on x86 Linux it is within the noise. Not measured on a GPU.

Models as their authors published them. The forward pass of the library's models was compared with the paper and the authors' code. The thirteen models below differed and were corrected: with the same weights copied into both, each now gives the output of the authors' code up to rounding. **Their results change**, on every task unless noted, and no longer equal upstream's. Checkpoints from before are refused, unless noted, with a message that says why, and the model keeps the weights it had: train again, or load them with the version that trained them.

- **PatchTST** has BatchNorm after each residual and learned positions; it had LayerNorm and fixed sinusoids. Dropout falls on the attention's projected output, there and again before the residual, and no longer on the attention weights. `--dropout` is no longer applied to the finished forecast or reconstruction, which pulled the values towards the window's mean: `--head_dropout` (default 0, as in the authors' scripts) sets that now; it was ignored. The projection of a patch has a bias, as in the authors' code. With two or more encoder layers, each layer adds the attention scores of the one before to its own (residual attention), as the authors' supervised code does; the paper does not mention it.
- **PAttn** is one attention layer with residual and norm, with projections without bias; it had a feed-forward part as well. `--d_ff` and `--activation` no longer affect it.
- **Informer**'s decoder reads the encoder with full attention; it was ProbSparse, which gave most steps the plain mean. Its value and time embeddings have a bias.
- **Crossformer** fills up a window that is no multiple of 12 steps in front, with its first step, and reads a forecast from the first step of its segments; it filled up behind the newest step and returned the last steps. Its embedding is the authors': a projection with a bias and the learned positions; it had no bias and added a fixed sinusoid, so new training runs give other results. Old weights are refused only where the window or horizon is no multiple of 12 (most M4 groups, MSL); all others load and forecast as before, up to rounding.
- **TSMixer** normalises each step and channel over the batch before both MLPs of a block, as Keras does, has one layer over time instead of two, dropout after the hidden activation too, and Keras's start values. `--d_model` is the width of the feature MLP alone.
- **MICN**: the feed-forward layers have their ReLU and dropout and no extra normalisation before them, and start from the authors' values; they were one linear map. The value and time embeddings have a bias, which matters in training with dropout. Imputation reads the calendar of the window; it was dropped. Imputation, anomaly detection and classification no longer depend on `--pred_len`: with the default of 96 the global convolution shrank to one position for windows of about 96 steps, without an error, and shorter windows stopped with one. Runs with `--pred_len 0`, as in the scripts, are not affected by that.
- **WPMixer** normalises the window and each wavelet series with a learned scale and shift per channel; the branches had no normalisation and the outer one learned nothing. Its scripts train with the authors' tuned wavelet, level, expansion factors, stride and embedding dropout, which never reached the model. New options `--wavelet`, `--level`, `--tfactor`, `--dfactor` and `--embedding_dropout` (default: the value of `--dropout`), and WPMixer reads `--stride` (one number). The other defaults are the former fixed values. For weather at horizon 720 the script follows the authors' script, which differs from the paper's table.
- **MultiPatchFormer**: every channel attends to every channel; a channel saw only those before it. The attention over time stays causal, as the authors' is. The window is normalised with a learned scale and shift per channel, and attention weights are no longer dropped in training.
- **KANAD**: the time basis is cos(2πni/T), the harmonics of the window; the order divided instead of multiplying. An order of 1 is unchanged. Older checkpoints carry their basis and reconstruct as before. Windows such as 49 steps no longer crash.
- **Pyraformer**: the attention has its residual, dropout and LayerNorm; without them the window reached the output only through the attention. Forecasts are read from a step of zeros behind the window that carries the first future time features. Biases and start values are where the authors have them. Time features of the horizon without those of the window are refused, and the other way round.
- **ETSformer** embeds its input with a causal convolution alone; it used a circular one plus positions and time features. It no longer reads the calendar. With `--use_amp` its Fourier transforms run in full precision; CUDA refused window lengths that are no power of two.
- **FEDformer** adds no positional encodings, and its cross-attention takes the complex tanh of its scores (Fourier and wavelet version). With `--label_len 0` the decoder's queries always include frequency 0; without it a forecast could ignore the window except for its mean. With `--label_len 0`, a checkpoint whose decoder frequencies lie beyond the horizon's spectrum, or whose decoder queries lack frequency 0, is refused. A decoder of very few steps whose drawn frequencies all lie beyond its spectrum is refused when the model is built: its forecast would not read the window. With `--use_amp` the frequency products are computed in full precision.
- **TemporalFusionTransformer** computes what the authors' code does, but for the normalisation per window and a point forecast instead of quantiles. Corrected: the embeddings (one linear map with bias per value), the gated residual networks behind the variable selection, the dropouts on the attention heads and before the gates, the LSTMs' static start states, LayerNorm's epsilon and all start values. Static series are no longer scaled per window, which turned them into zeros.

A fourteenth model changes in new training only:

- **TiDE** starts its dense layers from the authors' values (Glorot uniform, no bias) and normalises with their epsilon of 1e-3. Newly trained models differ; existing checkpoints load and forecast exactly as before.

Models with pretrained weights:

- TimeMoE and Sundial forecast with the pinned `transformers` 4.57.3; every forecast crashed (`'DynamicCache' object has no attribute 'seen_tokens'`). Their wrappers run the authors' rollout without the cache, and with the real weights the forecasts equal those of the authors' code on 4.40.1 up to rounding. They need `transformers` 4.40 or a newer 4, which the extra asks for; other versions are refused, since version 5 loads both and forecasts NaN. The code that comes with their weights is loaded from a fixed commit.
- **Changes results:** TimeMoE normalises a window with the standard deviation of a sample, as its authors' README does, not of a population.
- **Changes results:** TimesFM forecasts can fall below the training mean. The package's floor at 0, meant for series that cannot be negative, acted on standardised data. This affects windows that lie wholly above the training mean. Horizons above 1024 steps work: a quantile head whose output was never used refused them.
- **Changes results:** zero-shot evaluation with `--data m4` forecasts the held-out horizon of every series from the end of its history, one series at a time, as the authors evaluate. Before, it cut windows inside the held-out steps and scored padding zeros. `--pred_len` follows the seasonal pattern, and a series without the whole horizon in `test.npz` is refused by name.

- `requirements.txt` pins `timesfm` 3.0.2, and the extra asks for 2 or newer: 1.3.0 lacks the TimesFM 2.5 classes the model uses. The requirements now install on Python 3.11 to 3.13.
- TiRex forecasts with `--pred_len 1`; it crashed with an `IndexError`.
- TimeMoE forecasts from a history of a single value; it returned NaN.
- Zero-shot evaluation of a table works with a `--seq_len` shorter than `--label_len`, whose default is 48; it stopped while loading the first batch. The start tokens are cut to the window. The pretrained models do not read them, so no forecast changes.

Found on the way, no result changes:

- PatchTST and PAttn pass a gradient on to their input, with mean and deviation held fixed as in the authors' code; it stopped with an error.
- The recipe for a saved run in the documentation knows business days from the run's `--freq`, also written `1B` or `2B`, and refuses business hours; it named wrong future dates.

Scripts with the settings of the models' authors:

- **Changes results:** the scripts of WPMixer, TimeMixer, TSMixer, MICN, SegRNN, Times2D (all but ECL and M4), Koopa (ECL, ETTh2, Exchange, ILI, Traffic) and Nonstationary Transformer (ECL, ETTh2, Exchange, ILI, Traffic, Weather) train with the settings of the models' authors. On M4 only TimeMixer does; Times2D's Quarterly script there takes the authors' patience of 10, nothing else. The defaults of the command line are unchanged.
- **Changes results:** new trainings of Times2D start with small random position codes (uniform, ±0.02), as in the authors' code, instead of zeros. Saved checkpoints forecast as before.
- `--lradj TST` with `--pct_start`: PyTorch's one-cycle schedule per optimizer step, for long-term forecasting and M4. `--lradj segrnn` and `--lradj micn`: the schedules of the SegRNN and MICN repositories, for long-term forecasting.
- `--loss smoothL1` for long-term forecasting: trains with the smooth L1 loss, validation keeps the MSE.
- TSMixer: `--revin 1` adds the reversible instance normalisation of its paper. SegRNN: `--channel_id` and `--revin`; in imputation `--revin 1` normalises by the observed steps. MICN: `--conv_kernel`.
- Koopa: `--dynamic_dim`, `--hidden_dim`, `--hidden_layers` (2 or more), `--num_blocks`, `--koopa_seg_len`, `--multistep`.
- `--lradj TST` is refused in tasks that do not train with it; `--is_training 0` accepts every schedule of long-term forecasting. A `Forecaster` refuses `pct_start`, as it does the other settings of a run.
- `docs/research/reproduce.md` lists which scripts follow the authors and what still differs from their runs: incomplete batches, Times2D's repeated windows, Keras' Adam, random numbers.

Older bugs, found while the models were compared, most of them upstream's too:

- **Changes results:** TimeFilter's classification cuts each series into patches of its own when `--patch_len` does not divide the length; the last patch is padded. Before, a patch could mix two series. Checkpoints trained with such lengths are refused; others load as before.
- **Changes results:** imputation of a file with gaps: a gap is shown to the model as missing and is never scored, in training or in the test. Before, the errors were NaN. A series without any value in the training part is refused by name. Files without gaps give the same numbers.
- **Changes results:** SMD windows lie side by side for every `--seq_len`, so each step counts once; a rest shorter than a window is left out. Before, the step was always 100. Results with `--seq_len 100` are unchanged.
- **Changes results:** dates without separators (`20240101`, `2024010112`, also with minutes and seconds) are read as dates, whether stored as numbers or as text; they were read as nanoseconds since 1970. All dates of a split have one length. With a yearly `--freq`, years alone (`2024`) are read too. Other numbers, among them impossible times, mixed lengths and a split without a date are refused.
- A run tests the weights it trained, also when another run of the same name writes to its checkpoint folder meanwhile. Their result files can still be mixed when they overlap: give each run its own `--des`. That does not help on M4, whose forecast files and printed scores go through `./m4_results/<model>/` whatever the name; start such runs in different working directories. `--train_epochs 0` is refused instead of testing an older checkpoint.
- Two runs of one name that start at the same time no longer stop because the other one created a folder first.
- Long-term forecasting refuses a `--label_len` longer than `--seq_len` with a clear message; it stopped while stacking the first batch.
- `--loss` is refused where the task does not train with it; it was ignored. Short-term forecasting takes MSE, MAPE, MASE and SMAPE, long-term forecasting MSE and smoothL1; the other tasks have one loss each.
- `--use_amp` is refused by the tasks that ignored it. Long-term and zero-shot forecasting support it, and so does WPMixer on M4, whose wavelet layers use it themselves.
- SMAPE is no longer finite for a forecast that is NaN or infinite, so a diverged M4 model cannot replace a good one. Its gradient is finite where forecast and target are both 0.
- Time stamps with a zone may cross a clock change (`+01:00` and `+02:00` in one column) with `--embed timeF`; the loader stopped.
- The recipe for forecasting with a saved run (`docs/use/save.md`) refuses business days that are other days in UTC; it could continue them on a weekend.
- Threads can share a `Forecaster`: the normalisation layer keeps nothing of a call. `Normalize` (`tslib/layers/StandardNorm.py`) now returns its statistics with `norm` and takes them with `denorm`; a model of your own that uses it needs both.

Bugs found by a review of the whole fork, by a second AI model and with every finding checked again. Every fix of the code has a test that fails without it, and was read against the paper and the authors' code. Of 351 fingerprints (weights, forecasts and gradients of the models the tests can build, on every task), only TimeFilter's moved, and the last bits of FiLM's fixed matrices, which leave its forecasts and gradients as they were.

Results change in:

- **Imputation, every model:** validation and test score their own split only, and all of it. The loaders put the `--seq_len` rows before a split into its first windows, training rows among them, and left out its last `--pred_len` rows, which imputation does not use. A batch in which no value was masked is skipped; it made the epoch's loss NaN, which it still is if no value of the whole split was masked. The training windows and all other tasks are unchanged.
- **TimeFilter:** the router is trained. Its routing loss was computed and dropped; every training loop now adds it with the authors' weight of 0.05, and the reported losses stay the criterion alone. In a loop of your own use `tslib.utils.auxiliary.with_auxiliary`. An edge that the router or the KNN step excludes gets no weight, as the paper's filtered graph demands (equations 12 to 14; a node that loses every edge keeps itself); the authors' code leaves it a share of the softmax. `--top_p 0` keeps the edges of the best filter (equation 9). Older checkpoints load but forecast differently; a classification one whose `--c_out` was not the number of channels no longer loads.
- **Autoformer** with an odd encoder or decoder length finds the right lags, as the authors' code does; about half of all lags were one too low. It takes at least one lag and at most as many as there are steps; on one or two steps it took none, and a large `--factor` on a short decoder crashed.
- **`--label_len 0`** in Autoformer, FEDformer and Nonstationary Transformer starts the decoder from no step; it got the whole window, and crashed with time features. FEDformer's wavelet version (Python only) reads the encoder on a decoder of one or two steps; it ignored it.
- **Koopa** with a horizon that does not divide the window subtracts its reconstruction in the right place; it was shifted by the padding.
- **TimeMixer** with `--channel_independence 0` no longer mixes steps and series in imputation and anomaly detection.
- **Times2D trained on a GPU** trains and saves the two weights of its derivative heatmaps; they stayed at random values and were missing from the checkpoint. Such a checkpoint is refused with a message: train again (`--init` takes its other weights and names the missing ones).
- **Anomaly detection** with `--features MS` trains the reconstruction of every channel, as `M` does; it compared the last output channel with all input channels.
- **`--use_amp`** with `--lradj constant` or `warmup_cosine`: the schedule no longer advances on a step that mixed precision skips.
- **M4 scores** match forecasts and Naive2 to the series by id, and refuse missing or repeated ones. The first column holds the ids if it is called `id` or is text. A file without ids is read in the order of the data and needs one row per series. Numbers change only where a file was in another order than the data or lacked a series.
- **Augmentation in forecasting and imputation:** `--permutation`, `--randompermutation`, `--timewarp`, `--windowslice` and `--windowwarp` work on each input window alone and draw anew in every epoch. They moved values across the whole training table, which could put a window's targets into its input. `--jitter`, `--scaling`, `--rotation` and `--magwarp` still draw once per training table there, also next to the others.
- **Guided augmentation:** `--dtwwarp` and `--shapedtwwarp` warp towards another training sample, and `--spawner`, `--wdba`, `--discdtw` and `--discsdtw` pair a sample with others; they had no partner and changed nothing, or only added noise or a slice. The last four need classes: `run.py` refuses to train with them on every other task, M4 and anomaly detection included. `--wdba` adds up every step that DTW aligns more than once; it kept only the last one.
- **`--seed`** controls the augmentation in classification again, whatever the number of loader processes. Augmentation in forecasting no longer resets NumPy's generator, which changed FEDformer's later `--itr` runs.
- **`Forecaster`:** the frequency an index carries always decides its step; without one it is read from the dates, and refused where they are too few to tell. A few business days are no longer read as calendar days, and `24h` across a clock change continues in hours, not days. A frequency that no name says in full is refused, such as a calendar with holidays, however far away or long past they are. `predict` refuses a frame whose own frequency would go on with other dates.
- **`Forecaster.fit`** splits exactly at the share as written: 90 rows with `validation=0.3` train on 63, not 62. The default share is unchanged.
- **`ECL_script/FiLM.sh`** forecasts all 321 series, as the authors' script does; it passed one series to a model built for 321.

Saving and loading:

- `load_model` returns the scaling in double precision (single on an Apple GPU); it was rounded, which mattered for series with a large mean and a small spread. `tslib.forecast` takes windows scaled with it. A direct call of the model needs `.float()` now: without it, it stops with an error about the type.
- `Forecaster.save` keeps the type of a column label (dates, times, periods, intervals, tuples). It refuses, before it writes, a label that would not come back equal: NumPy dates, dateutil time zones, `datetime` with a named zone. Files saved before still load.
- A run writes `config.json` together with `checkpoint.pth`, no longer before the training, and records the checkpoint's hash in it. A refused, interrupted or overlapping run could leave one model's weights beside another's scaling, and `load_model` then forecast in the wrong units. `load_model` and `Forecaster.load` now refuse a pair that does not belong together, also after `checkpoint.pth` was changed by hand. Folders from before load as they did, unless their `config.json` is replaced while they are read. The folder of a Koopa run with one of the four switches that need classes no longer loads.
- `--is_training 0` reads checkpoints of several GPUs on one device and the reverse, in all five experiments.
- Koopa saves its frequency mask in the checkpoint. An older checkpoint of Koopa without them still loads, and says that they cannot be recovered and forecasts may differ.
- New results of a long-term forecasting run remove the `run.json` of an earlier run in the same folder. Runs whose arguments are a `dotdict` save them; `config.json` and `run.json` were empty.

Runs that stopped, or models that gave NaN:

- Imputation: what a masked step holds (NaN, for example) no longer reaches the output, in all 24 imputation models. A series without an observed step no longer gives NaN in PatchTST, TimesNet, TimeMixer and Nonstationary Transformer; a `run.py` run whose mask hid a whole series of a window reported NaN there and now gives numbers. In the experiments, which put zeros there, it changes no result where every series has an observed step.
- Koopa forecasts as far as its window or further (96/96, the defaults, stopped) and reads windows of odd length. TimeMixer runs on windows whose scales have an odd length, such as 100 steps. Informer runs when distilling shortens the window to one step, in batches of more than one window. MultiPatchFormer forecasts any horizon. FiLM and FEDformer run in double precision.
- ETSformer no longer mixes CPU and GPU tensors, and WPMixer's wavelet filters move with the model, so it runs on any GPU and on a Mac (tested with stand-ins, not on a GPU).
- Mamba and MambaSingleLayer run from the command line without `--d_ff`: the state then has 16 values, `mamba_ssm`'s default. An explicit 2048, `run.py`'s default for the other models, counts as not given. More than 256, the limit of its CUDA kernel, is refused when the model is built.
- MICN and TimeFilter take the number of channels from the data in classification; MICN keeps `--c_out` for data with one channel, so that its checkpoints load.
- M4 tests with fewer than 10 series in a pattern, trains SCINet, downloads into `--root_path` and fetches `submission-Naive2.csv`. Its forecast files keep the series ids in a column `id`.
- `--inverse` works when `--c_out` neither equals nor divides the number of series, and scales back in 32 bits under mixed precision. A model whose number of outputs does not fit the number of series is refused with the name of the argument.
- Classification loads in processes started by spawn (macOS, Windows) and augments series of different lengths. Augmentation takes series and windows of any length; one too short for a transformation stays as it is.
- `--freq` takes the yearly names of pandas (`A`, `Y`, `YE`, `YS`, `YE-DEC`, `2YE`) with `--embed timeF`, except the 52/53-week fiscal years; an invented one such as `YE-FOO` is an error. `time_features` also takes a pandas offset.
- Imputation runs with a `--label_len` longer than `--seq_len`, such as the default 48 with `--seq_len 20`; its batches could not be stacked.
- Early stopping counts epochs whose validation loss is NaN or infinite, so a diverged run stops. Classification stops on the accuracy, not on the loss.

Options, errors and scripts:

- LMSAutoTSF does not read `--down_sampling_*` and Times2D does not read `--stride`: both are fixed as in the authors' code. The help and the models page say so, and their scripts no longer pass them. No result changes.
- Classification reads the data set in `--root_path` whatever `--model_id` is and however its files are capitalised. Both splits come from the same data set. A missing local file, or two files for one split, is an error that names them; the loaders took the remote data set without a word.
- Refused with a message: a split shorter than a window, `--clip_grad nan`, a `--lr_min` that is not finite, `build_model` for classification without `num_class`, TemporalFusionTransformer without time features.
- `padding_mask` works without a length, with length 0 and for series beyond 32767 steps. ProbSparse attention returns one row per query when `output_attention` is set, in the precision of its input. `build_model` answers a dotted unknown name with the list of models and no longer recommends imputation for PAttn.
- DLinear takes `individual` as a constructor argument again, as upstream does. `Decomposition` and `WPMixerCore` lost their `device` argument; the arguments after it are keyword-only, so an old positional call fails instead of shifting.
- The two augmentation scripts name the switch in `--des`: their runs overwrote each other's results.
- The WPMixer scripts for electricity, traffic and weather run; they named datasets that do not exist. All WPMixer scripts and `ETSformer_M4.sh` read from `./dataset`. A test runs every script that calls `run.py` with a recording `python` and checks flags, models, tasks, datasets, folders and sizes.
- FiLM no longer hangs when it is built in a process that has had loader processes, as the second run of `--itr` has on M4: scipy's solver does not return there on several threads, so it runs on one (`threadpoolctl` is a dependency now, which scikit-learn already brought).
- The package requires PyTorch 2.3 and einops 0.5 or newer; CI runs the oldest versions. `requirements.txt` needs Python 3.11. The Docker image imports `tslib` from any folder. `benchmarks/speed.py` runs without matplotlib and trains TimeFilter with its routing loss.
- Documentation: the page on saving is one recipe that repeats a run's forecast for M, MS and S, with the run's own dates (business days, or dates with a UTC offset) and with every series of a run with `--c_out 1`; the walkthrough runs M4 and says which results it overwrites; the TimesNet tutorial matches the package, its early stopping and inverse scaling included, and a test runs its cells. Its loader draws the augmentation of a window once, not in every epoch.
- Documentation: the anomaly threshold is a percentile of the training and test errors together, as in the Anomaly Transformer's code; its paper takes a validation set.

Bugs found by a hunt for failing tests (six hunters wrote tests against the help texts, the papers and the authors' code; three verifiers tried to refute each finding). Each fix has a test that fails without it. The fixes that change results are marked; for the others, initial weights, forecasts and gradients of the 33 forecasting models and the output of the forecasting loaders are bit-equal to before.

- Runs that stopped: `--embed fixed` and `--embed learned` in the ETT and custom loaders (pandas 2); `--gpu_type mps` after its first run; `short_term_forecast` with the default `--loss MSE`; `--permutation` and `--randompermutation` with segments of unequal length (NumPy 1.24 and later); WPMixer with `--features MS --c_out 1`.
- Options that were ignored or misread: `--is_training 0` loads from `--checkpoints`, no longer always from `./checkpoints/`; the ETT loaders honour `--target` with `--features MS`; `--use_dtw` warps the time steps of a multivariate forecast and no longer strings its channels into one series; FreTS takes `--channel_independence 0`; `--freq 15min` with `--embed fixed` or `learned` uses the minute (ETT minute and custom loaders, TemporalFusionTransformer included).
- TiDE with three or more encoder or decoder layers gives each layer its own weights; they were one shared block. One and two layers are unchanged.
- TimeMixer: `--decomp_method dft_decomp` keeps each series' strongest frequencies (it erased the first window of a batch and took one threshold for the whole batch); `--down_sampling_method conv` trains and saves its convolution (it was a new random one in every forward pass). No script uses either.
- Early stopping keeps the best checkpoint when the validation loss turns NaN; it overwrote it.
- FEDformer saves its randomly selected frequency modes in the checkpoint, so a checkpoint reproduces the model outside the run that wrote it.
- Informer with `--n_heads 1`: ProbSparse attention no longer mixes the windows of a batch.
- UEA classification indexes the test split's classes as the training split does; a test split that lacked a class got other indices. A test split with a class the training split lacks is refused.
- **Changes results:** UEA classification with augmentation flags. The augmentation reseeded on every sample: each sample got the same noise in every epoch, and `--permutation` did nothing at the default seed. Samples now get their own draw. This fix left forecasting augmentation as it was.
- Fixed though no run reached them then: the `CORR` metric's denominator, the band of `shape_dtw`, and the class pairing of the guided augmentations.

Fixed where TSLib's own code was wrong, measured against the authors' code or a sibling model in this library. Each **changes results** of the model or dataset it names; how far a benchmark number moves is not measured:

- Pyraformer: the encoder passed `--dropout` as the embedding type, so the time features were lost and `--freq` and `--dropout` did not reach the embedding.
- Informer: ProbSparse attention returned its axes in another order than its caller reads. The authors' code returns the caller's order and interleaves the heads only in the decoder's self-attention (`mix`), which is kept. Every Informer run with more than one head changes.
- Informer: the distilling layer halves the sequence (48 steps from 96, was 49), as the authors' code does.
- Informer on M4: the decoder's start tokens are normalised like the encoder's window; they were left on the raw scale.
- SCINet: `--dropout` reaches the SCI blocks; they ran without dropout. Training changes, a trained model forecasts as before.
- Imputation in iTransformer, FISformer, FiLM, MSGNet, TiDE and TimeFilter: mean and deviation come from the observed steps, as in TimesNet and PatchTST; the masked zeros counted before.
- M4 training samples: a cut fewer than `label_len` steps into a series placed the target, and future values among the decoder's start tokens, shifted. The target now starts right after the input window. Series shorter than the sampling window plus `label_len` are affected.
- EthanolConcentration: the instance norm scales each channel by its deviation over time; it used the deviation across the channels of each step.

Known deviations the hunt confirmed and this fork leaves as they are: the authors' code has the same defect, so the published numbers were measured with it. Their tests are in `tests/`, marked `known_deviation`:

- TimeMixer pairs a window's channels with another window's time features; FEDformer's Fourier block returns its axes permuted; ETSformer's level never accumulates the growth; FreTS's frequency MLP uses only the diagonal of its weight matrix; LMSAutoTSF's low-pass filter passes all negative frequencies.

Models taken from open upstream pull requests. Each trains in the test suite and was run against its paper on CPU (ETTh1, horizon 96, the authors' script settings, unless noted):

- **FISformer** ([#862](https://github.com/thuml/Time-Series-Library/pull/862), Bülent Haznedar). Mean over the four ETT datasets and four horizons: MSE 0.3765, MAE 0.3952; the authors' README gives 0.375 and 0.395.
- **Times2D** ([#800](https://github.com/thuml/Time-Series-Library/pull/800), Reza Nematirad). MSE 0.3685, MAE 0.3992; paper 0.362 and 0.395. The five periods are fixed in the model, so `--period_list` has no effect and `--patch_length` needs five values.
- **LMSAutoTSF** ([#622](https://github.com/thuml/Time-Series-Library/pull/622), Ibrahim Delibasoglu). MSE 0.3828, MAE 0.3976; paper 0.383 and 0.397.

Not taken: PPDformer ([#691](https://github.com/thuml/Time-Series-Library/pull/691)). Its noise canceller keeps weights with the batch size as first axis, outside the model's parameters, so a run stops at the first batch of another size and a reloaded checkpoint gives other numbers.

Fixes found while taking the models in:

- `scripts/short_term_forecast/TSMixer_M4.sh` asked for the model `MTSMixer`, which has no model file, in its six commands; it names `TSMixer` now. A test checks that every `run.py` command in `scripts/` runs a model on a task the registry offers.
- Two scripts stopped in the argument parser and run now: `scripts/imputation/ETT_script/MICN_ETTh1.sh` passed `--conv_kernel 12 16` in its four commands, which `run.py` did not know then (the values are MICN's defaults); `scripts/long_term_forecast/ILI_script/Crossformer.sh` wrote `-dropout 0.6` with one dash in three of its four commands. A test checks the flags of all 1132 `run.py` commands in `scripts/`; it does not check their values.
- Classification: a feature that is constant in the training split no longer blows up in the test split (it was divided by machine epsilon once the test split used the training statistics).
- `run.py` finds the models when started from another directory than the repository root.
- `run.py` falls back to the CPU when CUDA is not there; before, it crashed unless `--no_use_gpu` was passed.

Bug fixes taken from open upstream pull requests. Each has a test that fails without it, except the typo fix, which changes no behaviour:

- **Changes results:** UEA classification normalises the test split with the training split's statistics, no longer with its own. Classification numbers differ from upstream's. ([#858](https://github.com/thuml/Time-Series-Library/pull/858), Weiping Yan)
- Classification validation no longer fails when a batch holds one sample. ([#863](https://github.com/thuml/Time-Series-Library/pull/863), sushan5140)
- M4 runs on NumPy 1.24 and later: series of unequal length load, validate and are scored by `M4Summary`. ([#857](https://github.com/thuml/Time-Series-Library/pull/857), kiwoong; extended to validation and `utils/m4_summary.py`)
- DLinear honours `--individual`; before, the flag was ignored. ([#856](https://github.com/thuml/Time-Series-Library/pull/856), HeyZiy)
- `--freq` values such as `15min` or `3h` no longer raise a KeyError in `TimeFeatureEmbedding`, TiDE and TemporalFusionTransformer. ([#261](https://github.com/thuml/Time-Series-Library/pull/261), guntherxing; reworked into one shared table)
- Typo `require_grad` in two embeddings; no change in behaviour. ([#743](https://github.com/thuml/Time-Series-Library/pull/743), anasashb)

Not taken: [#813](https://github.com/thuml/Time-Series-Library/pull/813) fixes the M4 loading error by padding or cutting every series, which changes the training data; #857 fixes it without.

- Tests: a `tests/` folder run by pytest, `requirements-test.txt` and a GitHub Actions workflow.
