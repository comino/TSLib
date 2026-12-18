# Changelog

What this fork changes against [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library),
newest first. The fork started from upstream `4e938a1` (2026-04-18).

## Unreleased

Tools:

- `--report` writes `run.json` next to a long-term forecasting run's results: its arguments, the commit of the code, the losses of every epoch, the epoch of the saved weights, and the errors on every validation and test window overall, per channel and per step. `--run_seed` seeds a run with another number than upstream's 2021, for every task, and `--deterministic` turns on PyTorch's deterministic algorithms.
- Long-term forecasting takes a training recipe of your own, flag by flag: `--optim adamw` with `--weight_decay` and `--no_decay_norm_bias`, the schedules per optimizer step `--lradj constant` and `--lradj warmup_cosine` with `--warmup_steps` and `--lr_min`, `--clip_grad`, and `--init` to start from a checkpoint's weights. Without these flags a run trains as before. The other tasks refuse them, and an unknown `--lradj` is refused at the start of a long-term forecasting training instead of failing after its first epoch.
- `Forecaster.fit` prints after its first steps how long an epoch will take, and for a long one that a smaller `d_model` is faster.
- A run starts no loader processes unless `--num_workers` is given (upstream: 10): the data of every dataset lies in memory, and extra loader processes are started again on every pass. One epoch of DLinear on a table of ETTh1's size took 0.4 s without them and 2.2 s with 10; where processes are started by spawn, as on macOS and Windows, 41.9 s (measured on Linux with that start method). No result changes: M4 and classification with augmentation, which draw random numbers per sample inside the loader processes, keep upstream's 10; everywhere else the count does not reach the result.
- `benchmarks/speed.py` measures a training step and a forecast of every forecasting model at two widths, and loading with several numbers of processes; the documentation has a page with its numbers.
- The plots of the test step close their figure.
- `tslib.Forecaster(name, pred_len).fit(frame).predict()` trains a forecasting model on a pandas DataFrame (one column per series) and returns the steps after its end as a DataFrame in the units of the data. It scales, builds the calendar features from a date index, holds back the newest fifth of the steps for early stopping, and saves and loads itself in the format of a run. Its training is not `run.py`'s: the learning rate is constant at 0.001; with `run.py`'s defaults a forecast on a table of 700 rows was worse than repeating the last value. `run.py` and the experiments are unchanged.
- `tslib.load_model(folder)` rebuilds the trained model of a `run.py` run from its folder under `./checkpoints`, with the run's arguments and the mean and standard deviation the run scaled or standardised its data with (none for M4). Every run that trains now writes them as `config.json` next to `checkpoint.pth`, whose format is unchanged. The experiments load a checkpoint onto the device of the run, so one trained on a GPU loads on a machine without one.
- FiLM, LMSAutoTSF, MICN and MSGNet no longer choose a device themselves. FiLM and LMSAutoTSF put tensors on a GPU whenever the machine had one, also in a model built or run for the CPU, which then failed on its first call. Results do not change. Still open: Times2D and the pretrained models Chronos, Chronos2, Moirai and TimesFM name `cuda` themselves.
- Model registry (`tslib/registry.py`): for every model its tasks, the package it needs and the arguments it cannot run without. `tslib.list_models(task)` reads it. `build_model` and the experiments behind `run.py` refuse a task a model does not offer and name the tasks it offers: 35 combinations among the 34 models the tests can build, each of which raised, returned `None` or gave a wrong shape with every setting tried. The entries of Koopa, Mamba, MambaSingleLayer and the seven pretrained models come from reading their code. A `--model` without a model file and a `--task_name` that is no task are refused the same way (an unknown task name used to start the long-term experiment). A model file without an entry runs as before. `run.py`'s defaults and the results of its runs stay as they were. One kind of run that finished is refused on purpose: zero-shot evaluation of a model without pretrained weights (PAttn, LMSAutoTSF, Times2D), whose number came from an untrained model.
- `build_model(name, seq_len=..., pred_len=..., enc_in=...)` builds a model that forecasts from those three arguments. Where the caller passes nothing, `dec_in` and `c_out` follow `enc_in` when the caller names neither and the task is not classification (they stayed at 7; TiDE keeps 7 for `c_out`, its decoder width; MICN and TimeFilter need `c_out` in classification too and get it), a `label_len` longer than the window is half the window (it stayed at 48), a model that fails on `run.py`'s default takes the registry's value (TimeMixer, ETSformer, SegRNN, Times2D, MICN), and a model without `run.py`'s default task (KANAD, MambaSingleLayer, the pretrained models) is built for its own. Limits of single models remain, for example MultiPatchFormer forecasts only from a window of 96 steps.
- Package: the code is one installable package, `tslib`. `pip install "git+https://github.com/comino/TSLib.git"` installs it with its core dependencies, and `from tslib import build_model, forecast` then works from any folder; packages single models need are extras (`pyproject.toml`); it requires pandas 2, since the data loaders do not run on pandas 3 yet. For this `models/`, `layers/`, `utils/`, `data_provider/` and `exp/` moved under `tslib/` and the code of `run.py` to `tslib/cli.py`: an import `from models.X` becomes `from tslib.models.X`, and `from run import build_parser` becomes `from tslib.cli import build_parser`. `run.py` stays as the entry of the scripts, which run unchanged; without a clone the same command line is `python -m tslib.cli`. No model's numbers change.
- `tslib.build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7)` returns the model that `run.py --model iTransformer` trains, with the command line's defaults; `tslib.default_args()` returns those defaults. The arguments are defined in `tslib.cli.build_parser()`.
- `tslib.forecast(model, x)` returns the forecast for a batch of windows: it builds the decoder input as the experiments do and cuts the output to the horizon. Tested on 33 forecasting models: all but those that download weights, Koopa (reads data when built) and Mamba (needs `mamba_ssm`).
- Light core: the package's dependencies (numpy, pandas, scikit-learn, scipy, einops, plus PyTorch) are enough to build the models, forecast and load local files. reformer-pytorch, matplotlib, sktime, datasets and huggingface_hub are imported when used; unused imports of matplotlib, patool and tqdm are gone. Before, every attention model needed reformer-pytorch and every data loader sktime and the Hugging Face packages.

Speed:

- Kernel-1 convolutions run as linear maps (`PointwiseConv1d`, 21 places: the feed-forward layers of the Transformer and Autoformer families, TimeXer, MSGNet, MICN, SCINet, Times2D, KANAD, MultiPatchFormer). Same weights and parameter names, so checkpoints stay valid; outputs differ in the last bits (1e-7), and a run with the same seed draws the same dropout masks. Training step on CPU, median of 15 (`benchmarks/pointwise_conv.py`: batch 32, window 96, `d_model` 128, torch 2.5.1), times faster:

  | Model | Apple Silicon, 1 thread | x86 Linux, 1 thread | x86 Linux, 4 threads |
  | -- | -- | -- | -- |
  | Transformer | 2.9 | 1.06 | 1.12 |
  | iTransformer | 5.5 | 1.05 | 1.09 |
  | Autoformer | 2.9 | 0.99 | 0.99 |
  | TimeXer | 4.4 | 1.04 | 1.03 |

  The gain is on Apple Silicon; on x86 Linux it is within the noise. Not measured on a GPU.

Bugs found by a hunt for failing tests (six hunters wrote tests against the help texts, the papers and the authors' code; three verifiers tried to refute each finding). Each fix has a test that fails without it. The fixes that change results are marked; for the others, initial weights, forecasts and gradients of the 33 forecasting models and the output of the forecasting loaders are bit-equal to before.

- Runs that stopped: `--embed fixed` and `--embed learned` in the ETT and custom loaders (pandas 2); `--gpu_type mps` after its first run; `short_term_forecast` with the default `--loss MSE`; `--permutation` and `--randompermutation` with segments of unequal length (NumPy 1.24 and later); WPMixer with `--features MS --c_out 1`.
- Options that were ignored or misread: `--is_training 0` loads from `--checkpoints`, no longer always from `./checkpoints/`; the ETT loaders honour `--target` with `--features MS`; `--use_dtw` warps the time steps of a multivariate forecast and no longer strings its channels into one series; FreTS takes `--channel_independence 0`; `--freq 15min` with `--embed fixed` or `learned` uses the minute (ETT minute and custom loaders, TemporalFusionTransformer included).
- TiDE with three or more encoder or decoder layers gives each layer its own weights; they were one shared block. One and two layers are unchanged.
- TimeMixer: `--decomp_method dft_decomp` keeps each series' strongest frequencies (it erased the first window of a batch and took one threshold for the whole batch); `--down_sampling_method conv` trains and saves its convolution (it was a new random one in every forward pass). No script uses either.
- Early stopping keeps the best checkpoint when the validation loss turns NaN; it overwrote it.
- FEDformer saves its randomly selected frequency modes in the checkpoint, so a checkpoint reproduces the model outside the run that wrote it. Older checkpoints load as before.
- Informer with `--n_heads 1`: ProbSparse attention no longer mixes the windows of a batch.
- UEA classification indexes the test split's classes as the training split does; a test split that lacked a class got other indices. A test split with a class the training split lacks is refused.
- **Changes results:** UEA classification with augmentation flags. The augmentation reseeded on every sample: each sample got the same noise in every epoch, and `--permutation` did nothing at the default seed. Samples now get their own draw. Forecasting augmentation is unchanged.
- Fixed though no run reaches them: the `CORR` metric's denominator, the band of `shape_dtw`, and the class pairing of the guided augmentations.

Fixed where TSLib's own code was wrong, measured against the authors' code or a sibling model in this library. Each **changes results** of the model or dataset it names; how far a benchmark number moves is not measured:

- Pyraformer: the encoder passed `--dropout` as the embedding type, so the time features were lost and `--freq` and `--dropout` did not reach the embedding. Checkpoints written before load only with `--embed learned` and a `--freq` that is not minute-based; with any other setting the embedding has other weights.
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
- Two scripts stopped in the argument parser and run now: `scripts/imputation/ETT_script/MICN_ETTh1.sh` passed `--conv_kernel 12 16` in its four commands, which `run.py` does not know (the values are MICN's fixed ones); `scripts/long_term_forecast/ILI_script/Crossformer.sh` wrote `-dropout 0.6` with one dash in three of its four commands. A test checks the flags of all 1132 `run.py` commands in `scripts/`; it does not check their values.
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
