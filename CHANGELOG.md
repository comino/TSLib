# Changelog

What this fork changes against [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library),
newest first. The fork started from upstream `4e938a1` (2026-04-18).

## Unreleased

Tools:

- `tslib.build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7)` returns the model that `run.py --model iTransformer` trains, with the command line's defaults; `tslib.default_args()` returns those defaults. `run.py` keeps its arguments in `build_parser()`.
- `tslib.forecast(model, x)` returns the forecast for a batch of windows: it builds the decoder input as the experiments do and cuts the output to the horizon. Tested on 34 forecasting models: all but those that download weights, Koopa (reads data when built) and Mamba (needs `mamba_ssm`).
- Light core: `requirements-core.txt` (numpy, pandas, scikit-learn, scipy, einops, plus PyTorch) is enough to build the models, forecast and load local files. reformer-pytorch, matplotlib, sktime, datasets and huggingface_hub are imported when used; unused imports of matplotlib, patool and tqdm are gone. Before, every attention model needed reformer-pytorch and every data loader sktime and the Hugging Face packages.

Speed:

- Kernel-1 convolutions run as linear maps (`PointwiseConv1d`, 21 places: the feed-forward layers of the Transformer and Autoformer families, TimeXer, MSGNet, MICN, SCINet, Times2D, KANAD, MultiPatchFormer). Same weights and parameter names, so checkpoints stay valid; outputs differ in the last bits (1e-7), and a run with the same seed draws the same dropout masks. Training step on CPU, median of 15 (`benchmarks/pointwise_conv.py`: batch 32, window 96, `d_model` 128, torch 2.5.1), times faster:

  | Model | Apple Silicon, 1 thread | x86 Linux, 1 thread | x86 Linux, 4 threads |
  | -- | -- | -- | -- |
  | Transformer | 2.9 | 1.06 | 1.12 |
  | iTransformer | 5.5 | 1.05 | 1.09 |
  | Autoformer | 2.9 | 0.99 | 0.99 |
  | TimeXer | 4.4 | 1.04 | 1.03 |

  The gain is on Apple Silicon; on x86 Linux it is within the noise. Not measured on a GPU.

Models taken from open upstream pull requests. Each trains in the test suite and was run against its paper on CPU (ETTh1, horizon 96, the authors' script settings, unless noted):

- **FISformer** ([#862](https://github.com/thuml/Time-Series-Library/pull/862), Bülent Haznedar). Mean over the four ETT datasets and four horizons: MSE 0.3765, MAE 0.3952; the authors' README gives 0.375 and 0.395.
- **Times2D** ([#800](https://github.com/thuml/Time-Series-Library/pull/800), Reza Nematirad). MSE 0.3685, MAE 0.3992; paper 0.362 and 0.395. The five periods are fixed in the model, so `--period_list` has no effect and `--patch_length` needs five values.
- **LMSAutoTSF** ([#622](https://github.com/thuml/Time-Series-Library/pull/622), Ibrahim Delibasoglu). MSE 0.3828, MAE 0.3976; paper 0.383 and 0.397.

Not taken: PPDformer ([#691](https://github.com/thuml/Time-Series-Library/pull/691)). Its noise canceller keeps weights with the batch size as first axis, outside the model's parameters, so a run stops at the first batch of another size and a reloaded checkpoint gives other numbers.

Fixes found while taking the models in:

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
