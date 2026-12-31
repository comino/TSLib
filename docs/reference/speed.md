# Speed without a GPU

Measured with [`benchmarks/speed.py`](https://github.com/comino/TSLib/blob/main/benchmarks/speed.py) on one machine: Linux, x86-64, 4 threads, PyTorch 2.5.1, no GPU. One run on a shared machine: read the proportions, not the digits.

## The time is the model at its width

A training step and a forecast for 32 windows of 96 steps and 7 series, 96 steps ahead, in milliseconds. "Default" is the width of the command line (`d_model=512`, `d_ff=2048`); "small" is `d_model=64`, `d_ff=128`.

| Model | Weights, default | Training step | Forecast | Weights, small | Training step | Forecast |
|---|---|---|---|---|---|---|
| Autoformer | 10,535,943 | 732 | 258 | 120,967 | 31 | 11 |
| Crossformer | 42,139,684 | 775 | 230 | 514,852 | 34 | 8.1 |
| DLinear | 18,624 | 0.6 | 0.2 | 18,624 | 0.5 | 0.2 |
| ETSformer | 5,279,839 | 548 | 190 | 53,855 | 36 | 12 |
| FEDformer | 16,827,399 | 1,152 | 248 | 219,271 | 62 | 16 |
| FISformer | 6,423,520 | 51 | 13 | 81,872 | 5.2 | 1.3 |
| FiLM | 12,582,930 | 568 | 153 | 12,582,930 | 564 | 159 |
| FreTS | 3,236,832 | 43 | 11 | 3,236,832 | 45 | 11 |
| Informer | 11,330,055 | 528 | 171 | 133,831 | 25 | 8.7 |
| LMSAutoTSF | 445,454 | 7.3 | 1.8 | 119,310 | 5.2 | 1.5 |
| LightTS | 121,002 | 2.7 | 0.6 | 12,698 | 1.6 | 0.3 |
| MICN | 25,200,743 | 585 | 135 | 405,735 | 19 | 5.6 |
| MSGNet | 9,548,127 | 1,934 | 521 | 3,105,119 | 213 | 63 |
| MambaSimple |  |  |  | 153,536 | 24,491 | 140 |
| MultiPatchFormer | 16,394,382 | 247 | 76 | 209,294 | 12 | 3.4 |
| Nonstationary_Transformer | 10,589,895 | 611 | 194 | 170,951 | 71 | 21 |
| PAttn | 1,648,224 | 39 | 12 | 91,424 | 2.8 | 1.1 |
| PatchTST | 6,909,536 | 251 | 70 | 142,624 | 10 | 2.8 |
| Pyraformer | 7,612,288 | 392 | 117 | 201,712 | 44 | 11 |
| SCINet | 48,672 | 22 | 5.4 | 48,672 | 23 | 5.7 |
| SegRNN | 1,676,896 | 10 | 2.8 | 37,664 | 1.2 | 0.3 |
| TSMixer | 48,686 | 7.1 | 0.7 | 35,246 | 2.5 | 0.3 |
| TiDE | 2,534,141 | 118 | 42 | 182,525 | 17 | 3.7 |
| TimeFilter | 5,049,688 | 98 | 34 | 80,824 | 16 | 8.3 |
| TimeMixer | 4,278,729 | 3,029 | 850 | 107,081 | 84 | 27 |
| TimeXer | 8,814,688 | 142 | 41 | 151,392 | 8.4 | 2.7 |
| Times2D | 48,394,218 | 4,123 | 1,259 | 1,417,258 | 197 | 67 |
| TimesNet |  |  |  | 9,394,759 | 3,063 | 1,243 |
| Transformer | 10,540,039 | 591 | 180 | 121,095 | 57 | 16 |
| iTransformer | 6,404,704 | 36 | 9.0 | 79,520 | 3.7 | 1.0 |

- **A smaller width is the largest lever.** Of 28 models, 11 train 10 to 30 times faster at the small width, two gain more, the others less. The experiment scripts of the papers set their own widths, often small ones.
- **Some models do not read `d_model`:** DLinear, FiLM, FreTS and SCINet keep their size.
- **Not measured:** Reformer, WPMixer and Mamba, which need another package, and Koopa and TemporalFusionTransformer, which are built around the benchmark files. With its package installed, `--models Reformer` measures one of the first three (Mamba on a CUDA GPU only, which this benchmark does not use).
- **Left out at the default width:** TimesNet (over a billion weights) and MambaSimple (over 12 GB of memory for a step). MambaSimple is slow at any width: it steps through the window in Python.
- An epoch is this step times the number of batches: a file of 17,420 rows read as `--data custom` has 376 batches of 32.
- A number is the median of five steps, or of as many as fit into ten seconds.

## Loading data needs no extra processes

The data of every dataset lies in memory, so a batch is a slice. Extra loader processes (`--num_workers`) only cost: every pass over the data starts them again, three passes per epoch (training, validation, test). Seconds for a table of ETTh1's size:

| Loader processes | One pass, started by fork | DLinear, one epoch | One pass, started by spawn | DLinear, one epoch |
|---|---|---|---|---|
| 0 | 0.1 | 0.4 | 0.1 | 0.4 |
| 2 | 0.5 | 1.3 | 3.4 | 9.9 |
| 10 | 0.7 | 2.2 | 14.2 | 41.9 |

Linux starts processes by fork; macOS and Windows start them by spawn, where each one loads PyTorch again. The spawn columns were measured on Linux with that start method, not on a Mac. So a run starts none unless you pass `--num_workers` (upstream: 10). Two kinds of run keep upstream's 10: M4, which draws random numbers for each sample inside the loader processes, so there the count decides the result, and classification with `--augmentation_ratio`, where it does not. Everywhere else it changes nothing: runs of long-term forecasting, imputation, anomaly detection and classification gave the same weights and forecasts with 0 and with 2 processes.

## Measure your machine

```bash
python benchmarks/speed.py                                        # the 30 models of this page, five to ten minutes
python benchmarks/speed.py --models DLinear PatchTST --threads 8  # two models
python benchmarks/speed.py --models DLinear --start spawn         # loader processes as macOS and Windows start them
```

It prints the tables of this page for your machine. The last column of the second one, the test of a run, draws plots: it needs the `plot` extra (matplotlib), and says so where it is missing.
