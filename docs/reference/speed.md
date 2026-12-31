# Speed without a GPU

Measured with [`benchmarks/speed.py`](https://github.com/comino/TSLib/blob/main/benchmarks/speed.py) on one machine: Linux, x86-64, 4 threads, PyTorch 2.5.1, no GPU. One run on a shared machine: read the proportions, not the digits.

## The time is the model at its width

A training step and a forecast for 32 windows of 96 steps and 7 series, 96 steps ahead, in milliseconds. "Default" is the width of the command line (`d_model=512`, `d_ff=2048`); "small" is `d_model=64`, `d_ff=128`.

| Model | Weights, default | Training step | Forecast | Weights, small | Training step | Forecast |
|---|---|---|---|---|---|---|
| Autoformer | 10,535,943 | 904 | 292 | 120,967 | 51 | 14 |
| Crossformer | 42,139,684 | 812 | 247 | 514,852 | 35 | 8.4 |
| DLinear | 18,624 | 0.6 | 0.3 | 18,624 | 0.6 | 0.2 |
| ETSformer | 5,279,839 | 613 | 221 | 53,855 | 55 | 17 |
| FEDformer | 16,827,399 | 1,646 | 323 | 219,271 | 125 | 36 |
| FISformer | 6,423,520 | 76 | 13 | 81,872 | 5.0 | 1.3 |
| FiLM | 12,582,930 | 626 | 172 | 12,582,930 | 661 | 157 |
| FreTS | 3,236,832 | 61 | 18 | 3,236,832 | 61 | 11 |
| Informer | 11,330,055 | 713 | 181 | 133,831 | 23 | 7.9 |
| LMSAutoTSF | 445,454 | 6.4 | 2.4 | 119,310 | 4.8 | 1.3 |
| LightTS | 121,002 | 2.4 | 0.6 | 12,698 | 1.3 | 0.3 |
| MICN | 25,200,743 | 555 | 139 | 405,735 | 15 | 5.2 |
| MSGNet | 9,548,127 | 2,158 | 534 | 3,105,119 | 210 | 63 |
| MambaSimple |  |  |  | 153,536 | 28,499 | 223 |
| MultiPatchFormer | 16,394,382 | 245 | 105 | 209,294 | 11 | 3.1 |
| Nonstationary_Transformer | 10,589,895 | 692 | 220 | 170,951 | 81 | 28 |
| PAttn | 1,648,224 | 163 | 41 | 91,424 | 5.5 | 1.5 |
| PatchTST | 6,909,536 | 242 | 77 | 142,624 | 9.5 | 2.7 |
| Pyraformer | 7,612,288 | 439 | 124 | 201,712 | 48 | 12 |
| SCINet | 48,672 | 24 | 5.7 | 48,672 | 23 | 5.6 |
| SegRNN | 1,676,896 | 11 | 2.9 | 37,664 | 1.5 | 0.4 |
| TSMixer | 48,686 | 6.8 | 0.8 | 35,246 | 1.5 | 0.3 |
| TiDE | 2,534,141 | 158 | 48 | 182,525 | 22 | 5.4 |
| TimeFilter | 5,049,688 | 136 | 58 | 80,824 | 16 | 8.6 |
| TimeMixer | 4,278,729 | 2,932 | 987 | 107,081 | 99 | 30 |
| TimeXer | 8,814,688 | 156 | 44 | 151,392 | 9.8 | 2.8 |
| Times2D | 48,394,218 | 5,032 | 1,420 | 1,417,258 | 207 | 147 |
| TimesNet |  |  |  | 9,394,759 | 3,231 | 1,286 |
| Transformer | 10,540,039 | 661 | 206 | 121,095 | 70 | 20 |
| iTransformer | 6,404,704 | 42 | 10 | 79,520 | 3.8 | 1.0 |

- **A smaller width is the largest lever.** Half of the models train 10 to 30 times faster at the small width, two gain more, the others less. The experiment scripts of the papers set their own widths, often small ones.
- **Some models do not read `d_model`:** DLinear, FiLM, FreTS and SCINet keep their size.
- **Not measured:** Reformer, WPMixer and Mamba, which need another package, and Koopa and TemporalFusionTransformer, which are built around the benchmark files. With its package installed, `--models Reformer` measures one of the first three (Mamba on a CUDA GPU only, which this benchmark does not use).
- **Left out at the default width:** TimesNet (over a billion weights) and MambaSimple (over 12 GB of memory for a step). MambaSimple is slow at any width: it steps through the window in Python.
- An epoch is this step times the number of batches: a file of 17,420 rows read as `--data custom` has 376 batches of 32.
- **Crossformer, ETSformer, Informer, MICN, MultiPatchFormer, PAttn, PatchTST, Pyraformer and TSMixer** were corrected since: their weights are counted anew, their times are from before.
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
