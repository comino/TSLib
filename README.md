# Time Series Library (TSLib)

> **About this fork.** This is an AI-driven fork of [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library). It aims to include modern models and to provide modern tools and benchmark datasets. Changes are written and tested by AI agents (Claude); the maintainer sets the direction.

[![tests](https://github.com/comino/TSLib/actions/workflows/tests.yml/badge.svg)](https://github.com/comino/TSLib/actions/workflows/tests.yml)

**What this fork adds** (details and upstream pull request numbers in [CHANGELOG.md](./CHANGELOG.md)):
- **Models:** FISformer, Times2D and LMSAutoTSF, each run against the numbers of its paper.
- **Fixes:** open upstream bug fixes for classification, M4, DLinear and `--freq`; `run.py` works on a machine without a GPU and from any directory.
- **Tests:** a pytest suite and CI. Every change of behaviour comes with a test.

TSLib is an open-source library for deep learning researchers, especially for deep time series analysis.

> **中文文档**：[README_zh.md](./README_zh.md)

We provide a neat code base to evaluate advanced deep time series models or develop your model, which covers five mainstream tasks: **long- and short-term forecasting, imputation, anomaly detection, and classification.**

:triangular_flag_on_post:**News** (2026.04) Due to the limited bandwidth of the current maintainers, we will not be actively adding new features to this library. Since the library was originally released three years ago, many of its benchmarks may no longer be meaningful for evaluating the effectiveness or progress of current research. However, the baseline implementations remain correct. We therefore recommend seeking out newer benchmarks.

:triangular_flag_on_post:**News** (2025.12) Many thanks to the great work from [ailuntz](https://github.com/thuml/Time-Series-Library/pull/805), which provides an updated requirements and docker deployment, as well as a well-organized document. This is quite meaningful to this project and beginners.

:triangular_flag_on_post:**News** (2025.11) Considering the rapid development of Large Time Series Models (LTSMs), we have newly added a [[zero-shot forecasting]](https://github.com/thuml/Time-Series-Library/blob/main/exp/exp_zero_shot_forecasting.py) feature in TSLib. You can try [this script](https://github.com/thuml/Time-Series-Library/blob/main/scripts/long_term_forecast/ETT_script/LTSM.sh) to evaluate LTSMs.

:triangular_flag_on_post:**News** (2025.10) Given the recent confusion among researchers regarding minor improvements on standard benchmarks, we propose the [[Accuracy Law]](https://arxiv.org/abs/2510.02729) to characterize the objectives of deep time series forecasting tasks, which can be used to identify saturated datasets.

:triangular_flag_on_post:**News** (2024.10) We have included [[TimeXer]](https://arxiv.org/abs/2402.19072), which defined a practical forecasting paradigm: Forecasting with Exogenous Variables. Considering both practicability and computation efficiency, we believe the new forecasting paradigm defined in TimeXer can be the "right" task for future research.

:triangular_flag_on_post:**News** (2024.10) Our lab has open-sourced [[OpenLTM]](https://github.com/thuml/OpenLTM), which provides a distinct pretrain-finetuning paradigm compared to TSLib. If you are interested in Large Time Series Models, you may find this repository helpful.

:triangular_flag_on_post:**News** (2024.07) We wrote a comprehensive survey of [[Deep Time Series Models]](https://arxiv.org/abs/2407.13278) with a rigorous benchmark based on TSLib. In this paper, we summarized the design principles of current time series models supported by insightful experiments, hoping to be helpful to future research.

:triangular_flag_on_post:**News** (2024.04) Many thanks for the great work from [frecklebars](https://github.com/thuml/Time-Series-Library/pull/378). The famous sequential model [Mamba](https://arxiv.org/abs/2312.00752) has been included in our library. See [this file](https://github.com/thuml/Time-Series-Library/blob/main/models/Mamba.py), where you need to install `mamba_ssm` with pip at first.

:triangular_flag_on_post:**News** (2024.03) Given the inconsistent look-back length of various papers, we split the long-term forecasting in the leaderboard into two categories: Look-Back-96 and Look-Back-Searching. We recommend researchers read [TimeMixer](https://openreview.net/pdf?id=7oLshfEIC2), which includes both look-back length settings in experiments for scientific rigor.

:triangular_flag_on_post:**News** (2023.10) We add an implementation to [iTransformer](https://arxiv.org/abs/2310.06625), which is the state-of-the-art model for long-term forecasting. The official code and complete scripts of iTransformer can be found [here](https://github.com/thuml/iTransformer).

:triangular_flag_on_post:**News** (2023.09) We added a detailed [tutorial](https://github.com/thuml/Time-Series-Library/blob/main/tutorial/TimesNet_tutorial.ipynb) for [TimesNet](https://openreview.net/pdf?id=ju_Uqw384Oq) and this library, which is quite friendly to beginners of deep time series analysis.

:triangular_flag_on_post:**News** (2023.02) We release the TSlib as a comprehensive benchmark and code base for time series models, which is extended from our previous GitHub repository [Autoformer](https://github.com/thuml/Autoformer).

## Models

☑ means the model is in this repo: the paper link leads to the publication, the code link to its model file.

| | Model | Paper | Venue | Code |
|:-:|---|---|---|---|
| ☑ | **FISformer** | [FISformer: Replacing Self-Attention With a Fuzzy Inference System in Transformer Models for Time Series Forecasting](https://doi.org/10.1109/TFUZZ.2026.3690012) | IEEE TFS 2026 | [FISformer.py](./tslib/models/FISformer.py) |
| ☑ | **MambaSL** | [MambaSL: Exploring Single-Layer Mamba for Time Series Classification](https://openreview.net/forum?id=YDl4vqQqGP) | ICLR 2026 | [MambaSingleLayer.py](./tslib/models/MambaSingleLayer.py) |
| ☑ | **Times2D** | [Times2D: Multi-Period Decomposition and Derivative Mapping for General Time Series Forecasting](https://arxiv.org/abs/2504.00118) | AAAI 2025 | [Times2D.py](./tslib/models/Times2D.py) |
| ☑ | **TimeFilter** | [TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting](https://arxiv.org/abs/2501.13041) | ICML 2025 | [TimeFilter.py](./tslib/models/TimeFilter.py) |
| ☑ | **KAN-AD** | [KAN-AD: Time Series Anomaly Detection with Kolmogorov-Arnold Networks](https://arxiv.org/abs/2411.00278) | ICML 2025 | [KANAD.py](./tslib/models/KANAD.py) |
| ☑ | **MultiPatchFormer** | [A multiscale model for multivariate time series forecasting](https://www.nature.com/articles/s41598-024-82417-4) | Scientific Reports 2025 | [MultiPatchFormer.py](./tslib/models/MultiPatchFormer.py) |
| ☑ | **WPMixer** | [WPMixer: Efficient Multi-Resolution Mixing for Long-Term Time Series Forecasting](https://arxiv.org/abs/2412.17176) | AAAI 2025 | [WPMixer.py](./tslib/models/WPMixer.py) |
| ☑ | **TimeXer** | [TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables](https://arxiv.org/abs/2402.19072) | NeurIPS 2024 | [TimeXer.py](./tslib/models/TimeXer.py) |
| ☑ | **TimeMixer** | [TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting](https://openreview.net/pdf?id=7oLshfEIC2) | ICLR 2024 | [TimeMixer.py](./tslib/models/TimeMixer.py) |
| ☑ | **iTransformer** | [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625) | ICLR 2024 | [iTransformer.py](./tslib/models/iTransformer.py) |
| ☑ | **LMSAutoTSF** | [LMS-AutoTSF: Learnable Multi-Scale Decomposition and Integrated Autocorrelation for Time Series Forecasting](https://arxiv.org/abs/2412.06866) | arXiv 2024 | [LMSAutoTSF.py](./tslib/models/LMSAutoTSF.py) |
| ☑ | **MSGNet** | [MSGNet: Learning Multi-Scale Inter-Series Correlations for Multivariate Time Series Forecasting](https://dl.acm.org/doi/10.1609/aaai.v38i10.28991) | AAAI 2024 | [MSGNet.py](./tslib/models/MSGNet.py) |
| ☑ | **PAttn** | [Are Language Models Actually Useful for Time Series Forecasting?](https://arxiv.org/pdf/2406.16964) | NeurIPS 2024 | [PAttn.py](./tslib/models/PAttn.py) |
| ☑ | **TSMixer** | [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://arxiv.org/pdf/2303.06053.pdf) | arXiv 2023 | [TSMixer.py](./tslib/models/TSMixer.py) |
| ☑ | **PatchTST** | [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://openreview.net/pdf?id=Jbdc0vTOcol) | ICLR 2023 | [PatchTST.py](./tslib/models/PatchTST.py) |
| ☑ | **TimesNet** | [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://openreview.net/pdf?id=ju_Uqw384Oq) | ICLR 2023 | [TimesNet.py](./tslib/models/TimesNet.py) |
| ☑ | **DLinear** | [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/pdf/2205.13504.pdf) | AAAI 2023 | [DLinear.py](./tslib/models/DLinear.py) |
| ☑ | **Mamba** | [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) | arXiv 2023 | [Mamba.py](./tslib/models/Mamba.py), [MambaSimple.py](./tslib/models/MambaSimple.py) |
| ☑ | **SegRNN** | [SegRNN: Segment Recurrent Neural Network for Long-Term Time Series Forecasting](https://arxiv.org/abs/2308.11200.pdf) | arXiv 2023 | [SegRNN.py](./tslib/models/SegRNN.py) |
| ☑ | **Koopa** | [Koopa: Learning Non-stationary Time Series Dynamics with Koopman Predictors](https://arxiv.org/pdf/2305.18803.pdf) | NeurIPS 2023 | [Koopa.py](./tslib/models/Koopa.py) |
| ☑ | **FreTS** | [Frequency-domain MLPs are More Effective Learners in Time Series Forecasting](https://arxiv.org/pdf/2311.06184.pdf) | NeurIPS 2023 | [FreTS.py](./tslib/models/FreTS.py) |
| ☑ | **MICN** | [MICN: Multi-scale Local and Global Context Modeling for Long-term Series Forecasting](https://openreview.net/pdf?id=zt53IDUR1U) | ICLR 2023 | [MICN.py](./tslib/models/MICN.py) |
| ☑ | **Crossformer** | [Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting](https://openreview.net/pdf?id=vSVLM2j9eie) | ICLR 2023 | [Crossformer.py](./tslib/models/Crossformer.py) |
| ☑ | **TiDE** | [Long-term Forecasting with TiDE: Time-series Dense Encoder](https://arxiv.org/pdf/2304.08424.pdf) | arXiv 2023 | [TiDE.py](./tslib/models/TiDE.py) |
| ☑ | **LightTS** | [Less Is More: Fast Multivariate Time Series Forecasting with Light Sampling-oriented MLP Structures](https://arxiv.org/abs/2207.01186) | arXiv 2022 | [LightTS.py](./tslib/models/LightTS.py) |
| ☑ | **ETSformer** | [ETSformer: Exponential Smoothing Transformers for Time-series Forecasting](https://arxiv.org/abs/2202.01381) | arXiv 2022 | [ETSformer.py](./tslib/models/ETSformer.py) |
| ☑ | **Non-stationary Transformer** | [Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting](https://openreview.net/pdf?id=ucNDIDRNjjv) | NeurIPS 2022 | [Nonstationary_Transformer.py](./tslib/models/Nonstationary_Transformer.py) |
| ☑ | **FEDformer** | [FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting](https://proceedings.mlr.press/v162/zhou22g.html) | ICML 2022 | [FEDformer.py](./tslib/models/FEDformer.py) |
| ☑ | **Pyraformer** | [Pyraformer: Low-complexity Pyramidal Attention for Long-range Time Series Modeling and Forecasting](https://openreview.net/pdf?id=0EXmFzUn5I) | ICLR 2022 | [Pyraformer.py](./tslib/models/Pyraformer.py) |
| ☑ | **SCINet** | [SCINet: Time Series Modeling and Forecasting with Sample Convolution and Interaction](https://openreview.net/pdf?id=AyajSjTAzmg) | NeurIPS 2022 | [SCINet.py](./tslib/models/SCINet.py) |
| ☑ | **FiLM** | [FiLM: Frequency improved Legendre Memory Model for Long-term Time Series Forecasting](https://openreview.net/forum?id=zTQdHSQUQWc) | NeurIPS 2022 | [FiLM.py](./tslib/models/FiLM.py) |
| ☑ | **Autoformer** | [Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://openreview.net/pdf?id=I55UqU-M11y) | NeurIPS 2021 | [Autoformer.py](./tslib/models/Autoformer.py) |
| ☑ | **Informer** | [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/17325/17132) | AAAI 2021 | [Informer.py](./tslib/models/Informer.py) |
| ☑ | **Reformer** | [Reformer: The Efficient Transformer](https://openreview.net/forum?id=rkgNKkHtvB) | ICLR 2020 | [Reformer.py](./tslib/models/Reformer.py) |
| ☑ | **TFT** | [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363) | arXiv 2019 | [TemporalFusionTransformer.py](./tslib/models/TemporalFusionTransformer.py) |
| ☑ | **Transformer** | [Attention is All You Need](https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) | NeurIPS 2017 | [Transformer.py](./tslib/models/Transformer.py) |

### Large Time Series Models

Pretrained models for zero-shot forecasting. They download their weights and need the packages named in [Installation](#installation). ☐ Toto is named by upstream, but its code is not in the repo.

| | Model | Paper | Venue | Code |
|:-:|---|---|---|---|
| ☑ | **Chronos2** | [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821) | arXiv 2025 | [Chronos2.py](./tslib/models/Chronos2.py) |
| ☑ | **TiRex** | [TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning](https://arxiv.org/pdf/2505.23719) | NeurIPS 2025 | [TiRex.py](./tslib/models/TiRex.py) |
| ☑ | **Sundial** | [Sundial: A Family of Highly Capable Time Series Foundation Models](https://arxiv.org/pdf/2502.00816) | ICML 2025 | [Sundial.py](./tslib/models/Sundial.py) |
| ☑ | **Time-MoE** | [Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts](https://arxiv.org/pdf/2409.16040) | ICLR 2025 | [TimeMoE.py](./tslib/models/TimeMoE.py) |
| ☐ | **Toto** | [Toto: Time Series Optimized Transformer for Observability](https://arxiv.org/pdf/2407.07874) | arXiv 2024 |  |
| ☑ | **Chronos** | [Chronos: Learning the Language of Time Series](https://arxiv.org/pdf/2403.07815) | TMLR 2024 | [Chronos.py](./tslib/models/Chronos.py) |
| ☑ | **Moirai** | [Unified Training of Universal Time Series Forecasting Transformers](https://arxiv.org/pdf/2402.02592) | ICML 2024 | [Moirai.py](./tslib/models/Moirai.py) |
| ☑ | **TimesFM** | [A decoder-only foundation model for time-series forecasting](https://arxiv.org/abs/2310.10688) | ICML 2024 | [TimesFM.py](./tslib/models/TimesFM.py) |

## What the Numbers Mean

The experiments keep upstream's protocol, so numbers stay comparable with upstream's, except where a fix corrected a model or a loader; [CHANGELOG.md](./CHANGELOG.md) marks those as changing results. Six of the protocol's choices are worth knowing before you quote a number:

- **Classification** selects the checkpoint on the test split, so the reported accuracy is an upper bound ([#366](https://github.com/thuml/Time-Series-Library/issues/366)).
- **M4** validates on the test horizons, following N-BEATS ([#207](https://github.com/thuml/Time-Series-Library/issues/207)).
- **Anomaly detection** validates on rows the model is trained on ([#664](https://github.com/thuml/Time-Series-Library/issues/664)).
- **Anomaly detection** scores overlapping test windows on PSM, MSL, SMAP and SWaT, so a point counts many times ([#320](https://github.com/thuml/Time-Series-Library/issues/320), [#561](https://github.com/thuml/Time-Series-Library/issues/561)).
- **TimesNet and MSGNet** take their periods from the batch's mean spectrum, so a forecast depends on the other windows of its batch ([#62](https://github.com/thuml/Time-Series-Library/issues/62)).
- **Validation loss** is the mean of the batch means, so the windows of a smaller last batch weigh more.

Bugs this fork knows of and does not fix, because the authors' code has them too and the published numbers were measured with them: [CHANGELOG.md](./CHANGELOG.md), "Known deviations".

## Getting Started

### Prepare Data
You can obtain the well-preprocessed datasets from [[Google Drive]](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing), [[Baidu Drive]](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy) or [[Hugging Face]](https://huggingface.co/datasets/thuml/Time-Series-Library). Then place the downloaded data in the folder `./dataset`.

### Installation

**As a library** (the models and `tslib.build_model`, `tslib.forecast`), usable from any folder:

```bash
pip install torch   # the build for your platform: https://pytorch.org
pip install "git+https://github.com/comino/TSLib.git"
```

This installs the package `tslib` with its core dependencies (numpy, pandas, scikit-learn, scipy, einops). A package that only one model or dataset needs is an extra: `pip install "tslib-torch[reformer] @ git+https://github.com/comino/TSLib.git"`. The extras: `reformer`, `wavelet` (WPMixer), `plot`, `datasets` (dataset downloads and UEA files), `chronos`, `tirex`, `timesfm`, `transformers` (Sundial, TimeMoE). Mamba and Moirai are not extras: they need the clone setup below (steps 3 to 5). pandas 3 is not supported yet; the package installs pandas 2.

The command line of `run.py` is then `python -m tslib.cli ...`; its test step draws plots, so it needs the `plot` extra.

**To reproduce the experiments** (`run.py` and the scripts), work in a clone:

1. Clone this repository.
   ```bash
   git clone https://github.com/comino/TSLib.git
   cd TSLib
   ```

2. Create a new Conda environment.
   ```bash
   conda create -n tslib python=3.11
   conda activate tslib
   ```

3. Install Core Dependencies
   > ⚠️ **CUDA Compatibility Notice**
   > The torch prebuilt package is **CUDA-version specific**. (See https://pytorch.org/get-started/previous-versions/)
   > Please make sure to install the package that matches your local CUDA version (e.g., `cu118` or `cu121`).
   > Recommended: torch==2.5.1

   ```bash
   pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

   pip install -r requirements.txt
   ```

4. Install Dependencies for Mamba Model (Required for tslib/models/Mamba.py)
   > ⚠️ **Linux only**
   > ⚠️ **CUDA Compatibility Notice**
   > The prebuilt Mamba wheel is **CUDA-version specific**.
   > Please make sure to install the wheel that matches your local CUDA version
   > (e.g., `cu11` or `cu12`). Installing a mismatched version may result in
   > runtime errors or import failures.

   Example for **CUDA 12**:

   ```bash
   pip install https://github.com/state-spaces/mamba/releases/download/v2.2.6.post3/mamba_ssm-2.2.6.post3+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
   ```

5. Install Dependencies for Moirai Model (Required for tslib/models/Moirai.py)
   ```bash
   pip install uni2ts --no-deps
   ```

### Docker Deployment
```bash
# Build and start the Docker container in detached mode
docker compose -f 'Time-Series-Library/docker-compose.yml' up -d --build

# Download / place the dataset into a newly created folder ./dataset at the repository root
mkdir -p dataset  # create the dataset directory

# Copy the local dataset into the container at /workspace/dataset
docker cp ./dataset tslib:/workspace/dataset

# Enter the running container to continue training / evaluation
docker exec -it tslib bash

# Switch to the workspace directory inside the container
cd /workspace

# Run zero-shot forecasting with the pre-trained Moirai model
python -u run.py \
  --task_name zero_shot_forecast \   # task type: zero-shot forecasting
  --is_training 0 \                  # 0 = inference only (no training)
  --root_path ./dataset/ETT-small/ \ # root directory of the dataset
  --data_path ETTh1.csv \            # dataset file name
  --model_id ETTh1_512_96 \          # experiment/model identifier
  --model Moirai \                   # model name (TimesFM / Moirai)
  --data ETTh1 \                     # dataset name
  --features M \                     # multivariate forecasting
  --seq_len 512 \                    # input sequence length
  --pred_len 96 \                    # prediction horizon
  --enc_in 7 \                       # number of input variables
  --des 'Exp' \                      # experiment description
  --itr 1                             # number of runs
```


### Quick Test

Quick test for all 5 tasks (1 epoch each):

```bash
# Run quick tests for all 5 tasks
export CUDA_VISIBLE_DEVICES=0

# 1. Long-term forecasting
python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id test_long --model DLinear --data ETTh1 --features M --seq_len 96 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --train_epochs 1 --num_workers 2

# 2. Short-term forecasting (using ETT dataset with shorter prediction length)
python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id test_short --model TimesNet --data ETTh1 --features M --seq_len 24 --label_len 12 --pred_len 24 --e_layers 2 --d_layers 1 --d_model 16 --d_ff 32 --enc_in 7 --dec_in 7 --c_out 7 --top_k 5 --train_epochs 1 --num_workers 2

# 3. Imputation
python -u run.py --task_name imputation --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id test_imp --model TimesNet --data ETTh1 --features M --seq_len 96 --e_layers 2 --d_layers 1 --d_model 16 --d_ff 32 --enc_in 7 --dec_in 7 --c_out 7 --top_k 3 --train_epochs 1 --num_workers 2 --label_len 0 --pred_len 0 --mask_rate 0.125 --learning_rate 0.001

# 4. Anomaly detection
python -u run.py --task_name anomaly_detection --is_training 1 --root_path ./dataset/PSM --model_id test_ad --model TimesNet --data PSM --features M --seq_len 100 --pred_len 0 --d_model 64 --d_ff 64 --e_layers 2 --enc_in 25 --c_out 25 --anomaly_ratio 1.0 --top_k 3 --train_epochs 1 --batch_size 128 --num_workers 2

# 5. Classification
python -u run.py --task_name classification --is_training 1 --root_path ./dataset/Heartbeat/ --model_id Heartbeat --model TimesNet --data UEA --e_layers 2 --d_layers 1 --factor 3 --d_model 64 --d_ff 128 --top_k 3 --train_epochs 1 --batch_size 16 --learning_rate 0.001 --num_workers 0
```


### Train and Evaluate

We provide the experiment scripts for all benchmarks under the folder `./scripts/`. You can reproduce the experiment results as the following examples:

> ⚠️ Some scripts have `CUDA_VISIBLE_DEVICES` set by default. Please modify or remove this setting according to your actual GPU configuration, otherwise it may prevent GPU usage.

```bash
# long-term forecast
bash ./scripts/long_term_forecast/ETT_script/TimesNet_ETTh1.sh
# short-term forecast
bash ./scripts/short_term_forecast/TimesNet_M4.sh
# imputation
bash ./scripts/imputation/ETT_script/TimesNet_ETTh1.sh
# anomaly detection
bash ./scripts/anomaly_detection/PSM/TimesNet.sh
# classification
bash ./scripts/classification/TimesNet.sh
```

### Use a Model from Python

Without `run.py`, from any folder once the package is installed, or from the root of a clone:

```python
import torch
from tslib import build_model, forecast

model = build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7).eval()  # other arguments: run.py's defaults
with torch.no_grad():
    y = forecast(model, torch.randn(32, 96, 7))                                 # [32, 24, 7]
```

`tslib.list_models()` names the models and `tslib.list_models("imputation")` those that offer a task. A task a model runs with no setting is refused with the list of tasks it offers, where it used to return `None` or fail inside its forward pass. A model file of your own needs no entry in `tslib/registry.py`.

Window, horizon and channels are enough: `build_model` fills what `run.py`'s defaults get wrong for such a call, unless you pass your own value. `dec_in` and `c_out` follow `enc_in`, a `label_len` longer than the window becomes half the window, and five models (TimeMixer, ETSformer, SegRNN, Times2D, MICN) get the value named in the registry where `run.py`'s default stops them. Some models keep limits of their own, such as a shortest window or a fixed channel count.

`build_model` takes every `run.py` argument by name. `forecast` builds the decoder input as the experiments do and takes time features as optional `x_mark` and `y_mark`; a model trained through `run.py` has seen them and needs them here too. Some models need a setting the defaults do not give; `tests/test_forecast.py` lists them.

For this, PyTorch and the package's core dependencies (numpy, pandas, scikit-learn, scipy, einops) are enough. Other packages are imported by the model or dataset that uses them: Reformer needs reformer-pytorch, WPMixer PyWavelets.

### Develop Your Own Model
- Add the model file to the folder `./tslib/models`. You can follow the `./tslib/models/Transformer.py`.
- Create the corresponding scripts under the folder `./scripts`.

### Note: 

(1) About classification: Since we include all five tasks in a unified code base, the accuracy of each subtask may fluctuate but the average performance can be reproduced (even a bit better). We have provided the reproduced checkpoints [here](https://github.com/thuml/Time-Series-Library/issues/494).

(2) About anomaly detection: Some discussion about the adjustment strategy in anomaly detection can be found [here](https://github.com/thuml/Anomaly-Transformer/issues/14). The key point is that the adjustment strategy corresponds to an event-level metric.

### Inspect the project structure:

```
Time-Series-Library/
├── README.md                     # README with tasks, models, usage
├── requirements.txt              # pip dependency list for quick environment setup
├── LICENSE / CONTRIBUTING.md     # Upstream license and contribution guide
├── run.py                        # Unified entry that parses args and dispatches tasks
├── tslib/                        # The package: installed by pip, imported as tslib
│   ├── __init__.py               # build_model, forecast, default_args
│   ├── cli.py                    # Arguments and task dispatch behind run.py
│   ├── exp/                          # Task pipelines wrapping train/val/test
│   │   ├── exp_basic.py              # Experiment base class, registers models, builds flows
│   │   ├── exp_long_term_forecasting.py    # Long-term forecasting logic
│   │   ├── exp_short_term_forecasting.py   # Short-term forecasting logic
│   │   ├── exp_imputation.py               # Missing-value imputation
│   │   ├── exp_anomaly_detection.py        # Anomaly detection
│   │   ├── exp_classification.py           # Classification
│   │   └── exp_zero_shot_forecasting.py    # LTSM zero-shot evaluation
│   ├── data_provider/                # Dataset loaders and splits
│   │   ├── data_factory.py           # Chooses the proper DataLoader per task
│   │   ├── data_loader.py            # Generic TS reader with sliding-window logic
│   │   ├── uea.py / m4.py            # Parsers for UEA, M4 and other formats
│   │   └── __init__.py               # Exposes factory interfaces upward
│   ├── models/                       # All model implementations
│   │   ├── TimesNet.py, TimeMixer.py # Main forecasting models
│   │   ├── Chronos2.py, TiRex.py     # LTSM zero-shot models
│   │   └── __init__.py               # Enables name-based instantiation inside exp
│   ├── layers/                       # Reusable attention / conv / embedding blocks
│   │   ├── Transformer_EncDec.py     # Transformer stacks
│   │   ├── AutoCorrelation.py        # Auto-correlation operator
│   │   ├── MultiWaveletCorrelation.py# Frequency-domain unit
│   │   └── Embed.py etc.             # Shared primitives
│   ├── utils/                        # Utility toolbox
│   │   ├── metrics.py                # MSE / MAE / DTW and other metrics
│   │   ├── tools.py                  # General helpers such as EarlyStopping
│   │   ├── augmentation.py           # Augmentations for classification / detection
│   │   ├── print_args.py             # Unified argument printer
│   │   └── masking.py / losses.py    # Task-specific helpers
├── scripts/                      # Bash recipes for reproducible experiments
│   ├── long_term_forecast/       # Long-term forecasting per dataset/model
│   ├── short_term_forecast/      # M4 and other short-term scripts
│   ├── imputation/               # Imputation scripts
│   ├── anomaly_detection/        # SMD / SMAP / SWAT detection scripts
│   ├── classification/           # UEA classification scripts
│   └── exogenous_forecast/       # TimeXer exogenous forecasting flow
├── tutorial/                     # TimesNet tutorial notebook and figures
└── pic/                          # README figures (dataset overview, etc.)
```

### Understand the project architecture:

- **E2E flow**: configure experiments via `scripts/*.sh` → run `python run.py ...` → `run.py` parses arguments and selects the proper `Exp_*` via `task_name` → the experiment builds datasets through `data_provider`, instantiates networks from `models`, and drives train/val/test with utilities in `utils` → metrics and checkpoints are written to `./checkpoints`.
- **Experiment layer (`tslib/exp/`)**: `Exp_Basic` registers models and devices; subclasses implement `_get_data`, `train`, and `test` to encapsulate task-specific differences so the same model can be reused.
- **Model & layer layer (`tslib/models/` + `tslib/layers/`)**: model files define architectures, while reusable attention/conv/frequency components live in `tslib/layers/` to minimize duplication.
- **Data layer (`tslib/data_provider/`)**: `data_factory` returns the correct `Dataset/DataLoader`; `data_loader` handles windowing, masking, and sampling, with arguments controlling window length, missing ratio, anomaly ratio, etc.
- **Script layer (`scripts/`)**: bash scripts capture paper configurations (dataset, window, model, GPU) for reproducibility and serve as templates for custom runs.
- **Utility layer (`tslib/utils/`)**: `metrics` centralizes evaluation, `tools` bundles essentials like `EarlyStopping` and `adjust_learning_rate`, while `augmentation`/`masking` cover task-specific preprocessing.
- **Learning path**: recommended reading order is `scripts -> run.py -> tslib/cli.py -> tslib/exp/exp_basic.py -> corresponding Exp subclass -> data_provider -> models`, using `tutorial/TimesNet_tutorial.ipynb` as a guided walkthrough before diving deeper.

## Citation

If you find this repo useful, please cite our paper.

```
@inproceedings{wu2023timesnet,
  title={TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis},
  author={Haixu Wu and Tengge Hu and Yong Liu and Hang Zhou and Jianmin Wang and Mingsheng Long},
  booktitle={International Conference on Learning Representations},
  year={2023},
}

@article{wang2024tssurvey,
  title={Deep Time Series Models: A Comprehensive Survey and Benchmark},
  author={Yuxuan Wang and Haixu Wu and Jiaxiang Dong and Yong Liu and Mingsheng Long and Jianmin Wang},
  booktitle={arXiv preprint arXiv:2407.13278},
  year={2024},
}
```

## Contact
If you have any questions or suggestions, feel free to contact our maintenance team:

Current:
- Haixu Wu (Ph.D., wuhaixu98@gmail.com)
- Yuxuan Wang (Ph.D. student, wangyuxu22@mails.tsinghua.edu.cn)
- Yong Liu (Ph.D. student, liuyong21@mails.tsinghua.edu.cn)
- Ailuntz (Student from Open-source Community, ailuntz@icloud.com)

Previous:
- Huikun Weng (Undergraduate, wenghk22@mails.tsinghua.edu.cn)
- Tengge Hu (Master student, htg21@mails.tsinghua.edu.cn)
- Haoran Zhang (Master student, z-hr20@mails.tsinghua.edu.cn)
- Jiawei Guo (Undergraduate, guo-jw21@mails.tsinghua.edu.cn)

Or describe it in Issues.

## Acknowledgement

This library is constructed based on the following repos:

- Forecasting: https://github.com/thuml/Autoformer.

- Anomaly Detection: https://github.com/thuml/Anomaly-Transformer.

- Classification: https://github.com/thuml/Flowformer.

All the experiment datasets are public, and we obtain them from the following links:

- Long-term Forecasting and Imputation: https://github.com/thuml/Autoformer.

- Short-term Forecasting: https://github.com/ServiceNow/N-BEATS.

- Anomaly Detection: https://github.com/thuml/Anomaly-Transformer.

- Classification: https://www.timeseriesclassification.com/.

## All Thanks To Our Contributors

<a href="https://github.com/thuml/Time-Series-Library/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=thuml/Time-Series-Library" />
</a>
