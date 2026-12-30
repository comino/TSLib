# Time Series Library (TSLib)

> **About this fork.** This is an AI-driven fork of [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library). It aims to include modern models and to provide modern tools and benchmark datasets. Changes are written and tested by AI agents (Claude); the maintainer sets the direction.

[![tests](https://github.com/comino/TSLib/actions/workflows/tests.yml/badge.svg)](https://github.com/comino/TSLib/actions/workflows/tests.yml)

**Documentation: [comino.github.io/TSLib](https://comino.github.io/TSLib/)**, with one path for [using the models](https://comino.github.io/TSLib/use/) and one for [doing research](https://comino.github.io/TSLib/research/).

**What this fork adds** (details and upstream pull request numbers in [CHANGELOG.md](./CHANGELOG.md)):
- **Models:** FISformer, Times2D and LMSAutoTSF, each run against the numbers of its paper.
- **Fixes:** open upstream bug fixes for classification, M4, DLinear and `--freq`; `run.py` works on a machine without a GPU and from any directory.
- **Tools:** `pip install`, a `Forecaster` that trains on a pandas DataFrame and forecasts in its units, every model by name from Python, a [documentation site](https://comino.github.io/TSLib/).
- **Tests:** a pytest suite and CI. Every change of behaviour comes with a test.

> **中文文档**：[README_zh.md](./README_zh.md)

## Quick Start

You need Python 3.10 or newer and PyTorch 2.3 or newer:

```bash
pip install torch   # the build for your platform: https://pytorch.org
pip install "git+https://github.com/comino/TSLib.git"
```

```python
import numpy as np
import pandas as pd
from tslib import Forecaster

frame = pd.DataFrame({"load": 500 + 100 * np.sin(np.arange(1000) * 2 * np.pi / 24) + np.random.randn(1000)},
                     index=pd.date_range("2024-01-01", periods=1000, freq="h"))   # your data: one column per series
future = Forecaster("DLinear", pred_len=24).fit(frame).predict()                  # [24, 1]: the next 24 hours
```

- **Use the models** on your own data, from Python or on a CSV file: [comino.github.io/TSLib/use](https://comino.github.io/TSLib/use/)
- **Do research**: clone, datasets, the experiment scripts of the paper tables, your own model: [comino.github.io/TSLib/research](https://comino.github.io/TSLib/research/)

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

Pretrained models for zero-shot forecasting. They download their weights and need the packages named on the [install page](./docs/use/index.md#models-that-need-one-more-package). ☐ Toto is named by upstream, but its code is not in the repo.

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

Before you quote a number measured with this library, read [what the numbers mean](https://comino.github.io/TSLib/research/protocol/): seven choices of the evaluation protocol.

## Credits and Citation

This library is a fork of [Time-Series-Library](https://github.com/thuml/Time-Series-Library) by the THUML group at Tsinghua University. The models, the experiments and the benchmark are their work and that of the papers' authors. The maintainer of this fork is not an author of any of it.

If you use this library in research, please cite the original authors:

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

and the paper of each model you use (see [Models](#models)).

## Contact

Questions, bugs and ideas about this fork: open an issue at [github.com/comino/TSLib/issues](https://github.com/comino/TSLib/issues). The original authors are not involved in this fork; please do not write to them about it.

## Acknowledgement

The original library is constructed based on the following repos:

- Forecasting: https://github.com/thuml/Autoformer.

- Anomaly Detection: https://github.com/thuml/Anomaly-Transformer.

- Classification: https://github.com/thuml/Flowformer.

All the experiment datasets are public; the original authors obtained them from the following links:

- Long-term Forecasting and Imputation: https://github.com/thuml/Autoformer.

- Short-term Forecasting: https://github.com/ServiceNow/N-BEATS.

- Anomaly Detection: https://github.com/thuml/Anomaly-Transformer.

- Classification: https://www.timeseriesclassification.com/.

## Thanks to the Contributors of the Original Library

<a href="https://github.com/thuml/Time-Series-Library/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=thuml/Time-Series-Library" />
</a>
