# Install

You need Python 3.10 or newer and PyTorch 2.3 or newer.

```bash
pip install torch   # the build for your machine: https://pytorch.org
pip install "git+https://github.com/comino/TSLib.git"
```

This installs the package `tslib` with six small dependencies (numpy, pandas, scikit-learn, scipy, threadpoolctl, einops). It works on a laptop without a GPU.

## Models that need one more package

A few models import a package the others do not need. Install it as an extra:

```bash
pip install "tslib-torch[reformer] @ git+https://github.com/comino/TSLib.git"
```

| Extra | For |
|---|---|
| `reformer` | Reformer |
| `wavelet` | WPMixer |
| `plot` | the plots of the command line's test step |
| `datasets` | the classification datasets and downloads from Hugging Face |
| `chronos`, `tirex`, `timesfm`, `transformers` | the pretrained models |

The [notes under the model table](../reference/models.md#notes) say which model needs what. Mamba and Moirai are not extras; they need the [research setup](../research/index.md).

Next: [your first forecast](forecast.md).
