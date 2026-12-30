# Set up for research

For experiments you work in a clone: it holds `run.py`, the experiment scripts of every paper table, and the tests.

## 1. Clone and install

```bash
git clone https://github.com/comino/TSLib.git
cd TSLib
conda create -n tslib python=3.11
conda activate tslib
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`requirements.txt` needs Python 3.11, 3.12 or 3.13: its pinned packages do not install on older or newer ones. It brings its own PyTorch: the packages of the pretrained models ask for 2.6 or newer and replace an older one installed first. If the last line prints `False` on a machine with a GPU, install the PyTorch build for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/). The tests of this library run on PyTorch 2.5.1 on the CPU.

`run.py` also runs on a machine without a GPU; it then uses the CPU.

## 2. Get the datasets

The preprocessed benchmark datasets are provided by the original authors: [[Google Drive]](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing), [[Baidu Drive]](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy) or [[Hugging Face]](https://huggingface.co/datasets/thuml/Time-Series-Library). Then place the downloaded data in the folder `./dataset`. So for example `./dataset/ETT-small/ETTh1.csv` exists.

## 3. Check the setup

One epoch of a linear model on ETTh1 takes under a minute:

```bash
python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id test_long --model DLinear --data ETTh1 --features M --seq_len 96 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --train_epochs 1 --num_workers 2
```

## Models that need more

- **Mamba** and **MambaSingleLayer** (Linux and CUDA only): install the `mamba_ssm` wheel that matches your CUDA and PyTorch version from the [Mamba releases](https://github.com/state-spaces/mamba/releases). For the PyTorch 2.6.0 from PyPI that `requirements.txt` brings, take the wheel named in the `Dockerfile`: it is built for 2.5 but loads, and the ones of the same release for 2.6 do not.
- **Moirai**: `pip install uni2ts --no-deps`.
- **TimeMoE** and **Sundial** need `transformers` 4.40 or a newer 4, as `requirements.txt` pins it: their code comes with the weights and does not work on older versions or on 5.
- **Chronos, Chronos2, Moirai and TimesFM** run on a CUDA GPU only: they name the device themselves.

## Docker

The repository holds a `Dockerfile` and a `docker-compose.yml` from the original library. This fork has not tested them.

Next: [reproduce a paper number](reproduce.md).
