# Set up for research

For experiments you work in a clone: it holds `run.py`, the experiment scripts of every paper table, and the tests.

## 1. Clone and install

```bash
git clone https://github.com/comino/TSLib.git
cd TSLib
conda create -n tslib python=3.11
conda activate tslib
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # the build for your CUDA version
pip install -r requirements.txt
```

`run.py` also runs on a machine without a GPU; it then uses the CPU.

## 2. Get the datasets

The preprocessed benchmark datasets are provided by the original authors: [[Google Drive]](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing), [[Baidu Drive]](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy) or [[Hugging Face]](https://huggingface.co/datasets/thuml/Time-Series-Library). Then place the downloaded data in the folder `./dataset`.

Put them in `./dataset`, so that for example `./dataset/ETT-small/ETTh1.csv` exists.

## 3. Check the setup

One epoch of a linear model on ETTh1 takes under a minute:

```bash
python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id test_long --model DLinear --data ETTh1 --features M --seq_len 96 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --train_epochs 1 --num_workers 2
```

## Two models need more

- **Mamba** (Linux and CUDA only): install the `mamba_ssm` wheel that matches your CUDA and PyTorch version from the [Mamba releases](https://github.com/state-spaces/mamba/releases).
- **Moirai**: `pip install uni2ts --no-deps`.

Next: [reproduce a paper number](reproduce.md).
