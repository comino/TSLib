# Add your model

## 1. One file

Create `tslib/models/MyModel.py` with a class `Model`. `tslib/models/DLinear.py` is a short example to copy.

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, configs):                      # configs: the arguments of run.py
        super().__init__()
        self.pred_len = configs.pred_len
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # x_enc: [batch, seq_len, channels]; return [batch, pred_len, channels]
        return self.linear(x_enc.transpose(1, 2)).transpose(1, 2)
```

The experiments find the file by its name. Nothing else has to be registered. This example forecasts only; for the other tasks `forward` has to return what that task expects, as `DLinear.py` shows.

## 2. Run it

```bash
python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id my_model --model MyModel --data ETTh1 --features M --seq_len 96 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7
```

To compare with the other models, copy one of their scripts in `./scripts` and replace the model name: same data, same split, same metrics.

## 3. Share it

To have the model in the library, open a pull request at [comino/TSLib](https://github.com/comino/TSLib/pulls) with:

- the model file,
- an entry in `tslib/registry.py` with the tasks it offers; the tests then check each of them,
- a line in `tools/papers.csv` with its paper,
- one script that reproduces a number of your paper.
