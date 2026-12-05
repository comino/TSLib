# Save and load

A model is a PyTorch module. Save its weights, and keep the arguments you built it with.

```python
import torch
from tslib import build_model

settings = dict(seq_len=96, pred_len=24, enc_in=3)
model = build_model("DLinear", **settings)
torch.save(model.state_dict(), "dlinear.pth")

again = build_model("DLinear", **settings)
again.load_state_dict(torch.load("dlinear.pth"))
```

Save the mean and standard deviation you scaled your data with next to the weights: a forecast is in scaled units until you turn it back.

A checkpoint written by the command line loads the same way, with the arguments of that run:

```text
weights = torch.load("checkpoints/<run name>/checkpoint.pth", map_location="cpu")
```
