import torch
from torch import nn
from tslib.layers.Transformer_EncDec import Encoder, EncoderLayer
from tslib.layers.SelfAttention_Family import FullAttention, AttentionLayer
from tslib.layers.Embed import PatchEmbedding
from tslib.utils.hub import load_forecaster

class Model(nn.Module):
    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.model = load_forecaster('Maple728/TimeMoE-50M', '446753ee48ff3726d0606a81d0092d54acee995e')
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    @torch.no_grad()
    def generate(self, x):
        """The authors' rollout [B, L] -> [B, L + pred_len]; their generate() fails on the pinned transformers."""
        x, end = x.unsqueeze(-1), x.shape[1] + self.pred_len
        while x.shape[1] < end:  # each pass takes the longest forecast head that fits
            steps = self.model(x, use_cache=False, max_horizon_length=end - x.shape[1]).logits[:, -1]
            x = torch.cat([x, steps.unsqueeze(-1)], dim=1)
        return x.squeeze(-1)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc.sub(means)
        # the authors' normalisation; the floor is for a constant window, such as a single value, which has no sample deviation
        stdev = x_enc.std(1, keepdim=True, unbiased=x_enc.shape[1] > 1).clamp(min=1e-5)
        x_enc = x_enc.div(stdev)

        outputs = []
        for i in range(x_enc.shape[-1]):
            output = self.generate(x_enc[...,i])
            outputs.append(output)
        dec_out = torch.stack(outputs, dim=-1).to(x_enc.device)
        dec_out = dec_out[:, -self.pred_len:, :]
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
