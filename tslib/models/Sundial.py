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
        self.model = load_forecaster('thuml/sundial-base-128m', '3212e42564493f520593e5414af4367fc4b49226')
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    @torch.no_grad()
    def generate(self, x, num_samples):
        """The authors' rollout [B, L] -> [B, num_samples, pred_len]; their generate() fails on the pinned transformers."""
        mean, std = x.mean(-1, keepdim=True), x.std(-1, keepdim=True, unbiased=False) + 1e-5
        x, end, samples = (x - mean) / std, x.shape[1] + self.pred_len, []
        while x.shape[1] < end:  # each pass gives up to 720 steps and goes on from the median sample
            samples.append(self.model(x, use_cache=False, num_samples=num_samples, max_output_length=end - x.shape[1]).logits)
            x = torch.cat([x, samples[-1].median(dim=1)[0]], dim=1)
        return torch.cat(samples, dim=-1) * std.unsqueeze(1) + mean.unsqueeze(1)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        outputs = []
        for i in range(x_enc.shape[-1]):
            output = self.generate(x_enc[...,i], num_samples=20)
            output = output.mean(dim=1)
            outputs.append(output)
        dec_out = torch.stack(outputs, dim=-1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
