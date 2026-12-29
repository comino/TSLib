import torch
from torch import nn


class Corrected(nn.Module):
    """A model whose computation was corrected: a checkpoint trained before that would load and forecast something else,
    or not fit at all, so it is refused. `corrected` says what changed."""
    corrected: str

    def __init__(self):
        super().__init__()
        self.register_buffer('revision', torch.tensor(1))  # in every checkpoint since the correction

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if prefix + 'revision' not in state_dict:
            error_msgs.append(f'these weights were trained before a correction of the model ({self.corrected}): '
                              'train it again, or load them with the version of TSLib that trained them')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
