import torch
from torch import nn


class Corrected(nn.Module):
    """A model whose computation was corrected: a checkpoint trained before that would load and forecast something else,
    or not fit at all, so it is refused. `corrected` says what changed; an instance whose configuration the correction
    does not touch sets it to None, and older weights load."""
    corrected: str | None

    def __init__(self):
        super().__init__()
        self.register_buffer('revision', torch.tensor(1))  # in every checkpoint since the correction

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if prefix + 'revision' not in state_dict and any(name.startswith(prefix) for name in state_dict):
            if self.corrected is not None:  # at once: an error in error_msgs is raised after the weights are copied
                raise RuntimeError(f'these weights were trained before a correction of the model ({self.corrected}): '
                                   'train it again, or load them with the version of TSLib that trained them')
            state_dict[prefix + 'revision'] = torch.tensor(1)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
