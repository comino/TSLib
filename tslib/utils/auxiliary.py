"""A loss that a model adds to the one it is trained on, such as TimeFilter's routing loss."""
from torch import nn


class Auxiliary(dict):
    """A model's `auxiliary`: device -> the loss of the last forward pass in training there. nn.DataParallel's replicas share
    this dict with the model; an attribute set on a replica would be lost."""

    def __reduce__(self):  # a copy of the model starts without: a graph cannot be copied
        return Auxiliary, ()


def with_auxiliary(model, loss):
    """What a training loop minimises: `loss` plus the model's own, the mean over its replicas. Unchanged for a model without."""
    kept = getattr(model.module if isinstance(model, nn.DataParallel) else model, 'auxiliary', None)
    if kept:
        loss = loss + sum(value.to(loss.device) for value in kept.values()) / len(kept)
        kept.clear()
    return loss
