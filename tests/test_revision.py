import pytest
import torch
from torch import nn

from tslib.utils.revision import Corrected
from tslib.utils.tools import load_weights


class Model(Corrected):
    corrected = 'the attention has its residual'

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 2)


@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize('prefix', ['', 'module.'])
def test_weights_from_before_a_correction_are_refused_with_the_reason(tmp_path, strict, prefix):
    torch.save({prefix + name: value for name, value in nn.ModuleDict({'head': nn.Linear(3, 2)}).state_dict().items()}, tmp_path / 'old.pth')
    with pytest.raises(RuntimeError, match='before a correction of the model .the attention has its residual.: train it again'):
        load_weights(Model(), tmp_path / 'old.pth', strict=strict)


@pytest.mark.parametrize('saved, loading', [(nn.Module, nn.Module), (nn.DataParallel, nn.Module), (nn.Module, nn.DataParallel)])
def test_weights_from_after_it_load(tmp_path, saved, loading):
    wrap = {nn.Module: lambda model: model, nn.DataParallel: nn.DataParallel}
    trained, fresh = Model(), Model()
    torch.save(wrap[saved](trained).state_dict(), tmp_path / 'new.pth')
    load_weights(wrap[loading](fresh), tmp_path / 'new.pth')
    assert torch.equal(fresh.head.weight, trained.head.weight)
    assert sum(p.numel() for p in fresh.parameters()) == 8  # the mark is no parameter


def test_a_refusal_leaves_the_model_as_it_was():
    fresh, old = Model(), {name: value for name, value in Model().state_dict().items() if name != 'revision'}
    before = {name: value.clone() for name, value in fresh.state_dict().items()}
    with pytest.raises(RuntimeError, match='before a correction'):
        fresh.load_state_dict(old)
    assert all(torch.equal(value, before[name]) for name, value in fresh.state_dict().items())


def test_a_start_that_brings_nothing_for_a_corrected_part_leaves_it_fresh():
    whole, top = nn.ModuleDict({'backbone': Model(), 'top': nn.Linear(2, 1)}), nn.Linear(2, 1)
    before = whole['backbone'].head.weight.clone()
    missing = whole.load_state_dict({f'top.{name}': value for name, value in top.state_dict().items()}, strict=False).missing_keys
    assert torch.equal(whole['top'].weight, top.weight) and torch.equal(whole['backbone'].head.weight, before)
    assert set(missing) == {'backbone.revision', 'backbone.head.weight', 'backbone.head.bias'}


def test_older_weights_of_an_untouched_configuration_load_into_a_model_without_storage():
    old, target = {name: value for name, value in Model().state_dict().items() if name != 'revision'}, Model().to('meta')
    target.corrected = None
    target.load_state_dict(old, assign=True)
    assert not target.revision.is_meta and target.revision.item() == 1 and not target.head.weight.is_meta
