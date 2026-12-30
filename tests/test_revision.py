import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from types import SimpleNamespace

from tslib import default_args, load_model
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from tslib.utils.revision import Corrected
from tslib.utils.tools import load_weights, save_run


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


@pytest.fixture
def older_run(tmp_path, monkeypatch):
    """A run's folder with weights from before the corrections, and the ways a user loads them. Of the models used here
    the names and shapes stayed the same, so only the mark tells them apart."""
    monkeypatch.chdir(tmp_path)
    dates = pd.date_range('2024-01-01', periods=400, freq='h')
    pd.DataFrame({'date': dates, 'a': np.sin(np.arange(400.)), 'OT': np.cos(np.arange(400.))}).to_csv('data.csv', index=False)

    def make(model, seq_len, pred_len):
        args = default_args(model=model, task_name='long_term_forecast', data='custom', root_path=str(tmp_path), data_path='data.csv',
                            seq_len=seq_len, label_len=6, pred_len=pred_len, enc_in=2, dec_in=2, c_out=2, d_model=8, d_ff=8,
                            n_heads=2, e_layers=1, d_layers=1, dropout=0., train_epochs=1, num_workers=0, use_gpu=False,
                            learning_rate=0., checkpoints=str(tmp_path / 'checkpoints'))
        torch.manual_seed(1)
        older = Exp_Long_Term_Forecast(args).model
        state = {name: value.clone() for name, value in older.state_dict().items() if name != 'revision'}
        folder = tmp_path / 'checkpoints' / 'older'
        folder.mkdir(parents=True)
        save_run(str(folder), SimpleNamespace(state_dict=lambda: state), args)

        def experiment(run):
            torch.manual_seed(2)
            exp = Exp_Long_Term_Forecast(args)
            run(exp)
            return exp.model

        def start():
            args.init = str(folder / 'checkpoint.pth')
            return experiment(lambda exp: exp.train('newer'))

        return older, {'load_model': lambda: load_model(folder), 'test': lambda: experiment(lambda exp: exp.test('older', test=1)),
                       'init': start}
    return make


@pytest.mark.parametrize('way', ['load_model', 'test', 'init'])
@pytest.mark.parametrize('model, seq_len, pred_len', [('Informer', 24, 12), ('Crossformer', 26, 13)])
def test_every_way_to_load_refuses_a_run_from_before_a_correction(older_run, model, seq_len, pred_len, way):
    with pytest.raises(RuntimeError, match='before a correction of the model .*train it again'):
        older_run(model, seq_len, pred_len)[1][way]()


@pytest.mark.parametrize('way', ['load_model', 'test', 'init'])
def test_every_way_to_load_takes_a_run_that_no_correction_touches(older_run, way):
    older, ways = older_run('Crossformer', 24, 12)
    loaded, expected = ways[way]().state_dict(), older.state_dict()
    assert loaded.keys() == expected.keys() and all(torch.equal(loaded[name], value) for name, value in expected.items())
