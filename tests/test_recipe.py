"""The opt-in training recipe of long-term forecasting. Expected values come from the definitions of AdamW, of a
linear warmup with a cosine decay and of clipping by norm, as the docs page states them, not from the code."""
import math
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tests.test_bughunt_exp import Level, bare, csv_dir, forecast_args  # noqa: F401  (csv_dir is a fixture)
from tslib import default_args
from tslib.data_provider import data_loader
from tslib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
from tslib.exp.exp_classification import Exp_Classification
from tslib.exp.exp_imputation import Exp_Imputation
from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast as Exp
from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from tslib.exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast
from tslib.utils import recipe
from tslib.utils.tools import dotdict

BATCHES = 9  # tiny.csv: 70 training rows, windows of 4 + 2 -> 65 windows, in batches of 8
RATE = 0.01


class Idle(nn.Module):
    """Forecasts with one weight; a matrix and a vector that the loss leaves alone (their gradient is zero, not absent)."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.full((1,), 0.1))
        self.matrix, self.vector = nn.Parameter(torch.ones(2, 2)), nn.Parameter(torch.ones(2))

    def forward(self, x, *_):
        return x[:, -2:, :] * self.w + 0 * (self.matrix.sum() + self.vector.sum())


def trained(root, monkeypatch, steps=None, **flags):  # the stub after one run, and what its optimizer did at every step
    monkeypatch.chdir(root)
    exp, steps = bare(Exp, Idle(), learning_rate=RATE, **{**forecast_args(root), **flags}), [] if steps is None else steps
    select = Exp._select_optimizer

    def spy(self):
        optimizer = select(self)
        step = optimizer.step

        def record(*args, **kwargs):
            norm = torch.sqrt(sum((p.grad ** 2).sum() for p in self.model.parameters())).item()
            rates = {group['lr'] for group in optimizer.param_groups}
            assert len(rates) == 1, f'the parameter groups train at different rates: {rates}'
            steps.append((type(optimizer), *rates, norm))
            return step(*args, **kwargs)
        optimizer.step = record
        return optimizer
    monkeypatch.setattr(Exp, '_select_optimizer', spy)
    exp.train('run')
    return exp.model, steps


def test_without_a_flag_a_run_trains_as_upstream(csv_dir, monkeypatch):
    # upstream's type1 sets, after epoch n, the rate to learning_rate * 0.5 ** (n - 1): the third epoch is the first at half
    model, steps = trained(csv_dir, monkeypatch, train_epochs=3)
    assert [kind for kind, _, _ in steps] == [torch.optim.Adam] * 3 * BATCHES
    assert [rate for _, rate, _ in steps] == [RATE] * 2 * BATCHES + [RATE / 2] * BATCHES
    assert torch.equal(model.matrix, torch.ones(2, 2)) and torch.equal(model.vector, torch.ones(2))


def test_cosine_falls_from_the_first_epoch_on(csv_dir, monkeypatch):
    # TimeFilter, utils/tools.py: after epoch n of N the rate is learning_rate / 2 * (1 + cos(pi n / N))
    _, steps = trained(csv_dir, monkeypatch, train_epochs=4, lradj='cosine')
    by_hand = [RATE * (1 + math.cos(math.pi * n / 4)) / 2 for n in range(4)]
    assert [rate for _, rate, _ in steps[::BATCHES]] == pytest.approx(by_hand)


def test_adamw_shrinks_a_weight_the_loss_leaves_alone_by_rate_times_decay_per_step(csv_dir, monkeypatch):
    model, steps = trained(csv_dir, monkeypatch, optim='adamw', weight_decay=0.5)
    assert len(steps) == BATCHES, 'precondition: one epoch of nine steps'
    shrunk = (1 - RATE * 0.5) ** BATCHES  # decoupled decay: w <- w - rate * decay * w
    assert model.matrix.detach().numpy() == pytest.approx(shrunk, rel=1e-5)
    assert model.vector.detach().numpy() == pytest.approx(shrunk, rel=1e-5)


def test_adamw_without_a_decay_takes_its_own_default(csv_dir, monkeypatch):  # torch.optim.AdamW: weight_decay 0.01
    model, _ = trained(csv_dir, monkeypatch, optim='adamw')
    assert model.matrix.detach().numpy() == pytest.approx((1 - RATE * 0.01) ** BATCHES, rel=1e-6)
    assert not torch.equal(model.matrix, torch.ones(2, 2))


def test_no_decay_norm_bias_spares_parameters_with_one_dimension(csv_dir, monkeypatch):
    model, _ = trained(csv_dir, monkeypatch, optim='adamw', weight_decay=0.5, no_decay_norm_bias=True)
    assert torch.equal(model.vector, torch.ones(2)), 'a vector (bias, normalisation weight) was decayed'
    assert model.matrix.detach().numpy() == pytest.approx((1 - RATE * 0.5) ** BATCHES, rel=1e-5)


def test_warmup_cosine_rises_linearly_then_follows_half_a_cosine_to_lr_min(csv_dir, monkeypatch):
    warm, low, total = 4, 1e-4, 2 * BATCHES
    _, steps = trained(csv_dir, monkeypatch, train_epochs=2, lradj='warmup_cosine', warmup_steps=warm, lr_min=low)
    rates = [rate for _, rate, _ in steps]
    assert len(rates) == total, 'precondition: both epochs ran'
    assert rates[:warm] == pytest.approx([RATE * k / warm for k in (1, 2, 3, 4)])
    cosine = [low + (RATE - low) * (1 + math.cos(math.pi * t / (total - warm - 1))) / 2 for t in range(total - warm)]
    assert rates[warm:] == pytest.approx(cosine)
    assert rates[warm] == pytest.approx(RATE) and rates[-1] == pytest.approx(low)
    assert all(later < earlier for earlier, later in zip(rates[warm:], rates[warm + 1:]))


@pytest.mark.parametrize('groups', [{}, dict(optim='adamw', no_decay_norm_bias=True)], ids=['one group', 'two groups'])
def test_constant_keeps_the_rate_after_the_warmup(csv_dir, monkeypatch, groups):
    _, steps = trained(csv_dir, monkeypatch, train_epochs=2, lradj='constant', warmup_steps=3, **groups)
    rates = [rate for _, rate, _ in steps]
    assert rates[:3] == pytest.approx([RATE / 3, 2 * RATE / 3, RATE]) and rates[3:] == [RATE] * (2 * BATCHES - 3)


def watched(monkeypatch):  # the learning rate and the first beta of every step that Adam takes
    seen, step = [], torch.optim.Adam.step

    def record(self, *args, **kwargs):
        seen.append((self.param_groups[0]['lr'], self.param_groups[0]['betas'][0]))
        return step(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, 'step', record)
    return seen


def one_cycle(epochs, steps_per_epoch, pct_start):
    """TimeMixer, run and experiment at e246105: OneCycleLR with these five arguments, advanced after every optimizer step."""
    optimizer, seen = torch.optim.Adam([nn.Parameter(torch.zeros(1))], lr=RATE), []
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer=optimizer, steps_per_epoch=steps_per_epoch, pct_start=pct_start,
                                                   epochs=epochs, max_lr=RATE)
    for _ in range(epochs * steps_per_epoch):
        seen.append((optimizer.param_groups[0]['lr'], optimizer.param_groups[0]['betas'][0]))
        optimizer.step()
        schedule.step()
    return seen


def same(steps, wanted):
    assert len(steps) == len(wanted), 'precondition: every epoch ran'
    np.testing.assert_allclose(steps, wanted, rtol=1e-9)


@pytest.mark.parametrize('flags, pct_start', [({}, 0.3), (dict(pct_start=0.2), 0.2)])  # PyTorch's default and TimeMixer's
def test_tst_is_pytorchs_one_cycle_per_optimizer_step(csv_dir, monkeypatch, flags, pct_start):
    steps, wanted = watched(monkeypatch), one_cycle(3, BATCHES, pct_start)
    steps.clear()
    trained(csv_dir, monkeypatch, train_epochs=3, lradj='TST', **flags)
    same(steps, wanted)


@pytest.mark.parametrize('pct_start', [0.0, 0.25, 0.5, 0.9])
def test_tst_takes_other_shares_as_pytorch_does(pct_start):
    settings = recipe.schedule(default_args(lradj='TST', learning_rate=RATE, pct_start=pct_start), 12)
    steps = [settings(step) for step in range(12)]
    same([(step['lr'], step['betas'][0]) for step in steps], one_cycle(3, 4, pct_start))


@pytest.mark.parametrize('pct_start, ends', [(0.25, (RATE, RATE / 25e4)), (1.0, (RATE / 25, RATE))])
def test_tst_runs_where_the_peak_is_the_first_or_the_last_step(pct_start, ends):  # OneCycleLR divides by zero there
    settings = recipe.schedule(default_args(lradj='TST', learning_rate=RATE, pct_start=pct_start), 4)
    assert [settings(step)['lr'] for step in (0, 3)] == pytest.approx(ends)


def test_segrnn_warms_for_an_epoch_keeps_the_rate_for_three_and_decays_by_a_fifth(csv_dir, monkeypatch):
    # SegRNN at 8e869ec, exp/exp_main.py and utils/tools.py: the OneCycleLR it creates sets max_lr / 25 and beta 0.95 and is never
    # stepped; after epoch n the rate becomes learning_rate * 0.8 ** max(0, n - 3)
    steps = watched(monkeypatch)
    trained(csv_dir, monkeypatch, train_epochs=6, patience=6, lradj='segrnn')
    rates = [RATE / 25, RATE, RATE, RATE, RATE * 0.8, RATE * 0.64]
    same(steps, [(rate, 0.95) for rate in rates for _ in range(BATCHES)])


def test_micn_keeps_the_rate_for_two_epochs_and_then_loses_a_quarter_of_it_per_epoch(csv_dir, monkeypatch):
    # MICN at 370c69b, utils/tools.py: its type1 sets, after epoch n, the rate to learning_rate * 0.75 ** (n - 1)
    steps = watched(monkeypatch)
    trained(csv_dir, monkeypatch, train_epochs=4, patience=4, lradj='micn')
    same(steps, [(RATE * factor, 0.9) for factor in (1, 1, 0.75, 0.75 ** 2) for _ in range(BATCHES)])


def test_m4_trains_with_the_one_cycle_too(tmp_path, monkeypatch):  # TimeMixer at e246105, exp/exp_short_term_forecasting.py
    def load(training=True, dataset_file=None):  # stands in for the M4 files, which are a download
        return SimpleNamespace(ids=np.arange(5).astype(str), groups=np.array(['Yearly'] * 5), values=np.full((5, 30 if training else 6), 100.0))
    monkeypatch.setattr(data_loader.M4Dataset, 'load', staticmethod(load))
    steps, wanted = watched(monkeypatch), one_cycle(3, 3, 0.2)
    steps.clear()
    exp = bare(Exp_Short_Term_Forecast, Level(lambda w, x: w.expand(len(x), 6, 1)), task_name='short_term_forecast', data='m4',
               seasonal_patterns='Yearly', seq_len=12, label_len=6, pred_len=6, batch_size=2, learning_rate=RATE, train_epochs=3,
               checkpoints=str(tmp_path), lradj='TST', pct_start=0.2)
    exp.args.frequency_map = 1
    recipe.check(exp.args, Exp_Short_Term_Forecast.RECIPE)
    exp.train('m4')
    same(steps, wanted)


def test_clip_grad_bounds_the_norm_of_the_gradient_of_every_step(csv_dir, monkeypatch):
    bound = 1e-3
    _, free = trained(csv_dir, monkeypatch)
    assert max(norm for _, _, norm in free) > 10 * bound, 'precondition: without clipping the gradients are larger'
    _, clipped = trained(csv_dir, monkeypatch, clip_grad=bound)
    assert max(norm for _, _, norm in clipped) <= bound * (1 + 1e-5)
    assert min(norm for _, _, norm in clipped) > 0


def checkpoint(root, monkeypatch, change=lambda state: state):  # the weights of a short run, saved as a run saves them
    monkeypatch.chdir(root)
    state = Exp(default_args(num_workers=0, **forecast_args(root))).train('first').state_dict()
    torch.save(change({name: weights.clone() for name, weights in state.items()}), root / 'start.pth')
    return state


def started(root, **flags):  # a run that cannot move its weights: what it ends with is what it started from
    return Exp(default_args(num_workers=0, learning_rate=0.0, init=str(root / 'start.pth'), **forecast_args(root), **flags))


def test_init_starts_the_training_from_the_checkpoints_weights(csv_dir, monkeypatch):
    saved = checkpoint(csv_dir, monkeypatch)
    torch.manual_seed(7)  # another initialisation than the first run's
    state = started(csv_dir).train('second').state_dict()
    assert saved.keys() == state.keys() and all(torch.equal(state[name], saved[name]) for name in saved)


def test_init_takes_the_checkpoint_of_a_multi_gpu_run(csv_dir, monkeypatch):  # saved from the DataParallel wrapper
    saved = checkpoint(csv_dir, monkeypatch, lambda state: {'module.' + name: weights for name, weights in state.items()})
    state = started(csv_dir).train('second').state_dict()
    assert all(torch.equal(state[name], saved[name]) for name in saved)


def test_init_loads_what_matches_and_names_the_rest(csv_dir, monkeypatch, capsys):
    def change(state):
        gone = sorted(state)[0]
        return {**{name: weights for name, weights in state.items() if name != gone}, 'head.extra': torch.zeros(3)}
    saved = checkpoint(csv_dir, monkeypatch, change)
    gone, kept = sorted(saved)[0], sorted(saved)[1:]
    capsys.readouterr()
    state = started(csv_dir).train('second').state_dict()
    printed = capsys.readouterr().out
    assert kept, 'precondition: more than one tensor'
    assert all(torch.equal(state[name], saved[name]) for name in kept)
    line = next((line for line in printed.splitlines() if 'start.pth' in line), '')
    assert gone in line and 'head.extra' in line, printed[-600:]


def test_init_of_weights_of_another_shape_is_an_error(csv_dir, monkeypatch):
    checkpoint(csv_dir, monkeypatch, lambda state: {name: torch.zeros(2, 3, 5) for name in state})
    with pytest.raises(RuntimeError, match='size mismatch'):
        started(csv_dir).train('second')


@pytest.mark.parametrize('flags, named', [
    (dict(weight_decay=0.1), 'weight_decay'),  # Adam's own decay is the coupled one: not offered
    (dict(no_decay_norm_bias=True), 'no_decay_norm_bias'),
    (dict(warmup_steps=5), 'warmup_steps'),  # the schedules per epoch have no warmup
    (dict(lr_min=1e-5, lradj='constant'), 'lr_min'),
    (dict(init='start.pth', is_training=0), 'init'),
    (dict(clip_grad=0.0), 'clip_grad'),
    (dict(clip_grad=-1.0), 'clip_grad'),
    (dict(clip_grad=float('nan')), 'clip_grad'),  # it would turn every weight into NaN
    (dict(lradj='warmup_cosine', lr_min=float('nan')), 'lr_min'),
    (dict(lradj='warmup_cosine', lr_min=float('inf')), 'lr_min'),
    (dict(lradj='warmup_cosine', warmup_steps=-1), 'warmup_steps'),
    (dict(pct_start=0.2), 'pct_start'),
    (dict(pct_start=0.2, lradj='constant'), 'pct_start'),
    (dict(pct_start=1.1, lradj='TST'), 'pct_start'),
    (dict(pct_start=float('nan'), lradj='TST'), 'pct_start'),
    (dict(warmup_steps=5, lradj='TST'), 'warmup_steps'),  # it has its own
    (dict(warmup_steps=5, lradj='segrnn'), 'warmup_steps'),
    (dict(warmup_steps=5, lradj='micn'), 'warmup_steps'),
    (dict(lradj='no_such'), 'lradj'),  # training reads it: upstream crashed after the first epoch
])
def test_a_flag_that_would_change_nothing_or_cannot_work_is_refused(csv_dir, flags, named):
    with pytest.raises(ValueError, match=named):
        Exp(default_args(num_workers=0, **{**forecast_args(csv_dir), **flags}))


@pytest.mark.parametrize('Other, task', [
    (Exp_Short_Term_Forecast, 'short_term_forecast'), (Exp_Imputation, 'imputation'),
    (Exp_Anomaly_Detection, 'anomaly_detection'), (Exp_Classification, 'classification'),
    (Exp_Zero_Shot_Forecast, 'zero_shot_forecast')])
@pytest.mark.parametrize('flags, named', [
    (dict(optim='adamw'), 'optim'), (dict(clip_grad=1.0), 'clip_grad'), (dict(init='start.pth'), 'init'),
    (dict(lradj='warmup_cosine'), 'lradj'), (dict(lradj='constant'), 'lradj'), (dict(lradj='segrnn'), 'lradj'), (dict(lradj='micn'), 'lradj'),
    (dict(lradj='TST', clip_grad=1.0), 'clip_grad'), (dict(pct_start=0.2), 'pct_start'), (dict(report=True), 'report')])
def test_the_other_tasks_refuse_the_recipe_instead_of_ignoring_it(Other, task, flags, named):
    with pytest.raises(ValueError, match=f'{named}.*long_term_forecast'):
        Other(default_args(task_name=task, model='DLinear', num_workers=0, **flags))


@pytest.mark.parametrize('Other, task', [(Exp_Imputation, 'imputation'), (Exp_Anomaly_Detection, 'anomaly_detection'),
                                         (Exp_Classification, 'classification'), (Exp_Zero_Shot_Forecast, 'zero_shot_forecast')])
def test_the_tasks_without_the_one_cycle_refuse_it(Other, task):
    with pytest.raises(ValueError, match='lradj'):
        Other(default_args(task_name=task, model='DLinear', num_workers=0, lradj='TST'))


NEW = 'pct_start optim weight_decay no_decay_norm_bias warmup_steps lr_min clip_grad init report run_seed deterministic'.split()


@pytest.mark.parametrize('made', [lambda fields: SimpleNamespace(**fields), dotdict], ids=['namespace', 'dotdict'])
def test_arguments_made_by_hand_without_the_new_fields_train_as_before(csv_dir, monkeypatch, made):
    # notebooks and upstream's tutorial build the arguments themselves; dotdict answers None for a field it lacks
    monkeypatch.chdir(csv_dir)
    whole = vars(default_args(num_workers=0, learning_rate=RATE, **{**forecast_args(csv_dir), 'train_epochs': 3}))
    fields = {name: value for name, value in whole.items() if name not in NEW}
    assert len(fields) == len(whole) - len(NEW), 'precondition: every new field was there to leave out'
    torch.manual_seed(3)
    by_hand = Exp(made(fields)).train('hand').state_dict()
    torch.manual_seed(3)
    by_parser = Exp(SimpleNamespace(**whole)).train('parser').state_dict()
    assert all(torch.equal(by_hand[name], by_parser[name]) for name in by_parser)
    exp = Exp(made(fields))  # and the report is off: the test step writes none
    exp.test('hand', test=1)
    assert not (csv_dir / 'results' / 'hand' / 'run.json').exists() and (csv_dir / 'results' / 'hand' / 'pred.npy').exists()


@pytest.mark.parametrize('flags', [dict(is_training=0), dict(is_training=0, lradj='segrnn'), dict(is_training=0, lradj='TST', pct_start=0.2),
                                   dict(is_training=0, lradj='constant'), dict(is_training=0, lradj='micn'),
                                   dict(task_name='classification', lradj='type4')])
def test_an_lradj_that_a_run_never_reads_is_not_refused(csv_dir, flags):  # main accepted it there; a script may pass one
    args = default_args(num_workers=0, **{**forecast_args(csv_dir), 'lradj': 'TST', **flags})
    Exp_ = Exp_Classification if flags.get('task_name') else Exp
    recipe.check(args, Exp_.RECIPE)  # what the experiment's constructor checks before it loads data


@pytest.mark.parametrize('lradj, room, low', [('warmup_cosine', BATCHES - 2, 0.0), ('warmup_cosine', BATCHES - 2, 1e-4), ('constant', BATCHES, 0.0)])
def test_a_warmup_that_leaves_the_schedule_no_room_is_refused_before_a_step(csv_dir, monkeypatch, lradj, room, low):
    # training.md: refused is a warmup "that leaves the schedule no room (for warmup_cosine at least two steps after it)"
    _, steps = trained(csv_dir, monkeypatch, lradj=lradj, warmup_steps=room, lr_min=low)
    rates = [rate for _, rate, _ in steps]
    assert rates == pytest.approx([RATE * k / room for k in range(1, room + 1)] + [RATE, low][:BATCHES - room]), 'the longest that fits'
    shutil.rmtree('checkpoints')
    for warm in sorted({room + 1, BATCHES, BATCHES + 1, 500} - {room}):
        steps = []
        with pytest.raises(ValueError, match=f'warmup_steps {warm}.*{BATCHES} optimizer steps.*at most {room}'):
            trained(csv_dir, monkeypatch, steps, lradj=lradj, warmup_steps=warm, lr_min=low)
        assert steps == [], 'the weights moved before the refusal'
    assert not list(csv_dir.glob('checkpoints/*/*')), 'a refused run wrote a checkpoint'


@pytest.mark.parametrize('clip', [None, 1.0])
@pytest.mark.parametrize('lradj', ['warmup_cosine', 'constant'])
def test_a_step_that_mixed_precision_skips_does_not_move_the_schedule(csv_dir, monkeypatch, lradj, clip):
    # training.md: the schedules count optimizer steps. A CPU GradScaler stands in for CUDA's: it skips a step the same way
    calls, skipped = [], (1, 3, BATCHES + 1)  # the first and third batch, and one of the second epoch

    class Overflows(Idle):
        def forward(self, x, *_):
            calls.append(self.training)
            return super().forward(x) * (float('inf') if self.training and sum(calls) in skipped else 1)
    monkeypatch.setitem(globals(), 'Idle', Overflows)
    monkeypatch.setattr(torch.cuda.amp, 'GradScaler', lambda: torch.amp.GradScaler('cpu', growth_interval=2))  # the scale also grows
    _, steps = trained(csv_dir, monkeypatch, train_epochs=2, lradj=lradj, warmup_steps=4, use_amp=True, clip_grad=clip)
    rates, total = [rate for _, rate, _ in steps], 2 * BATCHES
    assert len(rates) == total - len(skipped), 'precondition: the overflows were skipped'
    after = [RATE * (1 + math.cos(math.pi * t / (total - 5))) / 2 if lradj == 'warmup_cosine' else RATE for t in range(total - 4)]
    assert rates == pytest.approx(([RATE * k / 4 for k in (1, 2, 3, 4)] + after)[:len(rates)])


def test_an_empty_or_missing_init_is_refused_before_anything_is_built(csv_dir):  # `--init "$START"` with the variable unset
    for path in ('', str(csv_dir / 'no_such.pth')):
        with pytest.raises(ValueError, match='init'):
            Exp(default_args(num_workers=0, init=path, **forecast_args(csv_dir)))


@pytest.mark.parametrize('flags', [dict(optim='adamw'), dict(clip_grad=1.0), dict(lradj='warmup_cosine', lr_min=1e-5),
                                   dict(lradj='warmup_cosine', warmup_steps=2)])
def test_a_test_only_run_refuses_what_only_a_training_reads(csv_dir, flags):
    with pytest.raises(ValueError, match='is_training'):
        Exp(default_args(num_workers=0, is_training=0, **{**forecast_args(csv_dir), **flags}))
