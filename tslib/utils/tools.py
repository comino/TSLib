import hashlib
import io
import json
import os
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
import pandas as pd
import math



def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == "cosine":
        lr_adjust = {epoch: args.learning_rate /2 * (1 + math.cos(epoch / args.train_epochs * math.pi))}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


def arguments(args):
    """The arguments as a plain dict, also of a dotdict: vars() of one is empty."""
    return dict(args) if isinstance(args, dict) else vars(args)


def load_weights(model, file, device='cpu', strict=True):
    """Load a checkpoint into a model, either of them of one device or of several GPUs; returns (state, unmatched names)."""
    state = torch.load(file, map_location=device, weights_only=True)
    inner = model.module if isinstance(model, nn.DataParallel) else model
    names, bare = inner.state_dict().keys(), {name.removeprefix('module.') for name in state}
    # nn.DataParallel puts module. before the names; a model may have a child called module itself, and no name may come twice
    if len(bare) == len(state) and len(names & bare) > len(names & state.keys()):
        consume_prefix_in_state_dict_if_present(state, 'module.')
    return state, inner.load_state_dict(state, strict=strict)


def sha256(file):
    """The hash of an open file, which is then at its start again."""
    total = hashlib.sha256()
    while block := file.read(1 << 20):
        total.update(block)
    file.seek(0)
    return total.hexdigest()


def save_run(path, model, args=None, data=None, **more):
    """A model's weights and, with args, their config.json, which names them by hash: load_model refuses any other pair.
    Both are complete before the first is replaced, the config first, so that no older config stays beside new weights."""
    with tempfile.TemporaryDirectory(dir=path, prefix='saving-') as new:
        names = ['checkpoint.pth']
        torch.save(model.state_dict(), os.path.join(new, 'checkpoint.pth'))
        if args is not None:
            with open(os.path.join(new, 'checkpoint.pth'), 'rb') as weights:
                save_config(new, args, data, checkpoint_sha256=sha256(weights), **more)
            names = ['config.json', 'checkpoint.pth']
        for name in names:
            os.replace(os.path.join(new, name), os.path.join(path, name))


def save_config(path, args, data=None, **more):
    """Next to a run's weights: its arguments and how the training data was scaled, for tslib.load_model; `more` is added."""
    scaler, normalizer = getattr(data, 'scaler', None), getattr(data, 'normalizer', None)  # the classification loader's
    scaling = None
    if hasattr(scaler, 'mean_'):
        scaling = {'mean': scaler.mean_.tolist(), 'std': scaler.scale_.tolist()}
    elif getattr(normalizer, 'mean', None) is not None:
        scaling = {'mean': normalizer.mean.tolist(), 'std': normalizer.std.tolist()}
    with open(os.path.join(path, 'config.json'), 'w') as file:
        plain = lambda value: value.item() if hasattr(value, 'item') else str(value)  # numpy numbers; the device
        json.dump({'args': arguments(args), 'scaling': scaling, **more}, file, default=plain, indent=1)


class EarlyStopping:
    """Saves the best weights; with the run's args and training data also their config.json."""

    def __init__(self, patience=7, verbose=False, delta=0, args=None, data=None):
        self.args, self.data = args, data
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.best = None

    def __call__(self, val_loss, model, path):
        score = -val_loss
        # the first epoch is always saved, so that the test finds a checkpoint; after it a loss that is not finite never is
        better = self.best_score is None or (np.isfinite(score) and (
            not np.isfinite(self.best_score) or score >= self.best_score + self.delta))
        if not better:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        save_run(path, model, self.args, self.data)
        self.best = io.BytesIO()  # a copy as in the file: also of state that is no tensor, or that two modules share
        torch.save(model.state_dict(), self.best)
        self.val_loss_min = val_loss

    def restore(self, model):
        """Give the model its best weights back. Not from the folder: a run of the same name may have written there since."""
        if self.best is None:
            raise ValueError('nothing was trained: pass --train_epochs of at least 1, or --is_training 0 to test a saved model')
        self.best.seek(0)
        model.load_state_dict(torch.load(self.best, weights_only=False))  # written by this very run


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def check_width(outputs, series):
    """Refuse a forecast whose channels cannot be compared with the series: neither as many, nor one of either."""
    if outputs != series and 1 not in (outputs, series):
        raise ValueError(f'the model forecasts {outputs} series, the data has {series} series to compare with: '
                         'with --features M set --c_out to the number of series')


def in_units(data, outputs, series):
    """Forecasts [batch, steps, channels] in the units of the data; a single channel stands for every series."""
    outputs = outputs.astype(np.promote_types(outputs.dtype, np.float32))  # float16 ends at 65504
    if outputs.shape[-1] == 1:
        outputs = np.tile(outputs, [1, 1, series])
    return data.inverse_transform(outputs.reshape(-1, outputs.shape[-1])).reshape(outputs.shape)


def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    import matplotlib.pyplot as plt  # here, so that only plotting needs matplotlib
    plt.switch_backend('agg')
    plt.figure()
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.plot(true, label='GroundTruth', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')
    plt.close()


def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, -1, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)
