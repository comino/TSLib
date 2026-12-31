from tslib.data_provider.data_factory import data_provider
from tslib.exp.exp_basic import Exp_Basic
from tslib.utils.auxiliary import with_auxiliary
from tslib.utils.tools import EarlyStopping, adjust_learning_rate, visual, load_weights, in_units, check_width
from tslib.utils.metrics import metric
from tslib.utils import recipe, report
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import time
import warnings
import numpy as np
from tslib.utils.dtw_metric import dtw, accelerated_dtw
from tslib.utils.augmentation import run_augmentation, run_augmentation_single

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    RECIPE = AMP = True
    LOSSES = ('MSE', 'smoothL1')

    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model](self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        return recipe.optimizer(self.model, self.args)

    def _select_criterion(self, loss='MSE'):
        measure = {'MSE': nn.MSELoss, 'smoothL1': nn.SmoothL1Loss}[loss]()

        def criterion(pred, true):
            check_width(pred.shape[-1], true.shape[-1])
            return measure(pred, true)
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                loss = criterion(pred, true)

                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True, args=self.args, data=train_data)

        if self.args.init:
            recipe.start(self.model, self.args.init)
        model_optim = self._select_optimizer()
        criterion, mse = self._select_criterion(self.args.loss), self._select_criterion()
        rate = recipe.schedule(self.args, self.args.train_epochs * train_steps)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
        updates = 0  # of the optimizer: mixed precision skips a step whose gradients overflow

        self.history, self.best_epoch = [], None
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                if rate:
                    for group in model_optim.param_groups:
                        group.update(rate(updates))
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(with_auxiliary(self.model, loss)).backward()
                    if self.args.clip_grad:
                        scaler.unscale_(model_optim)
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad)
                    scaler.step(model_optim)
                    scale = scaler.get_scale()
                    scaler.update()
                    updates += scaler.get_scale() >= scale  # it is lowered after a skipped step
                else:
                    with_auxiliary(self.model, loss).backward()
                    if self.args.clip_grad:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad)
                    model_optim.step()
                    updates += 1

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, mse)
            test_loss = self.vali(test_data, test_loader, mse)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            self.history.append({'epoch': epoch + 1, 'train': float(train_loss), 'val': float(vali_loss), 'test': float(test_loss)})
            early_stopping(vali_loss, self.model, path)
            if early_stopping.counter == 0:  # it saved these weights
                self.best_epoch = epoch + 1
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if not rate:
                adjust_learning_rate(model_optim, epoch + 1, self.args)

        early_stopping.restore(self.model)
        return self.model

    @torch.no_grad()
    def _windows(self, data, batch_x, batch_y, batch_x_mark, batch_y_mark):
        """Forecast and truth of a batch as the test scores them: [batch, pred_len, series], in the data's units with --inverse."""
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)

        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)

        # decoder input
        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
        # encoder - decoder
        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        else:
            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

        f_dim = -1 if self.args.features == 'MS' else 0
        outputs = outputs[:, -self.args.pred_len:, f_dim:]
        batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
        check_width(outputs.shape[-1], batch_y[:, :, f_dim:].shape[-1])
        outputs = outputs.detach().cpu().numpy()
        batch_y = batch_y.detach().cpu().numpy()
        if data.scale and self.args.inverse:
            outputs = in_units(data, outputs, batch_y.shape[-1])
            batch_y = in_units(data, batch_y, batch_y.shape[-1])
        return outputs[:, :, f_dim:], batch_y[:, :, f_dim:]

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            load_weights(self.model, os.path.join(self.args.checkpoints, setting, 'checkpoint.pth'), self.device)

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                pred, true = self._windows(test_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.float().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y).sum()
            for i in range(preds.shape[0]):
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(preds[i], trues[i], dist=manhattan_distance)  # [pred_len, channels]
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f.write('\n')
        f.write('\n')
        f.close()

        if os.path.exists(folder_path + 'run.json'):  # the report of the results that are replaced now
            os.unlink(folder_path + 'run.json')
        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        if self.args.report:
            vali_data, _ = self._get_data(flag='val')
            with torch.random.fork_rng():  # the loader and some models draw: the next run of --itr must not see it
                val = [self._windows(vali_data, *batch) for batch in DataLoader(vali_data, batch_size=self.args.batch_size)]
            report.write(folder_path, self.args, getattr(self, 'history', None), getattr(self, 'best_epoch', None),
                         report.errors(*map(np.concatenate, zip(*val))), report.errors(preds, trues))

        return
