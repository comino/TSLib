from tslib.data_provider.data_factory import data_provider
from tslib.data_provider.m4 import M4Meta
from tslib.exp.exp_basic import Exp_Basic
from tslib.utils.tools import EarlyStopping, adjust_learning_rate, visual, in_units, check_width
from tslib.utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
import os
import time
import warnings
import numpy as np
from tslib.utils.dtw_metric import dtw, accelerated_dtw
from tslib.utils.augmentation import run_augmentation, run_augmentation_single

warnings.filterwarnings('ignore')


class Exp_Zero_Shot_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Zero_Shot_Forecast, self).__init__(args)

    def _build_model(self):
        if self.args.data == 'm4':  # M4 fixes the horizon, as in the short-term experiment
            self.args.pred_len = self.args.label_len = M4Meta.horizons_map[self.args.seasonal_patterns]
        else:  # the start tokens are the end of the window; pretrained models read none
            self.args.label_len = min(self.args.label_len, self.args.seq_len)
        model = self.model_dict[self.args.model](self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        if self.args.data == 'm4':  # its loader cuts windows inside the held-out steps and fills them up with zeros
            history, steps = data_provider(self.args, 'train')[0].timeseries, self.args.pred_len
            broken = [str(name) for name, held_out in zip(data_set.ids, data_set.timeseries) if len(held_out) != steps]
            if broken:
                raise ValueError(f'M4 holds out {steps} steps, but test.npz has fewer or more of {len(broken)} series: {", ".join(broken[:5])}')
            data_loader = DataLoader([self._m4_window(*series) for series in zip(history, data_set.timeseries)])
        return data_set, data_loader

    def _m4_window(self, history, held_out):
        """The end of a series, as long as it is up to seq_len, and the steps held out after it."""
        x = history[-self.args.seq_len:, None]
        known = np.concatenate([history[-self.args.label_len:], held_out])
        y, y_mark = np.zeros((2, self.args.label_len + self.args.pred_len, 1))
        y[-len(known):, 0], y_mark[-len(known):] = known, 1  # a short history leaves the first start tokens empty
        return x, y, np.ones_like(x), y_mark

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                # start_time = time.time()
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
                # print("Test cost time: {}".format(time.time() - start_time))
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                check_width(outputs.shape[-1], batch_y[:, :, f_dim:].shape[-1])
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    outputs = in_units(test_data, outputs, batch_y.shape[-1])
                    batch_y = in_units(test_data, batch_y, batch_y.shape[-1])

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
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
        f = open("result_zero_shot_forecast_search.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        return
