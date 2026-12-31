import os
import numpy as np
import pandas as pd
import glob
import re
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from tslib.utils.timefeatures import base_freq, read_dates, time_features
from tslib.data_provider.m4 import M4Dataset, M4Meta
from tslib.data_provider.uea import subsample, interpolate_missing, Normalizer
from tslib.utils.lazy import lazy
import warnings
from tslib.utils.augmentation import GUIDED_FLAGS, TIME_FLAGS, VALUE_FLAGS, item_rng, only, run_augmentation_single

load_from_tsfile_to_dataframe = lazy('sktime.datasets', 'load_from_tsfile_to_dataframe')
load_dataset = lazy('datasets', 'load_dataset')
hf_hub_download = lazy('huggingface_hub', 'hf_hub_download')
warnings.filterwarnings('ignore')

HUGGINGFACE_REPO = "thuml/Time-Series-Library"

def local_files(root_path, names):
    """The paths of a data set's files, None if the folder has none of them (then the hub has); a part of them is an error."""
    paths = [os.path.join(root_path, name) for name in names]
    missing = [path for path in paths if not os.path.exists(path)]
    if missing and len(missing) < len(paths):
        raise FileNotFoundError(f'{", ".join(missing)} is missing next to the other files of the data set: add it, or '
                                'pass a --root_path without any of them to download the whole set')
    return None if missing else paths


def ts_files(folder):
    """The classification files of a folder, whatever their case: {data set: {'TRAIN': [names], 'TEST': [names]}}."""
    sets, folder = {}, folder or '.'
    for file in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        match = re.fullmatch(r'(?!\._)(.+)_(train|test)\.ts', file, re.IGNORECASE)  # macOS writes ._ companions
        if match:
            sets.setdefault(match[1].lower(), {}).setdefault(match[2].upper(), []).append(file)
    return sets


class WindowDataset(Dataset):
    """The windows of one split of a table; the subclasses read the table."""
    epoch = 0

    def history(self):
        """Rows before a split that its first window reads. Imputation scores its whole input, so it reads none."""
        return 0 if getattr(self.args, 'task_name', None) == 'imputation' else self.seq_len

    def scaled(self, table, train):
        """The table's values, each series scaled by its first `train` rows."""
        late = table.columns[table[:train].isna().all()]
        if self.history() == 0 and len(late):  # imputation takes NaN for a gap: it would skip the values that have no scale
            raise ValueError(f'{", ".join(map(str, late))} has no value in the first {train} rows, the training part, which gives '
                             'the scale: leave the series out, or start the table where it has values')
        self.scaler.fit(table[:train].values)
        return self.scaler.transform(table.values)

    def set_windows(self, data, data_stamp):
        # imputation has no horizon, so its scored windows reach the end of the split; its training windows stay upstream's
        imputation = self.history() == 0
        self.horizon = 0 if imputation and self.set_type != 0 else self.pred_len
        self.start_tokens = min(self.label_len, self.seq_len) if imputation else self.label_len  # imputation reads none
        if self.start_tokens > self.seq_len:
            raise ValueError(f'--label_len {self.label_len} is longer than the window of --seq_len {self.seq_len}, whose last steps '
                             f'the decoder starts from: pass a --label_len of at most {self.seq_len}')
        if len(data) < self.seq_len + self.horizon:
            raise ValueError(f'the {["train", "val", "test"][self.set_type]} split has {len(data)} rows for its windows, one needs '
                             f'{self.seq_len + self.horizon}: pass a smaller --seq_len or --pred_len, or a longer table')
        self.data_x = self.data_y = data
        self.data_stamp = data_stamp
        self.augment_windows = False
        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x = run_augmentation_single(data, None, only(self.args, VALUE_FLAGS), np.random.RandomState(self.args.seed))[0]
            # over the whole table, moved values would carry a window's targets into its input
            self.augment_windows = any(getattr(self.args, flag) for flag in TIME_FLAGS)

    def augmented(self, window, index):
        """The window, its values moved in time; the guided warps follow a random earlier one, which ends before the first target."""
        rng = item_rng(self.args, self.epoch, index)
        earlier = rng.choice(index, min(index, 1))
        partners = np.array([self.data_x[i:i + self.seq_len] for i in earlier]).reshape(-1, *window.shape)
        labels = np.zeros(1 + len(partners))
        return run_augmentation_single(window[np.newaxis], labels[:1], only(self.args, TIME_FLAGS), rng, (partners, labels[1:]))[0][0]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.start_tokens
        r_end = s_end + self.horizon

        seq_x = self.data_x[s_begin:s_end]
        if self.augment_windows:
            seq_x = self.augmented(seq_x, index)
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.horizon + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_hour(WindowDataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()

        local_fp = os.path.join(self.root_path, self.data_path)
        cfg_name = os.path.splitext(os.path.basename(self.data_path))[0]

        if os.path.exists(local_fp):
            df_raw = pd.read_csv(local_fp)
        else:
            ds = load_dataset(HUGGINGFACE_REPO, name=cfg_name)
            df_raw = ds["train"].to_pandas()
            
        history = self.history()
        border1s = [0, 12 * 30 * 24 - history, 12 * 30 * 24 + 4 * 30 * 24 - history]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'MS':  # the experiments score the last channel
            df_raw = df_raw[[c for c in df_raw.columns if c != self.target] + [self.target]]
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            data = self.scaled(df_data, border2s[0])
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = read_dates(df_stamp.date, self.freq)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(columns=['date']).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values, utc=True), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0) 

        self.set_windows(data[border1:border2], data_stamp)


class Dataset_ETT_minute(WindowDataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        
        local_fp = os.path.join(self.root_path, self.data_path)
        cfg_name = os.path.splitext(os.path.basename(self.data_path))[0]

        if os.path.exists(local_fp):
            df_raw = pd.read_csv(local_fp)
        else:
            ds = load_dataset(HUGGINGFACE_REPO, name=cfg_name)
            df_raw = ds["train"].to_pandas()

        history = self.history()
        border1s = [0, 12 * 30 * 24 * 4 - history, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - history]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'MS':  # the experiments score the last channel
            df_raw = df_raw[[c for c in df_raw.columns if c != self.target] + [self.target]]
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            data = self.scaled(df_data, border2s[0])
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = read_dates(df_stamp.date, self.freq)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(columns=['date']).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values, utc=True), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.set_windows(data[border1:border2], data_stamp)


class Dataset_Custom(WindowDataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        local_fp = os.path.join(self.root_path, self.data_path)
        cfg_name = os.path.splitext(os.path.basename(self.data_path))[0]

        if os.path.exists(local_fp):
            df_raw = pd.read_csv(local_fp)
        else:
            ds = load_dataset(HUGGINGFACE_REPO, name=cfg_name)
            split_name = "train" if "train" in ds else list(ds.keys())[0]
            df_raw = ds[split_name].to_pandas()

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        history = self.history()
        border1s = [0, num_train - history, len(df_raw) - num_test - history]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            data = self.scaled(df_data, border2s[0])
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = read_dates(df_stamp.date, self.freq)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            if base_freq(self.freq) == 't':
                df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute // 15, 1)
            data_stamp = df_stamp.drop(columns=['date']).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values, utc=True), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.set_windows(data[border1:border2], data_stamp)


class Dataset_M4(Dataset):
    def __init__(self, args, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=False, inverse=False, timeenc=0, freq='15min',
                 seasonal_patterns='Yearly'):
        # size [seq_len, label_len, pred_len]
        # init
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.root_path = root_path

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]

        self.seasonal_patterns = seasonal_patterns
        self.history_size = M4Meta.history_size[seasonal_patterns]
        self.window_sampling_limit = int(self.history_size * self.pred_len)
        self.flag = flag

        self.__read_data__()

    def __read_data__(self):
        # M4Dataset.initialize()
        if self.flag == 'train':
            dataset = M4Dataset.load(training=True, dataset_file=self.root_path)
        else:
            dataset = M4Dataset.load(training=False, dataset_file=self.root_path)
        mask = dataset.groups == self.seasonal_patterns  # split different frequencies
        self.ids = np.array([i for i in dataset.ids[mask]])
        self.timeseries = [v[~np.isnan(v)] for v in dataset.values[mask]]

    def __getitem__(self, index):
        insample = np.zeros((self.seq_len, 1))
        insample_mask = np.zeros((self.seq_len, 1))
        outsample = np.zeros((self.pred_len + self.label_len, 1))
        outsample_mask = np.zeros((self.pred_len + self.label_len, 1))  # m4 dataset

        sampled_timeseries = self.timeseries[index]
        cut_point = np.random.randint(low=max(1, len(sampled_timeseries) - self.window_sampling_limit),
                                      high=len(sampled_timeseries),
                                      size=1)[0]

        insample_window = sampled_timeseries[max(0, cut_point - self.seq_len):cut_point]
        insample[-len(insample_window):, 0] = insample_window
        insample_mask[-len(insample_window):, 0] = 1.0
        outsample_window = sampled_timeseries[
                           max(0, cut_point - self.label_len):min(len(sampled_timeseries), cut_point + self.pred_len)]
        start = max(0, self.label_len - cut_point)  # a short history leaves the first start tokens empty
        outsample[start:start + len(outsample_window), 0] = outsample_window
        outsample_mask[start:start + len(outsample_window), 0] = 1.0
        return insample, outsample, insample_mask, outsample_mask

    def __len__(self):
        return len(self.timeseries)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def last_insample_window(self):
        """
        The last window of insample size of all timeseries.
        This function does not support batching and does not reshuffle timeseries.

        :return: Last insample window of all timeseries. Shape "timeseries, insample size"
        """
        insample = np.zeros((len(self.timeseries), self.seq_len))
        insample_mask = np.zeros((len(self.timeseries), self.seq_len))
        for i, ts in enumerate(self.timeseries):
            ts_last_window = ts[-self.seq_len:]
            insample[i, -len(ts):] = ts_last_window
            insample_mask[i, -len(ts):] = 1.0
        return insample, insample_mask


class PSMSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        files = local_files(root_path, ["train.csv", "test.csv", "test_label.csv"])

        if files:
            train_df, test_df, test_label_df = map(pd.read_csv, files)
        else:
            ds_data  = load_dataset(HUGGINGFACE_REPO, name="PSM-data")
            ds_label = load_dataset(HUGGINGFACE_REPO, name="PSM-label")
            train_df      = ds_data["train"].to_pandas()
            test_df       = ds_data["test"].to_pandas()
            test_label_df = ds_label[next(iter(ds_label))].to_pandas()

        data = train_df.values[:, 1:]
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        
        test_data = test_df.values[:, 1:]
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        
        self.train = data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = test_label_df.values[:, 1:]
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class MSLSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        
        names = ["MSL_train.npy", "MSL_test.npy", "MSL_test_label.npy"]
        files = local_files(root_path, names) or [
            hf_hub_download(repo_id=HUGGINGFACE_REPO, filename=f"MSL/{name}", repo_type="dataset") for name in names]
        train_data, test_data, test_label = map(np.load, files)

        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data  = self.scaler.transform(test_data)

        self.train = train_data
        self.test  = test_data
        self.test_labels = test_label

        data_len = len(self.train)
        self.val = self.train[int(data_len * 0.8):]

        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SMAPSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        
        names = ["SMAP_train.npy", "SMAP_test.npy", "SMAP_test_label.npy"]
        files = local_files(root_path, names) or [
            hf_hub_download(repo_id=HUGGINGFACE_REPO, filename=f"SMAP/{name}", repo_type="dataset") for name in names]
        train_data, test_data, test_label = map(np.load, files)

        # 标准化
        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data  = self.scaler.transform(test_data)

        self.train = train_data
        self.test  = test_data
        self.test_labels = test_label

        data_len = len(self.train)
        self.val = self.train[int(data_len * 0.8):]

        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):

        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SMDSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=None, flag="train"):
        self.flag = flag
        self.step = step or win_size  # windows side by side: every step once, but for a rest shorter than a window
        self.win_size = win_size
        self.scaler = StandardScaler()
        
        names = ["SMD_train.npy", "SMD_test.npy", "SMD_test_label.npy"]
        files = local_files(root_path, names) or [
            hf_hub_download(repo_id=HUGGINGFACE_REPO, filename=f"SMD/{name}", repo_type="dataset") for name in names]
        train_data, test_data, test_label = map(np.load, files)
            
        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data = self.scaler.transform(test_data)
        self.train = train_data
        self.test = test_data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = test_label
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SWATSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()

        files = local_files(root_path, ["swat_train2.csv", "swat2.csv"])
        if files:
            train_data, test_data = map(pd.read_csv, files)
        else:
            ds = load_dataset(HUGGINGFACE_REPO, name="SWaT")
            train_data = ds["train"].to_pandas()
            test_data  = ds["test"].to_pandas()
        labels = test_data.values[:, -1:]
        train_data = train_data.values[:, :-1]
        test_data = test_data.values[:, :-1]

        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data = self.scaler.transform(test_data)
        self.train = train_data
        self.test = test_data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = labels
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        """
        Number of images in the object dataset.
        """
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class UEAloader(Dataset):
    """
    Dataset class for datasets included in:
        Time Series Classification Archive (www.timeseriesclassification.com)
    Argument:
        limit_size: float in (0, 1) for debug
        normalizer: optional Normalizer fitted on the training split
    Attributes:
        all_df: (num_samples * seq_len, num_columns) dataframe indexed by integer indices, with multiple rows corresponding to the same index (sample).
            Each row is a time step; Each column contains either metadata (e.g. timestamp) or a feature.
        feature_df: (num_samples * seq_len, feat_dim) dataframe; contains the subset of columns of `all_df` which correspond to selected features
        feature_names: names of columns contained in `feature_df` (same as feature_df.columns)
        all_IDs: (num_samples,) series of IDs contained in `all_df`/`feature_df` (same as all_df.index.unique() )
        labels_df: (num_samples, num_labels) pd.DataFrame of label(s) for each sample
        max_seq_len: maximum sequence (time series) length. If None, script argument `max_seq_len` will be used.
            (Moreover, script argument overrides this attribute)
    """

    epoch = 0

    def __init__(self, args, root_path, file_list=None, limit_size=None, flag=None,
                 normalizer=None, class_names=None):
        self.args = args
        self.root_path = root_path
        self.flag = flag
        self.class_names = class_names  # the training split's, so a class has one index in both splits
        self.all_df, self.labels_df = self.load_all(root_path, file_list=file_list, flag=flag)
        self.all_IDs = self.all_df.index.unique()  # all sample IDs (integer indices 0 ... num_samples-1)

        if limit_size is not None:
            if limit_size > 1:
                limit_size = int(limit_size)
            else:  # interpret as proportion if in (0, 1]
                limit_size = int(limit_size * len(self.all_IDs))
            self.all_IDs = self.all_IDs[:limit_size]
            self.all_df = self.all_df.loc[self.all_IDs]

        # use all features
        self.feature_names = self.all_df.columns
        self.feature_df = self.all_df

        # pre_process
        self.normalizer = normalizer if normalizer is not None else Normalizer()
        self.feature_df = self.normalizer.normalize(self.feature_df)
        print(len(self.all_IDs))

    def _resolve_ts_path(self, root_path, dataset_name, flag):
        """The split's file of the data set --model_id names, else of the only one in root_path; the hub's if there is none.
        The choice does not look at the split, so both splits of a run are of one data set."""
        split = "TRAIN" if "train" in str(flag).lower() else "TEST"
        folder, name = os.path.split(os.path.join(root_path, dataset_name))
        sets = ts_files(folder)
        if name.lower() not in sets:
            folder, sets = root_path, ts_files(root_path)
            if not sets:
                return hf_hub_download(HUGGINGFACE_REPO, filename=f"{dataset_name}/{dataset_name}_{split}.ts", repo_type="dataset")
            if len(sets) > 1:
                files = [file for splits in sets.values() for some in splits.values() for file in some]
                raise ValueError(f'{root_path} holds several data sets, {", ".join(files)}: name one with --model_id')
            name, = sets
        splits = sets[name.lower()]
        if split not in splits:
            other = next(iter(splits.values()))[0]
            raise FileNotFoundError(f'{os.path.join(folder, other.rsplit("_", 1)[0])}_{split}.ts is missing next to {other}')
        if len(splits[split]) > 1:
            raise ValueError(f'{folder} holds more than one file for the {split} split, {", ".join(splits[split])}: keep one')
        return os.path.join(folder, splits[split][0])

    def load_all(self, root_path, file_list=None, flag=None):
        """
        Loads datasets from ts files contained in `root_path` into a dataframe, optionally choosing from `pattern`
        Args:
            root_path: directory containing all individual .ts files
            file_list: optionally, provide a list of file paths within `root_path` to consider.
                Otherwise, entire `root_path` contents will be used.
        Returns:
            all_df: a single (possibly concatenated) dataframe with all data corresponding to specified files
            labels_df: dataframe containing label(s) for each sample
        """
        # Select paths for training and evaluation
        dataset_name = self.args.model_id
        ts_path = self._resolve_ts_path(root_path, dataset_name, flag or "train")

        all_df, labels_df = self.load_single(ts_path)
        return all_df, labels_df

    def load_single(self, filepath):
        df, labels = load_from_tsfile_to_dataframe(filepath, return_separate_X_and_y=True,
                                                             replace_missing_vals_with='NaN')
        labels = pd.Series(pd.Categorical(labels, categories=self.class_names))  # None: this file's own classes
        if labels.isna().any():
            raise ValueError(f'{filepath} has a class the training split lacks')
        self.class_names = labels.cat.categories
        labels_df = pd.DataFrame(labels.cat.codes,
                                 dtype=np.int8)  # int8-32 gives an error when using nn.CrossEntropyLoss

        lengths = df.applymap(
            lambda x: len(x)).values  # (num_samples, num_dimensions) array containing the length of each series

        horiz_diffs = np.abs(lengths - np.expand_dims(lengths[:, 0], -1))

        if np.sum(horiz_diffs) > 0:  # if any row (sample) has varying length across dimensions
            df = df.applymap(subsample)

        lengths = df.applymap(lambda x: len(x)).values
        vert_diffs = np.abs(lengths - np.expand_dims(lengths[0, :], 0))
        if np.sum(vert_diffs) > 0:  # if any column (dimension) has varying length across samples
            self.max_seq_len = int(np.max(lengths[:, 0]))
        else:
            self.max_seq_len = lengths[0, 0]

        # First create a (seq_len, feat_dim) dataframe for each sample, indexed by a single integer ("ID" of the sample)
        # Then concatenate into a (num_samples * seq_len, feat_dim) dataframe, with multiple rows corresponding to the
        # sample index (i.e. the same scheme as all datasets in this project)

        df = pd.concat((pd.DataFrame({col: df.loc[row, col] for col in df.columns}).reset_index(drop=True).set_index(
            pd.Series(lengths[row, 0] * [row])) for row in range(df.shape[0])), axis=0)

        # Replace NaN values
        grp = df.groupby(by=df.index)
        df = grp.transform(interpolate_missing)

        return df, labels_df

    def instance_norm(self, case):
        if self.root_path.count('EthanolConcentration') > 0:  # special process for numerical stability
            mean = case.mean(0, keepdim=True)
            case = case - mean
            stdev = torch.sqrt(torch.var(case, dim=0, keepdim=True, unbiased=False) + 1e-5)
            case /= stdev
            return case
        else:
            return case

    def partners(self, sample, length, rng):
        """Random samples for the guided augmentations, stretched to a length, and their labels: up to 5 of the sample's
        class and 3 of the others."""
        labels = self.labels_df.loc[self.all_IDs].values[:, 0]
        same = labels == self.labels_df.loc[sample].values[0]
        classmates, others = self.all_IDs[same & (self.all_IDs != sample)], self.all_IDs[~same]
        chosen = [i for ids, most in ((classmates, 5), (others, 3)) for i in rng.choice(ids, min(len(ids), most), replace=False)]
        series = [self.feature_df.loc[[i]].values for i in chosen]
        steps = np.linspace(0, 1, length)
        stretched = [np.stack([np.interp(steps, np.linspace(0, 1, len(x)), channel) for channel in x.T], axis=1) for x in series]
        return np.array(stretched).reshape(-1, length, self.feature_df.shape[1]), self.labels_df.loc[chosen].values[:, 0]

    def __getitem__(self, ind):
        batch_x = self.feature_df.loc[[self.all_IDs[ind]]].values  # a list keeps the time axis of a single step
        labels = self.labels_df.loc[self.all_IDs[ind]].values
        if "train" in str(self.flag).lower() and self.args.augmentation_ratio > 0:
            sample = self.all_IDs[ind]
            rng = item_rng(self.args, self.epoch, sample)
            guided = any(getattr(self.args, flag) for flag in GUIDED_FLAGS)
            partners = self.partners(sample, len(batch_x), rng) if guided else None
            batch_x = run_augmentation_single(batch_x[np.newaxis], labels, self.args, rng, partners)[0][0]

        return self.instance_norm(torch.from_numpy(batch_x)), \
               torch.from_numpy(labels)

    def __len__(self):
        return len(self.all_IDs)
