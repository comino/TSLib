from tslib.data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_M4, PSMSegLoader, \
    MSLSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader, UEAloader
from tslib.data_provider.uea import collate_fn
from tslib.utils.augmentation import CLASS_FLAGS
from functools import partial
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'm4': Dataset_M4,
    'PSM': PSMSegLoader,
    'MSL': MSLSegLoader,
    'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader,
    'SWAT': SWATSegLoader,
    'UEA': UEAloader
}


class EpochDataLoader(DataLoader):
    """Counts the epochs in its data set, before the loader processes copy it: each epoch augments anew."""

    def __iter__(self):
        if hasattr(self.dataset, 'epoch'):  # the data sets that augment
            self.dataset.epoch += 1
        return super().__iter__()


def workers(args):
    """Loader processes of a run: the given count, else none, because the data lies in memory. M4 draws random numbers per
    sample inside them, so the count decides its results: it keeps upstream's 10, as classification with augmentation does."""
    if args.num_workers is not None:
        return args.num_workers
    return 10 if args.data == 'm4' or (args.task_name == 'classification' and args.augmentation_ratio > 0) else 0


def refuse_class_flags(args):
    """The augmentations that average or compare classes have none outside classification."""
    if args.task_name == 'classification' or not (getattr(args, 'augmentation_ratio', 0) or 0) > 0:
        return
    for flag in CLASS_FLAGS:
        if getattr(args, flag):
            raise ValueError(f'--{flag} needs the classes of --task_name classification; the warps that work without, '
                             'in forecasting and imputation on a table, are --dtwwarp and --shapedtwwarp')


def data_provider(args, flag, normalizer=None, class_names=None):
    if str(flag).lower() == 'train' and getattr(args, 'is_training', 1):  # a test alone may read the training data
        refuse_class_flags(args)
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq

    if args.task_name == 'anomaly_detection':
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            win_size=args.seq_len,
            flag=flag,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=workers(args),
            drop_last=drop_last)
        return data_set, data_loader
    elif args.task_name == 'classification':
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            flag=flag,
            normalizer=normalizer,
            class_names=class_names,
        )

        data_loader = EpochDataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=workers(args),
            drop_last=drop_last,
            collate_fn=partial(collate_fn, max_len=args.seq_len)
        )
        return data_set, data_loader
    else:
        if args.data == 'm4':
            drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )
        print(flag, len(data_set))
        data_loader = EpochDataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=workers(args),
            drop_last=drop_last)
        return data_set, data_loader
