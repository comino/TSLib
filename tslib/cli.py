import argparse
import os
import torch
import torch.backends
from tslib import registry
from tslib.data_provider.data_factory import workers
from tslib.utils.print_args import print_args
import random
import numpy as np

def build_parser():
    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection, zero_shot_forecast]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name: a file of tslib/models, for example DLinear')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length, at most --seq_len')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--tv_dt', type=int, default=0, help='whether to use time variant dt for MambaSL')
    parser.add_argument('--tv_B', type=int, default=0, help='whether to use time variant B for MambaSL')
    parser.add_argument('--tv_C', type=int, default=0, help='whether to use time variant C for MambaSL')
    parser.add_argument('--use_D', type=int, default=0, help='whether to use D for MambaSL')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='TimeMixer: num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='TimeMixer: down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='TimeMixer: down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')
    parser.add_argument('--channel_id', type=int, default=1, help='SegRNN: 1: the position code also names the series, 0: only the segment')
    parser.add_argument('--revin', type=int, default=0,
                        help='SegRNN: 1: standardise each window, 0: subtract its last value; '
                             'TSMixer: 1: reversible instance normalisation around the model, 0: none')

    # optimization
    parser.add_argument('--num_workers', type=int, default=None,
                        help='processes that load the data; default: none, the data is in memory (10 for M4 and for '
                             'classification with augmentation, which draw their samples in them)')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE',
                        help='loss function of the training. Long-term forecasting: MSE or smoothL1 (validation keeps the MSE); '
                             'short-term forecasting: MSE, MAPE, MASE or SMAPE; the other tasks have one each')
    parser.add_argument('--lradj', type=str, default='type1',
                        help='learning rate schedule. Per epoch: type1 (halves), type2, type3, cosine. '
                             'Per optimizer step, long-term forecasting only: constant, warmup_cosine, '
                             'TST (one cycle, as the code of PatchTST, TimeMixer and Times2D; also on M4), '
                             'segrnn and micn (those of the code of SegRNN and MICN)')
    parser.add_argument('--pct_start', type=float, default=0.3, help='with --lradj TST: share of the steps over which the rate rises')
    parser.add_argument('--use_amp', action='store_true', default=False,
                        help='use automatic mixed precision; long-term and zero-shot forecasting, and WPMixer on M4')

    # training recipe of long-term forecasting; without these a run trains as upstream's
    parser.add_argument('--optim', type=str, default='adam', choices=['adam', 'adamw'], help='optimizer')
    parser.add_argument('--weight_decay', type=float, default=None,
                        help='decoupled weight decay of --optim adamw (its own default: 0.01)')
    parser.add_argument('--no_decay_norm_bias', action='store_true', default=False,
                        help='no weight decay on parameters with one dimension: biases and normalisation weights')
    parser.add_argument('--warmup_steps', type=int, default=0,
                        help='with --lradj constant or warmup_cosine: optimizer steps over which the rate rises linearly')
    parser.add_argument('--lr_min', type=float, default=0.0, help='with --lradj warmup_cosine: the rate at the last step')
    parser.add_argument('--clip_grad', type=float, default=None, help='clip the norm of the gradient to this value')
    parser.add_argument('--init', type=str, default=None,
                        help='checkpoint whose weights the training starts from, where names match')
    parser.add_argument('--report', action='store_true', default=False,
                        help='write run.json next to the results: arguments, commit, losses per epoch, and the errors '
                             'on the validation and test windows overall, per channel and per step')
    parser.add_argument('--run_seed', type=int, default=None, help='seed of the run, for every task (default: 2021)')
    parser.add_argument('--deterministic', action='store_true', default=False,
                        help='torch.use_deterministic_algorithms: an operation without a deterministic form is an error')

    # GPU
    parser.add_argument('--use_gpu', action='store_true', default=True, help='use gpu (default: on)')
    parser.add_argument('--no_use_gpu', action='store_false', dest='use_gpu', help='disable gpu (force cpu)')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', action='store_true', default=False,
                        help='enable dtw metric (time consuming; default: off)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="seed of the data augmentation; the run's own seed is --run_seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # GCN
    parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
    parser.add_argument('--gcn_depth', type=int, default=2, help='')
    parser.add_argument('--gcn_dropout', type=float, default=0.3, help='not read by any model here')
    parser.add_argument('--propalpha', type=float, default=0.3, help='')
    parser.add_argument('--conv_channel', type=int, default=32, help='')
    parser.add_argument('--skip_channel', type=int, default=32, help='')

    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: a linear layer for each variate(channel) individually')

    
    # Times2d
    parser.add_argument('--patch_length', type=int, nargs='+', default=[16], help='Times2D: patch lengths, one for each of its five periods')
    parser.add_argument('--add', action='store_true', default=False, help='add')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--attn_dropout', type=float, default=0.05, help='attention dropout')
    parser.add_argument('--kernel_list', type=int, nargs='+', default=[3, 7, 9], help='not read by any model here')
    parser.add_argument('--period_list', type=int, nargs='+', default=[24, 12], help='not read by any model here: the periods of Times2D are fixed')
    parser.add_argument('--stride', type=int, nargs='+', default=None, help='WPMixer: step from one patch to the next, one number (default 8). Not read by Times2D: its patches lie side by side')
    parser.add_argument('--fc_dropout', type=float, default=0.0, help='not read by any model here')

    
    # WPMixer
    parser.add_argument('--wavelet', type=str, default='db2', help='WPMixer: wavelet of the decomposition, a discrete one of PyWavelets')
    parser.add_argument('--level', type=int, default=1, help='WPMixer: number of decomposition levels; 0: no decomposition')
    parser.add_argument('--tfactor', type=int, default=5, help='WPMixer: expansion factor of the patch mixer')
    parser.add_argument('--dfactor', type=int, default=5, help='WPMixer: expansion factor of the embedding mixer')
    parser.add_argument('--embedding_dropout', type=float, default=None,
                        help='WPMixer: dropout after the patch embedding (default: the value of --dropout)')

    # Koopa
    parser.add_argument('--dynamic_dim', type=int, default=128, help='Koopa: dimension of the Koopman embedding')
    parser.add_argument('--hidden_dim', type=int, default=64, help='Koopa: width of the encoders and decoders')
    parser.add_argument('--hidden_layers', type=int, default=2, help='Koopa: layers of the encoders and decoders, 2 or more')
    parser.add_argument('--num_blocks', type=int, default=3, help='Koopa: number of blocks')
    parser.add_argument('--koopa_seg_len', type=int, default=None,
                        help='Koopa: segment length (default: the horizon, or half the window if the horizon is not shorter than it)')
    parser.add_argument('--multistep', action='store_true', default=False,
                        help='Koopa: one operator for the whole horizon instead of one per segment')

    # MICN
    parser.add_argument('--conv_kernel', type=int, nargs='+', default=[12, 16],
                        help='MICN: kernels of the down- and upsampling convolutions, one per scale; the other kernels follow from them')

    # TimeFilter
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')

    return parser


def main():
    args = build_parser().parse_args()
    if args.run_seed is None:
        args.run_seed = 2021  # upstream's
    random.seed(args.run_seed)
    torch.manual_seed(args.run_seed)
    np.random.seed(args.run_seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    if args.gpu_type == 'cuda' and not torch.cuda.is_available():
        args.use_gpu = False  # the experiment would ask for CUDA and crash

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    # the device the experiment uses (Exp_Basic._acquire_device)
    gpus = {'cuda': f'cuda:{args.gpu}', 'mps': 'mps'}
    args.device = torch.device(gpus.get(args.gpu_type, 'cpu') if args.use_gpu else 'cpu')

    print('Args in experiment:')
    args.num_workers = workers(args)
    registry.fit_state(args)  # before the arguments are printed
    print_args(args)


    if args.task_name == 'long_term_forecast':
        from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        from tslib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        from tslib.exp.exp_imputation import Exp_Imputation
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        from tslib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        from tslib.exp.exp_classification import Exp_Classification
        Exp = Exp_Classification
    elif args.task_name == 'zero_shot_forecast':
        from tslib.exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast
        Exp = Exp_Zero_Shot_Forecast
    else:
        from tslib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        Exp = Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)
            
            # Override setting for specific model to ensure proper checkpoint naming and logging
            if args.model == 'MambaSingleLayer' and args.task_name == 'classification':
                setting = f'{args.task_name}_CLS_{args.model_id}_{args.model}_{args.data}_ft{args.features}' \
                        + f'_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_dm{args.d_model}_ds{args.d_ff}' \
                        + f'_expand{args.expand}_dc{args.d_conv}_nk{args.num_kernels}' \
                        + f'_tvdt{int(args.tv_dt)}_tvB{int(args.tv_B)}_tvC{int(args.tv_C)}_useD{int(args.use_D)}_{args.des}_{ii}'

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            if args.use_gpu:
                if args.gpu_type == 'mps':
                    torch.mps.empty_cache()
                elif args.gpu_type == 'cuda':
                    torch.cuda.empty_cache()
    else:
        exp = Exp(args)  # set experiments
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)
        
        # Override setting for specific model to ensure proper checkpoint naming and logging
        if args.model == 'MambaSingleLayer' and args.task_name == 'classification':
            setting = f'{args.task_name}_CLS_{args.model_id}_{args.model}_{args.data}_ft{args.features}' \
                    + f'_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_dm{args.d_model}_ds{args.d_ff}' \
                    + f'_expand{args.expand}_dc{args.d_conv}_nk{args.num_kernels}' \
                    + f'_tvdt{args.tv_dt}_tvB{args.tv_B}_tvC{args.tv_C}_useD{int(args.use_D)}_{args.des}_{ii}'

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.use_gpu:
            if args.gpu_type == 'mps':
                torch.mps.empty_cache()
            elif args.gpu_type == 'cuda':
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
