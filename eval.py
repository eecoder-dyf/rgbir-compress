import os
import sys
import torch
from torch.utils.data import DataLoader
from utils.tools import *
from utils.epoch import test_epoch_save, key_bitflip_experiment, inference_epoch
from dataset.image_mm import ImageFolder_MM
from model.net import Net
import random
from collections import OrderedDict
import argparse
import time
import compressai
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

# CUDA_VISIBLE_DEVICES=0 python eval.py --cuda --entropy-estimation --lambda 0.025 --load-checkpoint ./exp_lep_cheng_NIR_3/lambda_0.025/checkpoint_best_loss.pth.tar --model MMComressionModel
def parse_args(argv):
    parser = argparse.ArgumentParser(
        add_help=False,
    )
    # Common options.
    parser.add_argument(
        "--dataset",
        type=str,
        default="/home/dyf/database/LLVIP",
        help="dataset path")

    parser.add_argument(
        "-c",
        "--entropy-coder",
        choices=compressai.available_entropy_coders(),
        default=compressai.available_entropy_coders()[0],
        help="entropy coder (default: %(default)s)",
    )

    parser.add_argument(
        "--cuda",
        action="store_true",
        help="enable CUDA",
    )

    parser.add_argument(
        "--entropy-estimation",
        action="store_true",
        help="use evaluated entropy estimation (no entropy coding)",
    )

    parser.add_argument(
        '--lambda',
        dest='lmbda',
        type=float,
        nargs="+",
        default=(0.01,1.0),
        help='Bit-rate distortion parameter (default: %(default)s)'
    )

    parser.add_argument(
        '--load-checkpoint',
        type=str,
        help='Load checkpoint name'
    )

    parser.add_argument(
        '--visualize',
        action="store_true",
        help='visualize the compression results'
    )

    parser.add_argument(
        '--logdir',
        type=str,
        default='visualize',
        help='visualize store dir', 
    )

    parser.add_argument(
        '--split',
        type=str,
        default='test',
    )

    parser.add_argument(
        "--test-patch-size",
        type=int,
        nargs=2,
        default=None,
        help="Size of the patches to be cropped (default: %(default)s)",
    )

    parser.add_argument(
        '--NM',
        type=int,
        nargs=2,
        default=(192, 320),
        help='N for the compression model'
    )

    parser.add_argument(
        '--metric',
        type=str,
        default="vif",
        help='using iqa metric'
    )

    parser.add_argument(
        '--key-length',
        type=int,
        default=256,
        help='Key length'
    )

    parser.add_argument(
        '--onebit',
        action="store_true",
        help='whether to test one bit flip robustness'
    )



    args = parser.parse_args(argv)
    return args

def regular_test(args):
    val_dataset = ImageFolder_MM(root=args.dataset, split=args.split, size=args.test_patch_size, channels=3, modal_list=['visible', 'infrared', 'mask', 'infrared_fake'], resize=True)
    val_loader = DataLoader(val_dataset, batch_size=1, num_workers=1, shuffle=False, pin_memory=True)

    net = Net(N=args.NM[0], M=args.NM[1], key_length=args.key_length)   
    # compute_param_and_flops(net)
    if args.cuda and torch.cuda.is_available():
        device = 'cuda'
        device_ids = list(range(torch.cuda.device_count()))
        torch.cuda.set_device('cuda:{}'.format(device_ids[0]))
        net = net.cuda(device=device_ids[0])
    else:
        device = 'cpu'
        print("use cpu to inference")

    criterion = RateDistortionLoss_MM(lmbda=args.lmbda[0], lambda2=args.lmbda[1])
    checkpoint = args.load_checkpoint

    if os.path.exists(checkpoint):
        print("Loading", checkpoint)
        checkpoint = torch.load(checkpoint, map_location=device)
        checkpoint["state_dict"] = remove_module_dict(checkpoint["state_dict"])
        last_epoch = checkpoint["epoch"]
        net.load_state_dict(checkpoint["state_dict"])
    else:
        print("test the init net")
        last_epoch = -1
    
    if args.entropy_estimation:
        print("test by entropy estimation")
        logdir = Path(args.load_checkpoint).parent / args.logdir
        if args.visualize:
            val_loss = test_epoch_save(last_epoch, val_loader, net, criterion, args.key_length, logdir=logdir, metric=args.metric)
        else:
            if args.onebit:
                print("Test one bit flip")
                key_bitflip_experiment(last_epoch, val_loader, net, criterion, args.key_length, logdir=logdir)
            else:
                val_loss = test_epoch_save(last_epoch, val_loader, net, criterion, args.key_length, metric=args.metric)
    else:
        print("Inference test")
        net.update(force=True)
        inference_epoch(last_epoch, val_loader, net, criterion, metric=args.metric)

def main(argv):
    args = parse_args(argv)
    regular_test(args)

if __name__ == '__main__':
    main(sys.argv[1:])