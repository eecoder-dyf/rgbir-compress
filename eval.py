import sys
from functools import partial
from PIL import features
import torch
from torch.utils.data import DataLoader
from utils.checkpoint import load_checkpoint
from utils.tools import RateDistortionLoss_MM, remove_module_dict, save_picture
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
        description="Evaluate RGB, correct-key IR and wrong-key IR vs. Fake IR on full images.",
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
        required=True,
        help='Load checkpoint name'
    )

    parser.add_argument(
        '--visualize',
        action="store_true",
        help='visualize the compression results'
    )

    parser.add_argument(
        '--image-format', choices=('png', 'webp-lossless', 'webp', 'jpeg'), default='png',
        help='Image export format for --visualize and --onebit (default: png)'
    )
    parser.add_argument(
        '--image-quality', type=int, default=90,
        help='Quality for lossy WebP and JPEG exports (1-100, default: 90)'
    )
    parser.add_argument(
        '--main-only', action='store_true',
        help='With --visualize, save only visible, infrared and infrared_wrong'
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
        help='Full-image IQA metric for all three pairs, e.g. dists (default: vif)'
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
    if not 1 <= args.image_quality <= 100:
        parser.error("--image-quality must be between 1 and 100")
    if args.image_format.startswith('webp') and not features.check('webp'):
        parser.error("WebP export requires Pillow with WebP support")
    if args.main_only and not (args.entropy_estimation and args.visualize):
        parser.error("--main-only requires --entropy-estimation --visualize")
    return args

def regular_test(args):
    val_dataset = ImageFolder_MM(root=args.dataset, split=args.split, size=args.test_patch_size, channels=3, modal_list=['visible', 'infrared', 'mask', 'infrared_fake'])
    val_loader = DataLoader(val_dataset, batch_size=1, num_workers=1, shuffle=False, pin_memory=True)

    net = Net(N=args.NM[0], M=args.NM[1], key_length=args.key_length)   
    # compute_param_and_flops(net)
    if args.cuda and torch.cuda.is_available():
        device_ids = list(range(torch.cuda.device_count()))
        torch.cuda.set_device('cuda:{}'.format(device_ids[0]))
        net = net.cuda(device=device_ids[0])
    else:
        print("use cpu to inference")

    criterion = RateDistortionLoss_MM(lmbda=args.lmbda[0], lambda2=args.lmbda[1])
    print("Loading", args.load_checkpoint)
    checkpoint = load_checkpoint(args.load_checkpoint)
    last_epoch = checkpoint["epoch"]
    net.load_state_dict(remove_module_dict(checkpoint["state_dict"]))
    del checkpoint
    
    if args.entropy_estimation:
        print("test by entropy estimation")
        logdir = Path(args.load_checkpoint).parent / args.logdir
        save_fn = partial(save_picture, image_format=args.image_format, quality=args.image_quality)
        if args.onebit and not args.visualize:
            print("Test one bit flip")
            key_bitflip_experiment(last_epoch, val_loader, net, criterion, args.key_length,
                                   logdir=logdir, save_fn=save_fn)
        else:
            test_epoch_save(last_epoch, val_loader, net, criterion, args.key_length,
                            logdir=logdir if args.visualize else None, metric=args.metric,
                            save_fn=save_fn, main_only=args.main_only)
    else:
        print("Inference test")
        net.update(force=True)
        inference_epoch(last_epoch, val_loader, net, criterion, metric=args.metric)

def main(argv):
    args = parse_args(argv)
    regular_test(args)

if __name__ == '__main__':
    main(sys.argv[1:])
