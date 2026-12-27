import os
import sys
import torch
import torch.nn.functional as F
import shutil
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import torch.nn as nn
import math
import numpy as np
from compressai.utils.eval_model.__main__ import psnr
from compressai.optimizers import net_aux_optimizer
import subprocess
import torch.distributed as dist
from pathlib import Path
from torchvision.utils import make_grid
import kornia
import zipfile
from utils.checkpoint import checkpoint_to_cpu

class AverageMeter:
    """Compute running average."""
    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def reduce_tensor(self, rank):
        if not torch.is_tensor(self.sum):
            self.sum = torch.tensor(self.sum).to(rank)
        self.count = torch.tensor(self.count).to(rank)
        dist.all_reduce(self.count, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.sum, op=dist.ReduceOp.SUM)
        self.avg = self.sum / self.count

class SSIMLoss(nn.Module):
    """
    计算结构相似性损失 (1 - SSIM)
    """
    def __init__(self, window_size: int = 11, max_val: float = 1.0):
        super().__init__()
        self.window_size = window_size
        self.max_val = max_val

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        # kornia.losses.ssim_loss 返回 1 - ssim
        return kornia.losses.ssim_loss(img1, img2, self.window_size, max_val=self.max_val, reduction='mean')


class RateDistortionLoss_MM(nn.Module):
    def __init__(self, lmbda=1e-2, lambda2=1, lambda_ssim=0.0):
        super().__init__()
        self.distro = nn.MSELoss()
        self.distro2 = SSIMLoss()
        self.lmbda = lmbda
        self.lambda2 = lambda2
        self.lambda_ssim = lambda_ssim

    def forward(self, output, target1, target2):
        N, _, H, W = target1.shape
        out = {}
        num_pixels = N * H * W

        bpps = self.compute_bpp(output)
        out["bpp_loss"] = sum(bpps[name] for name in output["likelihoods"].keys())
        out['mse_loss'] = self.distro(output['x1_hat'], target1) + self.distro(output['x2_hat'], target2)
        out['loss'] = self.lmbda * 255 ** 2 * out['mse_loss'] + out['bpp_loss']

        return out
    
    def bpp_loss(self, output):
        bpps = self.compute_bpp(output)
        return sum(bpps[name] for name in output["likelihoods"].keys())

    def compute_bpp(self, output):
        N, _, H, W = output['x1_hat'].shape
        num_pixels = N * H * W

        bpps = {}
        for name in output["likelihoods"].keys():
            bpps[name] = torch.log(output["likelihoods"][name]).sum() / (-math.log(2) * num_pixels)

        return bpps
    
    def secret_loss(self, output_correct, output_wrong, target, mask, fake_output):
        N, B, H, W = target.shape
        num_pixels = N * H * W * B
        valid_pixel = mask.sum()
        s_loss = {}
        output_correct_mask = (output_correct * mask)
        output_wrong_mask = (output_wrong * mask)
        target_mask = (target * mask)
        fake_output_mask = (fake_output * mask) if fake_output is not None else None
        output_wrong_out = (output_wrong * (1 - mask))
        target_out = (target * (1 - mask))
        if valid_pixel == 0:
            mse_loss_wrong_out = self.distro(output_wrong_out, target_out)
            s_loss["secret_loss"] = target.new_zeros(())
            s_loss["mse_loss"] = mse_loss_wrong_out * self.lmbda * 255 ** 2
        else:
            mse_loss_correct = self.distro(output_correct_mask, target_mask) * num_pixels / valid_pixel
            # mse_loss_wrong_out = self.distro(output_wrong_out, target_out) 
            mse_loss_fake = self.distro(output_wrong_mask, fake_output_mask) * num_pixels / valid_pixel
            ssim_loss_fake = self.distro2(output_wrong, fake_output)
            s_loss["secret_loss"] = mse_loss_fake * self.lmbda * 255 ** 2  * self.lambda2 + ssim_loss_fake * self.lmbda * 255 ** 2  * self.lambda2 * self.lambda_ssim
            s_loss["mse_loss"] = (mse_loss_correct) * self.lmbda * 255 ** 2
        s_loss["loss"] = s_loss["secret_loss"] + s_loss["mse_loss"]
        return s_loss

class TestPadding(object):
    def __init__(self, h, w, p=64):
        self.h = h
        self.w = w
        self.new_h = (h + p - 1) // p * p
        self.new_w = (w + p - 1) // p * p
        self.padding_left = (self.new_w - w) // 2
        self.padding_right = self.new_w - w - self.padding_left
        self.padding_top = (self.new_h - h) // 2
        self.padding_bottom = self.new_h - h - self.padding_top

    def padding(self, x):
        return F.pad(
            x,
            (self.padding_left, self.padding_right, self.padding_top, self.padding_bottom),
            mode="constant",
            value=0,
        )

    def repadding(self, x):
        return F.pad(x, (-self.padding_left, -self.padding_right, -self.padding_top, -self.padding_bottom))

def save_checkpoint(state, is_best, filename='checkpoint_best_loss.pth.tar'):
    if is_best:
        if os.path.exists(filename):
            shutil.copy(filename, filename+'.copy') # 做好备份，防止写盘时突然断开导致模型文件损坏
        torch.save(checkpoint_to_cpu(state), filename)
        if os.path.exists(filename +".copy"):
            os.remove(filename+".copy")

def configure_optimizers(net, args):
    """Separate parameters for the main optimizer and the auxiliary optimizer.
    Return two optimizers"""
    conf = {
        "net": {"type": "Adam", "lr": args.learning_rate},
        "aux": {"type": "Adam", "lr": args.aux_learning_rate},
    }
    optimizer = net_aux_optimizer(net, conf)
    return optimizer["net"], optimizer["aux"]

class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)
        
def cal_psnr(input, target):
    mse = nn.functional.mse_loss(input, target)
    return 10 * math.log10(1/mse)

def backup_git_repository(repository_path, output_path): # 用于备份代码
    # 确保输出目录存在
    os.makedirs(output_path, exist_ok=True)

    # 获取当前分支的名称
    current_branch = subprocess.check_output(['git', '-C', repository_path, 'rev-parse', '--abbrev-ref', 'HEAD']).strip().decode('utf-8')
    result = subprocess.run(['git', 'ls-files'], cwd=repository_path, stdout=subprocess.PIPE, text=True)
    files = result.stdout.splitlines()

    # 创建压缩归档文件（.zip 格式），包含所有被跟踪的文件
    archive_filename = os.path.join(output_path, f'{current_branch}_backup.zip')
    with zipfile.ZipFile(archive_filename, 'w') as zipf:
        for file in files:
            zipf.write(os.path.join(repository_path, file), file)

    print(f'Backup created at: {archive_filename}')

def load_checkpoint_partially(net, state_dict):
    net_state_dict = net.state_dict()
    pretrained_dict = {k: v for k, v in state_dict.items() if k in net_state_dict and v.size() == net_state_dict[k].size()}
    net_state_dict.update(pretrained_dict)
    net.load_state_dict(net_state_dict)
    return net, pretrained_dict


def remove_module_dict(state_dict):
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            k = key.replace("module.", "")
        else:
            k = key
        new_state_dict[k] = state_dict[key]
    return new_state_dict


@torch.no_grad()
def save_picture(tensor, source_path, target_path, folder_name=None, normalize=False,
                 *, image_format='png', quality=90):
    if normalize:
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
        tensor = kornia.enhance.equalize(tensor)
        if tensor.shape[1] == 3:
            tensor = kornia.color.rgb_to_grayscale(tensor)
    source_path = Path(source_path)
    target_path = Path(target_path) / (folder_name or source_path.parent.name)
    target_path.mkdir(parents=True, exist_ok=True)
    path = target_path / source_path.name

    # Match torchvision.save_image's 8-bit rounding without modifying the model output.
    grid = make_grid(tensor.squeeze(0))
    pixels = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8)
    image = Image.fromarray(pixels.numpy())
    if image_format == 'png':
        image.save(path.with_suffix('.png'))
    elif image_format == 'webp-lossless':
        image.save(path.with_suffix('.webp'), lossless=True)
    elif image_format == 'webp':
        image.save(path.with_suffix('.webp'), quality=quality)
    elif image_format == 'jpeg':
        image.save(path.with_suffix('.jpg'), quality=quality, optimize=True)
    else:
        raise ValueError(f"Unsupported image format: {image_format}")

def compute_iqa(metric, org: torch.Tensor, rec: torch.Tensor, max_val: int = 255):
    org = (org * max_val).clamp(0, max_val).round() / max_val
    rec = (rec * max_val).clamp(0, max_val).round() / max_val
    if rec.size(1) == 1:
        rec = rec.repeat(1, 3, 1, 1)
        org = org.repeat(1, 3, 1, 1)
    iqa = metric(org, rec)
    return iqa.item()

def masked_psnr(output, target, mask):
    output = output.clamp(0, 1)
    target = target.clamp(0, 1)
    if mask.sum() == 0:
        return 100.0
    else:
        mse = (mask * (output - target) ** 2).sum() / mask.sum()
        return 10 * math.log10(1/mse)

def compute_param_and_flops(net, input_size=(1, 3, 512, 640)):
    from torch.utils.flop_counter import FlopCounterMode
    input1 = torch.randn(input_size)
    input2 = torch.randn(input_size)
    mask = torch.randint(0, 2, input_size, dtype=torch.float32)
    key = torch.randint(0, 256, (input1.shape[0], 16), dtype=torch.long)
    key = net.model_rgb.process_key(key)
    net.eval()
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    with FlopCounterMode(display=True) as flop_counter:
        net(input1, input2, mask, key)
    total_flops = flop_counter.get_total_flops()
    print(f"Model Params: {params / 1e6:.2f} M")
    print(f"Model FLOPs: {total_flops / 1e9:.4f} G")
