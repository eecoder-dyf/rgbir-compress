import os
import sys
import torch
import csv
from utils import *
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np
from .tools import *
from compressai.utils.eval_model.__main__ import compute_metrics
import time
import pyiqa
import torch.distributed as dist


def train_fsdp_epoch(epoch, dataloader, model, criterion, optimizer, aux_optimizer, rank, world_size, sampler=None):
    model.train()
    Loss = AverageMeter()
    
    AUX_Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), dynamic_ncols=True) if rank == 0 else enumerate(dataloader)
    if sampler:
        sampler.set_epoch(epoch)
    for i, d in loop:
        d1, d2, mask = d[0], d[1], d[2]
        x1 = d1['data'].to(rank)
        x2 = d2['data'].to(rank)
        mask = mask['data'].to(rank)
        optimizer.zero_grad()
        aux_optimizer.zero_grad()

        y1_hat, x2_hat_ir, likelihoods = model.module.forward_encode(x1, x2, mask)
        out_net = model.module.forward_decode(y1_hat, x2_hat_ir)

        out_net['likelihoods'] = likelihoods
        out_criterion = criterion(out_net, x1, x2)

        out_criterion['loss'].backward()
        optimizer.step()
        aux_loss = model.module.aux_loss()
        aux_loss.backward()
        aux_optimizer.step()

        Loss.update(out_criterion['loss'].item())
        AUX_Loss.update(aux_loss.item())
        MSE_Loss.update(out_criterion['mse_loss'].item())
        BPP_Loss.update(out_criterion['bpp_loss'].item())

        if rank == 0:
            disp_dict = {
                'loss': f'{Loss.avg:.3f}',
                'bpp': f'{BPP_Loss.avg:.3f}',
                'mse': f'{MSE_Loss.avg:.4e}',
                'aux': f'{AUX_Loss.avg:.0f}',
            }
            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(disp_dict)

    Loss.reduce_tensor(rank)
    return Loss.avg
    

def test_fsdp_epoch(epoch, dataloader, model, criterion, rank):
    model.eval()
    torch.manual_seed(3407)
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    PSNR2_T = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), dynamic_ncols=True) if rank == 0 else enumerate(dataloader)

    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'z1', 'z2']}

    with torch.no_grad():
        for i, d in loop:
            d1, d2, mask = d[0], d[1], d[2]
            x1 = d1['data'].to(rank)
            x2 = d2['data'].to(rank)
            mask = mask['data'].to(rank)
            
            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad, mask_pad = Pad.padding(x1), Pad.padding(x2), Pad.padding(mask)

            y1_hat, x2_hat_ir, likelihoods = model.module.forward_encode(x1_pad, x2_pad, mask_pad)
            out_net = model.module.forward_decode(y1_hat, x2_hat_ir)

            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])

            out_net['likelihoods'] = likelihoods
            out_criterion = criterion(out_net, x1, x2)

            Loss.update(out_criterion['loss'].item())
            MSE_Loss.update(out_criterion['mse_loss'].item())
            BPP_Loss.update(out_criterion['bpp_loss'].item())

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k].item())

            metric1 = compute_metrics(x1, out_net['x1_hat'])
            metric2 = compute_metrics(x2, out_net['x2_hat'])
            psnr2_t = masked_psnr(out_net['x2_hat'], x2, mask)
            PSNR1.update(metric1['psnr-rgb'])
            PSNR2.update(metric2['psnr-rgb'])
            PSNR2_T.update(psnr2_t)

            if rank == 0:
                loop.set_description(f"Epoch {epoch}")

    Loss.reduce_tensor(rank)
    MSE_Loss.reduce_tensor(rank)
    BPP_Loss.reduce_tensor(rank)
    PSNR1.reduce_tensor(rank)
    PSNR2.reduce_tensor(rank)
    PSNR2_T.reduce_tensor(rank)
    for k in bpp_dict.keys():
        bpp_dict[k].reduce_tensor(rank)
    if rank == 0:
        print(f'Test epoch {epoch}:'
              f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
              f'\tLoss: {Loss.avg:.3f} |'
              f'\tBpp loss: {BPP_Loss.avg / 2:.5f} |'
              f'\tMSE loss: {MSE_Loss.avg:.5f} |'
              f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
              f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
              f'\tPSNR2_T (dB): {PSNR2_T.avg:.4f} |')
        for i, k in enumerate(bpp_dict.keys()):
            end = '\t' if i < len(bpp_dict) - 1 else '\n'
            print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end=end)

    return Loss.avg


def test_epoch_save(epoch, dataloader, model, criterion, logdir=None, metric="ms_ssim"):
    device = next(model.parameters()).device
    model.eval()
    torch.manual_seed(3407)
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    PSNR2_T = AverageMeter()
    IQA1 = AverageMeter()
    IQA2 = AverageMeter()
    iqa = pyiqa.create_metric(metric, device=device)
    iqa_name = iqa.metric_name
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=100)

    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'z1', 'z2']}

    if logdir:
        logdir.mkdir(parents=True, exist_ok=True)
        csv_file = open(logdir / 'result.csv', 'w')
        csv_writer = csv.writer(csv_file)
        # 去掉 wrong/SEC 列，保留与 test_fsdp_epoch 一致的指标
        csv_writer.writerow(["file_name", "bpp", "psnr1", "psnr2", "psnr2_t", "iqa1", "iqa2"])

    with torch.no_grad():
        for i, d in loop:
            d1, d2, mask = d[0], d[1], d[2]
            x1 = d1['data'].to(device)
            x2 = d2['data'].to(device)
            mask = mask['data'].to(device)

            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad, mask_pad = Pad.padding(x1), Pad.padding(x2), Pad.padding(mask)

            # 与 test_fsdp_epoch 一致：无密钥、无 wrong 分支
            y1_hat, x2_hat_ir, likelihoods = model.forward_encode(x1_pad, x2_pad, mask_pad)
            out_net = model.forward_decode(y1_hat, x2_hat_ir)

            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])
            if 'x2_hat_rgb' in out_net:
                out_net['x2_hat_rgb'] = Pad.repadding(out_net['x2_hat_rgb'])
            if 'x2_hat_ir' in out_net:
                out_net['x2_hat_ir'] = Pad.repadding(out_net['x2_hat_ir'])

            # 保存不带 wrong 的图片
            if logdir:
                save_picture(out_net['x1_hat'], d1['file'][0], logdir, folder_name=d1['modal'][0])
                save_picture(out_net['x2_hat'], d2['file'][0], logdir, folder_name=d2['modal'][0])
                if 'x2_hat_rgb' in out_net:
                    save_picture(out_net['x2_hat_rgb'], d2['file'][0], logdir, folder_name=f"{d2['modal'][0]}_rgb")
                if 'x2_hat_ir' in out_net:
                    save_picture(out_net['x2_hat_ir'], d2['file'][0], logdir, folder_name=f"{d2['modal'][0]}_ir")

            out_net['likelihoods'] = likelihoods
            out_criterion = criterion(out_net, x1, x2)

            Loss.update(out_criterion['loss'].item())
            MSE_Loss.update(out_criterion['mse_loss'].item())
            BPP_Loss.update(out_criterion['bpp_loss'].item())

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k].item())

            metric1 = compute_metrics(x1, out_net['x1_hat'])
            metric2 = compute_metrics(x2, out_net['x2_hat'])
            psnr2_t = masked_psnr(out_net['x2_hat'], x2, mask)
            PSNR1.update(metric1['psnr-rgb'])
            PSNR2.update(metric2['psnr-rgb'])
            PSNR2_T.update(psnr2_t)

            loop.set_description(f"Epoch {epoch}")

            if logdir:
                name = os.path.basename(d1['file'][0])
                csv_writer.writerow([
                    name,
                    out_criterion['bpp_loss'].item() / 2,
                    metric1['psnr-rgb'],
                    metric2['psnr-rgb'],
                    psnr2_t,
                    compute_iqa(metric=iqa, org=x1, rec=out_net['x1_hat']),
                    compute_iqa(metric=iqa, org=x2, rec=out_net['x2_hat']),
                ])

    print(f'Test epoch {epoch}:'
          f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
          f'\tLoss: {Loss.avg:.3f} |'
          f'\tBpp loss: {BPP_Loss.avg / 2:.5f} |'
          f'\tMSE loss: {MSE_Loss.avg:.5f} |'
          f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
          f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
          f'\tPSNR2_T (dB): {PSNR2_T.avg:.4f} |'
          f'\n{iqa_name}: {(IQA1.avg + IQA2.avg) / 2:.4f} |'
          f'\t{iqa_name}1: {IQA1.avg:.4f} |'
          f'\t{iqa_name}2: {IQA2.avg:.4f}')

    for k in bpp_dict.keys():
        print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end='\t')
    print('\n')

    if logdir:
        csv_writer.writerow([
            'average',
            BPP_Loss.avg / 2,
            PSNR1.avg,
            PSNR2.avg,
            PSNR2_T.avg,
            IQA1.avg,
            IQA2.avg,
        ])
        csv_file.close()

    return Loss.avg
