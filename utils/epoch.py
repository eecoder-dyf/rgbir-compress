import os
import sys
import torch
import csv
from utils import *
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np
from .tools import *
from compressai.utils.eval_model.__main__ import compute_metrics, psnr
import time
import pyiqa
import torch.distributed as dist


def train_fsdp_epoch(epoch, dataloader, model, criterion, optimizer, aux_optimizer, kl, rank, world_size,
                     sampler=None, train_modules=None):
    if train_modules is None:
        model.train()
    else:
        # Keep frozen entropy models in inference mode to use quantization, not training noise.
        model.eval()
        for module in train_modules:
            module.train()
    Loss = AverageMeter()
    
    AUX_Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    SEC_Loss = AverageMeter()
    SEC_MSE_Loss = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), dynamic_ncols=True) if rank == 0 else enumerate(dataloader)
    if sampler:
        sampler.set_epoch(epoch)
    for i, d in loop:
        d1, d2, mask, fake_d2 = d[0], d[1], d[2], d[3]
        x1 = d1['data'].to(rank)
        x2 = d2['data'].to(rank)
        mask = mask['data'].to(rank)
        fake_x2 = fake_d2['data'].to(rank)
        bs = x1.size(0)
        key_correct = torch.randint(0, 256, (bs, kl // 16), dtype=torch.long).to(rank)
        key_wrong = torch.randint(0, 256, (bs, kl // 16), dtype=torch.long).to(rank)
        key_correct_cont = model.module.model_rgb.process_key(key_correct)
        key_wrong_cont = model.module.model_rgb.process_key(key_wrong)
        optimizer.zero_grad()
        if aux_optimizer is not None:
            aux_optimizer.zero_grad()

        out_net, out_net_wrong = model(x1, x2, mask, key_correct_cont, wrong_key=key_wrong_cont)
        rd_loss = criterion(out_net, x1, x2)
        secret_loss = criterion.secret_loss(out_net["x2_hat"], out_net_wrong["x2_hat"], x2, mask, fake_output=fake_x2)
        
        out_criterion = {}
        out_criterion['loss'] = rd_loss['loss'] + secret_loss["loss"]
        out_criterion['mse_loss'] = rd_loss['mse_loss']
        out_criterion['bpp_loss'] = rd_loss['bpp_loss']
        out_criterion['secret_loss'] = secret_loss["secret_loss"]
        out_criterion['sec_mse_loss'] = secret_loss["mse_loss"]

        out_criterion['loss'].backward()
        optimizer.step()
        if aux_optimizer is not None:
            aux_loss = model(aux_only=True)
            aux_loss.backward()
            aux_optimizer.step()
            AUX_Loss.update(aux_loss.item())

        Loss.update(out_criterion['loss'].item())
        MSE_Loss.update(out_criterion['mse_loss'].item())
        BPP_Loss.update(out_criterion['bpp_loss'].item())
        SEC_Loss.update(out_criterion['secret_loss'].item())
        SEC_MSE_Loss.update(out_criterion['sec_mse_loss'].item())

        if rank == 0:
            disp_dict = {
                'loss': f'{Loss.avg:.3f}',
                'bpp': f'{BPP_Loss.avg:.3f}',
                'mse': f'{MSE_Loss.avg:.4e}',
                'sec': f'{SEC_Loss.avg:.4f}',
                'sec_mse': f'{SEC_MSE_Loss.avg:.4f}',
            }
            if aux_optimizer is not None:
                disp_dict['aux'] = f'{AUX_Loss.avg:.0f}'
            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(disp_dict)

    Loss.reduce_tensor(rank)
    return Loss.avg
    

def test_fsdp_epoch(epoch, dataloader, model, criterion, kl, rank):
    model.eval()
    torch.manual_seed(3407)
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    SEC_Loss = AverageMeter()
    SEC_MSE_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    PSNR2_T = AverageMeter()
    PSNR2_W = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), dynamic_ncols=True) if rank == 0 else enumerate(dataloader)

    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'z1', 'z2']}

    with torch.no_grad():
        for i, d in loop:
            d1, d2, mask, fake_d2 = d[0], d[1], d[2], d[3]
            fake_x2 = fake_d2['data'].to(rank)
            x1 = d1['data'].to(rank)
            x2 = d2['data'].to(rank)
            mask = mask['data'].to(rank)
            bs = x1.size(0)
            key_correct = torch.randint(0, 256, (bs, kl // 16), dtype=torch.long).to(rank)
            key_wrong = torch.randint(0, 256, (bs, kl // 16), dtype=torch.long).to(rank)
            key_correct_cont = model.module.model_rgb.process_key(key_correct)
            key_wrong_cont = model.module.model_rgb.process_key(key_wrong)
            
            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad, mask_pad = Pad.padding(x1), Pad.padding(x2), Pad.padding(mask)

            y1_hat, x2_hat_ir, gdn2_out, likelihoods = model.module.forward_encode(x1_pad, x2_pad, mask_pad, key_correct_cont)
            out_net = model.module.forward_decode(y1_hat, x2_hat_ir, key_correct_cont, gdn2_out)
            out_net_wrong = model.module.forward_decode(y1_hat, x2_hat_ir, key_wrong_cont, gdn2_out)

            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])
            out_net_wrong['x1_hat'], out_net_wrong['x2_hat'] = Pad.repadding(out_net_wrong['x1_hat']), Pad.repadding(out_net_wrong['x2_hat'])

            out_net['likelihoods'] = likelihoods
            secret_loss = criterion.secret_loss(out_net["x2_hat"], out_net_wrong["x2_hat"], x2, mask, fake_output=fake_x2)
            rd_loss = criterion(out_net, x1, x2)
            
            out_criterion = {}
            out_criterion['loss'] = rd_loss['loss'] + secret_loss["loss"]
            out_criterion['secret_loss'] = secret_loss["secret_loss"]
            out_criterion['sec_mse_loss'] = secret_loss["mse_loss"]
            out_criterion['mse_loss'] = rd_loss['mse_loss']
            out_criterion['bpp_loss'] = rd_loss['bpp_loss']

            Loss.update(out_criterion['loss'].item())
            MSE_Loss.update(out_criterion['mse_loss'].item())
            BPP_Loss.update(out_criterion['bpp_loss'].item())
            SEC_Loss.update(out_criterion['secret_loss'].item())
            SEC_MSE_Loss.update(out_criterion['sec_mse_loss'].item() if hasattr(out_criterion['sec_mse_loss'], 'item') else out_criterion['sec_mse_loss'])

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k].item())

            metric1 = compute_metrics(x1, out_net['x1_hat'])
            metric2 = compute_metrics(x2, out_net['x2_hat'])
            psnr2_t = masked_psnr(out_net['x2_hat'], x2, mask)
            psnr2_w = masked_psnr(out_net_wrong['x2_hat'], fake_x2, mask)
            PSNR1.update(metric1['psnr-rgb'])
            PSNR2.update(metric2['psnr-rgb'])
            PSNR2_W.update(psnr2_w)
            PSNR2_T.update(psnr2_t)

            if rank == 0:
                loop.set_description(f"Epoch {epoch}")

    Loss.reduce_tensor(rank)
    MSE_Loss.reduce_tensor(rank)
    BPP_Loss.reduce_tensor(rank)
    SEC_Loss.reduce_tensor(rank)    
    PSNR1.reduce_tensor(rank)
    PSNR2.reduce_tensor(rank)
    PSNR2_W.reduce_tensor(rank)
    PSNR2_T.reduce_tensor(rank)
    for k in bpp_dict.keys():
        bpp_dict[k].reduce_tensor(rank)
    if rank == 0:
        print(f'Test epoch {epoch}:'
              f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
              f'\tLoss: {Loss.avg:.3f} |'
              f'\tBpp loss: {BPP_Loss.avg:.5f} |'
              f'\tMSE loss: {MSE_Loss.avg:.5f} |'
              f'\tSEC loss: {SEC_Loss.avg:.5f} |'
              f'\tSEC_MSE loss: {SEC_MSE_Loss.avg:.5f} |'
              f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
              f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
              f'\tPSNR2_W (dB): {PSNR2_W.avg:.4f} |'
              f'\tPSNR2_T (dB): {PSNR2_T.avg:.4f} |')
        for i, k in enumerate(bpp_dict.keys()):
            end = '\t' if i < len(bpp_dict) - 1 else '\n'
            print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end=end)

    return Loss.avg


def _full_image_scores(org, rec, iqa):
    """Use the same 8-bit PSNR and IQA for all three unpadded image pairs."""
    org = (org * 255).clamp(0, 255).round()
    rec = (rec * 255).clamp(0, 255).round()
    return psnr(org, rec).item(), iqa(org / 255, rec / 255).item()


def test_epoch_save(epoch, dataloader, model, criterion, kl, logdir=None, metric="ms_ssim",
                    *, save_fn=save_picture, main_only=False):
    device = next(model.parameters()).device
    model.eval()
    torch.manual_seed(3407)
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    SEC_Loss = AverageMeter()
    SEC_MSE_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    PSNR2_T = AverageMeter()
    PSNR2_W = AverageMeter()
    PSNR2_W_FULL = AverageMeter()
    IQA1 = AverageMeter()
    IQA2 = AverageMeter()
    IQA2_W_FULL = AverageMeter()
    iqa = pyiqa.create_metric(metric, device=device)
    iqa_name = iqa.metric_name
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=100)

    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'z1', 'z2']}

    if logdir:
        logdir.mkdir(parents=True, exist_ok=True)
        csv_file = open(logdir / 'result.csv', 'w', newline='')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "file_name", "bpp", "psnr1", "psnr2", "psnr2_wrong", "psnr2_true_masked",
            "iqa1", "iqa2", "sec_loss", "sec_mse_loss", "psnr2_wrong_full", "iqa2_wrong_full",
        ])

    with torch.no_grad():
        for i, d in loop:
            d1, d2, mask, fake_d2 = d[0], d[1], d[2], d[3]
            fake_x2 = fake_d2['data'].to(device)
            x1 = d1['data'].to(device)
            x2 = d2['data'].to(device)
            mask = mask['data'].to(device)

            key_correct = torch.randint(0, 256, (x1.size(0), kl // 16), dtype=torch.long).to(device)
            key_wrong = torch.randint(0, 256, (x1.size(0), kl // 16), dtype=torch.long).to(device)
            key_correct_cont = model.model_rgb.process_key(key_correct)
            key_wrong_cont = model.model_rgb.process_key(key_wrong)

            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad, mask_pad = Pad.padding(x1), Pad.padding(x2), Pad.padding(mask)

            y1_hat, x2_hat_ir, gdn2_out, likelihoods = model.forward_encode(x1_pad, x2_pad, mask_pad, key_correct_cont)
            out_net = model.forward_decode(y1_hat, x2_hat_ir, key_correct_cont, gdn2_out)
            out_net_wrong = model.forward_decode(y1_hat, x2_hat_ir, key_wrong_cont, gdn2_out)

            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])
            out_net_wrong['x1_hat'], out_net_wrong['x2_hat'] = Pad.repadding(out_net_wrong['x1_hat']), Pad.repadding(out_net_wrong['x2_hat'])

            # 保存图片
            if logdir:
                save_fn(out_net['x1_hat'], d1['file'][0], logdir, folder_name=d1['modal'][0])
                for output, suffix in ((out_net, ''), (out_net_wrong, '_wrong')):
                    folder = d2['modal'][0] + suffix
                    save_fn(output['x2_hat'], d2['file'][0], logdir, folder_name=folder)
                    if not main_only:
                        save_fn(output['x2_hat_rgb'], d2['file'][0], logdir, folder_name=folder + '_rgb')
                        save_fn(output['x2_hat_ir'], d2['file'][0], logdir, folder_name=folder + '_ir')

            out_net['likelihoods'] = likelihoods
            secret_loss = criterion.secret_loss(out_net["x2_hat"], out_net_wrong["x2_hat"], x2, mask, fake_output=fake_x2)
            rd_loss = criterion(out_net, x1, x2)

            out_criterion = {}
            out_criterion['loss'] = rd_loss['loss'] + secret_loss["loss"]
            out_criterion['secret_loss'] = secret_loss["secret_loss"]
            out_criterion['sec_mse_loss'] = secret_loss["mse_loss"]
            out_criterion['mse_loss'] = rd_loss['mse_loss']
            out_criterion['bpp_loss'] = rd_loss['bpp_loss']

            Loss.update(out_criterion['loss'].item())
            MSE_Loss.update(out_criterion['mse_loss'].item())
            BPP_Loss.update(out_criterion['bpp_loss'].item())
            SEC_Loss.update(out_criterion['secret_loss'].item())
            SEC_MSE_Loss.update(out_criterion['sec_mse_loss'].item() if hasattr(out_criterion['sec_mse_loss'], 'item') else out_criterion['sec_mse_loss'])

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k].item())

            psnr1, iqa1 = _full_image_scores(x1, out_net['x1_hat'], iqa)
            psnr2, iqa2 = _full_image_scores(x2, out_net['x2_hat'], iqa)
            psnr2_w_full, iqa2_w_full = _full_image_scores(fake_x2, out_net_wrong['x2_hat'], iqa)
            psnr2_t = masked_psnr(out_net['x2_hat'], x2, mask)
            psnr2_w = masked_psnr(out_net_wrong['x2_hat'], fake_x2, mask)
            PSNR1.update(psnr1)
            PSNR2.update(psnr2)
            PSNR2_T.update(psnr2_t)
            PSNR2_W.update(psnr2_w)
            PSNR2_W_FULL.update(psnr2_w_full)
            IQA1.update(iqa1)
            IQA2.update(iqa2)
            IQA2_W_FULL.update(iqa2_w_full)

            loop.set_description(f"Epoch {epoch}")

            if logdir:
                name = Path(d1['file'][0]).name
                csv_writer.writerow([
                    name,
                    out_criterion['bpp_loss'].item(),
                    psnr1,
                    psnr2,
                    psnr2_w,
                    psnr2_t,
                    iqa1,
                    iqa2,
                    SEC_Loss.val,
                    SEC_MSE_Loss.val,
                    psnr2_w_full,
                    iqa2_w_full,
                ])

    print(f'Test epoch {epoch}:'
        f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
        f'\tLoss: {Loss.avg:.3f} |'
        f'\tBpp loss: {BPP_Loss.avg:.5f} |'
        f'\tMSE loss: {MSE_Loss.avg:.5f} |'
        f'\tSEC loss: {SEC_Loss.avg:.5f} |'
        f'\tSEC_MSE loss: {SEC_MSE_Loss.avg:.5f} |'
        f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
        f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
        f'\tPSNR2_W (dB): {PSNR2_W.avg:.4f} |'
        f'\tPSNR2_T (dB): {PSNR2_T.avg:.4f} |'
        f'\n{iqa_name}: {(IQA1.avg + IQA2.avg) / 2:.4f} |'
        f'\t{iqa_name}1: {IQA1.avg:.4f} |'
        f'\t{iqa_name}2: {IQA2.avg:.4f}'
        f'\nWrong IR vs Fake IR (full image) | PSNR2_W_FULL (dB): {PSNR2_W_FULL.avg:.4f} |'
        f'\t{iqa_name}2_W_FULL: {IQA2_W_FULL.avg:.6f}')

    for k in bpp_dict.keys():
        print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end='\t')
    print('\n')

    if logdir:
        csv_writer.writerow([
            'average',
            BPP_Loss.avg,
            PSNR1.avg,
            PSNR2.avg,
            PSNR2_W.avg,
            PSNR2_T.avg,
            IQA1.avg,
            IQA2.avg,
            SEC_Loss.avg,
            SEC_MSE_Loss.avg,
            PSNR2_W_FULL.avg,
            IQA2_W_FULL.avg,
        ])
        csv_file.close()

    return Loss.avg

def key_bitflip_experiment(epoch, dataloader, model, criterion, kl, logdir, device=None,
                           *, save_fn=save_picture):
    """
    随机选取一位进行 1-bit 翻转实验（每个 batch 选一位并对该位翻转），保存图片和 CSV。
    用法示例：
        key_bitflip_experiment(0, dataloader, model, criterion, Path('logs/bitflip'), num_bits=128, max_batches=20)
    """
    from pathlib import Path
    import csv
    model_eval = model.module if hasattr(model, 'module') else model
    device = device or next(model.parameters()).device
    model_eval.eval()
    logdir = Path(logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    csv_file = open(logdir / 'key_bitflip_result.csv', 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['file_name', 'batch_idx', 'sample_idx', 'bit_idx', 'psnr_correct_vs_gt', 'psnr_flip_vs_gt', 'psnr_flip_vs_correct'])

    with torch.no_grad():
        loop = tqdm(enumerate(dataloader), total=len(dataloader), desc='key_bitflip')
        for bidx, d in loop:
            # expect each item to be a tuple/list (d1, d2, mask, fake_d2)
            if not (isinstance(d, tuple) or isinstance(d, list)):
                continue
            d1, d2, mask, fake_d2 = d[0], d[1], d[2], d[3]
            x1 = d1['data'].to(device)
            x2 = d2['data'].to(device)
            mask = mask['data'].to(device)
            bs = x1.size(0)

            # 随机生成密钥并随机选一位翻转
            key_correct = torch.randint(0, 256, (bs, kl // 16), dtype=torch.long).to(device)
            bit_idx = int(torch.randint(0, kl // 16, (1,)).item())
            byte_idx = bit_idx // 8
            bit_off = bit_idx % 8
            mask_val = 1 << bit_off
            key_flip = key_correct.clone()
            key_flip[:, byte_idx] = key_flip[:, byte_idx] ^ mask_val

            key_correct_cont = model_eval.model_rgb.process_key(key_correct)
            key_flip_cont = model_eval.model_rgb.process_key(key_flip)

            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad, mask_pad = Pad.padding(x1), Pad.padding(x2), Pad.padding(mask)

            y1_hat, x2_hat_ir, gdn2_out, likelihoods = model_eval.forward_encode(x1_pad, x2_pad, mask_pad, key_correct_cont)
            out_net = model_eval.forward_decode(y1_hat, x2_hat_ir, key_correct_cont, gdn2_out)
            out_net_flip = model_eval.forward_decode(y1_hat, x2_hat_ir, key_flip_cont, gdn2_out)

            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])
            out_net_flip['x1_hat'], out_net_flip['x2_hat'] = Pad.repadding(out_net_flip['x1_hat']), Pad.repadding(out_net_flip['x2_hat'])

            # 假设 batch_size == 1，不需要对每个样本循环
            psnr_correct_vs_gt = masked_psnr(out_net['x2_hat'], x2, mask)
            psnr_flip_vs_gt = masked_psnr(out_net_flip['x2_hat'], x2, mask)
            psnr_flip_vs_correct = masked_psnr(out_net_flip['x2_hat'], out_net['x2_hat'], mask)

            # 记录结果（sample_idx 固定为 0），并将图片保存到不包含 bit_idx 的目录
            fname = Path(d1['file'][0]).name if ('file' in d1 and len(d1['file'])>0) else f'batch{bidx}_sample0'
            csv_writer.writerow([fname, bidx, 0, bit_idx, psnr_correct_vs_gt, psnr_flip_vs_gt, psnr_flip_vs_correct])

            save_fn(out_net['x2_hat'], fname, logdir, folder_name='correct')
            save_fn(out_net_flip['x2_hat'], fname, logdir, folder_name='flip')
            save_fn(x2, fname, logdir, folder_name='gt')

    csv_file.close()
    print(f'Key bitflip (one random bit) experiment finished. Results saved to {logdir}')


def inference_epoch(epoch, dataloader, model, criterion, metric="ms_ssim"):
    device = next(model.parameters()).device
    model.eval()
    torch.manual_seed(3407)
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    PSNR2_T = AverageMeter()
    PSNR2_W = AverageMeter()
    PSNR2_W_FULL = AverageMeter()
    IQA1 = AverageMeter()
    IQA2 = AverageMeter()
    IQA2_W_FULL = AverageMeter()
    ENC_TIME = AverageMeter()
    DEC_TIME = AverageMeter()
    iqa = pyiqa.create_metric(metric, device=device)
    iqa_name = iqa.metric_name
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=100)

    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'z1', 'z2']}


    with torch.no_grad():
        for i, d in loop:
            d1, d2, mask, fake_d2 = d[0], d[1], d[2], d[3]
            fake_x2 = fake_d2['data'].to(device)
            x1 = d1['data'].to(device)
            x2 = d2['data'].to(device)
            mask = mask['data'].to(device)

            key_correct = torch.randint(0, 256, (x1.size(0), 16), dtype=torch.long).to(device)
            key_wrong = torch.randint(0, 256, (x1.size(0), 16), dtype=torch.long).to(device)
            key_correct_cont = model.model_rgb.process_key(key_correct)
            key_wrong_cont = model.model_rgb.process_key(key_wrong)

            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad, mask_pad = Pad.padding(x1), Pad.padding(x2), Pad.padding(mask)

            starter_enc, ender_enc = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            starter_enc.record()
            stream1, stream2 = model.compress(x1_pad, x2_pad, mask_pad, key_correct_cont)
            ender_enc.record()
            torch.cuda.synchronize()
            enc_time = starter_enc.elapsed_time(ender_enc)
            ENC_TIME.update(enc_time)

            starter_dec, ender_dec = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            starter_dec.record()
            out_net = model.decompress(stream1, stream2, key_correct_cont)
            ender_dec.record()
            torch.cuda.synchronize()
            dec_time = starter_dec.elapsed_time(ender_dec)
            DEC_TIME.update(dec_time)

            out_net_wrong = model.decompress(stream1, stream2, key_wrong_cont)

            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])
            out_net_wrong['x1_hat'], out_net_wrong['x2_hat'] = Pad.repadding(out_net_wrong['x1_hat']), Pad.repadding(out_net_wrong['x2_hat'])

            num_pixels = x1.size(0) * x1.size(2) * x1.size(3)
            bpp_y1 = len(stream1['strings'][0][0]) * 8 / num_pixels
            bpp_z1 = len(stream1['strings'][1][0]) * 8 / num_pixels
            bpp_y2 = len(stream2['strings'][0][0]) * 8 / num_pixels
            bpp_z2 = len(stream2['strings'][1][0]) * 8 / num_pixels
            bpp_dict['y1'].update(bpp_y1)
            bpp_dict['y2'].update(bpp_y2)
            bpp_dict['z1'].update(bpp_z1)
            bpp_dict['z2'].update(bpp_z2) 
            BPP_Loss.update(bpp_y1 + bpp_y2 + bpp_z1 + bpp_z2)


            psnr1, iqa1 = _full_image_scores(x1, out_net['x1_hat'], iqa)
            psnr2, iqa2 = _full_image_scores(x2, out_net['x2_hat'], iqa)
            psnr2_w_full, iqa2_w_full = _full_image_scores(fake_x2, out_net_wrong['x2_hat'], iqa)
            psnr2_t = masked_psnr(out_net['x2_hat'], x2, mask)
            psnr2_w = masked_psnr(out_net_wrong['x2_hat'], fake_x2, mask)
            PSNR1.update(psnr1)
            PSNR2.update(psnr2)
            PSNR2_T.update(psnr2_t)
            PSNR2_W.update(psnr2_w)
            PSNR2_W_FULL.update(psnr2_w_full)
            IQA1.update(iqa1)
            IQA2.update(iqa2)
            IQA2_W_FULL.update(iqa2_w_full)

            loop.set_description(f"Epoch {epoch}")


    print(f'Test epoch {epoch}:'
        f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
        f'\tBpp loss: {BPP_Loss.avg:.5f} |'
        f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
        f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
        f'\tPSNR2_W (dB): {PSNR2_W.avg:.4f} |'
        f'\tPSNR2_T (dB): {PSNR2_T.avg:.4f} |'
        f'\n{iqa_name}: {(IQA1.avg + IQA2.avg) / 2:.4f} |'
        f'\t{iqa_name}1: {IQA1.avg:.4f} |'
        f'\t{iqa_name}2: {IQA2.avg:.4f}'
        f'\nWrong IR vs Fake IR (full image) | PSNR2_W_FULL (dB): {PSNR2_W_FULL.avg:.4f} |'
        f'\t{iqa_name}2_W_FULL: {IQA2_W_FULL.avg:.6f}'
        f'\nEnc time (ms): {ENC_TIME.avg:.2f} \t | Dec time (ms): {DEC_TIME.avg:.2f}')

    for k in bpp_dict.keys():
        print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end='\t')
    print('\n')
