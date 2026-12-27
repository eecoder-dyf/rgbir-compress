import os
import sys
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.checkpoint import load_checkpoint
from utils.tools import (
    RateDistortionLoss_MM, backup_git_repository, configure_optimizers,
    load_checkpoint_partially, remove_module_dict, save_checkpoint,
)
from utils.epoch import train_fsdp_epoch, test_fsdp_epoch
from utils.config import parse_args
from dataset.image_mm import ImageFolder_MM
from model.net import Net
import random
from collections import OrderedDict
import functools
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import (
    CPUOffload,
    BackwardPrefetch,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    enable_wrap,
    wrap,
)
import torch.distributed as dist

def setup(rank, world_size, port=12365):
    if port is not None:  # torchrun supplies its own rendezvous address
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = str(port)

    # initialize the process group
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def main(rank, world_size, args, port):
    run_name = f'lambda_{args.lmbda[0]}_{args.lmbda[1]}'
    if args.ir_decoder_only:
        run_name += f'_ir_ssim_{args.lmbda[2]}'
    save_checkpoint_name = os.path.join(args.exp_name, run_name, args.save_checkpoint)
    checkpoint = args.load_checkpoint or save_checkpoint_name
    if (args.load_checkpoint or args.ir_decoder_only) and not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    setup(rank, world_size, port)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
    if args.save:
        if rank == 0:
            os.makedirs(args.exp_name, exist_ok=True)
            try:
                backup_git_repository('.', args.exp_name)
                print("backup git repository ok")
            except Exception as e:
                print("No git repository found. Try to backup model folder.")
                os.system(f"cp -r ./model {args.exp_name}")

    train_dataset = ImageFolder_MM(root=args.dataset, split='train', size=args.patch_size, channels=3,
                                   modal_list=['visible', 'infrared', 'mask', 'infrared_fake'])
    val_dataset = ImageFolder_MM(root=args.dataset, split='val', size=args.test_patch_size, channels=3,
                                 modal_list=['visible', 'infrared', 'mask', 'infrared_fake'])
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)


    train_loader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=False)
    val_loader = DataLoader(val_dataset, sampler=val_sampler, batch_size=1, num_workers=args.num_workers, pin_memory=False)

    
    # my_auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1000)
    init_start_event = torch.cuda.Event(enable_timing=True)
    init_end_event = torch.cuda.Event(enable_timing=True)

    if args.pretrained:
        print("use pretrained model")
        net = Net.from_pretrained(pretrained_quality=args.pretrained_quality, key_length=args.key_length).to(rank)
    else:
        net = Net(*args.NM, key_length=args.key_length).to(rank)
    
    train_modules = None
    if args.ir_decoder_only:
        train_modules = (net.model_rgb.g_s_2, net.model_rgb.embed_x3_conv)
        net.requires_grad_(False)
        for module in train_modules:
            module.requires_grad_(True)
        params = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=args.learning_rate)
        aux_optimizer = None
        if rank == 0:
            print(f"Training only model_rgb.g_s_2 and model_rgb.embed_x3_conv "
                  f"({sum(p.numel() for p in params):,} parameters)")
    else:
        optimizer, aux_optimizer = configure_optimizers(net, args)

    reduce_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=args.patience)
    if args.warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / args.warmup_epochs), last_epoch=-1)
    criterion = RateDistortionLoss_MM(lmbda=args.lmbda[0], lambda2=args.lmbda[1], lambda_ssim=args.lmbda[2])

    # CompressAI resizes entropy buffers on load. All ranks need matching shapes before DDP.
    last_epoch = -1
    if os.path.isfile(checkpoint):
        if rank == 0:
            print("Loading", checkpoint)
        state = load_checkpoint(checkpoint)
        weights = remove_module_dict(state["state_dict"])
        try:
            net.load_state_dict(weights)
        except RuntimeError:
            if args.ir_decoder_only:
                # Never freeze a partially initialized encoder.
                raise
            print("load full checkpoint failed, try to load partially")
            net, pretrained_dict = load_checkpoint_partially(net, weights)
            print("load {} pretrained parameters".format(len(pretrained_dict)))
        else:
            last_epoch = state["epoch"]
            if not args.no_optim:
                if state.get("ir_decoder_only", False) != args.ir_decoder_only:
                    print("Trainable modules changed, starting with fresh optimizer state")
                elif state.get("optimizer") is None or (
                    aux_optimizer is not None and state.get("aux_optimizer") is None
                ):
                    print("Checkpoint lacks optimizer state, starting with fresh optimizers")
                else:
                    optimizer.load_state_dict(state["optimizer"])
                    optimizer.param_groups[0]["lr"] = args.learning_rate
                    if aux_optimizer is not None:
                        aux_optimizer.load_state_dict(state["aux_optimizer"])
                        aux_optimizer.param_groups[0]["lr"] = args.aux_learning_rate
                    print("load optimizer ok")
            if rank == 0:
                print("load full checkpoint ok")
        del state, weights
    elif rank == 0:
        print("train from none")

    net = DDP(net, find_unused_parameters=not args.ir_decoder_only)

    if args.save and rank == 0:
        writer = SummaryWriter(log_dir=save_checkpoint_name.replace('_best_loss.pth.tar', '.log'))

    init_start_event.record()

    best_loss = float("inf")
    val_loss = test_fsdp_epoch(last_epoch, val_loader, net, criterion, args.key_length, rank)
    best_loss = min(val_loss, best_loss)

    for epoch in range(last_epoch + 1, args.epochs + 1 + last_epoch):
        lr_scheduler = warmup_scheduler if (epoch-last_epoch+1) <= args.warmup_epochs else reduce_scheduler
        if rank == 0: print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
        train_loss = train_fsdp_epoch(epoch, train_loader, net, criterion, optimizer, aux_optimizer,
                                      args.key_length, rank, world_size, train_sampler, train_modules)
        val_loss = test_fsdp_epoch(epoch, val_loader, net, criterion, args.key_length, rank)
        lr_scheduler.step(val_loss) if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) else lr_scheduler.step()
        if args.save and rank == 0:
            writer.add_scalar('train_loss', train_loss, global_step=epoch, walltime=None)
            writer.add_scalar('val_loss', val_loss, global_step=epoch, walltime=None)
        is_best = val_loss < best_loss
        best_loss = min(val_loss, best_loss)
        if rank == 0: print(f'is_best: {is_best:}')
        if args.save:
            dist.barrier()
            if rank == 0:
                print("saveing checkpoint to ", save_checkpoint_name)
                save_checkpoint(
                    {
                        'epoch': epoch,
                        'state_dict': net.module.state_dict(),
                        'loss': val_loss,
                        'optimizer': optimizer.state_dict(),
                        "aux_optimizer": aux_optimizer.state_dict() if aux_optimizer is not None else None,
                        "ir_decoder_only": args.ir_decoder_only,
                        # "lr_scheduler": lr_scheduler.state_dict(),
                    }, is_best, filename=save_checkpoint_name)  # 改成了True,每个都保存，注意改回来
        if rank == 0: print('\n')

    init_end_event.record()
    cleanup()

if __name__ == "__main__":
    WORLD_SIZE = torch.cuda.device_count()
    port = random.randint(10000, 20000)
    args = parse_args(sys.argv[1:])
    mp.spawn(main, args=(WORLD_SIZE, args, port), nprocs=WORLD_SIZE, join=True)
