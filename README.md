# The official repository of "Joint RGB and Near-infrared Image Compression via Common-Unique Feature Disentanglement"

## Environment

```
torch==2.4.1+cu124
compressai==1.2.8
tensorboard
simple-lama-inpainting
kornia
pyiqa
```

## Dataset

**Download:** [LLVIP Dataset](https://github.com/bupt-ai-cz/LLVIP) 

**Preprocessing**:

* Get mask from annotations:
  
  ```bash
  python mask.py
  ```

* Get fake infrared images for training:
  
  ```bash
  python inpainting.py --image_dir infrared/train --mask_dir mask/train --output_dir infrared_fake/train
  ```

Please arrange the dataset at the following structure:

```
LLVIP
├── infrared_fake
│   ├── test
│   └── train
├── infrared
│   ├── test
│   └── train
└── visible
│   ├── test
│   └── train
└── mask
    ├── test
    └── train
--
```

## Loading checkpoints

Use `--load-checkpoint` in training or evaluation with any CUDA or Ascend checkpoint produced by this project. No manual conversion or `torch_npu` installation is needed on NVIDIA GPUs. Match `--NM` and `--key-length` to the saved model. To resume with optimizer state, keep the same training mode and omit `--no-optim`. New checkpoints store the model and optimizer tensors on CPU. See [NPU.md](NPU.md) for Ascend commands.

## Training

Q=1

```bash
CUDA_VISIBLE_DEVICES=0,1 python -W ignore train_fsdp.py --cuda --save --num-workers 4 -e 200 --patch-size 512 640 --test-patch-size 512 640 -b 4 -lr 5e-5 --lambda 0.0932 1.0 0.0 --exp-name experiment --pretrained --pretrained-quality 7 --patience 5  --no-optim
```

Q=2

```bash
CUDA_VISIBLE_DEVICES=0,1 python -W ignore train_fsdp.py --cuda --save --num-workers 4 -e 200 --patch-size 512 640 --test-patch-size 512 640 -b 4 -lr 5e-5 --lambda 0.025 1.0 0.0 --exp-name experiment --pretrained --pretrained-quality 5 --patience 5  --no-optim
```

## Testing

Q=1

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py  --cuda --entropy-estimation --lambda 0.0932 1.0 --NM 192 320 --metric ms_ssim --test-patch-size 512 640 --split test --load-checkpoint experiment/lambda_0.0932_1.0/checkpoint_best_loss.pth.tar --visualize
```

Q=2 

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py  --cuda --entropy-estimation --lambda 0.025 1.0 --NM 128 192 --metric ms_ssim --test-patch-size 512 640 --split test --load-checkpoint experiment/lambda_0.025_1.0/checkpoint_best_loss.pth.tar --visualize
```

## Pretrained Weights:

Please download from [bhpan](https://bhpan.buaa.edu.cn/link/AAC37DA72213024BF28DD9F34B74992049)

Requesting for the bhpan key, please contact: yfdeng@buaa.edu.cn




























