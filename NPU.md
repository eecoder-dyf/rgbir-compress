# 昇腾 NPU 运行说明

`run_npu.py` 导入昇腾官方的 `torch_npu.contrib.transfer_to_npu`，在当前进程中把 CUDA 调用和 NCCL 通信自动映射到 NPU 和 HCCL。训练直接调用 `train_fsdp.main`，评估直接调用 `eval.main`。GPU 仍使用原入口。训练时的双密钥前向计算在 `model/net.py` 的 `Net.forward`，损失和优化器更新在 `utils/epoch.py` 的 `train_fsdp_epoch`。

在项目根目录执行。当前主机的 `cai128` 已有 PyTorch 2.7.1、torch_npu 2.7.1.post2、CompressAI 1.2.8。若新终端未加载 CANN，先执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`。

```bash
conda activate cai128
npu-smi info
export DATA=/实际路径/LLVIP
```

将示例中的卡号换成可用的物理卡号。入口只用 NPU，无需 `--cuda`。请确保 `visible`、`infrared`、`mask`、`infrared_fake` 四个目录下的文件按名称排序后一一对应。

训练时，四个模态共享同一组随机裁剪坐标，裁剪尺寸由 `--patch-size 高 宽` 指定。原图不足时只在右侧或底部补零。验证和测试保留原图尺寸，旧命令中的 `--test-patch-size` 会被忽略。所有阶段均不缩放图片。

## 单卡训练

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python run_npu.py train \
  --dataset "$DATA" --exp-name experiment_npu --save \
  -e 1 -b 1 -n 0 --patch-size 256 256 \
  --NM 128 192 --lambda 0.025 1.0 0.0
```

训练固定读取 `train` 和 `val`，请确保四个模态均包含这两个目录。训练尺寸用 64 的倍数，验证和评估的短边需大于 160 像素以计算 MS-SSIM。

## 单机双卡训练

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 run_npu.py train \
  --dataset "$DATA" --exp-name experiment_npu_q1 --save \
  -e 200 -b 4 -n 2 -lr 5e-5 --patch-size 512 640 \
  --NM 192 320 --lambda 0.0932 1.0 0.0 --pretrained --pretrained-quality 7 --patience 5
```

每卡一个进程，`-b` 为每卡批量。首次使用 `--pretrained` 可能需要联网下载 CompressAI 权重。Q2 对应 `--NM 128 192 --lambda 0.025 1.0 0.0 --pretrained-quality 5`。

训练先验证初始模型，启用 `--save` 时仅在验证损失改善后保存最佳权重和两个优化器的状态。相同实验目录和 λ 会自动加载已有最佳权重。可用 `--load-checkpoint` 指定文件，用 `--no-optim` 跳过优化器状态。续训时学习率按命令行重新设置，`-e` 表示追加轮数。请保持 `--NM` 和 `--key-length` 与权重一致。

## GPU 和 NPU 之间加载权重

训练和评估都可以用 `--load-checkpoint` 直接指定本项目原有的 CUDA 或昇腾 checkpoint，无需提前转换。根据当前机器选择入口，NVIDIA 使用 `train_fsdp.py` 或 `eval.py --cuda`，昇腾使用 `run_npu.py train` 或 `run_npu.py eval`。NVIDIA 环境无需安装 `torch_npu`。

新文件以 CPU 张量保存模型和优化器状态。续训时保持 `--ir-decoder-only` 设置一致即可恢复已有优化器。切换训练模式或加载仅含权重和轮次的文件时，训练会重新初始化优化器。显式指定的文件不存在时，训练和评估都会报错。

## 单卡评估

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python run_npu.py eval \
  --dataset "$DATA" --split test \
  --NM 128 192 --lambda 0.025 1.0 --metric ms_ssim \
  --load-checkpoint experiment_npu/lambda_0.025_1.0/checkpoint_best_loss.pth.tar \
  --entropy-estimation --visualize
```

图片和 CSV 默认写入权重同目录下的 `visualize/`。去掉最后两个选项即可实际编码和解码。

真实编解码和熵估计都会将错误密钥解码的 IR 与 `infrared_fake` 做全图比较。将示例中的 `--metric ms_ssim` 换成 `--metric dists`，即可查看以下指标。

| 终端输出 | `result.csv` 列 | 统计范围 |
| --- | --- | --- |
| `PSNR2_W` | `psnr2_wrong` | 掩码区域 PSNR |
| `PSNR2_W_FULL` | `psnr2_wrong_full` | 全图 PSNR |
| `dists2_W_FULL` | `iqa2_wrong_full` | 全图 DISTS，随 `--metric` 切换 |

全图指标在去除补边后按 8 位像素计算，包含背景。原有的双模态 IQA 均值仍只统计 RGB 和正确密钥 IR。使用 `--entropy-estimation --visualize` 时，CSV 同时记录逐图结果和均值。

### 减少评估图片占用的空间

GPU 和 NPU 评估都可以在 `--entropy-estimation --visualize` 后追加以下选项。默认仍为每个样本保存 7 张 PNG。

| 用途 | 追加参数 |
| --- | --- |
| 保留 7 张图，像素与原 PNG 一致 | `--image-format webp-lossless --logdir lossless` |
| 只保存 3 张无损主图 | `--main-only --image-format webp-lossless --logdir main_lossless` |
| 日常预览，有损压缩 | `--main-only --image-format webp --image-quality 90 --logdir preview` |

`--main-only` 只保留 `visible`、`infrared` 和 `infrared_wrong`。保存格式和数量不影响模型码率或 CSV 中的指标。需要从文件重新计算指标时，请选 PNG 或无损 WebP。

`--image-format` 也适用于 `--onebit` 输出。`--image-quality` 仅用于 `webp` 和 `jpeg`，范围为 1–100，默认 90。两种 WebP 都使用 `.webp` 后缀，建议分别指定不同的 `--logdir` 以免覆盖。
