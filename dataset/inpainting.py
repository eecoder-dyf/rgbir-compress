import argparse
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm  # 引入tqdm来显示进度条

# 假设 simple_lama_inpainting 已经通过 pip install 安装
from simple_lama_inpainting import SimpleLama

def batch_inpaint_mixed_extensions(image_dir: str, mask_dir: str, output_dir: str):
    """
    使用 LaMa 模型批量修复一个文件夹中的所有图像。
    此版本专门处理原始图像为.jpg，而掩码为.png的情况。

    Args:
        image_dir (str): 包含原始图像 (.jpg) 的文件夹路径。
        mask_dir (str): 包含掩码图像 (.png) 的文件夹路径。
        output_dir (str): 用于保存修复后图像的文件夹路径。
    """
    # 1. 设置路径
    image_path = Path(image_dir)
    mask_path = Path(mask_dir)
    output_path = Path(output_dir)

    # 确保输出文件夹存在
    output_path.mkdir(parents=True, exist_ok=True)

    # 2. 初始化 LaMa 模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用的设备: {device}")
    model = SimpleLama(device)
    print("LaMa 模型已成功加载。")

    # 3. 查找所有 .jpg 格式的图片文件
    image_files = list(image_path.glob('*.jpg'))
    
    # 您也可以很容易地支持多种图片格式
    # image_extensions = ['.png', '.jpg', '.jpeg']
    # image_files = [p for p in image_path.iterdir() if p.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"错误: 在文件夹 '{image_dir}' 中没有找到任何 .jpg 图片文件。")
        return

    print(f"找到 {len(image_files)} 张图片，开始处理...")

    # 4. 遍历并处理每张图片
    for image_file in tqdm(image_files, desc="处理进度"):
        # ★★★ 核心修改部分 ★★★
        # 获取图片的文件名（不含扩展名），然后拼接上 .png 作为掩码文件名
        mask_filename = image_file.stem + '.png'
        mask_file = mask_path / mask_filename
        
        # 检查对应的掩码文件是否存在
        if not mask_file.exists():
            print(f"警告: 未找到图片 '{image_file.name}' 对应的掩码文件 '{mask_filename}'，已跳过。")
            continue

        try:
            # 读取图片和掩码
            image = Image.open(image_file).convert("RGB")
            mask = Image.open(mask_file).convert("L")

            # 执行修复
            result = model(image, mask)

            # 保存结果 (输出文件将与原图同名，但保存在输出目录中)
            output_file = output_path / (image_file.stem + '.png')
            result.save(output_file)

        except Exception as e:
            print(f"处理文件 '{image_file.name}' 时发生错误: {e}")

    print("\n所有图片处理完毕！")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="使用 LaMa 模型批量修复图像 (支持不同扩展名)。")
    parser.add_argument("--image_dir", type=str, help="包含原始图像 (.jpg) 的文件夹路径。")
    parser.add_argument("--mask_dir", type=str, help="包含掩码图像 (.png) 的文件夹路径。")
    parser.add_argument("--output_dir", type=str, help="用于保存修复后图像的文件夹路径。")

    args = parser.parse_args()
    
    batch_inpaint_mixed_extensions(args.image_dir, args.mask_dir, args.output_dir)