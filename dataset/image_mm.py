import os
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
import random


class ImageFolder_MM(Dataset):
    def __init__(self, root=Path.home() / "database/LLVIP", split='train', size=None, channels=3,
                 modal_list=None) -> None:
        super().__init__()
        self.split = split
        self.size = size
        self.root = Path(root)
        self.channels = channels
        if modal_list is None:
            raise ValueError("modal_list must be provided")
        else:
            self.modal_list = modal_list
        self.file_dict = {}
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.gif', '.webp'}
        for m in self.modal_list:
            m_root = self.root / m / split
            self.file_dict[m] = sorted([
                x for x in m_root.iterdir()
                if x.is_file() and x.suffix.lower() in image_exts
            ])

    def __len__(self):
        # 取所有模态中最小的样本数，保证每个模态都有对应的图像
        return min(len(self.file_dict[m]) for m in self.modal_list)

    def train_transforms(self, images):
        height, width = images[0].shape[-2:]
        if any(img.shape[-2:] != (height, width) for img in images):
            raise ValueError("All modalities must have matching image dimensions")
        h, w = self.size
        # 高、宽分别补足到裁剪尺寸，所有模态共用相同的补零区域和裁剪坐标。
        pad_bottom = max(0, h - height)
        pad_right = max(0, w - width)
        if pad_bottom or pad_right:
            pad = (0, pad_right, 0, pad_bottom)
            images = [F.pad(img, pad, mode="constant", value=0) for img in images]

        top = random.randint(0, height + pad_bottom - h)
        left = random.randint(0, width + pad_right - w)
        return [img[:, top:top + h, left:left + w] for img in images]

    def __getitem__(self, index):
        input_list = []
        # 读取所有模态的图像
        for m in self.modal_list:
            out_dict = {}
            if self.channels == 3:
                img = Image.open(self.file_dict[m][index]).convert('RGB')
            else:
                img = Image.open(self.file_dict[m][index]).convert('L')
            img = transforms.ToTensor()(img)
            out_dict['modal'] = m
            out_dict['file'] = str(self.file_dict[m][index])
            out_dict['data'] = img
            input_list.append(out_dict)

        if self.split == 'train' and self.size is not None:
            crops = self.train_transforms([item['data'] for item in input_list])
            for item, crop in zip(input_list, crops):
                item['data'] = crop
        return input_list


if __name__ == "__main__":
    dataset = ImageFolder_MM(modal_list=['visible', 'infrared', 'mask'], size=(256, 256))
    x = dataset.__getitem__(0)
    print(x)
