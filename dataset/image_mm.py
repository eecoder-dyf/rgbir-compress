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
                 modal_list=None, resize=False) -> None:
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

        self.resize = resize

    def __len__(self):
        # 取所有模态中最小的样本数，保证每个模态都有对应的图像
        return min(len(self.file_dict[m]) for m in self.modal_list)

    def train_transforms(self, input_list):
        # input_list: list of tensors, 每个模态一个
        H, W = self.size[0], self.size[1]
        # 取第一个模态的shape为基准
        base = input_list[0]
        if base.shape[1] >= H and base.shape[2] >= W:
            x = random.randint(0, base.shape[1] - H)
            y = random.randint(0, base.shape[2] - W)
            output_list = [img[:, x:x + H, y:y + W] for img in input_list]
        else:
            output_list = [F.pad(img, (0, W - img.shape[2], 0, H - img.shape[1]), mode='constant') for img in input_list]
        flip = (random.random() > 0.5)
        if flip:
            output_list = [transforms.functional.hflip(img) for img in output_list]
        return output_list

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

        # 数据增强/裁剪
        if self.size is not None and self.resize==False:
            if self.split == 'train':
                # 取出所有模态的data，做同步增强
                datas = [d['data'] for d in input_list]
                datas = self.train_transforms(datas)
                for i, d in enumerate(input_list):
                    d['data'] = datas[i]
            elif self.split == 'val':
                for d in input_list:
                    d['data'] = transforms.CenterCrop(self.size)(d['data'])
        elif self.size is not None and self.resize==True:
            for d in input_list:
                d['data'] = transforms.Resize(self.size, interpolation=transforms.InterpolationMode.NEAREST)(d['data'])
        return input_list


if __name__ == "__main__":
    dataset = ImageFolder_MM(modal_list=['visible', 'infrared', 'mask'], size=(256, 256))
    x = dataset.__getitem__(0)
    print(x)