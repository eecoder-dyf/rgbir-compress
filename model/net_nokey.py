import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import hashlib

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.layers import GDN, MaskedConv2d
from compressai.registry import register_model
from compressai.models.utils import conv, deconv
from compressai.models.base import (
    CompressionModel,
)
from compressai.models.google import ScaleHyperprior
from compressai.zoo import bmshj2018_hyperprior
from compressai.models.utils import remap_old_keys, update_registered_buffers
from copy import deepcopy

class CryptoNet(CompressionModel):
    def __init__(self, N, M, **kwargs):
        super().__init__(**kwargs)

        self.N = int(N)
        self.M = int(M)

        self.g_a_1 = nn.Sequential(
            conv(3, N),
            GDN(N),
            conv(N, N),
            GDN(N),
        )

        # g_a_2 有两个GDN，所以会被自动插入两个FiLM层
        self.g_a_2  = nn.Sequential(
            conv(3, N),
            GDN(N),
            conv(N, N),
            GDN(N),
        )

        self.fuse_conv = conv(2 * N, N, kernel_size=1, stride=1)

        self.g_a = nn.Sequential(
            conv(N, N),
            GDN(N),
            conv(N, M),
        )

        self.h_a = nn.Sequential(
            conv(M, N, stride=1, kernel_size=3),
            nn.LeakyReLU(inplace=True),
            conv(N, N),
            nn.LeakyReLU(inplace=True),
            conv(N, N),
        )

        self.h_s = nn.Sequential(
            deconv(N, N),
            nn.ReLU(inplace=True),
            deconv(N, N),
            nn.ReLU(inplace=True),
            conv(N, M, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
        )

        self.g_s = nn.Sequential(
            deconv(M, N),
            GDN(N, inverse=True),
            deconv(N, N),
            GDN(N, inverse=True),
        )

        self.g_s_1 = nn.Sequential(
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, 3),
        )
        
        # --- MODIFIED: g_s_2 现在也会被插入两个FiLM层 ---
        # 它有一个GDN (自动处理) + 最后一个deconv层 (通过新参数film_after_last_conv=True手动开启)
        self.g_s_2 = nn.Sequential(
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, 3),
        )

        self.defuse_conv = conv(N, 2 * N, kernel_size=1, stride=1)

        self.entropy_bottleneck = EntropyBottleneck(N)
        self.gaussian_conditional = GaussianConditional(None)

    
    def forward_encode(self, x1, x2):
        f1 = self.g_a_1(x1)
        f2 = self.g_a_2(x2)
        
        f = torch.cat([f1, f2], dim=1)
        f = self.fuse_conv(f)

        y = self.g_a(f)
        z = self.h_a(torch.abs(y))

        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        scales_hat = self.h_s(z_hat)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales_hat)
        likelihoods = {"y": y_likelihoods, "z": z_likelihoods}

        return y_hat, likelihoods

    def forward_decode(self, y_hat):
        defused = self.g_s(y_hat)
        defused1, defused2 = self.defuse_conv(defused).chunk(2, 1)

        x1_hat = self.g_s_1(defused1)
        x2_hat = self.g_s_2(defused2)

        return x1_hat, x2_hat

    def forward(self, x1, x2):
        f1 = self.g_a_1(x1)
        f2 = self.g_a_2(x2)
        
        f = torch.cat([f1, f2], dim=1)
        f = self.fuse_conv(f)

        y = self.g_a(f)
        z = self.h_a(torch.abs(y))

        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        scales_hat = self.h_s(z_hat)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales_hat)
        
        defused = self.g_s(y_hat)
        defused1, defused2 = self.defuse_conv(defused).chunk(2, 1)

        x1_hat = self.g_s_1(defused1)
        x2_hat = self.g_s_2(defused2)

        return {
            "x1_hat": x1_hat,
            "x2_hat": x2_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }
    
    @classmethod
    def from_pretrained(cls, pretrained_quality=3, **kwargs):
        """
        从预训练的 ScaleHyperprior 模型创建并初始化 CryptoNet
        """
        # 加载预训练的 ScaleHyperprior
        pretrained = bmshj2018_hyperprior(quality=pretrained_quality, pretrained=True)
        
        # 从预训练模型获取 N 和 M
        N = pretrained.N
        M = pretrained.M
        
        # 创建 CryptoNet 实例
        crypto_net = cls(N, M, **kwargs)
        
        # 用预训练权重初始化
        crypto_net.init_from_scalehyperprior(pretrained)
        
        return crypto_net
    
    def init_from_scalehyperprior(self, pretrained_model):
        """
        用预训练的 ScaleHyperprior 模型初始化当前 CryptoNet 实例
        """
        # 1. 初始化 g_a_1 和 g_a_2 (从原 g_a 拷贝相同的权重)
        pretrained_g_a = pretrained_model.g_a
        
        if len(pretrained_g_a) >= 4:  # 确保有足够的层
            # 复制前两个卷积+GDN层到 g_a_1
            self.g_a_1[0].load_state_dict(pretrained_g_a[0].state_dict())  # conv
            self.g_a_1[1].load_state_dict(pretrained_g_a[1].state_dict())  # GDN
            self.g_a_1[2].load_state_dict(pretrained_g_a[2].state_dict())  # conv
            self.g_a_1[3].load_state_dict(pretrained_g_a[3].state_dict())  # GDN
            
            # 复制相同权重到 g_a_2 的底层模块
            self.g_a_2[0].load_state_dict(pretrained_g_a[0].state_dict())
            self.g_a_2[1].load_state_dict(pretrained_g_a[1].state_dict())
            self.g_a_2[2].load_state_dict(pretrained_g_a[2].state_dict())
            self.g_a_2[3].load_state_dict(pretrained_g_a[3].state_dict())

        # 2. 初始化 g_a (剩余层)
        if len(pretrained_g_a) > 4:
            for i, layer in enumerate(self.g_a):
                if i + 4 < len(pretrained_g_a):
                    layer.load_state_dict(pretrained_g_a[i + 4].state_dict())
        
        # 3. 初始化 g_s、g_s_1、g_s_2 (从原 g_s 拆分)
        pretrained_g_s = pretrained_model.g_s
        
        # g_s (前面部分)
        if len(pretrained_g_s) >= 4:
            self.g_s[0].load_state_dict(pretrained_g_s[0].state_dict())  # deconv
            self.g_s[1].load_state_dict(pretrained_g_s[1].state_dict())  # GDN
            self.g_s[2].load_state_dict(pretrained_g_s[2].state_dict())  # deconv
            self.g_s[3].load_state_dict(pretrained_g_s[3].state_dict())  # GDN
        
        # g_s_1 (后面部分)
        if len(pretrained_g_s) > 4:
            for i, layer in enumerate(self.g_s_1):
                if i + 4 < len(pretrained_g_s):
                    layer.load_state_dict(pretrained_g_s[i + 4].state_dict())
        
        # g_s_2 (复制 g_s_1 的权重作为初始化)
        if len(pretrained_g_s) > 4:
            for i, layer in enumerate(self.g_s_2):
                if i + 4 < len(pretrained_g_s):
                    layer.load_state_dict(pretrained_g_s[i + 4].state_dict())

        # 4. 初始化其他共享的模块
        self.h_a.load_state_dict(pretrained_model.h_a.state_dict())
        self.h_s.load_state_dict(pretrained_model.h_s.state_dict())
        
        # 5. 使用基类的 load_state_dict 处理 EntropyBottleneck 和 GaussianConditional
        # 构造只包含这两个模块的 state_dict
        entropy_state_dict = {}
        gaussian_state_dict = {}
        
        pretrained_state = pretrained_model.state_dict()
        for key, value in pretrained_state.items():
            if key.startswith('entropy_bottleneck.'):
                entropy_state_dict[key] = value
            elif key.startswith('gaussian_conditional.'):
                gaussian_state_dict[key] = value
        
        # 使用基类的 load_state_dict 方法加载
        self.load_state_dict(entropy_state_dict, strict=False)
        self.load_state_dict(gaussian_state_dict, strict=False)
        
        print("CryptoNet initialized from ScaleHyperprior pretrained weights")

class Net(CompressionModel):
    def __init__(self, N=192, M=320, **kwargs):
        super().__init__(**kwargs)
        self.model_rgb = CryptoNet(N, M)
        self.model_ir = ScaleHyperprior(N, M)

    @classmethod
    def from_pretrained(cls, pretrained_quality=3, **kwargs):
        model_rgb = CryptoNet.from_pretrained(pretrained_quality, **kwargs)
        model_ir = bmshj2018_hyperprior(quality=pretrained_quality, pretrained=True)
        net = cls(model_rgb.N, model_rgb.M, **kwargs)
        print("model with N, M:", model_rgb.N, model_rgb.M)
        net.model_rgb = model_rgb
        net.model_ir = model_ir
        return net

    def forward_encode(self, x1, x2, mask):
        x2_masked = x2 * mask
        x2_unmasked = x2 * (1 - mask)

        y1_hat, likelihoods1 = self.model_rgb.forward_encode(x1, x2_masked)
        out_ir = self.model_ir(x2_unmasked)
        x2_hat_ir = out_ir["x_hat"]
        likelihoods = {"y1": likelihoods1["y"], "z1": likelihoods1["z"],
                       "y2": out_ir["likelihoods"]["y"], "z2": out_ir["likelihoods"]["z"]}

        return y1_hat, x2_hat_ir, likelihoods
    
    def forward_decode(self, y1_hat, x2_hat_ir):
        x1_hat, x2_hat_rgb = self.model_rgb.forward_decode(y1_hat)
        x2_hat = x2_hat_rgb + x2_hat_ir

        return {
            "x1_hat": x1_hat,
            "x2_hat": x2_hat,
            "x2_hat_rgb": x2_hat_rgb,
            "x2_hat_ir": x2_hat_ir,
        }


if __name__ == "__main__":
    model = CryptoNet(192, 320)
    x = torch.randn(1, 3, 256, 256)
    y = torch.randn(1, 3, 256, 256)

    out = model(x, y)
    print(out['x1_hat'].shape, out['x2_hat'].shape)