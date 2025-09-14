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
from copy import deepcopy

# --- FiLM生成器模块 (保持不变) ---
class FiLMGenerator(nn.Module):
    def __init__(self, condition_dim, num_features):
        super().__init__()
        self.generator = nn.Sequential(
            nn.Linear(condition_dim, condition_dim),
            nn.ReLU(),
            nn.Linear(condition_dim, num_features * 2)
        )
        self.generator[-1].weight.data.zero_()
        with torch.no_grad():
            self.generator[-1].bias[:num_features].fill_(1.0)
            self.generator[-1].bias[num_features:].fill_(0.0)

    def forward(self, c):
        params = self.generator(c)
        gamma, beta = torch.chunk(params, 2, dim=1)
        return gamma, beta

# --- MODIFIED: FiLMSequential 包装器 (增强版) ---
class FiLMSequential(nn.Module):
    """
    一个增强的包装器，它会自动在 nn.Sequential 模块的
    GDN层 和/或 最后一个卷积/反卷积层 之后注入FiLM。
    """
    def __init__(self, sequential_module: nn.Sequential, condition_dim: int, film_after_last_conv: bool = False):
        super().__init__()
        self.sequential_module = sequential_module
        self.film_generators = nn.ModuleList()
        self.film_after_last_conv = film_after_last_conv
        
        # 1. 为每个GDN层创建FiLM生成器
        for layer in self.sequential_module:
            if isinstance(layer, GDN):
                num_features = num_features = layer.beta.size(0)
                self.film_generators.append(FiLMGenerator(condition_dim, num_features))
        
        # 2. (可选) 为最后一个卷积/反卷积层创建FiLM生成器
        if self.film_after_last_conv:
            last_conv_layer = None
            for layer in reversed(self.sequential_module):
                if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                    last_conv_layer = layer
                    break
            if last_conv_layer:
                num_features = last_conv_layer.out_channels
                self.film_generators.append(FiLMGenerator(condition_dim, num_features))

    def forward(self, x, key):
        film_idx = 0
        for i, layer in enumerate(self.sequential_module):
            x = layer(x)
            
            # 在GDN层之后应用FiLM
            if isinstance(layer, GDN):
                if film_idx < len(self.film_generators):
                    gamma, beta = self.film_generators[film_idx](key)
                    x = x * gamma.unsqueeze(-1).unsqueeze(-1) + beta.unsqueeze(-1).unsqueeze(-1)
                    film_idx += 1
            
            # (可选) 在最后一个卷积/反卷积层之后应用FiLM
            if self.film_after_last_conv and i == len(self.sequential_module) - 1:
                 if film_idx < len(self.film_generators):
                    gamma, beta = self.film_generators[film_idx](key)
                    x = x * gamma.unsqueeze(-1).unsqueeze(-1) + beta.unsqueeze(-1).unsqueeze(-1)
                    film_idx += 1
        return x


# --- MODIFIED: CryptoNet 主模型 ---
class CryptoNet(CompressionModel):
    def __init__(self, N, M, **kwargs):
        super().__init__(**kwargs)

        self.N = int(N)
        self.M = int(M)

        condition_dim = 32

        self.g_a_1 = nn.Sequential(
            conv(3, N),
            GDN(N),
            conv(N, N),
            GDN(N),
        )

        # g_a_2 有两个GDN，所以会被自动插入两个FiLM层
        g_a_2_sequential = nn.Sequential(
            conv(3, N),
            GDN(N),
            conv(N, N),
            GDN(N),
        )
        self.g_a_2 = FiLMSequential(g_a_2_sequential, condition_dim)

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
        g_s_2_sequential = nn.Sequential(
            deconv(N, N),
            GDN(N, inverse=True),
            deconv(N, 3),
        )
        self.g_s_2 = FiLMSequential(g_s_2_sequential, condition_dim, film_after_last_conv=True)

        self.defuse_conv = conv(N, 2 * N, kernel_size=1, stride=1)

        self.entropy_bottleneck = EntropyBottleneck(N)
        self.gaussian_conditional = GaussianConditional(None)

    
    def process_key(self, key_int: torch.Tensor) -> torch.Tensor:
        hashed_key_length = 32
        batch_size = key_int.shape[0]
        processed_keys = []
        for i in range(batch_size):
            key_bytes = key_int[i].cpu().numpy().astype('uint8').tobytes()
            hasher = hashlib.blake2s(digest_size=hashed_key_length)
            hasher.update(key_bytes)
            hashed_bytes = hasher.digest()
            hashed_key_int = torch.tensor(list(hashed_bytes), dtype=torch.long, device=key_int.device)
            processed_keys.append(hashed_key_int)
        
        hashed_keys_batch = torch.stack(processed_keys)
        # embedded_key = self.key_embedding(hashed_keys_batch)
        # return torch.sum(embedded_key, dim=1)
        embedded_key = hashed_keys_batch.float() / 255.0  # 归一化到 [0, 1]
        return embedded_key
    
    def forward_encode(self, x1, x2, key_cont):
        f1 = self.g_a_1(x1)
        f2 = self.g_a_2(x2, key_cont)
        
        f = torch.cat([f1, f2], dim=1)
        f = self.fuse_conv(f)

        y = self.g_a(f)
        z = self.h_a(torch.abs(y))

        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        scales_hat = self.h_s(z_hat)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales_hat)
        likelihoods = {"y": y_likelihoods, "z": z_likelihoods}

        return y_hat, likelihoods

    def forward_decode(self, y_hat, key_cont):
        defused = self.g_s(y_hat)
        defused1, defused2 = self.defuse_conv(defused).chunk(2, 1)

        x1_hat = self.g_s_1(defused1)
        x2_hat = self.g_s_2(defused2, key_cont)

        return x1_hat, x2_hat

    def forward(self, x1, x2, key_cont):
        f1 = self.g_a_1(x1)
        f2 = self.g_a_2(x2, key_cont)
        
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
        x2_hat = self.g_s_2(defused2, key_cont)

        return {
            "x1_hat": x1_hat,
            "x2_hat": x2_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }
    
class Net(CompressionModel):
    def __init__(self, N=192, M=320, **kwargs):
        super().__init__(**kwargs)
        self.model_rgb = CryptoNet(N, M)
        self.model_ir = ScaleHyperprior(N, M)

    def forward_encode(self, x1, x2, mask, key_cont):
        x2_masked = x2 * mask
        x2_unmasked = x2 * (1 - mask)

        y1_hat, likelihoods1 = self.model_rgb.forward_encode(x1, x2_masked, key_cont)
        out_ir = self.model_ir(x2_unmasked)
        x2_hat_ir = out_ir["x_hat"]
        likelihoods = {"y1": likelihoods1["y"], "z1": likelihoods1["z"],
                       "y2": out_ir["likelihoods"]["y"], "z2": out_ir["likelihoods"]["z"]}

        return y1_hat, x2_hat_ir, likelihoods
    
    def forward_decode(self, mask, y1_hat, x2_hat_ir, key_cont):
        x1_hat, x2_hat_rgb = self.model_rgb.forward_decode(y1_hat, key_cont)
        x2_hat = x2_hat_rgb * mask + x2_hat_ir * (1 - mask)

        return {
            "x1_hat": x1_hat,
            "x2_hat": x2_hat,
        }


if __name__ == "__main__":
    model = CryptoNet(192, 320)
    x = torch.randn(1, 3, 256, 256)
    y = torch.randn(1, 3, 256, 256)
    key = torch.randint(0, 256, (1, 16), dtype=torch.long)
    key_cont = model.process_key(key)
    print(key_cont.shape)

    out = model(x, y, key_cont)
    print(out['x1_hat'].shape, out['x2_hat'].shape)
    

