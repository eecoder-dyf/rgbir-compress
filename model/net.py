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
    GDN层 和/或 第一个反卷积层前注入FiLM。
    """
    def __init__(self, sequential_module: nn.Sequential, condition_dim: int, film_after_last_conv: bool = False):
        super().__init__()
        self.sequential_module = sequential_module
        self.film_generators = nn.ModuleList()
        self.film_after_last_conv = film_after_last_conv

        # 1. 为每个GDN层创建FiLM生成器
        for layer in self.sequential_module:
            if isinstance(layer, GDN):
                num_features = layer.beta.size(0)
                self.film_generators.append(FiLMGenerator(condition_dim, num_features))

        # 2. (可选) 为第一个反卷积层前创建FiLM生成器
        if self.film_after_last_conv:
            for layer in self.sequential_module:
                if isinstance(layer, nn.ConvTranspose2d):
                    num_features = layer.in_channels
                    self.film_generators.append(FiLMGenerator(condition_dim, num_features))
                    break

    def forward(self, x, key):
        film_idx = 0
        for i, layer in enumerate(self.sequential_module):
            # (可选) 在第一个反卷积层前应用FiLM
            if self.film_after_last_conv and isinstance(layer, nn.ConvTranspose2d) and film_idx < len(self.film_generators):
                gamma, beta = self.film_generators[film_idx](key)
                x = x * gamma.unsqueeze(-1).unsqueeze(-1) + beta.unsqueeze(-1).unsqueeze(-1)
                film_idx += 1

            x = layer(x)

            # 在GDN层之后应用FiLM
            if isinstance(layer, GDN):
                if film_idx < len(self.film_generators):
                    gamma, beta = self.film_generators[film_idx](key)
                    x = x * gamma.unsqueeze(-1).unsqueeze(-1) + beta.unsqueeze(-1).unsqueeze(-1)
                    film_idx += 1
        return x


# --- MODIFIED: CryptoNet 主模型 ---
class CryptoNet(CompressionModel):
    def __init__(self, N, M, key_length=256, **kwargs):
        super().__init__(**kwargs)

        self.KL = key_length
        self.N = int(N)
        self.M = int(M)

        condition_dim = key_length // 8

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

        self.embed_x3_conv = nn.Sequential(
            conv(2 * N, N, kernel_size=3, stride=1),
            nn.LeakyReLU(inplace=True),
        )

        self.entropy_bottleneck = EntropyBottleneck(N)
        self.gaussian_conditional = GaussianConditional(None)

    
    def process_key(self, key_int: torch.Tensor) -> torch.Tensor:
        hashed_key_length = self.KL // 8
        batch_size = key_int.shape[0]
        processed_keys = []
        for i in range(batch_size):
            key_bytes = key_int[i].cpu().numpy().astype('uint8').tobytes()
            hasher = hashlib.blake2b(digest_size=hashed_key_length)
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

    def forward_decode(self, y_hat, key_cont, y3_gdn2_out):
        defused = self.g_s(y_hat)
        defused1, defused2 = self.defuse_conv(defused).chunk(2, 1)

        defused2 = self.embed_x3_conv(torch.cat([defused2, y3_gdn2_out], dim=1))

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

    def compress(self, x1, x2, key_cont):
        f1 = self.g_a_1(x1)
        f2 = self.g_a_2(x2, key_cont)
        
        f = torch.cat([f1, f2], dim=1)
        f = self.fuse_conv(f)

        y = self.g_a(f)
        z = self.h_a(torch.abs(y))

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        scales_hat = self.h_s(z_hat)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_strings = self.gaussian_conditional.compress(y, indexes)
        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}
    
    def decompress(self, strings, shape, key_cont, y3_gdn2_out):
        assert isinstance(strings, list) and len(strings) == 2
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        scales_hat = self.h_s(z_hat)
        indexes = self.gaussian_conditional.build_indexes(scales_hat)
        y_hat = self.gaussian_conditional.decompress(strings[0], indexes, z_hat.dtype)
        defused = self.g_s(y_hat)
        defused1, defused2 = self.defuse_conv(defused).chunk(2, 1)

        defused2 = self.embed_x3_conv(torch.cat([defused2, y3_gdn2_out], dim=1))

        x1_hat = self.g_s_1(defused1)
        x2_hat = self.g_s_2(defused2, key_cont)

        return {
            "x1_hat": x1_hat,
            "x2_hat": x2_hat,
        }

    
    @classmethod
    def from_pretrained(cls, pretrained_quality=3, key_length=256, **kwargs):
        """
        从预训练的 ScaleHyperprior 模型创建并初始化 CryptoNet
        """
        # 加载预训练的 ScaleHyperprior
        pretrained = bmshj2018_hyperprior(quality=pretrained_quality, pretrained=True)
        
        # 从预训练模型获取 N 和 M
        N = pretrained.N
        M = pretrained.M
        
        # 创建 CryptoNet 实例
        crypto_net = cls(N, M, key_length, **kwargs)
        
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
            self.g_a_2.sequential_module[0].load_state_dict(pretrained_g_a[0].state_dict())
            self.g_a_2.sequential_module[1].load_state_dict(pretrained_g_a[1].state_dict())
            self.g_a_2.sequential_module[2].load_state_dict(pretrained_g_a[2].state_dict())
            self.g_a_2.sequential_module[3].load_state_dict(pretrained_g_a[3].state_dict())
        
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
        self.g_s_2.sequential_module[0].load_state_dict(self.g_s_1[0].state_dict())
        self.g_s_2.sequential_module[1].load_state_dict(self.g_s_1[1].state_dict())
        self.g_s_2.sequential_module[2].load_state_dict(self.g_s_1[2].state_dict())
        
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
    def __init__(self, N=192, M=320, key_length=256, **kwargs):
        super().__init__(**kwargs)
        self.model_rgb = CryptoNet(N, M, key_length)
        self.model_ir = ScaleHyperprior(N, M)

    def _get_hs_second_gdn_module(self):
        """
        返回 model_ir.g_s 中的第二个 GDN 层（0-based索引的第2个）。
        """
        assert hasattr(self.model_ir, "g_s"), "model_ir 没有 g_s 模块"
        gdn_indices = [i for i, m in enumerate(self.model_ir.g_s) if isinstance(m, GDN)]
        if len(gdn_indices) < 2:
            raise RuntimeError("model_ir.g_s 中少于 2 个 GDN 层，无法获取第二个 GDN 的输出")
        return self.model_ir.g_s[gdn_indices[1]]

    def _forward_ir_with_gdn2(self, x):
        """
        前向时临时注册 hook，捕获 h_s 的第二个 GDN 输出。
        返回: (out_ir, hs_gdn2_out_tensor)
        """
        saved = {}

        def hook_fn(module, inp, out):
            # 不 detach，保留梯度，便于将来把该特征用于下游计算
            saved["gdn2_out"] = out

        gdn2 = self._get_hs_second_gdn_module()
        handle = gdn2.register_forward_hook(hook_fn)
        try:
            out_ir = self.model_ir(x)
        finally:
            handle.remove()

        return out_ir, saved.get("gdn2_out", None)

    def _decompress_ir_with_gdn2(self, strings, shape):
        """
        在 decompress 过程中临时注册 hook，捕获 self.model_ir 在运行
        `g_s(y_hat)` 时第二个 GDN 的输出。
        返回: (out_ir, hs_gdn2_out_tensor)
        """
        saved = {}

        def hook_fn(module, inp, out):
            saved["gdn2_out"] = out

        gdn2 = self._get_hs_second_gdn_module()
        handle = gdn2.register_forward_hook(hook_fn)
        try:
            out_ir = self.model_ir.decompress(strings, shape)
        finally:
            handle.remove()

        return out_ir, saved.get("gdn2_out", None)

    @classmethod
    def from_pretrained(cls, pretrained_quality=3, key_length=256, **kwargs):
        model_rgb = CryptoNet.from_pretrained(pretrained_quality, key_length, **kwargs)
        model_ir = bmshj2018_hyperprior(quality=pretrained_quality, pretrained=True)
        net = cls(model_rgb.N, model_rgb.M, **kwargs)
        print("model with N, M:", model_rgb.N, model_rgb.M)
        net.model_rgb = model_rgb
        net.model_ir = model_ir
        return net

    def forward_encode(self, x1, x2, mask, key_cont):
        x2_masked = x2 * mask
        x2_unmasked = x2 * (1 - mask)

        y1_hat, likelihoods1 = self.model_rgb.forward_encode(x1, x2_masked, key_cont)
        # out_ir = self.model_ir(x2_unmasked)
        out_ir, gdn2_out = self._forward_ir_with_gdn2(x2_unmasked)
        x2_hat_ir = out_ir["x_hat"]
        likelihoods = {"y1": likelihoods1["y"], "z1": likelihoods1["z"],
                       "y2": out_ir["likelihoods"]["y"], "z2": out_ir["likelihoods"]["z"]}

        return y1_hat, x2_hat_ir, gdn2_out, likelihoods

    def forward_decode(self, y1_hat, x2_hat_ir, key_cont, gdn2_out):
        x1_hat, x2_hat_rgb = self.model_rgb.forward_decode(y1_hat, key_cont, gdn2_out)
        x2_hat = x2_hat_rgb + x2_hat_ir

        return {
            "x1_hat": x1_hat,
            "x2_hat": x2_hat,
            "x2_hat_rgb": x2_hat_rgb,
            "x2_hat_ir": x2_hat_ir,
        }

    def forward(self, x1=None, x2=None, mask=None, key_cont=None, *, wrong_key=None, aux_only=False):
        # Keep the auxiliary backward pass inside DDP after the main optimizer step.
        if aux_only:
            return self.aux_loss()
        y1_hat, x2_hat_ir, gdn2_out, likelihoods = self.forward_encode(x1, x2, mask, key_cont)
        decode_out = self.forward_decode(y1_hat, x2_hat_ir, key_cont, gdn2_out)
        decode_out["likelihoods"] = likelihoods
        if wrong_key is not None:
            return decode_out, self.forward_decode(y1_hat, x2_hat_ir, wrong_key, gdn2_out)
        return decode_out

    def compress(self, x1, x2, mask, key_cont):
        x2_masked = x2 * mask
        x2_unmasked = x2 * (1 - mask)

        stream1 = self.model_rgb.compress(x1, x2_masked, key_cont)
        stream2 = self.model_ir.compress(x2_unmasked)

        return stream1, stream2
    
    def decompress(self, stream1, stream2, key_cont):
        out_ir, gdn2_out = self._decompress_ir_with_gdn2(stream2["strings"], stream2["shape"])
        x2_hat_ir = out_ir["x_hat"]

        our_rgb = self.model_rgb.decompress(stream1["strings"], stream1["shape"], key_cont=key_cont, y3_gdn2_out=gdn2_out)
        x2_hat = our_rgb["x2_hat"] + x2_hat_ir
        x1_hat = our_rgb["x1_hat"]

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