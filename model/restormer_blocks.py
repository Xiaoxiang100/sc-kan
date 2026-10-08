"""Restormer building blocks, ported from the official implementation.

The tensor layout remains ``[B, C, H, W]`` throughout.  ``to_3d`` is used
only by LayerNorm, exactly as in the upstream Restormer code.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def to_3d(x: Tensor) -> Tensor:
    return x.flatten(2).transpose(1, 2)


def to_4d(x: Tensor, height: int, width: int) -> Tensor:
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[-1], height, width)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x: Tensor) -> Tensor:
        variance = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(variance + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(-1, keepdim=True)
        variance = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(variance + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim: int, layernorm_type: str = "WithBias") -> None:
        super().__init__()
        if layernorm_type == "BiasFree":
            self.body: nn.Module = BiasFree_LayerNorm(dim)
        elif layernorm_type == "WithBias":
            self.body = WithBias_LayerNorm(dim)
        else:
            raise ValueError(f"unsupported LayerNorm type: {layernorm_type}")

    def forward(self, x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), height, width)


class FeedForward(nn.Module):
    """Official GDFN: pointwise expansion, depthwise spatial mixing, gate."""

    def __init__(self, dim: int, ffn_expansion_factor: float, bias: bool = False) -> None:
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    """Official MDTA, with channel-channel rather than HW-by-HW attention."""

    def __init__(self, dim: int, num_heads: int, bias: bool = False) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by heads={num_heads}")
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        channels_per_head = channels // self.num_heads
        q = q.reshape(batch, self.num_heads, channels_per_head, height * width)
        k = k.reshape(batch, self.num_heads, channels_per_head, height * width)
        v = v.reshape(batch, self.num_heads, channels_per_head, height * width)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attention = (q @ k.transpose(-2, -1)) * self.temperature
        out = attention.softmax(dim=-1) @ v
        return self.project_out(out.reshape(batch, channels, height, width))


class TransformerBlock(nn.Module):
    """The unmodified Restormer MDTA + GDFN residual block."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layernorm_type: str = "WithBias",
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim, layernorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, layernorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, 3, 1, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class Downsample(nn.Module):
    """Official Conv + PixelUnshuffle downsampler: C -> 2C, H/W -> H/2/W/2."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, 1, 1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x)


class Upsample(nn.Module):
    """Official Conv + PixelShuffle upsampler: C -> C/2, H/W -> 2H/2W."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 3, 1, 1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x)


class RestormerFeatureExtractor(nn.Module):
    """Full official four-level U-shape, ending in a task-specific feature head."""

    def __init__(
        self,
        in_channels: int,
        dim: int = 48,
        num_blocks: tuple[int, int, int, int] = (4, 6, 6, 8),
        num_refinement_blocks: int = 4,
        heads: tuple[int, int, int, int] = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        out_features: int = 32,
    ) -> None:
        super().__init__()
        block = lambda channels, nheads, count: nn.Sequential(*[
            TransformerBlock(channels, nheads, ffn_expansion_factor, False, "WithBias")
            for _ in range(count)
        ])
        self.patch_embed = OverlapPatchEmbed(in_channels, dim, bias=False)
        self.encoder_level1 = block(dim, heads[0], num_blocks[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = block(dim * 2, heads[1], num_blocks[1])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = block(dim * 4, heads[2], num_blocks[2])
        self.down3_4 = Downsample(dim * 4)
        self.latent = block(dim * 8, heads[3], num_blocks[3])
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.decoder_level3 = block(dim * 4, heads[2], num_blocks[2])
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.decoder_level2 = block(dim * 2, heads[1], num_blocks[1])
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = block(dim * 2, heads[0], num_blocks[0])
        self.refinement = block(dim * 2, heads[0], num_refinement_blocks)
        self.feature_head = nn.Conv2d(dim * 2, out_features, 3, 1, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        level1 = self.encoder_level1(self.patch_embed(x))
        level2 = self.encoder_level2(self.down1_2(level1))
        level3 = self.encoder_level3(self.down2_3(level2))
        latent = self.latent(self.down3_4(level3))
        decode3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(latent), level3], dim=1)))
        decode2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(decode3), level2], dim=1)))
        decode1 = self.decoder_level1(torch.cat([self.up2_1(decode2), level1], dim=1))
        return self.feature_head(self.refinement(decode1))
