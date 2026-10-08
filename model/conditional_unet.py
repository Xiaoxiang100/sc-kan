"""Reusable conditional U-Net copied from the wavelet-injection baseline.

The topology and conditioning operators follow ``baseline/panmamba_wavelet_injection.py``.
The only intentional generalization is that one condition tensor is accepted by both the
encoder and decoder, so experiments can replace the wavelet condition with raw MS/PAN.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from .panmamba_cnn_f4_kancab import KANLinear


def _zero_kan_output(layer: KANLinear) -> None:
    """Make a KAN layer initially produce exactly zero."""
    nn.init.zeros_(layer.base_weight)
    nn.init.zeros_(layer.spline_weight)


class KANFiLMInjection(nn.Module):
    """Predict spatial FiLM scale/shift maps from the raw MS/PAN condition."""

    def __init__(
        self,
        feature_dim: int,
        cond_dim: int,
        hidden_dim: int,
        descriptor_dim: int = 8,
    ) -> None:
        super().__init__()
        self.x_conv = nn.Conv2d(feature_dim, hidden_dim, 1, bias=True)
        self.local_condition = nn.Sequential(
            nn.Conv2d(cond_dim, descriptor_dim, 3, padding=1, bias=False),
            nn.GroupNorm(1, descriptor_dim),
            nn.SiLU(),
        )
        self.kan1 = KANLinear(descriptor_dim, descriptor_dim)
        self.kan2 = KANLinear(descriptor_dim, hidden_dim * 2)
        _zero_kan_output(self.kan2)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        descriptor = torch.tanh(self.local_condition(cond)).permute(0, 2, 3, 1)
        parameters = self.kan2(self.kan1(descriptor)).permute(0, 3, 1, 2)
        scale, shift = parameters.chunk(2, dim=1)
        # Bound the modulation during early optimization while preserving signs.
        scale = 0.1 * torch.tanh(scale)
        shift = 0.1 * torch.tanh(shift)
        return self.x_conv(x) * (1.0 + scale) + shift


class KANChannelFFN(nn.Module):
    """Local spatial mixing followed by a token-wise Efficient-KAN channel FFN."""

    def __init__(self, channels: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.spatial = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=False
        )
        self.kan1 = KANLinear(channels, hidden_dim)
        self.kan2 = KANLinear(hidden_dim, channels)
        _zero_kan_output(self.kan2)

    def forward(self, x: Tensor) -> Tensor:
        tokens = torch.tanh(self.spatial(self.norm(x))).permute(0, 2, 3, 1)
        return self.kan2(self.kan1(tokens)).permute(0, 3, 1, 2)


class DropPath(nn.Module):
    """Per-sample stochastic depth equivalent to timm's DropPath."""

    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if self.probability == 0.0 or not self.training:
            return x
        keep_probability = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_probability)
        return x * mask / keep_probability


class Swish(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)


class Block(nn.Module):
    def __init__(self, dim: int, dim_out: int, groups: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim: int, dim_out: int, dropout: float = 0.0, norm_groups: int = 1) -> None:
        super().__init__()
        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.block2(self.block1(x)) + self.res_conv(x)


class SelfAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 8, norm_groups: int = 1) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(norm_groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        head_dim = channels // self.heads
        qkv = self.qkv(self.norm(x)).view(
            batch, self.heads, head_dim * 3, height, width
        )
        query, key, value = qkv.chunk(3, dim=2)
        attention = torch.einsum(
            "bnchw,bncyx->bnhwyx", query, key
        ).contiguous() / math.sqrt(channels)
        attention = attention.view(batch, self.heads, height, width, -1)
        attention = attention.softmax(dim=-1)
        attention = attention.view(batch, self.heads, height, width, height, width)
        result = torch.einsum("bnhwyx,bncyx->bnchw", attention, value).contiguous()
        return self.out(result.view(batch, channels, height, width)) + x


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class CondInjection(nn.Module):
    """Original encoder-side spatial affine conditioning."""

    def __init__(self, feature_dim: int, cond_dim: int, hidden_dim: int, groups: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cond_dim, hidden_dim * 4, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_dim * 4),
            nn.SiLU(),
            nn.Conv2d(hidden_dim * 4, hidden_dim * 2, 1, bias=True),
        )
        self.x_conv = nn.Conv2d(feature_dim, hidden_dim, 1, bias=True)
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.body(cond).chunk(2, dim=1)
        return self.x_conv(x) * (1.0 + scale) + shift


class FastAttnCondInjection(nn.Module):
    """Original decoder-side efficient cross-attention plus convolutional FFN."""

    def __init__(
        self,
        feature_dim: int,
        cond_dim: int,
        qkv_dim: int,
        dim_out: int,
        groups: int = 1,
        heads: int = 8,
        drop_path_probability: float = 0.2,
        ffn_kind: str = "conv",
    ) -> None:
        super().__init__()
        if feature_dim % heads:
            raise ValueError("feature_dim must be divisible by heads")
        self.prenorm_x = nn.GroupNorm(groups, feature_dim)
        self.q = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, 3, padding=1, bias=False, groups=feature_dim),
            nn.Conv2d(feature_dim, qkv_dim, 1, bias=True),
        )
        self.kv = nn.Sequential(
            nn.Conv2d(cond_dim, cond_dim, 3, padding=1, bias=False, groups=cond_dim),
            nn.Conv2d(cond_dim, qkv_dim * 2, 1, bias=True),
        )
        self.heads = heads
        self.scale = 1.0 / math.sqrt(qkv_dim // heads)
        self.attn_out = nn.Conv2d(qkv_dim, dim_out, 1, bias=True)
        self.attn_res = (
            nn.Conv2d(feature_dim, dim_out, 1, bias=True)
            if feature_dim != dim_out
            else nn.Identity()
        )
        if ffn_kind == "conv":
            self.ffn = nn.Sequential(
                nn.Conv2d(dim_out, dim_out * 2, 3, padding=1, bias=False),
                nn.SiLU(),
                nn.Conv2d(dim_out * 2, dim_out, 3, padding=1, bias=False),
                nn.Conv2d(dim_out, dim_out, 1, bias=True),
            )
        elif ffn_kind == "kan":
            self.ffn = KANChannelFFN(dim_out, hidden_dim=16)
        else:
            raise ValueError(f"unsupported FFN kind: {ffn_kind}")
        self.ffn_drop_path = DropPath(drop_path_probability)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        x = self.prenorm_x(x)
        query = self.q(x)
        key, value = self.kv(cond).chunk(2, dim=1)
        query = query.softmax(dim=-2)
        key = key.softmax(dim=-1)
        _, _, height, width = query.shape
        query, key, value = map(
            lambda item: rearrange(
                item, "b (h c) x y -> b h c (x y)", h=self.heads
            ),
            (query, key, value),
        )
        context = torch.einsum("b h d n,b h e n->b h d e", key, value)
        result = torch.einsum(
            "b h d e,b h d n->b h e n", context, query * self.scale
        )
        result = rearrange(
            result,
            "b h c (x y) -> b (h c) x y",
            x=height,
            y=width,
            h=self.heads,
        )
        attended = self.attn_out(result) + self.attn_res(x)
        return attended + self.ffn_drop_path(self.ffn(attended))


class LocalKANCompatibilityCondInjection(nn.Module):
    """Local cross-modal attention whose compatibility score is learned by KAN.

    For every U-Net query position, a shared KAN scores the nine condition
    candidates in a 3x3 neighbourhood from ``[q-k, q*k]``. Softmax remains a
    normalization step over candidates; KAN replaces the dot-product score.
    """

    def __init__(
        self,
        feature_dim: int,
        cond_dim: int,
        dim_out: int,
        relation_dim: int = 8,
        hidden_dim: int = 8,
        window_size: int = 3,
        drop_path_probability: float = 0.2,
        wavelet_descriptor: bool = False,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.wavelet_descriptor = wavelet_descriptor
        self.prenorm_x = nn.GroupNorm(1, feature_dim)
        self.query = nn.Sequential(
            nn.Conv2d(
                feature_dim,
                feature_dim,
                3,
                padding=1,
                groups=feature_dim,
                bias=False,
            ),
            nn.Conv2d(feature_dim, relation_dim, 1, bias=True),
        )
        self.key = nn.Sequential(
            nn.Conv2d(
                cond_dim, cond_dim, 3, padding=1, groups=cond_dim, bias=False
            ),
            nn.Conv2d(cond_dim, relation_dim, 1, bias=True),
        )
        self.value = nn.Conv2d(cond_dim, dim_out, 1, bias=True)
        # When enabled, append the signed H/V/D Haar relationships between
        # the MS query location and each PAN candidate: difference + product.
        score_dim = relation_dim * 2 + (6 if wavelet_descriptor else 0)
        self.score1 = KANLinear(score_dim, hidden_dim)
        self.score2 = KANLinear(hidden_dim, 1)
        self.attn_out = nn.Conv2d(dim_out, dim_out, 1, bias=True)
        self.attn_res = (
            nn.Conv2d(feature_dim, dim_out, 1, bias=True)
            if feature_dim != dim_out
            else nn.Identity()
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(dim_out, dim_out * 2, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(dim_out * 2, dim_out, 3, padding=1, bias=False),
            nn.Conv2d(dim_out, dim_out, 1, bias=True),
        )
        self.ffn_drop_path = DropPath(drop_path_probability)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        normalized = self.prenorm_x(x)
        query = torch.tanh(self.query(normalized)).flatten(2).transpose(1, 2)
        key = torch.tanh(self.key(cond))
        value = self.value(cond)
        padding = self.window_size // 2
        key_windows = F.unfold(
            key, kernel_size=self.window_size, padding=padding
        ).view(
            key.shape[0], key.shape[1], self.window_size**2, -1
        ).permute(0, 3, 2, 1)
        value_windows = F.unfold(
            value, kernel_size=self.window_size, padding=padding
        ).view(
            value.shape[0], value.shape[1], self.window_size**2, -1
        ).permute(0, 3, 2, 1)
        query = query.unsqueeze(2).expand_as(key_windows)
        relation = torch.cat((query - key_windows, query * key_windows), dim=-1)
        if self.wavelet_descriptor:
            if cond.shape[1] < 2:
                raise ValueError("wavelet compatibility requires MS channels plus PAN")
            ms_intensity = cond[:, :-1].mean(dim=1, keepdim=True)
            pan = cond[:, -1:]

            def haar_details(image: Tensor) -> Tensor:
                x00 = image[..., 0::2, 0::2]
                x01 = image[..., 0::2, 1::2]
                x10 = image[..., 1::2, 0::2]
                x11 = image[..., 1::2, 1::2]
                horizontal = (x00 + x01 - x10 - x11) * 0.5
                vertical = (x00 - x01 + x10 - x11) * 0.5
                diagonal = (x00 - x01 - x10 + x11) * 0.5
                details = torch.cat((horizontal, vertical, diagonal), dim=1)
                return F.interpolate(details, size=image.shape[-2:], mode="nearest")

            ms_wavelet = haar_details(ms_intensity).flatten(2).transpose(1, 2)
            pan_wavelet = haar_details(pan)
            pan_wavelet_windows = F.unfold(
                pan_wavelet, kernel_size=self.window_size, padding=padding
            ).view(
                pan.shape[0], 3, self.window_size**2, -1
            ).permute(0, 3, 2, 1)
            ms_wavelet = ms_wavelet.unsqueeze(2).expand_as(pan_wavelet_windows)
            frequency_relation = torch.cat(
                (ms_wavelet - pan_wavelet_windows, ms_wavelet * pan_wavelet_windows),
                dim=-1,
            )
            relation = torch.cat((relation, frequency_relation), dim=-1)
        scores = self.score2(self.score1(relation)).squeeze(-1)
        weights = scores.softmax(dim=-1).unsqueeze(-1)
        attended = (weights * value_windows).sum(dim=2)
        height, width = x.shape[-2:]
        attended = attended.transpose(1, 2).reshape(
            x.shape[0], value.shape[1], height, width
        )
        attended = self.attn_out(attended) + self.attn_res(normalized)
        return attended + self.ffn_drop_path(self.ffn(attended))


class ResnetBlockWithAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        *,
        cond_dim: int | None = None,
        norm_groups: int = 1,
        dropout: float = 0.2,
        with_attention: bool = False,
        encoder: bool = True,
        condition_variant: str = "baseline",
        enable_kan_variant: bool = False,
    ) -> None:
        super().__init__()
        plain_variants = {
            "plain",
            "plain_kan_film",
            "plain_kan_compatibility",
            "plain_kan_joint",
        }
        if condition_variant in plain_variants:
            self.with_condition = cond_dim is not None and enable_kan_variant and (
                (encoder and condition_variant in {"plain_kan_film", "plain_kan_joint"})
                or (
                    not encoder
                    and condition_variant
                    in {"plain_kan_compatibility", "plain_kan_joint"}
                )
            )
        else:
            self.with_condition = cond_dim is not None
        self.res_block = ResnetBlock(
            dim_out if self.with_condition else dim,
            dim_out,
            norm_groups=norm_groups,
            dropout=dropout,
        )
        self.attention = (
            SelfAttention(dim_out, heads=8, norm_groups=norm_groups)
            if with_attention
            else nn.Identity()
        )
        if self.with_condition:
            if encoder:
                self.condition = (
                    KANFiLMInjection(dim, cond_dim, hidden_dim=dim_out)
                    if condition_variant
                    in {
                        "kan_film",
                        "kan_film_compatibility",
                        "kan_film_wavelet_compatibility",
                        "plain_kan_film",
                        "plain_kan_joint",
                    }
                    and enable_kan_variant
                    else CondInjection(
                        dim, cond_dim, hidden_dim=dim_out, groups=norm_groups
                    )
                )
            elif condition_variant in {
                "kan_compatibility",
                "kan_film_compatibility",
                "kan_film_wavelet_compatibility",
                "plain_kan_compatibility",
                "plain_kan_joint",
            } and enable_kan_variant:
                self.condition = LocalKANCompatibilityCondInjection(
                    dim,
                    cond_dim,
                    dim_out=dim_out,
                    wavelet_descriptor=(
                        condition_variant == "kan_film_wavelet_compatibility"
                    ),
                )
            else:
                self.condition = FastAttnCondInjection(
                    dim,
                    cond_dim,
                    qkv_dim=dim,
                    dim_out=dim_out,
                    groups=norm_groups,
                    heads=8,
                    drop_path_probability=0.2,
                    ffn_kind=(
                        "kan"
                        if condition_variant == "kan_ffn" and enable_kan_variant
                        else "conv"
                    ),
                )

    def forward(self, x: Tensor, cond: Tensor | None = None) -> Tensor:
        if self.with_condition:
            if cond is None:
                raise ValueError("condition tensor is required")
            cond = F.interpolate(cond, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.condition(x, cond)
        return self.attention(self.res_block(x))


class ConditionalUNet(nn.Module):
    """Five-level U-Net from the wavelet baseline with a shared raw condition."""

    def __init__(
        self,
        base_channels: int = 32,
        cond_channels: int = 5,
        decoder_cond_channels: int | None = None,
        channel_multipliers: tuple[int, ...] = (1, 2, 2, 2, 4),
        residual_blocks: int | tuple[int, ...] = 4,
        input_resolution: int = 128,
        attention_resolutions: tuple[int, ...] = (8,),
        condition_variant: str = "baseline",
        kan_resolutions: tuple[int, ...] = (8,),
        downsample_steps: tuple[int, ...] | None = None,
        decoder_extra_residual_blocks: tuple[int, ...] | None = None,
        decoder_extra_condition_blocks: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        decoder_cond_channels = (
            cond_channels if decoder_cond_channels is None else decoder_cond_channels
        )
        valid_variants = {
            "baseline",
            "kan_film",
            "kan_compatibility",
            "kan_film_compatibility",
            "kan_film_wavelet_compatibility",
            "kan_ffn",
            "plain",
            "plain_kan_film",
            "plain_kan_compatibility",
            "plain_kan_joint",
        }
        if condition_variant not in valid_variants:
            raise ValueError(f"unsupported condition variant: {condition_variant}")
        if isinstance(residual_blocks, int):
            block_counts = (residual_blocks,) * len(channel_multipliers)
        else:
            block_counts = tuple(residual_blocks)
        if len(block_counts) != len(channel_multipliers) or min(block_counts) < 1:
            raise ValueError(
                "residual_blocks must be a positive int or one positive count per scale"
            )
        if decoder_extra_residual_blocks is None:
            decoder_extra_counts = (0,) * len(channel_multipliers)
        else:
            decoder_extra_counts = tuple(decoder_extra_residual_blocks)
        if (
            len(decoder_extra_counts) != len(channel_multipliers)
            or min(decoder_extra_counts) < 0
        ):
            raise ValueError(
                "decoder_extra_residual_blocks must contain one non-negative count per scale"
            )
        if decoder_extra_condition_blocks is None:
            decoder_extra_condition_counts = (0,) * len(channel_multipliers)
        else:
            decoder_extra_condition_counts = tuple(decoder_extra_condition_blocks)
        if (
            len(decoder_extra_condition_counts) != len(channel_multipliers)
            or min(decoder_extra_condition_counts) < 0
        ):
            raise ValueError(
                "decoder_extra_condition_blocks must contain one non-negative count per scale"
            )
        if downsample_steps is None:
            scale_steps = (1,) * (len(channel_multipliers) - 1)
        else:
            scale_steps = tuple(downsample_steps)
        if (
            len(scale_steps) != len(channel_multipliers) - 1
            or (scale_steps and min(scale_steps) < 1)
        ):
            raise ValueError("downsample_steps must contain one positive count per scale transition")
        previous_channels = base_channels
        feature_channels = [previous_channels]
        resolution = input_resolution
        down_layers: list[nn.Module] = [
            nn.Conv2d(base_channels, base_channels, 3, padding=1)
        ]
        for index, multiplier in enumerate(channel_multipliers):
            current_channels = base_channels * multiplier
            use_attention = resolution in attention_resolutions
            for _ in range(block_counts[index]):
                block = ResnetBlockWithAttention(
                    previous_channels,
                    current_channels,
                    cond_dim=cond_channels,
                    with_attention=use_attention,
                    encoder=True,
                    condition_variant=condition_variant,
                    enable_kan_variant=resolution in kan_resolutions,
                )
                block.kan_resolution = resolution
                down_layers.append(block)
                feature_channels.append(current_channels)
                previous_channels = current_channels
            if index != len(channel_multipliers) - 1:
                steps = scale_steps[index]
                down_layers.append(
                    Downsample(previous_channels)
                    if steps == 1
                    else nn.Sequential(*(Downsample(previous_channels) for _ in range(steps)))
                )
                feature_channels.append(previous_channels)
                resolution //= 2**steps
        self.downs = nn.ModuleList(down_layers)

        self.middle = nn.ModuleList(
            [
                ResnetBlockWithAttention(
                    previous_channels, previous_channels, with_attention=True
                ),
                ResnetBlockWithAttention(
                    previous_channels, previous_channels, with_attention=False
                ),
            ]
        )

        up_layers: list[nn.Module] = []
        for index in reversed(range(len(channel_multipliers))):
            current_channels = base_channels * channel_multipliers[index]
            use_attention = resolution in attention_resolutions
            for _ in range(block_counts[index] + 1):
                block = ResnetBlockWithAttention(
                    previous_channels + feature_channels.pop(),
                    current_channels,
                    cond_dim=decoder_cond_channels,
                    with_attention=use_attention,
                    encoder=False,
                    condition_variant=condition_variant,
                    enable_kan_variant=resolution in kan_resolutions,
                )
                block.kan_resolution = resolution
                block.consume_skip = True
                up_layers.append(block)
                previous_channels = current_channels
            # Complete decoder condition blocks, but without consuming another skip.
            # They retain the same condition/attention/KAN behavior as the stage's
            # original decoder blocks and isolate conditional modeling depth.
            for _ in range(decoder_extra_condition_counts[index]):
                block = ResnetBlockWithAttention(
                    previous_channels,
                    current_channels,
                    cond_dim=decoder_cond_channels,
                    with_attention=use_attention,
                    encoder=False,
                    condition_variant=condition_variant,
                    enable_kan_variant=resolution in kan_resolutions,
                )
                block.kan_resolution = resolution
                block.consume_skip = False
                up_layers.append(block)
                previous_channels = current_channels
            # Capacity-only decoder blocks: no additional condition/KAN module
            # and no extra skip consumption, so selective KAN ablations remain
            # identical while decoder reconstruction capacity changes.
            for _ in range(decoder_extra_counts[index]):
                up_layers.append(
                    ResnetBlock(
                        previous_channels,
                        current_channels,
                        norm_groups=1,
                    )
                )
                previous_channels = current_channels
            if index >= 1:
                steps = scale_steps[index - 1]
                up_layers.append(
                    Upsample(previous_channels)
                    if steps == 1
                    else nn.Sequential(*(Upsample(previous_channels) for _ in range(steps)))
                )
                resolution *= 2**steps
        if feature_channels:
            raise RuntimeError("U-Net skip-channel construction is inconsistent")
        self.ups = nn.ModuleList(up_layers)

    def condition_kan_layers(
        self, resolutions: tuple[int, ...] | None = None
    ) -> list[tuple[int, str, KANLinear]]:
        """Return only conditional KAN layers, grouped by their spatial scale.

        Feature-extraction KAN-CAB layers live outside this module and are
        therefore deliberately excluded.
        """
        selected = None if resolutions is None else {int(value) for value in resolutions}
        layers: list[tuple[int, str, KANLinear]] = []
        for stage_name, stage in (("encoder", self.downs), ("decoder", self.ups)):
            for block in stage:
                if not isinstance(block, ResnetBlockWithAttention):
                    continue
                resolution = int(block.kan_resolution)
                if selected is not None and resolution not in selected:
                    continue
                if not hasattr(block, "condition"):
                    continue
                for module in block.condition.modules():
                    if isinstance(module, KANLinear):
                        layers.append((resolution, stage_name, module))
        return layers

    def kan_smoothness_loss(
        self, resolutions: tuple[int, ...] | None = None
    ) -> Tensor:
        """Mean squared second difference of conditional spline coefficients."""
        layers = self.condition_kan_layers(resolutions)
        if not layers:
            return next(self.parameters()).new_zeros(())
        penalties = []
        for _, _, layer in layers:
            coefficients = layer.scaled_spline_weight
            second_difference = (
                coefficients[..., 2:]
                - 2.0 * coefficients[..., 1:-1]
                + coefficients[..., :-2]
            )
            penalties.append(second_difference.square().mean())
        return torch.stack(penalties).mean()

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        decoder_cond: Tensor | None = None,
    ) -> Tensor:
        decoder_cond = cond if decoder_cond is None else decoder_cond
        skips: list[Tensor] = []
        for layer in self.downs:
            x = layer(x, cond) if isinstance(layer, ResnetBlockWithAttention) else layer(x)
            skips.append(x)
        for layer in self.middle:
            x = layer(x)
        for layer in self.ups:
            if isinstance(layer, ResnetBlockWithAttention):
                if getattr(layer, "consume_skip", True):
                    x = torch.cat((x, skips.pop()), dim=1)
                x = layer(x, decoder_cond)
            else:
                x = layer(x)
        if skips:
            raise RuntimeError("U-Net did not consume every skip feature")
        return x
