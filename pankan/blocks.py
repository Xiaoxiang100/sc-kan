"""Operators used by PanKAN. See THIRD_PARTY_NOTICES.md for provenance.

No alternative networks or ablation variants are included.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from einops import rearrange

class HinResBlock(nn.Module):

    def __init__(self, in_size: int, out_size: int, relu_slope: float=0.2, use_HIN: bool=True):
        super().__init__()
        self.identity = nn.Conv2d(in_size, out_size, 1, 1, 0)
        self.conv_1 = nn.Conv2d(in_size, out_size, 3, padding=1, bias=True)
        self.relu_1 = nn.LeakyReLU(relu_slope, inplace=False)
        self.conv_2 = nn.Conv2d(out_size, out_size, 3, padding=1, bias=True)
        self.relu_2 = nn.LeakyReLU(relu_slope, inplace=False)
        self.norm = nn.InstanceNorm2d(out_size // 2, affine=True)
        self.use_HIN = use_HIN

    def forward(self, x: Tensor) -> Tensor:
        residual = self.relu_1(self.conv_1(x))
        first, second = torch.chunk(residual, 2, dim=1)
        residual = torch.cat([self.norm(first), second], dim=1)
        residual = self.relu_2(self.conv_2(residual))
        return x + residual

class ConvFuse(nn.Module):

    def __init__(self, in_size: int, out_size: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, 3, padding=1)
        self.out = HinResBlock(out_size, out_size)

    def forward(self, ms: Tensor, pan: Tensor) -> Tensor:
        fused = self.conv1(torch.cat([ms, pan], dim=1))
        return fused + self.out(fused)

class KANLinear(nn.Module):
    """Efficient B-spline KAN layer used by the released HSR-KAN model."""

    def __init__(self, in_features: int, out_features: int, grid_size: int=5, spline_order: int=3, scale_noise: float=0.1, scale_base: float=1.0, scale_spline: float=1.0, enable_standalone_scale_spline: bool=True, grid_eps: float=0.02, grid_range: tuple[float, float]=(-1.0, 1.0)) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.scale_noise = float(scale_noise)
        self.scale_base = float(scale_base)
        self.scale_spline = float(scale_spline)
        self.enable_standalone_scale_spline = bool(enable_standalone_scale_spline)
        self.grid_eps = float(grid_eps)
        step = (grid_range[1] - grid_range[0]) / self.grid_size
        grid = (torch.arange(-self.spline_order, self.grid_size + self.spline_order + 1) * step + grid_range[0]).expand(self.in_features, -1).contiguous()
        self.register_buffer('grid', grid)
        self.base_weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.spline_weight = nn.Parameter(torch.empty(self.out_features, self.in_features, self.grid_size + self.spline_order))
        if self.enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(torch.empty(self.out_features, self.in_features))
        else:
            self.register_parameter('spline_scaler', None)
        self.base_activation = nn.SiLU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5) * self.scale_noise / self.grid_size
            coefficient = self.curve2coeff(self.grid.T[self.spline_order:-self.spline_order], noise)
            multiplier = 1.0 if self.enable_standalone_scale_spline else self.scale_spline
            self.spline_weight.copy_(multiplier * coefficient)
            if self.spline_scaler is not None:
                nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f'expected [N,{self.in_features}], got {tuple(x.shape)}')
        expanded = x.unsqueeze(-1)
        grid = self.grid
        bases = ((expanded >= grid[:, :-1]) & (expanded < grid[:, 1:])).to(x.dtype)
        for order in range(1, self.spline_order + 1):
            left = (expanded - grid[:, :-(order + 1)]) / (grid[:, order:-1] - grid[:, :-(order + 1)]) * bases[:, :, :-1]
            right = (grid[:, order + 1:] - expanded) / (grid[:, order + 1:] - grid[:, 1:-order]) * bases[:, :, 1:]
            bases = left + right
        return bases.contiguous()

    def curve2coeff(self, x: Tensor, y: Tensor) -> Tensor:
        basis = self.b_splines(x).transpose(0, 1)
        target = y.transpose(0, 1)
        solution = torch.linalg.lstsq(basis, target).solution
        return solution.permute(2, 0, 1).contiguous()

    @property
    def scaled_spline_weight(self) -> Tensor:
        if self.spline_scaler is None:
            return self.spline_weight
        return self.spline_weight * self.spline_scaler.unsqueeze(-1)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f'expected last dimension {self.in_features}, got {x.shape[-1]}')
        original_shape = x.shape
        flat = x.reshape(-1, self.in_features)
        base = F.linear(self.base_activation(flat), self.base_weight)
        spline = F.linear(self.b_splines(flat).reshape(flat.shape[0], -1), self.scaled_spline_weight.reshape(self.out_features, -1))
        return (base + spline).reshape(*original_shape[:-1], self.out_features)

    def regularization_terms(self) -> tuple[Tensor, Tensor]:
        """Efficient-KAN L1 surrogate and entropy regularization terms."""
        l1_fake = self.spline_weight.abs().mean(dim=-1)
        activation = l1_fake.sum()
        probability = l1_fake / activation.clamp_min(1e-12)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum()
        return (activation, entropy)

class KANChannelAttentionBlock(nn.Module):
    """Exact HSR-KAN CAB: x + x * KAN2(KAN1(GAP(x)))."""

    def __init__(self, dim: int, grid_size: int=5, spline_order: int=3) -> None:
        super().__init__()
        self.kan1 = KANLinear(dim, dim, grid_size, spline_order)
        self.kan2 = KANLinear(dim, dim, grid_size, spline_order)

    def forward(self, x: Tensor) -> Tensor:
        score = F.adaptive_avg_pool2d(x, 1).flatten(1)
        score = self.kan2(self.kan1(score)).unsqueeze(-1).unsqueeze(-1)
        return x + x * score

    def regularization_terms(self) -> tuple[Tensor, Tensor]:
        act1, ent1 = self.kan1.regularization_terms()
        act2, ent2 = self.kan2.regularization_terms()
        return (act1 + act2, ent1 + ent2)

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
        return x / torch.sqrt(variance + 1e-05) * self.weight

class WithBias_LayerNorm(nn.Module):

    def __init__(self, normalized_shape: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(-1, keepdim=True)
        variance = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(variance + 1e-05) * self.weight + self.bias

class LayerNorm(nn.Module):

    def __init__(self, dim: int, layernorm_type: str='WithBias') -> None:
        super().__init__()
        if layernorm_type == 'BiasFree':
            self.body: nn.Module = BiasFree_LayerNorm(dim)
        elif layernorm_type == 'WithBias':
            self.body = WithBias_LayerNorm(dim)
        else:
            raise ValueError(f'unsupported LayerNorm type: {layernorm_type}')

    def forward(self, x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), height, width)

class FeedForward(nn.Module):
    """Official GDFN: pointwise expansion, depthwise spatial mixing, gate."""

    def __init__(self, dim: int, ffn_expansion_factor: float, bias: bool=False) -> None:
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)

class GDFNFeatureBlock(nn.Module):
    """Official Restormer pre-norm GDFN residual block, without MDTA."""

    def __init__(self, channels: int, expansion_factor: float=2.66) -> None:
        super().__init__()
        self.norm = LayerNorm(channels, 'WithBias')
        self.gdfn = FeedForward(channels, expansion_factor, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.gdfn(self.norm(x))

class ChannelAttention(nn.Module):

    def __init__(self, channel, reduction):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True), nn.ReLU(inplace=True), nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True), nn.Sigmoid())
        self.process = nn.Sequential(nn.Conv2d(channel, channel, 3, stride=1, padding=1), nn.ReLU(), nn.Conv2d(channel, channel, 3, stride=1, padding=1))

    def forward(self, x):
        res = self.process(x)
        y = self.avg_pool(res)
        z = self.conv_du(y)
        return z * res + x

class Refine(nn.Module):

    def __init__(self, n_feat, out_channel):
        super(Refine, self).__init__()
        self.conv_in = nn.Conv2d(n_feat, n_feat, 3, stride=1, padding=1)
        self.process = nn.Sequential(ChannelAttention(n_feat, 4))
        self.conv_last = nn.Conv2d(in_channels=n_feat, out_channels=out_channel, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        out = self.conv_in(x)
        out = self.process(out)
        out = self.conv_last(out)
        return out

def _zero_kan_output(layer: KANLinear) -> None:
    """Make a KAN layer initially produce exactly zero."""
    nn.init.zeros_(layer.base_weight)
    nn.init.zeros_(layer.spline_weight)

class KANFiLMInjection(nn.Module):
    """Predict spatial FiLM scale/shift maps from the raw MS/PAN condition."""

    def __init__(self, feature_dim: int, cond_dim: int, hidden_dim: int, descriptor_dim: int=8) -> None:
        super().__init__()
        self.x_conv = nn.Conv2d(feature_dim, hidden_dim, 1, bias=True)
        self.local_condition = nn.Sequential(nn.Conv2d(cond_dim, descriptor_dim, 3, padding=1, bias=False), nn.GroupNorm(1, descriptor_dim), nn.SiLU())
        self.kan1 = KANLinear(descriptor_dim, descriptor_dim)
        self.kan2 = KANLinear(descriptor_dim, hidden_dim * 2)
        _zero_kan_output(self.kan2)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        descriptor = torch.tanh(self.local_condition(cond)).permute(0, 2, 3, 1)
        parameters = self.kan2(self.kan1(descriptor)).permute(0, 3, 1, 2)
        scale, shift = parameters.chunk(2, dim=1)
        scale = 0.1 * torch.tanh(scale)
        shift = 0.1 * torch.tanh(shift)
        return self.x_conv(x) * (1.0 + scale) + shift

class DropPath(nn.Module):
    """Per-sample stochastic depth equivalent to timm's DropPath."""

    def __init__(self, probability: float=0.0) -> None:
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

    def __init__(self, dim: int, dim_out: int, groups: int=1, dropout: float=0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.GroupNorm(groups, dim), Swish(), nn.Dropout(dropout) if dropout else nn.Identity(), nn.Conv2d(dim, dim_out, 3, padding=1))

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)

class ResnetBlock(nn.Module):

    def __init__(self, dim: int, dim_out: int, dropout: float=0.0, norm_groups: int=1) -> None:
        super().__init__()
        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.block2(self.block1(x)) + self.res_conv(x)

class SelfAttention(nn.Module):

    def __init__(self, channels: int, heads: int=8, norm_groups: int=1) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(norm_groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        head_dim = channels // self.heads
        qkv = self.qkv(self.norm(x)).view(batch, self.heads, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)
        attention = torch.einsum('bnchw,bncyx->bnhwyx', query, key).contiguous() / math.sqrt(channels)
        attention = attention.view(batch, self.heads, height, width, -1)
        attention = attention.softmax(dim=-1)
        attention = attention.view(batch, self.heads, height, width, height, width)
        result = torch.einsum('bnhwyx,bncyx->bnchw', attention, value).contiguous()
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
        return self.conv(F.interpolate(x, scale_factor=2, mode='nearest'))

class CondInjection(nn.Module):
    """Original encoder-side spatial affine conditioning."""

    def __init__(self, feature_dim: int, cond_dim: int, hidden_dim: int, groups: int=1) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cond_dim, hidden_dim * 4, 3, padding=1, bias=False), nn.GroupNorm(groups, hidden_dim * 4), nn.SiLU(), nn.Conv2d(hidden_dim * 4, hidden_dim * 2, 1, bias=True))
        self.x_conv = nn.Conv2d(feature_dim, hidden_dim, 1, bias=True)
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.body(cond).chunk(2, dim=1)
        return self.x_conv(x) * (1.0 + scale) + shift

class FastAttnCondInjection(nn.Module):
    """Original decoder-side efficient cross-attention plus convolutional FFN."""

    def __init__(self, feature_dim: int, cond_dim: int, qkv_dim: int, dim_out: int, groups: int=1, heads: int=8, drop_path_probability: float=0.2) -> None:
        super().__init__()
        if feature_dim % heads:
            raise ValueError('feature_dim must be divisible by heads')
        self.prenorm_x = nn.GroupNorm(groups, feature_dim)
        self.q = nn.Sequential(nn.Conv2d(feature_dim, feature_dim, 3, padding=1, bias=False, groups=feature_dim), nn.Conv2d(feature_dim, qkv_dim, 1, bias=True))
        self.kv = nn.Sequential(nn.Conv2d(cond_dim, cond_dim, 3, padding=1, bias=False, groups=cond_dim), nn.Conv2d(cond_dim, qkv_dim * 2, 1, bias=True))
        self.heads = heads
        self.scale = 1.0 / math.sqrt(qkv_dim // heads)
        self.attn_out = nn.Conv2d(qkv_dim, dim_out, 1, bias=True)
        self.attn_res = nn.Conv2d(feature_dim, dim_out, 1, bias=True) if feature_dim != dim_out else nn.Identity()
        self.ffn = nn.Sequential(nn.Conv2d(dim_out, dim_out * 2, 3, padding=1, bias=False), nn.SiLU(), nn.Conv2d(dim_out * 2, dim_out, 3, padding=1, bias=False), nn.Conv2d(dim_out, dim_out, 1, bias=True))
        self.ffn_drop_path = DropPath(drop_path_probability)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        x = self.prenorm_x(x)
        query = self.q(x)
        key, value = self.kv(cond).chunk(2, dim=1)
        query = query.softmax(dim=-2)
        key = key.softmax(dim=-1)
        _, _, height, width = query.shape
        query, key, value = map(lambda item: rearrange(item, 'b (h c) x y -> b h c (x y)', h=self.heads), (query, key, value))
        context = torch.einsum('b h d n,b h e n->b h d e', key, value)
        result = torch.einsum('b h d e,b h d n->b h e n', context, query * self.scale)
        result = rearrange(result, 'b h c (x y) -> b (h c) x y', x=height, y=width, h=self.heads)
        attended = self.attn_out(result) + self.attn_res(x)
        return attended + self.ffn_drop_path(self.ffn(attended))

class LocalKANCompatibilityCondInjection(nn.Module):
    """Local cross-modal attention whose compatibility score is learned by KAN.

    For every U-Net query position, a shared KAN scores the nine condition
    candidates in a 3x3 neighbourhood from ``[q-k, q*k]``. Softmax remains a
    normalization step over candidates; KAN replaces the dot-product score.
    """

    def __init__(self, feature_dim: int, cond_dim: int, dim_out: int, relation_dim: int=8, hidden_dim: int=8, window_size: int=3, drop_path_probability: float=0.2) -> None:
        super().__init__()
        self.window_size = window_size
        self.prenorm_x = nn.GroupNorm(1, feature_dim)
        self.query = nn.Sequential(nn.Conv2d(feature_dim, feature_dim, 3, padding=1, groups=feature_dim, bias=False), nn.Conv2d(feature_dim, relation_dim, 1, bias=True))
        self.key = nn.Sequential(nn.Conv2d(cond_dim, cond_dim, 3, padding=1, groups=cond_dim, bias=False), nn.Conv2d(cond_dim, relation_dim, 1, bias=True))
        self.value = nn.Conv2d(cond_dim, dim_out, 1, bias=True)
        score_dim = relation_dim * 2
        self.score1 = KANLinear(score_dim, hidden_dim)
        self.score2 = KANLinear(hidden_dim, 1)
        self.attn_out = nn.Conv2d(dim_out, dim_out, 1, bias=True)
        self.attn_res = nn.Conv2d(feature_dim, dim_out, 1, bias=True) if feature_dim != dim_out else nn.Identity()
        self.ffn = nn.Sequential(nn.Conv2d(dim_out, dim_out * 2, 3, padding=1, bias=False), nn.SiLU(), nn.Conv2d(dim_out * 2, dim_out, 3, padding=1, bias=False), nn.Conv2d(dim_out, dim_out, 1, bias=True))
        self.ffn_drop_path = DropPath(drop_path_probability)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        normalized = self.prenorm_x(x)
        query = torch.tanh(self.query(normalized)).flatten(2).transpose(1, 2)
        key = torch.tanh(self.key(cond))
        value = self.value(cond)
        padding = self.window_size // 2
        key_windows = F.unfold(key, kernel_size=self.window_size, padding=padding).view(key.shape[0], key.shape[1], self.window_size ** 2, -1).permute(0, 3, 2, 1)
        value_windows = F.unfold(value, kernel_size=self.window_size, padding=padding).view(value.shape[0], value.shape[1], self.window_size ** 2, -1).permute(0, 3, 2, 1)
        query = query.unsqueeze(2).expand_as(key_windows)
        relation = torch.cat((query - key_windows, query * key_windows), dim=-1)
        scores = self.score2(self.score1(relation)).squeeze(-1)
        weights = scores.softmax(dim=-1).unsqueeze(-1)
        attended = (weights * value_windows).sum(dim=2)
        height, width = x.shape[-2:]
        attended = attended.transpose(1, 2).reshape(x.shape[0], value.shape[1], height, width)
        attended = self.attn_out(attended) + self.attn_res(normalized)
        return attended + self.ffn_drop_path(self.ffn(attended))
