"""CNN ABL9 with exact HSR-KAN channel attention after every ConvFuse."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .panmamba_cnn_abl9 import ConvFuse, HinResBlock
from .refine import Refine


class KANLinear(nn.Module):
    """Efficient B-spline KAN layer used by the released HSR-KAN model."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        enable_standalone_scale_spline: bool = True,
        grid_eps: float = 0.02,
        grid_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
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
        grid = (
            torch.arange(-self.spline_order, self.grid_size + self.spline_order + 1)
            * step
            + grid_range[0]
        ).expand(self.in_features, -1).contiguous()
        self.register_buffer("grid", grid)
        self.base_weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(
                self.out_features,
                self.in_features,
                self.grid_size + self.spline_order,
            )
        )
        if self.enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(
                torch.empty(self.out_features, self.in_features)
            )
        else:
            self.register_parameter("spline_scaler", None)
        self.base_activation = nn.SiLU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(
            self.base_weight,
            a=math.sqrt(5) * self.scale_base,
        )
        with torch.no_grad():
            noise = (
                torch.rand(
                    self.grid_size + 1,
                    self.in_features,
                    self.out_features,
                )
                - 0.5
            ) * self.scale_noise / self.grid_size
            coefficient = self.curve2coeff(
                self.grid.T[self.spline_order : -self.spline_order],
                noise,
            )
            multiplier = (
                1.0 if self.enable_standalone_scale_spline else self.scale_spline
            )
            self.spline_weight.copy_(multiplier * coefficient)
            if self.spline_scaler is not None:
                nn.init.kaiming_uniform_(
                    self.spline_scaler,
                    a=math.sqrt(5) * self.scale_spline,
                )

    def b_splines(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f"expected [N,{self.in_features}], got {tuple(x.shape)}"
            )
        expanded = x.unsqueeze(-1)
        grid = self.grid
        bases = ((expanded >= grid[:, :-1]) & (expanded < grid[:, 1:])).to(x.dtype)
        for order in range(1, self.spline_order + 1):
            left = (
                (expanded - grid[:, : -(order + 1)])
                / (grid[:, order:-1] - grid[:, : -(order + 1)])
                * bases[:, :, :-1]
            )
            right = (
                (grid[:, order + 1 :] - expanded)
                / (grid[:, order + 1 :] - grid[:, 1:-order])
                * bases[:, :, 1:]
            )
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
            raise ValueError(
                f"expected last dimension {self.in_features}, got {x.shape[-1]}"
            )
        original_shape = x.shape
        flat = x.reshape(-1, self.in_features)
        base = F.linear(self.base_activation(flat), self.base_weight)
        spline = F.linear(
            self.b_splines(flat).reshape(flat.shape[0], -1),
            self.scaled_spline_weight.reshape(self.out_features, -1),
        )
        return (base + spline).reshape(*original_shape[:-1], self.out_features)

    def regularization_terms(self) -> tuple[Tensor, Tensor]:
        """Efficient-KAN L1 surrogate and entropy regularization terms."""
        l1_fake = self.spline_weight.abs().mean(dim=-1)
        activation = l1_fake.sum()
        probability = l1_fake / activation.clamp_min(1.0e-12)
        entropy = -(probability * probability.clamp_min(1.0e-12).log()).sum()
        return activation, entropy

class KANChannelAttentionBlock(nn.Module):
    """Exact HSR-KAN CAB: x + x * KAN2(KAN1(GAP(x)))."""

    def __init__(self, dim: int, grid_size: int = 5, spline_order: int = 3) -> None:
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
        return act1 + act2, ent1 + ent2

class HINKANFuse(nn.Module):
    """F4: complete original ConvFuse followed by exact KAN-CAB."""

    def __init__(self, channels: int, grid_size: int = 5, spline_order: int = 3) -> None:
        super().__init__()
        self.original = ConvFuse(channels * 2, channels)
        self.cab = KANChannelAttentionBlock(channels, grid_size, spline_order)

    def forward(self, ms: Tensor, pan: Tensor) -> Tensor:
        return self.cab(self.original(ms, pan))

    def regularization_terms(self) -> tuple[Tensor, Tensor]:
        return self.cab.regularization_terms()

class Net(nn.Module):
    """Original CNN ABL9 with only its five fusion stages changed to F4."""

    def __init__(self, num_channels=None, base_filter=None, args=None):
        super().__init__()
        del num_channels, base_filter, args
        channels = 32
        self.pan_encoder = nn.Sequential(
            nn.Conv2d(1, channels, 3, 1, 1),
            *(HinResBlock(channels, channels) for _ in range(3)),
        )
        self.ms_encoder = nn.Sequential(
            nn.Conv2d(4, channels, 3, 1, 1),
            *(HinResBlock(channels, channels) for _ in range(3)),
        )
        self.deep_fusion = nn.ModuleList(HINKANFuse(channels) for _ in range(5))
        self.pan_feature_extraction = nn.Sequential(
            *(HinResBlock(channels, channels) for _ in range(8))
        )
        self.ms_feature_extraction = nn.Sequential(
            *(HinResBlock(channels, channels) for _ in range(8))
        )
        self.output = Refine(channels, 4)

    def forward(self, ms: Tensor, _bms: Tensor, pan: Tensor) -> Tensor:
        ms_bic = F.interpolate(ms, scale_factor=4)
        ms_features = self.ms_feature_extraction(self.ms_encoder(ms_bic))
        pan_features = self.pan_feature_extraction(self.pan_encoder(pan))
        for fusion in self.deep_fusion:
            ms_features = fusion(ms_features, pan_features)
        return self.output(ms_features) + ms_bic

    def kan_regularization_terms(self) -> tuple[Tensor, Tensor]:
        """Sum penalties over only the five fusion KAN-CABs."""
        terms = [fusion.regularization_terms() for fusion in self.deep_fusion]
        return (
            torch.stack([term[0] for term in terms]).sum(),
            torch.stack([term[1] for term in terms]).sum(),
        )
