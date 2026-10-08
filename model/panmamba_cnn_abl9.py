"""Collaborator-provided ABL9 CNN for the upstream Pan-Mamba solver.

This intentionally keeps the original three-input ``forward(ms, bms, pan)``
interface.  The second argument is ignored exactly as in the supplied model.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .refine import Refine


class HinResBlock(nn.Module):
    def __init__(self, in_size: int, out_size: int, relu_slope: float = 0.2, use_HIN: bool = True):
        super().__init__()
        # Retained for exact fidelity to the supplied source, although its
        # forward method uses the direct residual and never calls identity.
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


class Net(nn.Module):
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
        self.deep_fusion1 = ConvFuse(channels * 2, channels)
        self.deep_fusion2 = ConvFuse(channels * 2, channels)
        self.deep_fusion3 = ConvFuse(channels * 2, channels)
        self.deep_fusion4 = ConvFuse(channels * 2, channels)
        self.deep_fusion5 = ConvFuse(channels * 2, channels)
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
        ms_features = self.deep_fusion1(ms_features, pan_features)
        ms_features = self.deep_fusion2(ms_features, pan_features)
        ms_features = self.deep_fusion3(ms_features, pan_features)
        ms_features = self.deep_fusion4(ms_features, pan_features)
        ms_features = self.deep_fusion5(ms_features, pan_features)
        return self.output(ms_features) + ms_bic

