"""F4 baseline with official GDFN residual blocks in feature extraction.

Only the eight PAN and eight MS feature-extraction HIN blocks are replaced.
The shallow HIN encoders and the established five-stage F4 fusion are fixed.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from .panmamba_cnn_abl9 import HinResBlock
from .panmamba_cnn_f4_kancab import HINKANFuse
from .refine import Refine
from .restormer_blocks import FeedForward, LayerNorm


class GDFNFeatureBlock(nn.Module):
    """Official Restormer pre-norm GDFN residual block, without MDTA."""

    def __init__(self, channels: int, expansion_factor: float = 2.66) -> None:
        super().__init__()
        self.norm = LayerNorm(channels, "WithBias")
        self.gdfn = FeedForward(channels, expansion_factor, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.gdfn(self.norm(x))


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
        self.pan_feature_extraction = nn.Sequential(
            *(GDFNFeatureBlock(channels, 2.66) for _ in range(8))
        )
        self.ms_feature_extraction = nn.Sequential(
            *(GDFNFeatureBlock(channels, 2.66) for _ in range(8))
        )
        self.deep_fusion = nn.ModuleList(HINKANFuse(channels) for _ in range(5))
        self.output = Refine(channels, 4)

    def forward(self, ms: Tensor, _bms: Tensor, pan: Tensor) -> Tensor:
        ms_up = F.interpolate(ms, scale_factor=4)
        ms_features = self.ms_feature_extraction(self.ms_encoder(ms_up))
        pan_features = self.pan_feature_extraction(self.pan_encoder(pan))
        for fusion in self.deep_fusion:
            ms_features = fusion(ms_features, pan_features)
        return self.output(ms_features) + ms_up
