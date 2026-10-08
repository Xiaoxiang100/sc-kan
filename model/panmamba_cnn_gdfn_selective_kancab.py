"""Selective feature KAN-CAB ablations on a plain GDFN + ConvFuse backbone."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from .panmamba_cnn_abl9 import ConvFuse, HinResBlock
from .panmamba_cnn_f4_gdfn_feature import GDFNFeatureBlock
from .panmamba_cnn_f4_kancab import KANChannelAttentionBlock
from .refine import Refine


class GDFNSelectiveKANCABBlock(nn.Module):
    """A GDFN block with an optional, post-GDFN KAN channel calibration."""

    def __init__(self, channels: int, use_kancab: bool) -> None:
        super().__init__()
        self.gdfn = GDFNFeatureBlock(channels, 2.66)
        self.cab = KANChannelAttentionBlock(channels) if use_kancab else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.cab(self.gdfn(x))


class SelectiveGDFNKANCABNet(nn.Module):
    """Symmetric PAN/MS GDFN branches; KAN-CAB is only used at selected depths."""

    def __init__(self, depth: int, kancab_positions: tuple[int, ...]) -> None:
        super().__init__()
        if kancab_positions and (
            min(kancab_positions) < 1 or max(kancab_positions) > depth
        ):
            raise ValueError("KAN-CAB positions must be valid one-based block indices")
        channels = 32
        selected = set(kancab_positions)
        self.pan_encoder = nn.Sequential(
            nn.Conv2d(1, channels, 3, 1, 1),
            *(HinResBlock(channels, channels) for _ in range(3)),
        )
        self.ms_encoder = nn.Sequential(
            nn.Conv2d(4, channels, 3, 1, 1),
            *(HinResBlock(channels, channels) for _ in range(3)),
        )
        self.pan_feature_extraction = nn.Sequential(
            *(GDFNSelectiveKANCABBlock(channels, index in selected) for index in range(1, depth + 1))
        )
        self.ms_feature_extraction = nn.Sequential(
            *(GDFNSelectiveKANCABBlock(channels, index in selected) for index in range(1, depth + 1))
        )
        self.deep_fusion = nn.ModuleList(ConvFuse(channels * 2, channels) for _ in range(5))
        self.output = Refine(channels, 4)

    def forward(self, ms: Tensor, _bms: Tensor, pan: Tensor) -> Tensor:
        ms_up = F.interpolate(ms, scale_factor=4)
        ms_features = self.ms_feature_extraction(self.ms_encoder(ms_up))
        pan_features = self.pan_feature_extraction(self.pan_encoder(pan))
        for fusion in self.deep_fusion:
            ms_features = fusion(ms_features, pan_features)
        return self.output(ms_features) + ms_up
