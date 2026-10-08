"""GDFN8 + terminal KAN-CAB backbone with a raw-MS/PAN conditional U-Net.

This is the no-wavelet, no-new-KAN baseline for conditional U-Net ablations.
The U-Net is inserted after the two modality-specific feature extractors and
before the unchanged five ConvFuse stages.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .conditional_unet import ConditionalUNet
from .panmamba_cnn_gdfn8_kancab1_convfuse import Net as BackboneNet


class Net(BackboneNet):
    def __init__(self, num_channels=None, base_filter=None, args=None) -> None:
        super().__init__(num_channels=num_channels, base_filter=base_filter, args=args)
        self.conditional_unet = ConditionalUNet(base_channels=32, cond_channels=5)

    def forward(self, ms: Tensor, _bms: Tensor, pan: Tensor) -> Tensor:
        ms_up = F.interpolate(ms, scale_factor=4)
        condition = torch.cat((ms_up, pan), dim=1)
        ms_features = self.ms_feature_extraction(self.ms_encoder(ms_up))
        pan_features = self.pan_feature_extraction(self.pan_encoder(pan))
        ms_features = self.conditional_unet(ms_features, condition)
        for fusion in self.deep_fusion:
            ms_features = fusion(ms_features, pan_features)
        return self.output(ms_features) + ms_up
