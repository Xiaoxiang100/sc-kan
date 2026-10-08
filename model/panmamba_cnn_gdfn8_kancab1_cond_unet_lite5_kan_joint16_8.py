"""Five-level Lite U-Net with joint KAN conditioning at 16x16 and 8x8."""
from .conditional_unet import ConditionalUNet
from .panmamba_cnn_gdfn8_kancab1_cond_unet import Net as BaselineNet


class Net(BaselineNet):
    def __init__(self, num_channels=None, base_filter=None, args=None):
        super().__init__(num_channels=num_channels, base_filter=base_filter, args=args)
        self.conditional_unet = ConditionalUNet(
            base_channels=32,
            cond_channels=5,
            channel_multipliers=(1, 1, 1, 1, 1),
            residual_blocks=1,
            input_resolution=128,
            attention_resolutions=(8,),
            condition_variant="kan_film_compatibility",
            kan_resolutions=(16, 8),
        )
