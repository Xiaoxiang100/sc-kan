"""Eight GDFN blocks; KAN-CAB only after block 8 in each modality branch."""
from .panmamba_cnn_gdfn_selective_kancab import SelectiveGDFNKANCABNet

class Net(SelectiveGDFNKANCABNet):
    def __init__(self, num_channels=None, base_filter=None, args=None):
        del num_channels, base_filter, args
        super().__init__(depth=8, kancab_positions=(8,))
