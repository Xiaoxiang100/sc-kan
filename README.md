# SC-KAN: Selective KAN Conditioning for Pan-Sharpening

This repository contains the selected four-band reduced-resolution pan-sharpening model, its training and evaluation wrappers, and the `bestPSNR.pth` checkpoints used for the reported WV2, WV3, and GF2 results.

## Architecture

Two modality-specific branches process upsampled multispectral (MS) and panchromatic (PAN) inputs. Each branch has a shallow HIN encoder, eight GDFN blocks, and one terminal KAN channel attention block (KAN-CAB). The MS feature is conditioned by a five-scale U-shaped module (128, 64, 32, 16, and 8 pixels). At the 16×16 and 8×8 stages, KAN-based feature modulation is used in the encoder and local condition aggregation is used in the decoder. Other stages retain the baseline conditional operators. Five ConvFuse blocks combine the conditioned MS feature with the PAN feature. A refinement head predicts a residual added to the upsampled MS input.

The exact entry point is `model.panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_joint16_8.Net`. The model call is `prediction = net(ms, bms, pan)`, where `ms` is `[B,4,32,32]`, `pan` is `[B,1,128,128]`, and `bms` is accepted for compatibility with the Pan-Mamba runner. The model upsamples `ms` internally using the default `torch.nn.functional.interpolate` mode, then predicts `[B,4,128,128]`.

## Checkpoints and results

All metrics below are **NewPan evaluations** of the saved `bestPSNR.pth`, not training-progress PSNR values. SAM is in radians. The historical `test128` split also served as training-time validation, so these are protocol-matched experimental results rather than an independent held-out test.

| Dataset | Checkpoint | Images | Best epoch | PSNR ↑ | SSIM ↑ | SAM ↓ | ERGAS ↓ | Training setting |
|---|---|---:|---:|---:|---:|---:|---:|---|
| WV2 | `weights/wv2_bestPSNR.pth` | 80 | 295 | 42.570914 | 0.974667 | 0.020375 | 0.862318 | 300 epochs, AdamW 2e-4, augmentation, seed 42 |
| WV3 | `weights/wv3_bestPSNR.pth` | 200 | 275 | 31.388231 | 0.932842 | 0.067876 | 2.816197 | 300 epochs, AdamW 5e-4, no augmentation, no shuffle, seed 42 |
| GF2 | `weights/gf2_bestPSNR.pth` | 200 | 285 | 47.916695 | 0.990192 | 0.009899 | 0.521572 | 300 epochs, AdamW 5e-4, augmentation, seed 42 |

Each run used batch size 4, cosine decay, gradient clipping at 1, an L1 reconstruction objective, and zero KAN-specific regularization. See `configs/` for the original experiment configurations. The paths in those files point to the original training server and must be changed for a new environment.

## Model loading

```python
import torch
from model import Net

checkpoint = torch.load("weights/wv2_bestPSNR.pth", map_location="cpu", weights_only=False)
network = Net().eval()
state = checkpoint["net"]
if state and all(name.startswith("module.") for name in state):
    state = {name.removeprefix("module."): tensor for name, tensor in state.items()}
network.load_state_dict(state, strict=True)
```

Checkpoint files contain the training runner's dictionary, including model weights under `net`. Use `weights_only=False` only for these trusted project checkpoints.

## Reproducing training and evaluation

Training used the [Pan-Mamba](https://github.com/alexhe101/Pan-Mamba) data loader and solver through `scripts/train.py`. Place the files in `model/` into `Pan-Mamba/pan-sharpening/model/`, then update the selected YAML's data and output paths. An example command is:

```bash
python scripts/train.py --repo /path/to/Pan-Mamba --config configs/wv2.yml
```

The runner applies the original PIL degradation, corrects the optional geometric augmentation to transform all inputs consistently, and adds an AdamW option. `scripts/export_tiffs.py` uses the Pan-Mamba test loader to generate eight-bit TIFF predictions from a checkpoint. The final metrics were computed with the project's NewPan evaluation script on all images in each `test128` split. Dataset imagery and the evaluator are not included.

## Attribution

KAN-CAB follows the channel attention design in [HSR-KAN](https://arxiv.org/abs/2409.06705); it is an adopted component, not a newly proposed module. The conditional U-shaped backbone originated from the project group's wavelet-injection baseline and is adapted here to use raw PAN and upsampled MS as conditions. The implementation also reuses Pan-Mamba-style HIN blocks and refinement components, Restormer's GDFN design, and Efficient-KAN-style KAN layers. Cite the original works when reusing these components.
