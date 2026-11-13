# PanKAN / SC-KAN

Core PyTorch model, best checkpoints, inference and the actual reference evaluation code.
No baseline networks, private baseline files, ablation variants or experiment archives
are included. PanKAN is implemented independently in `pankan/network.py`; reusable
operators actually used by this model are in `pankan/blocks.py`.

## Architecture
PAN and MS are separately encoded using shallow HIN blocks, eight GDFN blocks and one
terminal KAN-CAB per branch. A five-scale conditional U-shaped path injects information
from concatenated raw PAN and upsampled MS into the MS feature. KAN modulation (encoder)
and KAN compatibility (decoder) operate at 16x16 and 8x8; other scales use conventional
condition operators. Deepest self-attention and ordinary residual processing are retained.
Five ConvFuse stages combine the updated MS and PAN features before residual prediction.
HIN, residual and convolution operators remain because they are components of PanKAN
itself; alternative baseline models have been removed. Attribution is preserved separately.

## Historical NewPan results
| Dataset | Checkpoint | PSNR | SSIM | SAM (rad) | ERGAS | Images |
|---|---|---:|---:|---:|---:|---:|
| WV2 | weights/wv2.pth | 42.570914 | 0.974667 | 0.020375 | 0.862318 | 80 |
| WV3 | weights/wv3.pth | 31.415015 | 0.933213 | 0.067564 | 2.806017 | 200 |
| GF2 | weights/gf2.pth | 48.023908 | 0.990190 | 0.009643 | 0.503914 | 200 |

WV2: 300e AdamW 2e-4 with augmentation, best epoch295. WV3: 500e AdamW 5e-4 without
augmentation, best epoch395. GF2: L1/AdamW 5e-4 augmented 300e parent best epoch285,
then low-LR L1 continuation (cosine period300; initial LR3.1772992682453384e-6);
continuation epoch6 was selected by a post-hoc NewPan sweep of epochs1-15.
This GF2 checkpoint is not the upstream automatic bestPSNR selection.
Historically test128 also served as training-time validation, not an independent test split.
These are historical full-image NewPan metrics, not newly rerun benchmark results.
See weights/manifest.json for hashes and provenance. Optimizer buffers are not distributed.

## Install and load
Python3.10+; install an appropriate PyTorch build for your CPU/CUDA, then:
```
pip install -r requirements.txt
```
```python
import torch
from pankan import PanKAN
net = PanKAN().eval()
checkpoint = torch.load('weights/gf2.pth', map_location='cpu', weights_only=True)
net.load_state_dict(checkpoint['net'], strict=True)
# output = net(ms, bms, pan)
# ms [B,4,32,32], pan [B,1,128,128], normalized to [0,1]
# bms is accepted for historical interface compatibility and is not used.
```

## Inference
```
python infer.py --checkpoint weights/gf2.pth --input sample.npz --output-dir outputs/example --device cpu
```
NPZ keys: ms float32[4,32,32], pan float32[1,128,128], in [0,1], original four-band order.
Outputs: floating-point prediction.npy[4,128,128] and prediction.tif.
The TIFF stores four bands using the historical CMYK container convention; it is not
a true CMYK color image. Do not convert it to RGB for evaluation.
Benchmark LRMS must be prepared with the original PIL degradation; this command does
not replace benchmark data preparation and cannot establish reported scores on arbitrary patches.

## Evaluation (included)
**The reported reference metrics use `evaluation/metrics.py`, called by
`evaluation/evaluate.py`. This is the historical NewPan Python reference evaluator.**
```
python evaluation/evaluate.py --gt-dir /path/to/test128/ms --prediction-dir /path/to/predictions --output outputs/metrics.json
```
Use all80 WV2 or all200 WV3/GF2 test images. Prediction TIFF filenames must match GT,
with identical shape and spectral-band order. Use 8-bit four-band TIFFs, exported by
clamping to [0,1], multiplying by255, then truncating to uint8 (no rounding, RGB conversion
or TTA). The script reports the mean of per-image PSNR, SSIM, SAM(radians), ERGAS, SCC
and Q. Training-log PSNR is a different evaluation route and is not interchangeable.
GT directory must contain only valid test images. Raw datasets are not included.
The evaluator's upstream GNU-3.0 notice and license are retained under evaluation/.

## Refactoring verification
The independent network strictly loads every tensor of all three checkpoints (631 keys).
`verification.json` records exact output comparisons against the historical implementation
using multiple deterministic inputs. Synthetic checks establish code equivalence, not
a fresh benchmark reproduction. Historical tensor names are retained for compatibility.
This focused distribution contains inference/evaluation rather than a separate baseline
trainer. Full private training logs and old checkpoints remain outside this repository.

## License and attribution
See THIRD_PARTY_NOTICES.md. An overall license for the model and weights still requires
author approval and upstream review; this candidate does not assign a blanket license.
GPLv3 reference metric code is separately marked in evaluation/LICENSE.
