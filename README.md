<div align="center">

# SC-KAN

### Selective KAN Conditioning for Pan-Sharpening

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.3-EE4C2C?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-Pan--Sharpening-8A2BE2)
![Datasets](https://img.shields.io/badge/Datasets-WV2%20%7C%20WV3%20%7C%20GF2-2EA44F)

**KAN where it matters, convolution where it does not.**

[Overview](#-overview) · [Results](#-results) · [Quick Start](#-quick-start) · [Evaluation](#-evaluation) · [Repository Layout](#-repository-layout) · [License](#-license-and-attribution)

</div>

---

## ✨ Overview

Replacing every convolution with a KAN layer is expensive and, for pan-sharpening, not necessarily better. SC-KAN applies KAN **selectively** at the places where nonlinear feature conditioning pays off, and keeps efficient convolutional operators elsewhere.

<p align="center">
  <img src="assets/fig1_projection_bubble.png" width="88%" alt="Projection study: accuracy vs. latency, training time vs. memory">
</p>

<p align="center"><em>Projection study: where KAN is placed determines both accuracy and cost.</em></p>

### Architecture

<p align="center">
  <img src="assets/fig2_architecture.png" width="95%" alt="SC-KAN architecture">
</p>

| Stage | Design |
|---|---|
| **Dual-branch encoder** | PAN and MS are encoded separately: shallow HIN block, eight GDFN blocks, one terminal KAN-CAB per branch |
| **Conditional U-path** | Five scales (128, 64, 32, 16, 8). Condition is the concatenation of raw PAN and upsampled MS |
| **Selective KAN** | KAN modulation (encoder) and KAN compatibility (decoder) only at **16×16** and **8×8**. Other scales use conventional condition operators |
| **Deepest scale** | Self-attention and ordinary residual processing are retained |
| **Fusion head** | Five ConvFuse stages combine updated MS and PAN features, then predict a residual added to upsampled MS |

<p align="center">
  <img src="assets/fig3_modules.png" width="95%" alt="Key modules">
</p>

---

## 📊 Results

Historical full-image NewPan evaluation of the released checkpoints (`weights/`).

| Dataset | Checkpoint | PSNR ↑ | SSIM ↑ | SAM (rad) ↓ | ERGAS ↓ | Images |
|:---:|---|---:|---:|---:|---:|---:|
| **WV2** | `weights/wv2.pth` | 42.570914 | 0.974667 | 0.020375 | 0.862318 | 80 |
| **WV3** | `weights/wv3.pth` | 31.415015 | 0.933213 | 0.067564 | 2.806017 | 200 |
| **GF2** | `weights/gf2.pth` | 48.023908 | 0.990190 | 0.009643 | 0.503914 | 200 |

<details>
<summary><b>Training and checkpoint provenance (click to expand)</b></summary>

| Dataset | Setting | Selected epoch |
|:---:|---|---|
| WV2 | 300 epochs, AdamW 2e-4, with augmentation | 295 (upstream bestPSNR) |
| WV3 | 500 epochs, AdamW 5e-4, no augmentation | 395 (upstream bestPSNR) |
| GF2 | L1 / AdamW 5e-4, augmented 300-epoch parent (best epoch 285), then low-LR L1 continuation (cosine period 300, initial LR 3.1773e-6) | continuation epoch 6, chosen by a post-hoc NewPan sweep of epochs 1 to 15 |

- The GF2 checkpoint is **not** the upstream automatic bestPSNR selection.
- `test128` also served as training-time validation, so these are not independent held-out results.
- These are historical metrics, not newly rerun benchmarks.
- Hashes and provenance: [`weights/manifest.json`](weights/manifest.json). Optimizer states are not distributed.

</details>

---

## 🚀 Quick Start

```bash
git clone https://github.com/Xiaoxiang100/sc-kan.git
cd sc-kan
git lfs install && git lfs pull        # checkpoints are stored with Git LFS
pip install -r requirements.txt        # install a PyTorch build matching your CPU/CUDA first
```

### Load a model

```python
import torch
from pankan import PanKAN

net = PanKAN().eval()
ckpt = torch.load("weights/gf2.pth", map_location="cpu", weights_only=True)
net.load_state_dict(ckpt["net"], strict=True)

# out = net(ms, bms, pan)
# ms  : [B, 4, 32, 32]    pan : [B, 1, 128, 128]    both normalized to [0, 1]
# bms : kept only for historical interface compatibility, unused
```

### Run inference

```bash
python infer.py --checkpoint weights/gf2.pth --input sample.npz \
                --output-dir outputs/example --device cpu
```

- NPZ keys: `ms` float32 `[4,32,32]`, `pan` float32 `[1,128,128]`, in `[0,1]`, original four-band order.
- Outputs: floating-point `prediction.npy` `[4,128,128]` and `prediction.tif`.
- The TIFF stores four bands in the historical CMYK container convention. It is **not** a true CMYK image, so do not convert it to RGB for evaluation.
- Benchmark LRMS must be prepared with the original PIL degradation. This command does not replace benchmark data preparation.

---

## 🧪 Evaluation

The reported reference metrics come from `evaluation/metrics.py`, called by `evaluation/evaluate.py` (the historical NewPan Python reference evaluator).

```bash
python evaluation/evaluate.py \
    --gt-dir /path/to/test128/ms \
    --prediction-dir /path/to/predictions \
    --output outputs/metrics.json
```

- Use all 80 WV2 images or all 200 WV3/GF2 images.
- Prediction TIFF names must match the GT, with identical shape and band order.
- Export 8-bit four-band TIFFs: clamp to `[0,1]`, multiply by 255, truncate to `uint8` (no rounding, no RGB conversion, no TTA).
- Reported: mean per-image PSNR, SSIM, SAM (radians), ERGAS, SCC and Q.
- Training-log PSNR is a different evaluation route and is not interchangeable.
- Raw datasets are not included.

### Refactoring verification

The independent network strictly loads all 631 tensors of the three checkpoints. [`verification.json`](verification.json) records exact output comparisons against the historical implementation on deterministic inputs. This establishes code equivalence, not a fresh benchmark reproduction.

---

## 🗂 Repository Layout

```text
sc-kan/
├── pankan/
│   ├── network.py          # PanKAN (SC-KAN) model
│   └── blocks.py           # operators used by the model
├── weights/                # wv2 / wv3 / gf2 checkpoints (Git LFS) + manifest.json
├── evaluation/             # NewPan reference metrics (GPL-3.0, see LICENSE inside)
├── assets/                 # figures used in this README
├── infer.py                # inference entry point
├── verification.json       # equivalence checks against the historical implementation
├── THIRD_PARTY_NOTICES.md  # operator provenance
└── requirements.txt
```

No baseline networks, ablation variants, private logs or old checkpoints are included.

---

## 📄 License and Attribution

- Operator provenance: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) (Restormer, Efficient-KAN, HSR-KAN, Pan-Mamba lineage).
- The GPL-3.0 reference metric code is separately marked in [`evaluation/LICENSE`](evaluation/LICENSE).
- **An overall license for the model and weights has not been assigned yet.** It requires author approval and upstream review.
