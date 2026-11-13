"""Standalone normalized NPZ inference; no Pan-Mamba checkout required."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from pankan import PanKAN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True, help='NPZ: ms [4,32,32], pan [1,128,128], float32 [0,1]')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if a.output_dir.exists():
        raise FileExistsError('Choose a new output directory')
    with np.load(a.input, allow_pickle=False) as data:
        ms, pan = data['ms'], data['pan']
    if ms.shape != (4, 32, 32) or pan.shape != (1, 128, 128):
        raise ValueError('Expected ms [4,32,32], pan [1,128,128]')
    for value in (ms, pan):
        if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError('Inputs must be normalized finite values in [0,1]')
    model = PanKAN().to(a.device).eval()
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state['net'], strict=True)
    ms = torch.as_tensor(ms, dtype=torch.float32, device=a.device)[None]
    pan = torch.as_tensor(pan, dtype=torch.float32, device=a.device)[None]
    with torch.inference_mode():
        out = model(ms, torch.nn.functional.interpolate(ms, scale_factor=4), pan)[0].cpu().numpy()
    assert out.shape == (4,128,128) and np.isfinite(out).all()
    a.output_dir.mkdir(parents=True)
    np.save(a.output_dir/'prediction.npy', out)
    image = (out.clip(0,1).transpose(1,2,0)*255).astype(np.uint8)
    # CMYK is only the four-band TIFF storage convention, not a color conversion.
    Image.fromarray(image, mode='CMYK').save(a.output_dir/'prediction.tif')


if __name__ == '__main__':
    main()
