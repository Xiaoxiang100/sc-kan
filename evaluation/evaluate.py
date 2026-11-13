#!/usr/bin/env python3
"""Run the original newpan reference metrics on a directory of prediction TIFFs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from metrics import ref_evaluate


NAMES = ("psnr", "ssim", "sam_rad", "ergas", "scc", "q")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = sorted(path.name for path in args.gt_dir.iterdir() if path.is_file())
    if not names:
        raise RuntimeError(f"no ground-truth files found in {args.gt_dir}")
    per_image: list[list[float]] = []
    for name in names:
        prediction_path = args.prediction_dir / name
        if not prediction_path.is_file():
            raise FileNotFoundError(prediction_path)
        ground_truth = np.asarray(Image.open(args.gt_dir / name), dtype=np.uint8)
        prediction = np.asarray(Image.open(prediction_path), dtype=np.uint8)
        per_image.append([float(value) for value in ref_evaluate(prediction, ground_truth)])
    values = np.asarray(per_image, dtype=np.float64)
    result = {
        "protocol": "newpan/py_tra/demo_deep_methods.py ref_evaluate; mean of per-image metrics",
        "images": len(names),
        "gt_dir": str(args.gt_dir),
        "prediction_dir": str(args.prediction_dir),
        "metrics": dict(zip(NAMES, values.mean(axis=0).tolist())),
        "sam_deg": float(np.degrees(values[:, 2]).mean()),
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
