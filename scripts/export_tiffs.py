#!/usr/bin/env python3
"""Export a Restormer experiment checkpoint to NewPan-compatible TIFF files."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-module", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    source_root = (args.repo / "pan-sharpening").resolve()
    sys.path.insert(0, str(source_root))
    from data.data import get_test_data

    net = importlib.import_module(f"model.{args.model_module}").Net
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    # Evaluation must be deterministic and must not invoke the upstream PIL
    # augmentation path (whose 180-degree branch can swap BMS with PAN).
    cfg["data"]["data_augmentation"] = False
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = net(num_channels=4, base_filter=32, args=cfg)
    state = checkpoint["net"]
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    loader = DataLoader(get_test_data(cfg, cfg["data_dir_eval"]), batch_size=4, shuffle=False, num_workers=0)
    device = torch.device(args.device)
    model = model.to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    count, started = 0, time.time()
    with torch.inference_mode():
        for _ms, lms, pan, bms, names in loader:
            prediction = model(lms.to(device), bms.to(device), pan.to(device))
            arrays = np.uint8(prediction.clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255)
            for array, name in zip(arrays, names):
                Image.fromarray(array, mode="CMYK").save(args.output_dir / str(name))
                count += 1
    manifest = {"experiment": args.model_module, "checkpoint": str(args.checkpoint), "checkpoint_epoch": int(checkpoint["epoch"]), "dataset_root": cfg["data_dir_eval"], "images": count, "wall_seconds": time.time() - started, "conversion": "prediction.clamp(0,1) * 255 -> np.uint8", "protocol": "upstream Pan-Mamba data and NewPan reference evaluation"}
    (args.output_dir.parent / "inference_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
