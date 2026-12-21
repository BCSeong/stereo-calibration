# -*- coding: utf-8 -*-
"""Sharpness (Laplacian variance of the ALL frame, centre crop) per Z level and lane, Celestica Y-scan; plus crops for a visual check.
usage: python focus_check.py <crops.png> [--root DIR]"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out_png", type=Path, help="output PNG with the 512 x 512 crops of lane y 142000 um, frame 30, one per Z level")
ap.add_argument("--root", type=Path, default=Path(r"F:\captured_data\FVI\celestica_board\step2300"),
                help="Celestica Y x Z capture, one folder per Z level with one folder per lane (default: %(default)s)")
args = ap.parse_args()
root = args.root
crops = []
for lv in sorted(p for p in root.iterdir() if p.is_dir()):
    row = []
    for lane in sorted(p for p in lv.iterdir() if p.is_dir()):
        vals = []
        for k in (10, 30, 50):
            raw = cv2.imread(str(lane / f"frame__{k:06d}_ALL.bmp"), cv2.IMREAD_UNCHANGED)
            g = cv2.cvtColor(raw, cv2.COLOR_BayerGB2GRAY).astype(np.float32)
            c = g[1536:3584, 1024:4096]
            vals.append(float(cv2.Laplacian(cv2.GaussianBlur(c, (0, 0), 1.0), cv2.CV_32F).var()))
            if lane.name.endswith("142000um") and k == 30:
                crops.append(cv2.resize(g[2300:2812, 2300:2812], (512, 512)).astype(np.uint8))
        print(f"{lv.name} {lane.name}: sharp {np.median(vals):8.2f}", flush=True)
cv2.imwrite(str(args.out_png), np.hstack(crops))
