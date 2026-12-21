# -*- coding: utf-8 -*-
"""Raw BayerGB8 5120x5120 frames -> mono8 (COLOR_BayerGB2GRAY), centre 2048 rows (5120 x 2048 w x h), PNG.

Production stereo calibration of 2026-12-13 (recon/calibration/stereo/LotaCalibrationResult.json), from the repo root:
  python calib_v3/small_target/tools/stereo_multi/prep.py <work>/input/_1
  python -m calib_v3.small_target <work>/input <work>/out -p 1000 -b 22 --flatfield      (answer the two prompts: n, n)
Python: lota_tools/.venv39 (OpenCV 4.10) for both steps, as for the production result. OpenCV >= 4.13 gives a
BayerGB2GRAY that differs by +-1 grey level, which moves some detected dot centroids (p99 0.4 px, max 1.8 px).
usage: python prep.py <dst_dir> [--src SRC_DIR]"""
import argparse
from pathlib import Path
import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dst", type=Path, help="output folder for the PNG frames (e.g. <work>/input/_1)")
ap.add_argument("--src", type=Path, default=Path(r"D:\LOTA\real_time\captured_data\FVI\sterero_cal"),
                help="folder with the raw frame_*.bmp (default: %(default)s)")
args = ap.parse_args()
SRC, DST = args.src, args.dst
DST.mkdir(parents=True, exist_ok=True)
files = sorted(SRC.glob("frame_*.bmp"))
for p in files:
    raw = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    g = cv2.cvtColor(raw, cv2.COLOR_BayerGB2GRAY)
    H = g.shape[0]
    g = np.ascontiguousarray(g[H // 2 - 1024:H // 2 + 1024])
    cv2.imwrite(str(DST / (p.stem + ".png")), g)
print(len(files), "frames ->", DST, "shape", g.shape)
