# -*- coding: utf-8 -*-
"""Flat-field copy of the calibration input, to look at what --flatfield does: background = closing (45 px ellipse,
removes the 22-33 px dark dots) + Gaussian blur (sigma 15); output = gray / background * 200 (calib_v3.small_target.
detector.flatfield_normalize, the --flatfield default for blob 22 px). Same file names, so runs are comparable.
usage: python make_flatfield.py <src_dir with *.png> <dst_dir>"""
import sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root
from calib_v3.small_target.detector import flatfield_normalize
src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for p in sorted(src.glob("*.png")):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(str(dst / p.name), flatfield_normalize(g, 45))
print("done", len(list(dst.glob("*.png"))))
