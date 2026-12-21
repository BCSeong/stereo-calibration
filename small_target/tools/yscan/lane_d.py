# -*- coding: utf-8 -*-
"""Board d (= Z / Z0) per lane and Z level of the multi-lane captures, from the step shift of consecutive ALL frames
(rect rows 1150..1999, as recon/scripts/step_shifts.py): d = S / du, S = 2300 um / 23.046 um = 99.80 px.
usage: python lane_d.py [--calib_dir DIR] [--celestica DIR] [--kyboard DIR]"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--calib_dir", type=Path, default=Path(r"D:\LOTA\real_time\captured_data\FVI\recon\calibration\stereo"),
                help="folder with the remap LUT map_x.tiff / map_y.tiff (default: %(default)s)")
ap.add_argument("--celestica", type=Path, default=Path(r"F:\captured_data\FVI\celestica_board\step2300"),
                help="Celestica Y x Z capture, one folder per Z level with one folder per lane (default: %(default)s)")
ap.add_argument("--kyboard", type=Path, default=Path(r"F:\captured_data\FVI\KYBoard"), help="KYBoard Y-scan, one folder per lane (default: %(default)s)")
args = ap.parse_args()
CAL = args.calib_dir
mx = cv2.imread(str(CAL / "map_x.tiff"), cv2.IMREAD_UNCHANGED); my = cv2.imread(str(CAL / "map_y.tiff"), cv2.IMREAD_UNCHANGED)
S, Z0 = 2300 / 23.045853056375805, 251.136

def rect(p):
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    raw = raw[..., 0] if raw.ndim == 3 else raw
    g = cv2.cvtColor(np.ascontiguousarray(raw[1536:3584]), cv2.COLOR_BayerGR2GRAY)
    return cv2.remap(g, mx, my, cv2.INTER_LINEAR)[1150:2000].astype(np.float64)

def lane_d(folder, pairs=(5, 15, 25, 35, 45)):
    du = []
    for k in pairs:
        a, b = folder / f"frame__{k:06d}_ALL.bmp", folder / f"frame__{k + 1:06d}_ALL.bmp"
        if not b.exists():
            continue
        A, B = rect(a), rect(b)
        (x, _), r = cv2.phaseCorrelate(A, B, cv2.createHanningWindow(A.shape[::-1], cv2.CV_64F))
        du.append(x)
    du = float(np.median(du))
    return du, S / du

for root, levels in ((args.celestica, None), (args.kyboard, [""])):
    lvls = sorted(p for p in root.iterdir() if p.is_dir()) if levels is None else [root]
    for lv in lvls:
        for lane in sorted(p for p in lv.iterdir() if p.is_dir()):
            du, d = lane_d(lane)
            print(f"{root.parent.name if levels else ''}{root.name}/{lv.name if levels is None else ''}/{lane.name}: du {du:7.2f} px  d {d:.4f}  board Z {d * Z0:7.2f} mm", flush=True)
