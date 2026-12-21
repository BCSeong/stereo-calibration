# -*- coding: utf-8 -*-
"""Board-only step shift: phase correlation restricted to the dark board gaps between cages (rows whose mean is dark),
and Laplacian sharpness of those rows, per Z level (Celestica Y-scan) -> d = S/du, Z = d*Z0.
usage: python board_gap.py [--root DIR]"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
S, Z0 = 2300 / 23.045853056375805, 251.136
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", type=Path, default=Path(r"F:\captured_data\FVI\celestica_board\step2300"),
                help="Celestica Y x Z capture, one folder per Z level with one folder per lane (default: %(default)s)")
root = ap.parse_args().root

def gray(p):
    return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), cv2.COLOR_BayerGB2GRAY).astype(np.float64)

for lv in sorted(p for p in root.iterdir() if p.is_dir()):
    for lane in sorted(p for p in lv.iterdir() if p.is_dir())[::2]:
        res = []
        for k in (10, 25, 40):
            A, B = gray(lane / f"frame__{k:06d}_ALL.bmp"), gray(lane / f"frame__{k + 1:06d}_ALL.bmp")
            prof = cv2.GaussianBlur(A.mean(1)[:, None], (1, 0), 15).ravel()
            dark = prof < 0.5 * np.median(prof)            # board gaps (cages are bright)
            rows = np.where(dark)[0]
            rows = rows[(rows > 200) & (rows < 4920)]
            if len(rows) < 60:
                continue
            a, b = A[rows, 600:4520], B[rows, 600:4520]
            (x, _), r = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_64F))
            sh = float(cv2.Laplacian(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0), cv2.CV_32F).var())
            res.append((x, r, sh, len(rows)))
        if res:
            du = np.median([q[0] for q in res]); sh = np.median([q[2] for q in res])
            print(f"{lv.name} {lane.name}: board-gap rows {res[0][3]:4d}  du {du:7.2f}  Z {S / du * Z0:6.1f} mm  peak {np.median([q[1] for q in res]):.2f}  sharp {sh:6.2f}", flush=True)
