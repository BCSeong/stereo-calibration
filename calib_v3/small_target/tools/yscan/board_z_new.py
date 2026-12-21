# -*- coding: utf-8 -*-
"""New Celestica Y x Z capture (2026-12-14 evening): board Z and tall-top Z per level from step shifts of consecutive
ALL frames (raw, BayerGB). Board = phase correlation on the darkest rows (board between parts), tall = brightest
rows (cage tops), as board_gap.py. Z = S / |du| * Z0, S = 2300 um / 23.046 um.
usage: python board_z_new.py [--root DIR]"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
S, Z0 = 2300 / 23.045853056375805, 251.136
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", type=Path, default=Path(r"F:\captured_data\FVI\celestica_board\step2300"),
                help="Celestica Y x Z capture, one folder per Z level with multi_lane_y_*um lanes (default: %(default)s)")
root = ap.parse_args().root


def gray(p):
    return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), cv2.COLOR_BayerGB2GRAY).astype(np.float64)


def du_rows(A, B, rows):
    a, b = A[rows, 600:4520], B[rows, 600:4520]
    (x, _), pk = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_64F))
    return abs(x), pk


for lv in sorted(p for p in root.iterdir() if p.is_dir()):
    for y in ("075000", "175000", "275000"):
        lane = lv / f"multi_lane_y_{y}um"
        res = []
        for k in (15, 30, 45):
            A, B = gray(lane / f"frame__{k:06d}_ALL.bmp"), gray(lane / f"frame__{k + 1:06d}_ALL.bmp")
            prof = cv2.GaussianBlur(A.mean(1)[:, None], (1, 0), 15).ravel()
            dark = np.where(prof < np.percentile(prof, 25))[0]
            bright = np.where(prof > np.percentile(prof, 75))[0]
            dark, bright = dark[(dark > 200) & (dark < 4920)], bright[(bright > 200) & (bright < 4920)]
            res.append((*du_rows(A, B, dark), *du_rows(A, B, bright)))
        r = np.median(np.array(res), 0)
        print(f"{lv.name} y {y}: dark rows du {r[0]:6.2f} (pk {r[1]:.2f}) Z {S / r[0] * Z0:6.1f} mm | "
              f"bright rows du {r[2]:6.2f} (pk {r[3]:.2f}) Z {S / r[2] * Z0:6.1f} mm", flush=True)
