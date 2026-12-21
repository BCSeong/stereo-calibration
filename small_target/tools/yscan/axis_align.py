# -*- coding: utf-8 -*-
"""Stage axis alignment from the Y-scan captures (raw full frames, BayerGB).
X step: shift between frames k, k+1 of one lane (expect pure column shift).
Y step: shift between lane i and lane i+1 at the same frame index (same X position) -> mostly row shift.
Angles: X-step direction vs image columns, Y-step direction vs image rows, X-Y non-orthogonality.
usage: python axis_align.py [--kyboard DIR] [--celestica DIR]"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")

def gray(p):
    return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), cv2.COLOR_BayerGB2GRAY).astype(np.float64)

def run(name, lanes, ks):
    xs, ys = [], []
    for ln in lanes[:3]:
        for k in ks:
            A, B = gray(ln / f"frame__{k:06d}_ALL.bmp"), gray(ln / f"frame__{k + 1:06d}_ALL.bmp")
            (x, y), pk = cv2.phaseCorrelate(A[1536:3584, 512:4608], B[1536:3584, 512:4608])
            xs.append((y, x, pk))
    for la, lb in zip(lanes[:-1], lanes[1:]):
        for k in ks:
            A, B = gray(la / f"frame__{k:06d}_ALL.bmp"), gray(lb / f"frame__{k:06d}_ALL.bmp")
            best = None
            for dv in range(-2000, 2001, 50):           # coarse search of the lane step (rows)
                h = 1024
                r0 = 2560 - h // 2
                a = A[r0:r0 + h, 1024:4096]; b = B[r0 + dv:r0 + dv + h, 1024:4096]
                (x, y), pk = cv2.phaseCorrelate(a, b)
                if best is None or pk > best[2]:
                    best = (dv + y, x, pk)
            ys.append(best)
    xs, ys = np.array(xs), np.array(ys)
    print(name)
    print("  X step (dv, du, peak) median:", np.round(np.median(xs, 0), 3), " n", len(xs))
    print("  Y step (dv, du, peak) per pair:", [tuple(np.round(q, 2)) for q in ys])
    xv, xu = np.median(xs[:, 0]), np.median(xs[:, 1]); good = ys[ys[:, 2] > 0.1]
    yv, yu = np.median(good[:, 0]), np.median(good[:, 1])
    ax = np.degrees(np.arctan2(xv, xu)); ay = np.degrees(np.arctan2(-yu, yv)) if yv else np.nan
    print(f"  X-step angle vs columns {ax:+.3f} deg ; Y-step angle vs rows {ay:+.3f} deg ; |Y step| {np.hypot(yv, yu):.1f} px ; |X step| {np.hypot(xv, xu):.2f} px")
    print(f"  non-orthogonality (Y vs X) {np.degrees(np.arctan2(yu, yv) + np.arctan2(xv, xu)):+.3f} deg  (sign convention: 0 = perpendicular)")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--kyboard", type=Path, default=Path(r"F:\captured_data\FVI\KYBoard"), help="KYBoard Y-scan, one folder per lane (default: %(default)s)")
ap.add_argument("--celestica", type=Path, default=Path(r"F:\captured_data\FVI\celestica_board\step2300\z01_20.0000mm"),
                help="Celestica Y-scan at stage 20 mm, one folder per lane (default: %(default)s)")
args = ap.parse_args()
ky = args.kyboard
run("KYBoard (board in focus, Y step 20 mm)", sorted(p for p in ky.iterdir() if p.is_dir()), (30, 60))
ce = args.celestica
run("Celestica stage 20 mm (Y step 42 mm)", sorted(p for p in ce.iterdir() if p.is_dir()), (20, 40))
