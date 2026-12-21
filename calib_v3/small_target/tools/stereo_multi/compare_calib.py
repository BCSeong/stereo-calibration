# -*- coding: utf-8 -*-
"""Compare two calibration runs: overall RMS, K/dist, residuals by image x region, tvec step consistency per target."""
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")


def load(run):
    run = Path(run)
    rep = json.load(open(run / "report" / "ErrorDotsReport.json", encoding="utf-8"))
    cal = json.load(open(next(run.rglob("LotaCalibrationResult.json")), encoding="utf-8"))
    return rep, cal


def analyse(run, label):
    rep, cal = load(run)
    K, D = np.array(cal["camera_matrix"], float), np.array(cal["distortion"], float)
    d = rep["debug"]
    bins = {"left x<600": (0, 600), "centre": (600, 4520), "right x>=4520": (4520, 5121)}
    res_by_bin = defaultdict(list)
    steps = defaultdict(list)
    prev = {}
    n_pts = 0
    for name, op, ip, rv, tv in zip(d["names_detected"], d["object_points"], d["image_points"], d["rvecs"], d["tvecs"]):
        op, ip = np.array(op, float), np.array(ip, float).reshape(-1, 2)
        pr, _ = cv2.projectPoints(op, np.array(rv, float), np.array(tv, float), K, D)
        r = np.hypot(*(pr.reshape(-1, 2) - ip).T)
        n_pts += len(r)
        for b, (lo, hi) in bins.items():
            m = (ip[:, 0] >= lo) & (ip[:, 0] < hi)
            res_by_bin[b].extend(r[m].tolist())
        tid = name.split("#")[1] if "#" in name else "all"
        frame = int(name.split("frame_")[1][:6])
        t = np.ravel(tv).astype(float)
        if tid in prev and prev[tid][0] == frame - 1:
            steps[tid].append(np.linalg.norm(t - prev[tid][1]) / 1000.0)
        prev[tid] = (frame, t)
    print(f"== {label}: views {len(d['names_detected'])}, points {n_pts}, RMS {rep['error']['reprojected']:.4f} px")
    print(f"   K fx {K[0,0]:.1f} fy {K[1,1]:.1f} cx {K[0,2]:.1f} cy {K[1,2]:.1f} | dist {np.round(D, 4).tolist()}")
    for b, v in res_by_bin.items():
        v = np.array(v)
        print(f"   residual {b:14s}: n {len(v):6d}  RMS {np.sqrt((v**2).mean()):.3f}  p99 {np.percentile(v, 99):.3f}  max {v.max():.2f} px")
    for tid, s in sorted(steps.items()):
        s = np.array(s)
        print(f"   tvec step {tid}: n {len(s)}  mean {s.mean():.4f} mm  std {s.std()*1000:.2f} um")
    return K, D


if __name__ == "__main__":
    runs = sys.argv[1:]
    out = [analyse(r, Path(r).name) for r in runs]
    if len(out) == 2:
        (K1, D1), (K2, D2) = out
        # undistorted position difference over the image (what the remap LUT would change)
        xs, ys = np.meshgrid(np.linspace(0, 5119, 64), np.linspace(0, 2047, 26))
        P = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2).astype(np.float64)
        u1 = cv2.undistortPoints(P, K1, D1, P=K1).reshape(-1, 2)
        u2 = cv2.undistortPoints(P, K2, D2, P=K1).reshape(-1, 2)
        dd = np.hypot(*(u1 - u2).T)
        print(f"== undistorted position difference (same K1 for output): median {np.median(dd):.3f}  max {dd.max():.3f} px")
