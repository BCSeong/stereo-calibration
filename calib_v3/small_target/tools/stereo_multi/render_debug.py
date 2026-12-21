# -*- coding: utf-8 -*-
"""Debug views for two-target frames, from the FULL multi-target calibration run (<run_dir>):
- *_ids.png   : detected dot IDs per target (colour per target, sparse ID labels, u/v axes, fiducial)
- *_err.png   : reprojection residual vectors (x300) with the full calibration K/dist and each view's rvec/tvec
- *_zoom_*.png: 1:1 crops with every dot's ID and residual (inner edges of both targets, left image edge)
Inputs are the exact calibration inputs (<input_dir>/*.png) and outputs (report/ErrorDotsReport.json, LotaCalibrationResult.json).
usage: python render_debug.py <run_dir> <input_dir with frame_NNNNNN.png> [frame numbers, default 30 62 101] [--out OUT_DIR]
       (default --out: <run_dir>/debug_view)"""
import json, sys, argparse
from pathlib import Path
import numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run", type=Path, help="calib_v3.small_target output folder")
ap.add_argument("input", type=Path, help="folder with the calibration input frame_NNNNNN.png")
ap.add_argument("frames", type=int, nargs="*", default=[30, 62, 101])
ap.add_argument("--out", type=Path, default=None, help="output folder for the PNGs")
args = ap.parse_args()
RUN = args.run
OUT = args.out or RUN / "debug_view"
OUT.mkdir(exist_ok=True)
rep = json.load(open(RUN / "report" / "ErrorDotsReport.json", encoding="utf-8"))
dbg = rep["debug"]
cal = json.load(open(next(RUN.rglob("LotaCalibrationResult.json")), encoding="utf-8"))
K = np.array(cal["camera_matrix"], np.float64)
dist = np.array(cal["distortion"], np.float64)
PITCH = 1000.0
COLORS = {"T045": (0, 200, 255), "T135": (255, 120, 0), "T225": (60, 220, 60), "T315": (220, 60, 255)}  # BGR
SCALE_ERR = 300.0
frames = args.frames


def views_of(frame):
    out = []
    for i, n in enumerate(dbg["names_detected"]):
        if f"frame_{frame:06d}.png#" in n:
            tid = n.split("#")[1]
            op = np.array(dbg["object_points"][i], np.float64)
            ip = np.array(dbg["image_points"][i], np.float64).reshape(-1, 2)
            proj, _ = cv2.projectPoints(op, np.array(dbg["rvecs"][i], np.float64), np.array(dbg["tvecs"][i], np.float64), K, dist)
            res = proj.reshape(-1, 2) - ip
            ids = np.rint(op[:, :2] / PITCH).astype(int)
            out.append({"tid": tid, "ids": ids, "ip": ip, "res": res, "rms": float(np.sqrt((res ** 2).sum(1).mean())),
                        "rep_rms": rep["error"]["per_view_reprojection"][i]})
    return out


def label(img, text, org, color, scale=0.5, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


for f in frames:
    gray = cv2.imread(str(args.input / f"frame_{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
    vs = views_of(f)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    ids_img, err_img = base.copy(), (base * 0.6).astype(np.uint8)
    for v in vs:
        c = COLORS.get(v["tid"][:4], (255, 255, 255))
        lut = {tuple(k): p for k, p in zip(v["ids"], v["ip"])}
        for (u, w), p in zip(v["ids"], v["ip"]):
            cv2.circle(ids_img, tuple(np.rint(p).astype(int)), 7, c, 2)
            if u % 10 == 0 and w % 10 == 0:
                label(ids_img, f"{u},{w}", (int(p[0]) + 8, int(p[1]) - 8), c, 0.9, 2)
        if (0, 0) in lut:
            p0 = lut[(0, 0)]
            for key, name in (((5, 0), "+u"), ((0, 5), "+v")):
                if key in lut:
                    p1 = lut[key]
                    cv2.arrowedLine(ids_img, tuple(np.rint(p0).astype(int)), tuple(np.rint(p1).astype(int)), (0, 0, 255), 4, tipLength=0.15)
                    label(ids_img, name, (int(p1[0]) + 10, int(p1[1])), (0, 0, 255), 1.2, 3)
            cv2.circle(ids_img, tuple(np.rint(p0).astype(int)), 30, (0, 0, 255), 4)
            label(ids_img, f"{v['tid']}  n={len(v['ids'])}  ID(0,0)", (int(p0[0]) - 200, int(p0[1]) - 60), c, 1.3, 3)
        mag = np.hypot(*v["res"].T)
        for p, r, m in zip(v["ip"], v["res"], mag):
            col = (0, 255, 0) if m < 0.2 else (0, 255, 255) if m < 0.5 else (0, 0, 255)
            q = p + r * SCALE_ERR
            cv2.line(err_img, tuple(np.rint(p).astype(int)), tuple(np.rint(q).astype(int)), col, 2)
        x0 = int(np.median(v["ip"][:, 0]))
        label(err_img, f"{v['tid']}  RMS {v['rms']:.3f} px (report {v['rep_rms']:.3f})  max {mag.max():.2f} px", (max(x0 - 500, 10), 60), c, 1.3, 3)
    label(err_img, f"frame {f}: residual x{SCALE_ERR:.0f}  green <0.2 px, yellow <0.5, red >=0.5", (10, 2010), (255, 255, 255), 1.2, 3)
    for name, img in (("ids", ids_img), ("err", err_img)):
        small = cv2.resize(img, (2560, 1024), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"frame{f:03d}_{name}.png"), small, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    # 1:1 crops: inner edge of each target (towards the other), and the far-left image edge
    left, right = sorted(vs, key=lambda v: np.median(v["ip"][:, 0]))[:2] if len(vs) >= 2 else (vs[0], vs[0])
    crops = {"leftTarget_innerEdge": (int(left["ip"][:, 0].max()) - 500, 1024),
             "rightTarget_innerEdge": (int(right["ip"][:, 0].min()) + 260, 1024),
             "imageLeftEdge": (260, 1024)}
    for cname, (cx, cy) in crops.items():
        x0, y0 = max(0, cx - 260), max(0, cy - 260)
        z = base[y0:y0 + 520, x0:x0 + 520].copy()
        for v in vs:
            c = COLORS.get(v["tid"][:4], (255, 255, 255))
            for (u, w), p, r in zip(v["ids"], v["ip"], v["res"]):
                if x0 <= p[0] < x0 + 520 and y0 <= p[1] < y0 + 520:
                    q = (p - [x0, y0])
                    cv2.circle(z, tuple(np.rint(q).astype(int)), 11, c, 1)
                    cv2.line(z, tuple(np.rint(q).astype(int)), tuple(np.rint(q + r * SCALE_ERR).astype(int)), (0, 0, 255), 1)
                    label(z, f"{u},{w}", (int(q[0]) - 14, int(q[1]) - 13), c, 0.33, 1)
        z = cv2.resize(z, (1040, 1040), interpolation=cv2.INTER_NEAREST)
        label(z, f"frame {f} {cname}  x0={x0}  1:1 (x2 display), residual x{SCALE_ERR:.0f}", (10, 25), (255, 255, 255), 0.6, 1)
        cv2.imwrite(str(OUT / f"frame{f:03d}_zoom_{cname}.png"), z, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f, [(v["tid"], len(v["ids"]), round(v["rms"], 3), round(v["rep_rms"], 3)) for v in vs])
