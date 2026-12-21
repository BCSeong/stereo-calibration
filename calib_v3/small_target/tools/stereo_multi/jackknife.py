# -*- coding: utf-8 -*-
"""Leave-one-target-out jackknife of the calibration: how much do fx, principal point, resolution (Z/fx) and the
undistortion LUT move when one of the 4 targets is left out? (OpenCV, every 4th point per view; flat-field run data)
Methods: M1 5-coef, M2 k3 fixed.
usage: python jackknife.py <run_dir of calib_v3.small_target (with report/ErrorDotsReport.json)>"""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")
RUN = Path(sys.argv[1])
W, H = 5120, 2048
rep = json.load(open(RUN / "report" / "ErrorDotsReport.json", encoding="utf-8"))["debug"]
V = [(n.split("#")[1], np.ascontiguousarray(np.array(o, np.float32)[::4] / 1000.0), np.ascontiguousarray(np.array(i, np.float32).reshape(-1, 1, 2)[::4]))
     for n, o, i in zip(rep["names_detected"], rep["object_points"], rep["image_points"])]
gx, gy = np.meshgrid(np.linspace(0, W - 1, 64), np.linspace(0, H - 1, 26))
G = np.stack([gx.ravel(), gy.ravel()], 1).reshape(-1, 1, 2).astype(np.float64)


def calib(vs, flags):
    rms, K, D, rv, tv = cv2.calibrateCamera([v[1] for v in vs], [v[2] for v in vs], (W, H), None, None, flags=flags)
    Z = float(np.mean([np.ravel(t)[2] for t in tv]))
    return rms, K, D, Z


def ortho_map(K, D, Z):
    """image px -> position on the target plane (mm) at mean target distance Z: what the orthographic LUT encodes"""
    return cv2.undistortPoints(G, K, D).reshape(-1, 2) * Z


for name, flags in (("M1 5-coef", 0), ("M2 k3 fixed", cv2.CALIB_FIX_K3)):
    rmsF, KF, DF, ZF = calib(V, flags)
    mF = ortho_map(KF, DF, ZF)
    print(f"== {name}: full fx {KF[0,0]:.1f} cx {KF[0,2]:.1f} cy {KF[1,2]:.1f} Z {ZF:.2f} mm res {ZF/KF[0,0]*1000:.4f} um/px dist {np.round(DF.ravel(), 3).tolist()}")
    for hold in ("T045", "T135", "T225", "T315"):
        rms, K, D, Z = calib([v for v in V if v[0] != hold], flags)
        m = ortho_map(K, D, Z)
        d_all = np.hypot(*(m - mF).T) * 1000 / (ZF / KF[0, 0] * 1000)   # in px at the target
        A = np.hstack([m, np.ones((len(m), 1))]); X, *_ = np.linalg.lstsq(A, mF, rcond=None)
        d_na = np.hypot(*(A @ X - mF).T) * 1000 / (ZF / KF[0, 0] * 1000)
        print(f"   -{hold}: fx {K[0,0]:.1f} ({100*(K[0,0]/KF[0,0]-1):+.2f}%) cx {K[0,2]:.1f} cy {K[1,2]:.1f} Z {Z:.2f} res {Z/K[0,0]*1000:.4f} um/px "
              f"({100*((Z/K[0,0])/(ZF/KF[0,0])-1):+.3f}%) | LUT diff vs full: total max {d_all.max():.2f} px, non-affine max {d_na.max():.3f} px | dist {np.round(D.ravel(), 3).tolist()}")
