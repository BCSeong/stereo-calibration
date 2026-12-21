# -*- coding: utf-8 -*-
"""Is the large cross-validation error real or a PnP artefact? Calibrate halves with the repo's fast solver (M1),
then evaluate the other half with three pose estimates: (a) solvePnP ITERATIVE from scratch, (b) IPPE (planar) +
LM refine, (c) LM refine starting from the full-data calibration pose. Also per-target in-sample check.
usage: python crossval_check.py <run_dir of calib_v3.small_target (with report/ErrorDotsReport.json)>"""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root
from calib_v3.calibrate_points.fast_calib import fast_calibrate_camera
RUN = Path(sys.argv[1])
W, H = 5120, 2048
rep = json.load(open(RUN / "report" / "ErrorDotsReport.json", encoding="utf-8"))["debug"]
V = [(n.split("#")[1], np.array(o, np.float64) / 1000.0, np.array(i, np.float64).reshape(-1, 1, 2),
      np.array(r, np.float64).reshape(3, 1), np.array(t, np.float64).reshape(3, 1) / (1000.0 if abs(np.ravel(t)[2]) > 5000 else 1.0))
     for n, o, i, r, t in zip(rep["names_detected"], rep["object_points"], rep["image_points"], rep["rvecs"], rep["tvecs"])]


def calib(vs):
    # OpenCV (the fast solver does not converge on these subsets); every 4th point per view for speed, evaluation uses all
    obj = [v[1][::4].astype(np.float32) for v in vs]; img = [v[2][::4].astype(np.float32) for v in vs]
    rms, K, D, _, _ = cv2.calibrateCamera(obj, img, (W, H), None, None)
    return rms, K, D


def evaluate(K, D, vs):
    res = {"a_iterative": [], "b_ippe_refine": [], "c_refine_from_full": []}
    for tid, o, i, r0, t0 in vs:
        ok, r, t = cv2.solvePnP(o, i, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        res["a_iterative"].append(np.hypot(*(cv2.projectPoints(o, r, t, K, D)[0] - i).reshape(-1, 2).T))
        ok, r, t = cv2.solvePnP(o, i, K, D, flags=cv2.SOLVEPNP_IPPE)
        r, t = cv2.solvePnPRefineLM(o, i, K, D, r, t)
        res["b_ippe_refine"].append(np.hypot(*(cv2.projectPoints(o, r, t, K, D)[0] - i).reshape(-1, 2).T))
        r, t = cv2.solvePnPRefineLM(o, i, K, D, r0.copy(), t0.copy())
        res["c_refine_from_full"].append(np.hypot(*(cv2.projectPoints(o, r, t, K, D)[0] - i).reshape(-1, 2).T))
    out = {}
    for k, e in res.items():
        per_view = np.array([np.sqrt((x ** 2).mean()) for x in e]); a = np.concatenate(e)
        out[k] = f"RMS {np.sqrt((a**2).mean()):.3f} p99 {np.percentile(a, 99):.3f} | worst views {np.round(np.sort(per_view)[-3:], 2).tolist()}"
    return out


A = [v for v in V if v[0] in ("T045", "T225")]; B = [v for v in V if v[0] in ("T135", "T315")]
rmsA, KA, DA = calib(A); rmsB, KB, DB = calib(B); rmsF, KF, DF = calib(V)
print(f"in-sample RMS: A {rmsA:.4f}  B {rmsB:.4f}  full {rmsF:.4f} | fx A {KA[0,0]:.1f} B {KB[0,0]:.1f} full {KF[0,0]:.1f}")
for name, (K, D, vs) in {"A->B": (KA, DA, B), "B->A": (KB, DB, A)}.items():
    for k, s in evaluate(K, D, vs).items():
        print(f"{name} {k:20s} {s}")
# leave-one-target-out
for hold in ("T045", "T135", "T225", "T315"):
    tr = [v for v in V if v[0] != hold]; te = [v for v in V if v[0] == hold]
    rms, K, D = calib(tr)
    print(f"leave-out {hold}: train RMS {rms:.4f} | test {evaluate(K, D, te)['c_refine_from_full']}")
