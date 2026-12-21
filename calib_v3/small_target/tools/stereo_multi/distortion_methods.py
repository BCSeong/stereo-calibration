# -*- coding: utf-8 -*-
"""Which distortion estimate is least sensitive to the data? (the product is a LUT, so judge the mapping, not coefficients)
Data: views (image, target) of the flat-field multi-target run: object points (um), image points (px).
Methods
  M1  OpenCV 5-coef (k1,k2,p1,p2,k3)                       = current tool
  M2  OpenCV 4-coef, k3 fixed to 0
  M3  M2 + smooth residual field: Chebyshev polynomial dX(x,y), dY(x,y) (deg DX in x, DY in y) fitted to all
      residuals (observed - projected) in distorted image coordinates; observations are corrected by the field
      and poses re-estimated (solvePnP), 3 iterations. Field = what the radial/tangential model cannot follow.
Evaluation
  split halves by target: A = {T045, T225}, B = {T135, T315} (each half sweeps the whole FOV)
  (1) repeatability: undistorted position of a 64x26 image grid from A vs from B, after removing the best affine
      (K/pose absorb an affine) -> non-affine difference (px). Smaller = less data-sensitive LUT
  (2) cross-validation: calibrate on A, re-estimate poses of B views with A's model (PnP), RMS on B (and B->A)
  (3) full-data residual RMS by image region
usage: python distortion_methods.py <run_dir of calib_v3.small_target (with report/ErrorDotsReport.json)>"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")
RUN = Path(sys.argv[1])
DX, DY = 8, 4
W, H = 5120, 2048
rep = json.load(open(RUN / "report" / "ErrorDotsReport.json", encoding="utf-8"))["debug"]
views = []
for n, op, ip in zip(rep["names_detected"], rep["object_points"], rep["image_points"]):
    views.append((n.split("#")[1], np.array(op, np.float32) / 1000.0, np.array(ip, np.float32).reshape(-1, 1, 2)))
A = [v for v in views if v[0] in ("T045", "T225")]
B = [v for v in views if v[0] in ("T135", "T315")]
print(f"views {len(views)}  A {len(A)}  B {len(B)}", flush=True)


def cheb_design(xy):
    x = 2 * xy[:, 0] / (W - 1) - 1; y = 2 * xy[:, 1] / (H - 1) - 1
    Tx = np.polynomial.chebyshev.chebvander(x, DX); Ty = np.polynomial.chebyshev.chebvander(y, DY)
    return np.einsum("ni,nj->nij", Tx, Ty).reshape(len(xy), -1)


class Field:
    def __init__(self, coef=None): self.coef = coef
    def __call__(self, xy):
        if self.coef is None: return np.zeros_like(xy)
        return cheb_design(xy) @ self.coef


def calibrate(vs, method):
    obj = [v[1] for v in vs]; img = [v[2] for v in vs]
    flags = cv2.CALIB_FIX_K3 if method in ("M2", "M3") else 0
    rms, K, D, rv, tv = cv2.calibrateCamera(obj, img, (W, H), None, None, flags=flags)
    field = Field()
    if method == "M3":
        for it in range(3):
            obs = np.vstack([i.reshape(-1, 2) for i in img]).astype(np.float64)
            proj = np.vstack([cv2.projectPoints(o, r, t, K, D)[0].reshape(-1, 2) for o, r, t in zip(obj, rv, tv)])
            # field is defined at the observed (distorted) position: observed = projected + field(observed)
            Xd = cheb_design(obs)
            coef, *_ = np.linalg.lstsq(Xd, obs - proj + field(obs), rcond=None)
            field = Field(coef)
            corr = [(i.reshape(-1, 2) - field(i.reshape(-1, 2).astype(np.float64))).astype(np.float32).reshape(-1, 1, 2) for i in img]
            rms, K, D, rv, tv = cv2.calibrateCamera(obj, corr, (W, H), K, D, flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS)
    return {"K": K, "D": D, "field": field, "rms": rms, "rv": rv, "tv": tv}


def undistort(model, pts):
    p = pts - model["field"](pts)
    return cv2.undistortPoints(p.reshape(-1, 1, 2), model["K"], model["D"]).reshape(-1, 2)  # normalized


def eval_on(model, vs):
    errs = []
    for _, o, i in vs:
        ii = i.reshape(-1, 2).astype(np.float64)
        corr = (ii - model["field"](ii)).astype(np.float32).reshape(-1, 1, 2)
        ok, r, t = cv2.solvePnP(o, corr, model["K"], model["D"], flags=cv2.SOLVEPNP_ITERATIVE)
        pr = cv2.projectPoints(o, r, t, model["K"], model["D"])[0].reshape(-1, 2) + model["field"](ii)
        errs.append(np.hypot(*(pr - ii).T))
    e = np.concatenate(errs)
    return float(np.sqrt((e ** 2).mean())), float(np.percentile(e, 99))


gx, gy = np.meshgrid(np.linspace(0, W - 1, 64), np.linspace(0, H - 1, 26))
G = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
results = {}
for method in ("M1", "M2", "M3"):
    t0 = time.time()
    mA, mB = calibrate(A, method), calibrate(B, method)
    uA, uB = undistort(mA, G) * mA["K"][0, 0], undistort(mB, G) * mA["K"][0, 0]   # same pixel scale
    # remove best affine between the two undistorted grids (absorbed by K / pose)
    M = np.hstack([uB, np.ones((len(uB), 1))]); X, *_ = np.linalg.lstsq(M, uA, rcond=None)
    d = np.hypot(*(uA - M @ X).T)
    edge = (G[:, 0] < 600) | (G[:, 0] >= 4520)
    cvA, cvB = eval_on(mA, B), eval_on(mB, A)
    full = calibrate(views, method)
    results[method] = full
    print(f"{method}: split-half non-affine LUT difference median {np.median(d):.3f} p95 {np.percentile(d, 95):.3f} max {d.max():.3f} px "
          f"(edges max {d[edge].max():.3f}) | cross-val RMS A->B {cvA[0]:.3f} (p99 {cvA[1]:.3f}) B->A {cvB[0]:.3f} (p99 {cvB[1]:.3f}) px "
          f"| full-data RMS {full['rms']:.4f} | dist A {np.round(mA['D'].ravel(), 3).tolist()} B {np.round(mB['D'].ravel(), 3).tolist()} "
          f"| {time.time() - t0:.0f}s", flush=True)
# full-data residual by region for each method
for method, m in results.items():
    rr, xx = [], []
    for (tid, o, i), r, t in zip(views, m["rv"], m["tv"]):
        ii = i.reshape(-1, 2).astype(np.float64)
        pr = cv2.projectPoints(o, r, t, m["K"], m["D"])[0].reshape(-1, 2) + m["field"](ii)
        rr.append(np.hypot(*(pr - ii).T)); xx.append(ii[:, 0])
    rr, xx = np.concatenate(rr), np.concatenate(xx)
    s = " | ".join(f"{lab} RMS {np.sqrt((rr[msk] ** 2).mean()):.3f} p99 {np.percentile(rr[msk], 99):.3f}"
                   for lab, msk in (("left", xx < 600), ("centre", (xx >= 600) & (xx < 4520)), ("right", xx >= 4520)))
    print(f"{method} full-data residual: {s}", flush=True)
