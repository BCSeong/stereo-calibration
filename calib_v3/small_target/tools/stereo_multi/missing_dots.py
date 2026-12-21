# -*- coding: utf-8 -*-
"""Why are dots missing (visible in the image but without an ID)?
Expected positions: project each target's full key set (union of all keys ever detected for that target)
with the FULL calibration (K, dist) and the view's rvec/tvec (<run_dir>). For every expected-but-unassigned key:
  A) a detected blob is there            -> lost in grid growth or in the final 6-sigma pruning
     (decided by re-running growth with pruning disabled)
  B) no detected blob, but a contour     -> rejected by a blob filter (area / fill / eccentricity) or by the FNN filter
  C) no contour at all                   -> not segmented by the global Otsu binarisation (merged / too faint)
Also: ID-shift check = |detected - predicted| for every assigned dot (an ID shift would be ~1 pitch = 43 px).
--flatfield: detect on the flat-fielded image (calib_v3.small_target.detector.flatfield_normalize, kernel 45 px).
usage: python missing_dots.py <run_dir> <input_dir with frame_NNNNNN.png> <frames, comma separated> [--flatfield] [--out JSON]
       (default --out: <run_dir>/missing_dots_<0|1>_<first>_<last>.json, 1 = --flatfield)"""
import sys, json, argparse
from dataclasses import replace
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np, cv2
from scipy.spatial import cKDTree
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root
from calib_v3.utils.types import AppConfig, merge_config_from_app
from calib_v3.utils.config import GridConfig, AffineCandidateConfig, ScoringConfig
from calib_v3.small_target.detector import MultiTargetDetector, SmallTargetBlobConfig, flatfield_normalize
import logging; logging.disable(logging.CRITICAL)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run", type=Path, help="calib_v3.small_target output folder (report/ErrorDotsReport.json, LotaCalibrationResult.json)")
ap.add_argument("input", type=Path, help="folder with the calibration input frame_NNNNNN.png")
ap.add_argument("frames", help="frame numbers, comma separated, e.g. 26,62,125")
ap.add_argument("--flatfield", action="store_true", help="flat-field the image before detection")
ap.add_argument("--out", type=Path, default=None, help="output JSON")
args = ap.parse_args()
RUN = args.run
rep = json.load(open(RUN / "report" / "ErrorDotsReport.json", encoding="utf-8"))["debug"]
cal = json.load(open(next(RUN.rglob("LotaCalibrationResult.json")), encoding="utf-8"))
K, DIST = np.array(cal["camera_matrix"], float), np.array(cal["distortion"], float)
PITCH = 1000.0
blob = 22.0
app = AppConfig(src=RUN, dst=RUN, debug_dir=RUN)
app.dot_pitch_um, app.blob_dia_in_px = PITCH, blob
app.max_area, app.min_area = 4.0 * 3.14 * (blob / 2) ** 2, 0.60 * 3.14 * (blob / 2) ** 2
BC, GC = merge_config_from_app(app, SmallTargetBlobConfig()), merge_config_from_app(app, GridConfig())
AC, SC = merge_config_from_app(app, AffineCandidateConfig()), merge_config_from_app(app, ScoringConfig())
det = MultiTargetDetector(BC, GC, AC, SC, RUN)
det_noprune = MultiTargetDetector(BC, GC, AC, replace(SC, sigma_prune=1e9), RUN)
W, H, MARGIN = 5120, 2048, 14

views = defaultdict(list)  # frame -> [(tid, keys, img_pts, rvec, tvec)]
full_keys = defaultdict(set)
for name, op, ip, rv, tv in zip(rep["names_detected"], rep["object_points"], rep["image_points"], rep["rvecs"], rep["tvecs"]):
    frame = int(name.split("frame_")[1][:6]); tid = name.split("#")[1]
    keys = [tuple(k) for k in np.rint(np.array(op)[:, :2] / PITCH).astype(int)]
    views[frame].append((tid, keys, np.array(ip, float).reshape(-1, 2), np.array(rv, float), np.array(tv, float)))
    full_keys[tid].update(keys)

def contour_reason(binimg, p):
    """which detect_blobs filter would reject the contour nearest to p (or 'no contour')"""
    x, y = int(round(p[0])), int(round(p[1]))
    x0, y0 = max(0, x - 40), max(0, y - 40)
    roi = binimg[y0:y + 41, x0:x + 41]
    cnts, _ = cv2.findContours(roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best, bd = None, 1e9
    for c in cnts:
        M = cv2.moments(c)
        if M["m00"] <= 0: continue
        cx, cy = M["m10"] / M["m00"] + x0, M["m01"] / M["m00"] + y0
        d = np.hypot(cx - p[0], cy - p[1])
        if d < bd: best, bd = c, d
    if best is None or bd > 10:
        return "C:no_contour"
    a = cv2.contourArea(best)
    if len(best) < max(4, int(np.sqrt(BC.min_area) * 0.5)): return "B:prefilter_len"
    if a < BC.min_area: return f"B:area_small({a:.0f}<{BC.min_area:.0f})"
    if BC.max_area and a > BC.max_area: return f"B:area_large({a:.0f}>{BC.max_area:.0f})"
    (_, _), r = cv2.minEnclosingCircle(best)
    if a / (np.pi * r * r) < BC.min_fill: return "B:fill"
    if len(best) >= 5:
        (_, _), (MA, ma), _ = cv2.fitEllipse(best)
        if min(MA, ma) / max(MA, ma) < np.sqrt(1 - BC.max_eccentricity ** 2): return "B:eccentricity"
    return "B:fnn_or_merge"

frames = [int(a) for a in args.frames.split(",")]
summary = {}
for f in frames:
    gray = cv2.imread(str(args.input / f"frame_{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
    if args.flatfield:  # flat-field: background = closing (removes dark dots) + blur, then gray / background
        gray = flatfield_normalize(gray, int(2 * blob) | 1)
    res = det.run_on_image_multi(Path(f"frame_{f:06d}.png"), gray)
    res_np = {r.target_id: r for r in det_noprune.run_on_image_multi(Path(f"frame_{f:06d}.png"), gray)}
    pts = res[0].points_xy
    tree = cKDTree(pts)
    _, binimg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binimg = 255 - binimg  # dots (dark) as foreground for findContours
    rec = {"targets": {}}
    res_by = {r.target_id: r for r in res}
    for tid, keys, ip, rv, tv in views.get(f, []):
        # assigned = THIS run's detection (flat-field or not), expected = calibration projection
        det_grid = res_by[tid].grid_assign if tid in res_by else {}
        allk = sorted(full_keys[tid] | set(det_grid))
        obj = np.array([[u * PITCH, v * PITCH, 0.0] for u, v in allk])
        pred, _ = cv2.projectPoints(obj, rv, tv, K, DIST); pred = pred.reshape(-1, 2)
        inside = (pred[:, 0] > MARGIN) & (pred[:, 0] < W - MARGIN) & (pred[:, 1] > MARGIN) & (pred[:, 1] < H - MARGIN)
        assigned = set(det_grid)
        # ID-shift check on assigned dots (an ID shift would be ~1 pitch = 43 px)
        kp = dict(zip(allk, pred))
        dev = np.array([np.hypot(*(pts[i] - kp[k])) for k, i in det_grid.items()]) if det_grid else np.zeros(1)
        reasons, xs = Counter(), defaultdict(list)
        np_grid = res_np.get(tid).grid_assign if tid in res_np else {}
        for k, p, ok in zip(allk, pred, inside):
            if not ok or k in assigned: continue
            d, j = tree.query(p)
            if d <= 6:
                r = "A:pruned_6sigma" if np_grid.get(k) == j else "A:growth_not_reached"
            else:
                r = contour_reason(binimg, p)
            key = r.split("(")[0]
            reasons[key] += 1; xs[key].append(float(p[0]))
        rec["targets"][tid] = {"assigned": len(assigned), "assigned_in_report": len(keys), "expected_inside": int(inside.sum()),
                               "missing": int(sum(reasons.values())), "reasons": dict(reasons),
                               "missing_x_ranges": {k: [round(min(v)), round(max(v))] for k, v in xs.items()},
                               "id_shift_dev_px_max": round(float(dev.max()), 2), "n_dev_gt_10px": int((dev > 10).sum())}
    summary[f] = rec
    print(f, json.dumps(rec, ensure_ascii=False), flush=True)
out = args.out or RUN / f"missing_dots_{int(args.flatfield)}_{frames[0]}_{frames[-1]}.json"
json.dump(summary, open(out, "w"), indent=1)
