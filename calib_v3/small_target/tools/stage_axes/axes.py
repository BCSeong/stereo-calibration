# -*- coding: utf-8 -*-
"""Stage X / Y / Z axis directions in the camera frame from the stereo-target scans (F:/captured_data/FVI/stereo_cal,
2026-12-14). Dots: python -m calib_v3.small_target on the frames of prep.py (<run>/report/ErrorDotsReport.json). Pose: solvePnP
with the production calibration (--calib, default recon/calibration/stereo/LotaCalibrationResult.json, ROI rows 1536..3583).
Per axis: joint line fit t = slope * s + offset_target (one offset per target) over the commanded position s [mm]
-> slope [camera mm / mm].

Output stage_axes.json (--out, default <run>/stage_axes.json; the production copy is recon/calibration/stage_axes.json):
  unit_vectors  : slope / |slope|, oriented so that the ideal component is positive (x -> camera +x = image u,
                  y -> camera +y = image v, z -> camera +z = away from the camera)
  stage_sign    : +1 if a commanded + move moves the target along that oriented vector, else -1
  scale         : |slope| (camera mm per commanded mm; target pitch 1.000 mm assumed)
  stage_axis_correction : 1000 * (unit_vector - ideal) [um per mm of commanded motion, camera frame]
Also <run>/poses.json (per-view pose of the views used).
usage: python axes.py <run_dir> [--calib LotaCalibrationResult.json] [--src CAPTURE_DIR] [--out stage_axes.json]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
MIN_PTS, MAX_REPROJ_PX, CLIP_SIGMA = 100, 0.5, 4.0


def commanded(SRC):
    """folder -> axis and commanded position [mm] of every frame (from capture_config.json / folder names)."""
    cx = json.loads((SRC / "Xscan" / "capture_config.json").read_text(encoding="utf-8"))
    x0, dx = int(cx["main_start_pos"]) / 1000, int(cx["main_scan_interval"]) / 1000
    x1 = int(cx["main_end_pos"]) / 1000
    step = -dx if x1 < x0 else dx
    zmap = {d.name.split("_")[0]: float(d.name.split("_")[1].removesuffix("mm")) for d in (SRC / "Zscan").glob("z*_*mm")}

    def pos(folder, frame):
        if folder == "x":
            return "x", x0 + (frame - 1) * step
        if folder.startswith("y"):
            return "y", int(folder[1:]) / 1000
        return "z", zmap[folder]
    return pos


def views(RUN, SRC):
    rep = json.loads((RUN / "report" / "ErrorDotsReport.json").read_text(encoding="utf-8"))["debug"]
    pos = commanded(SRC)
    out = []
    for name, op, ip in zip(rep["names_detected"], rep["object_points"], rep["image_points"]):
        path, tgt = name.split("#")
        folder = path.replace("\\", "/").split("/")[0]
        frame = int(re.findall(r"frame_+(\d+)", path)[0])
        axis, s = pos(folder, frame)
        out.append(dict(axis=axis, s=s, folder=folder, frame=frame, target=tgt,
                        obj=np.ascontiguousarray(np.array(op, np.float64) / 1000.0),          # um -> mm
                        img=np.ascontiguousarray(np.array(ip, np.float64).reshape(-1, 1, 2))))
    return out


def fit_axis(vs):
    """Joint fit t = a * s + b_target; iterative clip of views whose residual > CLIP_SIGMA * rms. Returns dict."""
    keep = np.ones(len(vs), bool)
    tg = sorted({v["target"] for v in vs})
    for _ in range(3):
        sel = [v for v, k in zip(vs, keep) if k]
        tsel = sorted({v["target"] for v in sel})
        A = np.zeros((len(sel), 1 + len(tsel)))
        A[:, 0] = [v["s"] for v in sel]
        for i, v in enumerate(sel):
            A[i, 1 + tsel.index(v["target"])] = 1
        T = np.array([v["t"] for v in sel])
        coef, *_ = np.linalg.lstsq(A, T, rcond=None)
        res = T - A @ coef
        rn = np.linalg.norm(res, axis=1)
        rms = np.sqrt(np.mean(rn ** 2))
        allres = np.array([np.linalg.norm(v["t"] - (coef[0] * v["s"] + (coef[1 + tsel.index(v["target"])] if v["target"] in tsel else 0)))
                           if v["target"] in tsel else np.inf for v in vs])
        new = allres <= CLIP_SIGMA * rms
        if (new == keep).all():
            break
        keep = new
    dof = max(len(sel) - A.shape[1], 1)
    sig = np.sqrt(np.sum(res ** 2, 0) / dof)                       # per component [mm]
    cov = np.linalg.inv(A.T @ A)[0, 0]
    se = sig * np.sqrt(cov)                                        # slope standard error per component [mm/mm]
    s = np.array([v["s"] for v in sel])
    return dict(slope=coef[0], slope_se=se, resid_rms_um=1000 * float(rms), resid_rms_xyz_um=(1000 * np.sqrt(np.mean(res ** 2, 0))).tolist(),
                frames=len({(v["folder"], v["frame"]) for v in sel}), views=len(sel), targets=tsel, rejected=int((~keep).sum()),
                span_mm=[float(s.min()), float(s.max())], all_targets=tg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="calib_v3.small_target output folder of the stage-axis frames (report/ErrorDotsReport.json)")
    ap.add_argument("--calib", type=Path, default=Path(r"D:\LOTA\real_time\captured_data\FVI\recon\calibration\stereo\LotaCalibrationResult.json"),
                    help="calibration whose K / distortion / transport are used (default: %(default)s)")
    ap.add_argument("--src", type=Path, default=Path(r"F:\captured_data\FVI\stereo_cal"),
                    help="capture folder: Xscan/capture_config.json and the Zscan folder names (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=None, help="output stage_axes.json (default: <run>/stage_axes.json)")
    args = ap.parse_args()
    RUN, SRC = args.run, args.src
    calres = json.loads(args.calib.read_text(encoding="utf-8"))
    K, D = np.array(calres["camera_matrix"]), np.array(calres["distortion"])
    vs = views(RUN, SRC)
    good = []
    for v in vs:
        if len(v["obj"]) < MIN_PTS:
            continue
        ok, r, t = cv2.solvePnP(v["obj"], v["img"], K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(v["obj"], r, t, K, D)
        v["reproj"] = float(np.sqrt(np.mean(np.sum((proj - v["img"]) ** 2, -1))))
        v["t"] = t.ravel()
        if ok and v["reproj"] <= MAX_REPROJ_PX:
            good.append(v)
    print(f"views {len(vs)}, used {len(good)} (>= {MIN_PTS} dots, reprojection <= {MAX_REPROJ_PX} px)")
    ideal = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
    out = {"stage_axis_correction": {}, "units": "um per mm of commanded motion, camera frame",
           "unit_vectors": {}, "stage_sign": {}, "scale": {}, "scale_se": {}, "slope_se_um_per_mm": {},
           "residual_rms_um": {}, "frames_used": {}, "views_used": {}, "commanded_span_mm": {}, "targets": {}}
    fits = {}
    for ax in "xyz":
        f = fit_axis([v for v in good if v["axis"] == ax])
        fits[ax] = f
        a = f["slope"]
        scale = float(np.linalg.norm(a))
        u = a / scale
        k = int(np.argmax(ideal[ax]))
        sign = 1 if u[k] > 0 else -1
        u = sign * u
        out["unit_vectors"][ax] = u.tolist()
        out["stage_sign"][ax] = sign
        out["scale"][ax] = scale
        out["scale_se"][ax] = float(abs(f["slope_se"][k]))
        out["stage_axis_correction"][ax] = (1000 * (u - ideal[ax])).tolist()
        out["slope_se_um_per_mm"][ax] = (1000 * f["slope_se"]).tolist()
        out["residual_rms_um"][ax] = f["resid_rms_um"]
        out["frames_used"][ax] = f["frames"]
        out["views_used"][ax] = f["views"]
        out["commanded_span_mm"][ax] = f["span_mm"]
        out["targets"][ax] = f["targets"]
        print(f"{ax}: frames {f['frames']} views {f['views']} (rejected {f['rejected']}) span {f['span_mm']} mm targets {f['targets']}")
        print(f"   unit {np.round(u, 6)}  sign {sign:+d}  scale {scale:.5f} (se {out['scale_se'][ax]:.5f})")
        print(f"   correction {np.round(1000 * (u - ideal[ax]), 2)} um/mm  slope se {np.round(1000 * f['slope_se'], 2)} um/mm  resid {f['resid_rms_um']:.1f} um")
    ux, uy, uz = (np.array(out["unit_vectors"][a]) for a in "xyz")
    nonorth = 90 - np.degrees(np.arccos(abs(ux @ uy)))
    in_plane = 90 - np.degrees(np.arccos(abs(ux[:2] @ uy[:2]) / np.linalg.norm(ux[:2]) / np.linalg.norm(uy[:2])))
    tr = np.array(calres["transport"])
    tr = tr * np.sign(tr[0])
    cmp_ = {
        "xy_nonorthogonality_deg_3d": float(nonorth),
        "xy_nonorthogonality_deg_image_plane": float(in_plane),
        "xy_nonorthogonality_deg_previous_image_shift": 0.014,
        "z_lateral_um_per_mm": [1000 * uz[0], 1000 * uz[1]],
        "z_lateral_um_per_mm_previous": [3.71, -2.22],
        "z_tilt_deg": float(np.degrees(np.arccos(uz[2]))),
        "x_vs_production_transport_deg": float(np.degrees(np.arccos(min(1.0, abs(ux @ tr) / np.linalg.norm(tr))))),
        "production_transport_oriented": tr.tolist(),
    }
    out["comparison"] = cmp_
    print("comparison:", json.dumps(cmp_, indent=1))
    out["source"] = f"{SRC} 2026-12-14 (Xscan 140 frames, Yscan 35 lanes, Zscan 7 levels)"
    out["conventions"] = ("camera frame of the production calibration (recon/calibration/stereo, ROI rows 1536..3583): "
                          "x = image u (columns, feed direction), y = image v (rows, lane direction), z = optical axis, "
                          "+z = away from the camera. unit_vectors oriented along +x / +y / +z; stage_sign = sign of the "
                          "camera motion of the target for a + commanded move (z: +1 = target moves away). "
                          "stage_axis_correction = 1000 * (unit_vector - ideal axis) [um/mm], direction only; scale separate "
                          "(target pitch 1.000 mm assumed, so a common scale error of all axes points to the target pitch).")
    out["notes"] = ("Xscan/Yscan actual Z not recorded (GUI before the current_position_mm fix; config z_start 15.0 is only the "
                    "Z-scan entry) - irrelevant for directions (PnP gives 3D). Xscan positions = 335 - 2.3 (k - 1) mm "
                    "(external trigger, constant trigger offset does not change the slope). Zscan has 7 points (5 mm steps): "
                    "see slope_se_um_per_mm and residual_rms_um. Pose: solvePnP per (image, target), views with "
                    f">= {MIN_PTS} dots and reprojection <= {MAX_REPROJ_PX} px; joint line fit with one offset per target, "
                    f"views beyond {CLIP_SIGMA} x rms rejected. Script: stereo-calibration/calib_v3/small_target/tools/stage_axes/axes.py")
    dst = args.out or RUN / "stage_axes.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RUN / "poses.json").write_text(json.dumps([dict(axis=v["axis"], s=v["s"], folder=v["folder"], frame=v["frame"], target=v["target"],
                                                      n=len(v["obj"]), reproj=v["reproj"], t=v["t"].tolist()) for v in good], indent=0), encoding="utf-8")
    print("saved", dst)
