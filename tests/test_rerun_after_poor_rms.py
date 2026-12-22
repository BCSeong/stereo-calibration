# -*- coding: utf-8 -*-
"""Re-calibration after a poor RMS (no --save_debug, prompt answered y) must still save the results.

Bug (calib_v3.main and its copy calib_v3.small_target.main): the re-run branch compared STATE.reprojected, which is
only set later (convert_and_update_runtime_state), so `None <= 0.5` raised TypeError, the run ended with
"[EXCEPTION] Calibration failed" and nothing was saved.

Synthetic data, no image files: detection (iter_detections / iter_detections_multi) is replaced by projected dot grids
(known K, distortion and poses, 3 tilts x 5 x-steps). Everything after detection is the real code: calibrate_shared,
outlier removal, transport, LUT, saving. Cases per entry:
  normal : noise 0.05 px, RMS <= 0.5 -> no re-run prompt, results saved
  re-run : 2 of 15 views with 3 px noise, RMS > 0.5 -> prompt answered y -> the 2 views are removed, results saved
usage (repo root): python tests/test_rerun_after_poor_rms.py   (also collected by pytest)
"""
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
import calib_v3.main as calib_main
import calib_v3.small_target.main as small_main
from calib_v3.get_points.three_dots import DetectionResult
from calib_v3.small_target.detector import TargetDetectionResult

H, W = 1024, 1280
K = np.array([[1500.0, 0.0, 640.0], [0.0, 1500.0, 512.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.05, 0.02, 0.0, 0.0, 0.0])
UV = np.array([(u, v) for v in range(16) for u in range(20)])        # 20 x 16 dots, pitch 1 mm
OBJ_MM = np.c_[UV.astype(np.float64), np.zeros(len(UV))]
TILTS = [(0.25, 0.0), (-0.2, 0.25), (0.1, -0.3)]                     # rad (about x, y), one folder each
STEPS = 5                                                            # x steps of 2 mm per folder, Z = 50 mm
OUTLIER_VIEWS = (3, 10)                                              # view index = folder * STEPS + step


def make_views(outliers):
    """{(folder name, file name): image points (N, 2) float32} in view order."""
    rng = np.random.default_rng(0)
    views = {}
    for f, (rx, ry) in enumerate(TILTS):
        rvec = np.array([rx, ry, 0.0])
        R, _ = cv2.Rodrigues(rvec)
        for k in range(STEPS):
            tvec = -R @ OBJ_MM.mean(0) + np.array([(k - 2) * 2.0, 0.0, 50.0])
            pts, _ = cv2.projectPoints(OBJ_MM, rvec, tvec, K, DIST)
            sigma = 3.0 if (f * STEPS + k) in outliers else 0.05
            views[(f"_{f + 1}", f"frame_{k:03d}.png")] = (pts.reshape(-1, 2) + rng.normal(0, sigma, (len(UV), 2))).astype(np.float32)
    return views


def fake_detections(views, target_id=None):
    """Replacement for iter_detections / iter_detections_multi: same signature, yields (path, shape, result)."""
    def it(det, images, workers, keep_debug_image=False):
        for p in images:
            res = DetectionResult(Tc=np.eye(2, 3), center_index=0,
                                  grid_assign={(int(u), int(v)): i for i, (u, v) in enumerate(UV)},
                                  points_xy=views[(p.parent.name, p.name)], diameters=np.full(len(UV), 22.0),
                                  chosen_triplet=(0, 1, 2), all_keypoints=[])
            if target_id is not None:
                res = TargetDetectionResult(**{k: getattr(res, k) for k in res.__dataclass_fields__}, target_id=target_id)
            yield p, (H, W), res
    return it


def run_case(entry, outliers, answers):
    """Run entry.run on the synthetic views with the interactive answers; return (STATE, dst, prompts asked, log text)."""
    tmp = Path(tempfile.mkdtemp(prefix="calib_v3_test_"))
    try:
        src, dst = tmp / "src", tmp / "out"
        views = make_views(outliers)
        for folder, name in views:  # placeholder files: run() lists the images, the fake detection never reads them
            (src / folder).mkdir(parents=True, exist_ok=True)
            (src / folder / name).touch()
        asked = []

        def fake_input(prompt=""):
            asked.append(prompt)
            assert len(asked) <= len(answers), f"unexpected prompt #{len(asked)}"
            return answers[len(asked) - 1]

        if entry is calib_main:
            patch = mock.patch.object(calib_main, "iter_detections", fake_detections(views))
        else:
            patch = mock.patch.object(small_main, "iter_detections_multi", fake_detections(views, "T000"))
        with patch, mock.patch("builtins.input", fake_input):
            state = entry.run([str(src), str(dst), "-p", "1000", "-b", "22", "--workers", "1"])
        for h in logging.getLogger("calib_v3").handlers:  # release calibration.log (Windows) before rmtree
            h.close()
        log = (dst / "report" / "calibration.log").read_text(encoding="utf-8")
        result = json.loads((dst / "LotaCalibrationResult.json").read_text(encoding="utf-8")) \
            if (dst / "LotaCalibrationResult.json").exists() else None
        return state, result, asked, log
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_normal(entry):
    state, result, asked, log = run_case(entry, outliers=(), answers=["n", "n"])
    assert "[EXCEPTION]" not in log, log[log.find("[EXCEPTION]"):][:300]
    assert len(asked) == 2, asked                                  # no re-run prompt
    assert result is not None, "LotaCalibrationResult.json not written"
    assert state.reprojected <= 0.5 and len(state.CALIB_RESULT.kept_indices) == len(TILTS) * STEPS
    return state.reprojected


def check_rerun(entry):
    state, result, asked, log = run_case(entry, outliers=OUTLIER_VIEWS, answers=["n", "n", "y"])
    assert len(asked) == 3, asked                                  # the re-run prompt was asked and answered y
    assert "[EXCEPTION]" not in log, log[log.find("[EXCEPTION]"):][:300]
    assert result is not None, "LotaCalibrationResult.json not written"
    first = float(log.split("[INFO] Reprojection error: ")[1].split()[0])
    kept = state.CALIB_RESULT.kept_indices
    assert first > 0.5, first                                      # the re-run branch was really taken
    assert sorted(set(range(len(TILTS) * STEPS)) - set(kept)) == list(OUTLIER_VIEWS), kept
    assert state.reprojected <= 0.5 and result["error"]["reprojected"] == state.reprojected
    return first, state.reprojected


def test_main_normal():
    check_normal(calib_main)


def test_main_rerun():
    check_rerun(calib_main)


def test_small_target_normal():
    check_normal(small_main)


def test_small_target_rerun():
    check_rerun(small_main)


if __name__ == "__main__":
    failed = 0
    for name, fn, entry in (("calib_v3.main normal", check_normal, calib_main),
                            ("calib_v3.main re-run", check_rerun, calib_main),
                            ("calib_v3.small_target normal", check_normal, small_main),
                            ("calib_v3.small_target re-run", check_rerun, small_main)):
        try:
            out = fn(entry)
            print(f"PASS  {name}: RMS {out}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)
