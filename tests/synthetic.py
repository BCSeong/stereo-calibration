# -*- coding: utf-8 -*-
"""Synthetic calibration views for the tests: a 20 x 16 dot grid (pitch 1 mm) projected with known K, distortion and
poses (3 tilts = 3 folders, 5 x-steps of 2 mm each, Z = 50 mm), plus Gaussian noise on the dot positions.
Imports no calib_v3 entry module (calib_v3.main, calib_v3.small_target.main), so a test can still run those with runpy.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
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
    """{(folder name, file name): image points (N, 2) float32} in view order; noise 3 px on the outlier views,
    0.05 px on the others (RMS 0.07 px without outliers, 1.56 px with OUTLIER_VIEWS)."""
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


def detection_result(points, target_id=None):
    """A successful DetectionResult (TargetDetectionResult if target_id is given) with every dot of the grid."""
    res = DetectionResult(Tc=np.eye(2, 3), center_index=0,
                          grid_assign={(int(u), int(v)): i for i, (u, v) in enumerate(UV)},
                          points_xy=points, diameters=np.full(len(UV), 22.0),
                          chosen_triplet=(0, 1, 2), all_keypoints=[])
    if target_id is not None:
        res = TargetDetectionResult(**{k: getattr(res, k) for k in res.__dataclass_fields__}, target_id=target_id)
    return res
