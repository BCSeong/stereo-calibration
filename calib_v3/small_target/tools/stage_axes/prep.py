# -*- coding: utf-8 -*-
"""Stage-axis stereo-target captures (F:/captured_data/FVI/stereo_cal, 2026-12-14) -> mono8 PNG, centre 2048 rows
(rows 1536..3583 = ROI of the production calibration).
  Xscan/frame__NNNNNN.bmp                          -> <dst>/x/frame__NNNNNN.png
  Yscan/multi_lane_y_YYYYYYum/frame__000001_*.bmp  -> <dst>/yYYYYYY/frame__000001.png
  Zscan/zNN_Z.ZZZZmm/frame__000001_*.bmp           -> <dst>/zNN/frame__000001.png
Stage axes (recon/calibration/stage_axes.json), from the repo root:
  python calib_v3/small_target/tools/stage_axes/prep.py <work>/input
  python -m calib_v3.small_target <work>/input <work>/out -p 1000 -b 22 --flatfield      (answer the two prompts: n, n)
  python calib_v3/small_target/tools/stage_axes/axes.py <work>/out
Python: the calibration step needs lota_tools/.venv39 (OpenCV 4.10). The stage_axes.json of 2026-12-14 was made with
prep.py and axes.py run by Python 3.11 / OpenCV 5.0 (BayerGB2GRAY differs by +-1 grey level from 4.10, solvePnP by
~1e-5); with .venv39 for all three steps the corrections change by <= 0.0013 um/mm (slope s.e. 0.01-0.23 um/mm).
usage: python prep.py <dst_dir> [--src SRC_DIR]"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dst", type=Path, help="output folder (calibration input, e.g. <work>/input)")
ap.add_argument("--src", type=Path, default=Path(r"F:\captured_data\FVI\stereo_cal"),
                help="capture folder with Xscan / Yscan / Zscan (default: %(default)s)")
args = ap.parse_args()
SRC, DST = args.src, args.dst


def one(args):
    p, out = args
    g = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), cv2.COLOR_BayerGB2GRAY)
    H = g.shape[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.ascontiguousarray(g[H // 2 - 1024:H // 2 + 1024]))


jobs = [(p, DST / "x" / (p.stem + ".png")) for p in sorted((SRC / "Xscan").glob("frame__*.bmp"))]
for d in sorted((SRC / "Yscan").glob("multi_lane_y_*um")):
    y = d.name.split("_y_")[1].removesuffix("um")
    jobs += [(p, DST / f"y{y}" / "frame__000001.png") for p in sorted(d.glob("frame__*.bmp"))[:1]]
for d in sorted((SRC / "Zscan").glob("z*_*mm")):
    jobs += [(p, DST / d.name.split("_")[0] / "frame__000001.png") for p in sorted(d.glob("frame__*.bmp"))[:1]]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(one, jobs))
print(len(jobs), "frames")
