# -*- coding: utf-8 -*-
"""Quick check of MultiTargetDetector.run_on_image_multi against the single-target run_on_image on a few prepared frames.
usage: python quick_multi.py <input_dir with frame_NNNNNN.png> <frame numbers...>"""
import sys, logging
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root
from calib_v3.utils.types import AppConfig, merge_config_from_app
from calib_v3.utils.config import GridConfig, AffineCandidateConfig, ScoringConfig
from calib_v3.utils.logger import get_logger
from calib_v3.small_target.detector import MultiTargetDetector, SmallTargetBlobConfig

IN = Path(sys.argv[1])
blob = 22.0
app = AppConfig(src=IN, dst=Path("."), debug_dir=Path("."))
app.dot_pitch_um, app.blob_dia_in_px = 1000.0, blob
app.max_area, app.min_area = 4.0 * 3.14 * (blob / 2) ** 2, 0.60 * 3.14 * (blob / 2) ** 2
det = MultiTargetDetector(*(merge_config_from_app(app, c()) for c in (SmallTargetBlobConfig, GridConfig, AffineCandidateConfig, ScoringConfig)), app.debug_dir)
lg = get_logger(); lg.setLevel(logging.INFO)
h = logging.StreamHandler(sys.stdout); h.setLevel(logging.INFO); lg.addHandler(h)
for f in sys.argv[2:]:
    p = IN / f"frame_{int(f):06d}.png"
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    single = det.run_on_image(p, g)
    multi = det.run_on_image_multi(p, g)
    print(f, "single n=", len(single.grid_assign), "u-dir", MultiTargetDetector.target_id_from_Tc(single.Tc) if single.Tc is not None else None,
          "| multi:", [(r.target_id, len(r.grid_assign)) for r in multi])
