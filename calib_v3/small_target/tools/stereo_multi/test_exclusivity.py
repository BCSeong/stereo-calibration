# -*- coding: utf-8 -*-
"""Force an overlap between the two targets of one frame and check that run_on_image_multi removes the shared blobs
from every target. usage: python test_exclusivity.py <two-target frame, e.g. <work>/input/_1/frame_000061.png>"""
import sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root
from calib_v3.utils.types import AppConfig, merge_config_from_app
from calib_v3.utils.config import GridConfig, AffineCandidateConfig, ScoringConfig
from calib_v3.small_target.detector import MultiTargetDetector, SmallTargetBlobConfig

blob = 22.0
app = AppConfig(src=Path('.'), dst=Path('.'), debug_dir=Path('.'))
app.dot_pitch_um, app.blob_dia_in_px = 1000.0, blob
app.max_area, app.min_area = 4.0 * 3.14 * (blob / 2) ** 2, 0.60 * 3.14 * (blob / 2) ** 2
det = MultiTargetDetector(*(merge_config_from_app(app, c()) for c in (SmallTargetBlobConfig, GridConfig, AffineCandidateConfig, ScoringConfig)), app.debug_dir)
p = Path(sys.argv[1])
g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
ref = {r.target_id: dict(r.grid_assign) for r in det.run_on_image_multi(p, g)}
print('reference:', {k: len(v) for k, v in ref.items()})

orig = det._grow_grid
calls = []
def grow(pts, Tc, best_P):
    grid = orig(pts, Tc, best_P)
    calls.append(grid)
    if len(calls) == 2:  # second target also claims 7 blobs of the first target under fake keys
        steal = list(calls[0].values())[:7]
        grid = dict(grid); grid.update({(500 + i, 500): idx for i, idx in enumerate(steal)})
    return grid
det._grow_grid = grow
res = {r.target_id: dict(r.grid_assign) for r in det.run_on_image_multi(p, g)}
print('with forced overlap:', {k: len(v) for k, v in res.items()})
stolen = set(list(calls[0].values())[:7])
ok = all(not (set(v.values()) & stolen) for v in res.values())
owner = next(t for t, v in ref.items() if stolen <= set(v.values()))  # target the 7 blobs really belong to
other = next(t for t in ref if t != owner)
ok &= res[owner] == {k: i for k, i in ref[owner].items() if i not in stolen} and res[other] == ref[other]
print('owner of the stolen blobs:', owner)
print('shared blobs removed from all targets and nothing else changed:', ok)
