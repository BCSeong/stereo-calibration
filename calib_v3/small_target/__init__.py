"""calib_v3.small_target: optional, temporary calibration tool for dot targets smaller than the FoV.

Several targets (each with its own 3-dot fiducial) in one image; every (image, target) is one calibration view.
Reuses calib_v3 by import and does not change it; nothing else in calib_v3 imports this subpackage.
Run: python -m calib_v3.small_target (or run_small_target.bat, see README).
tools/: preparation and analysis scripts used with it (stereo_multi, stage_axes, yscan).
"""
