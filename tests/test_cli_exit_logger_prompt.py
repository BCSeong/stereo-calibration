# -*- coding: utf-8 -*-
"""CLI exit code, re-calibration prompt wording and log file release of calib_v3.main / calib_v3.small_target.

1) exit code of `python -m calib_v3.main`, `python -m calib_v3.small_target` and `python -m calib_v3.small_target.main`:
   0 = RMS <= 0.5 px (also after a re-calibration that reaches it), 1 = RMS > 0.5 px. Each case runs in a child process
   (this file with --child) that replaces only the per-image detection (ThreeDotDetector.run_on_image /
   MultiTargetDetector.run_on_image_multi) by the synthetic views of tests/synthetic.py and then runs the entry module
   with runpy as __main__; the answers to the prompts come from stdin.
2) prompt and log text of the re-calibration branch: what it does (remove outlier views, re-calibrate), no "debug".
3) init_logger closes the file handler of the previous run: after two runs in one process the first calibration.log
   is not held open (it can be deleted, which Windows refuses for an open file).
usage (repo root): python tests/test_cli_exit_logger_prompt.py   (also collected by pytest)
"""
import logging
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/ (synthetic.py)
from synthetic import H, W, OUTLIER_VIEWS, make_views, detection_result

ARGS = ["-p", "1000", "-b", "22", "--workers", "1"]


def child(module, src, dst, outliers):
    """Run `python -m <module> src dst ...` in this process with the synthetic detection; exits with its exit code."""
    from calib_v3.get_points.three_dots import ThreeDotDetector
    from calib_v3.small_target.detector import MultiTargetDetector
    views = make_views(OUTLIER_VIEWS if outliers == "1" else ())
    ThreeDotDetector.run_on_image = lambda self, p, gray: detection_result(views[(p.parent.name, p.name)])
    MultiTargetDetector.run_on_image_multi = lambda self, p, gray: [detection_result(views[(p.parent.name, p.name)], "T000")]
    sys.argv = [module, src, dst] + ARGS
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def run_cli(module, outliers, answers):
    """(exit code, stdout, calibration.log text) of the entry module in a child process."""
    tmp = Path(tempfile.mkdtemp(prefix="calib_v3_test_"))
    try:
        src, dst = tmp / "src", tmp / "out"
        blank = np.zeros((H, W), np.uint8)  # the child reads the image files; detection ignores the pixels
        for folder, name in make_views(()):
            (src / folder).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(src / folder / name), blank)
        p = subprocess.run([sys.executable, __file__, "--child", module, str(src), str(dst), "1" if outliers else "0"],
                           input="\n".join(answers) + "\n", capture_output=True, text=True, encoding="utf-8",
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=600)
        log = dst / "report" / "calibration.log"
        return p.returncode, p.stdout, log.read_text(encoding="utf-8") if log.exists() else p.stderr[-2000:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_exit_codes(module):
    """normal -> 0; RMS > 0.5 and 'n' -> 1; RMS > 0.5 and 'y' (re-calibration reaches 0.07 px) -> 0. Returns the codes."""
    code_normal, _, log = run_cli(module, outliers=False, answers=["n", "n"])
    assert code_normal == 0, f"normal run: exit code {code_normal}\n{log[-1500:]}"
    code_n, _, log = run_cli(module, outliers=True, answers=["n", "n", "n"])
    assert code_n == 1, f"RMS > 0.5, no re-calibration: exit code {code_n}\n{log[-1500:]}"
    code_y, _, log = run_cli(module, outliers=True, answers=["n", "n", "y"])
    assert code_y == 0, f"RMS > 0.5, re-calibrated to <= 0.5: exit code {code_y}\n{log[-1500:]}"
    return code_normal, code_n, code_y


def check_prompt_and_log(module):
    code, out, log_n = run_cli(module, outliers=True, answers=["n", "n", "n"])
    prompt = out[out.find("[FAIL]"):].splitlines()[0] if "[FAIL]" in out else ""
    assert "Remove outlier views" in prompt and "re-calibrate" in prompt and "debug" not in prompt.lower(), repr(prompt)
    assert "No re-calibration" in log_n and "Exiting without re-calibration" not in log_n, log_n[-1500:]
    code, out, log_y = run_cli(module, outliers=True, answers=["n", "n", "y"])
    assert "Re-calibrating without outlier views" in log_y and "debug enabled" not in log_y, log_y[-1500:]
    return prompt


def check_logger_release():
    """Two runs in one process: the first run's calibration.log must not stay open."""
    import calib_v3.main as calib_main
    from test_rerun_after_poor_rms import fake_detections
    tmp = Path(tempfile.mkdtemp(prefix="calib_v3_test_"))
    lg = logging.getLogger("calib_v3")
    try:
        views = make_views(())
        for folder, name in views:
            (tmp / "src" / folder).mkdir(parents=True, exist_ok=True)
            (tmp / "src" / folder / name).touch()
        first_handlers = None
        with mock.patch.object(calib_main, "iter_detections", fake_detections(views)), \
                mock.patch("builtins.input", side_effect=["n", "n", "n", "n"]):
            for run in ("out1", "out2"):
                calib_main.run([str(tmp / "src"), str(tmp / run)] + ARGS)
                if first_handlers is None:
                    first_handlers = [h for h in lg.handlers if isinstance(h, logging.FileHandler)]
        assert len(lg.handlers) == 2, lg.handlers                               # one file + one console handler
        assert all(h.stream is None for h in first_handlers), "first run's FileHandler not closed"
        first_log = tmp / "out1" / "report" / "calibration.log"
        os.remove(first_log)                                                    # PermissionError if still open
        return len(first_handlers)
    finally:
        for h in lg.handlers:
            h.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_exit_code_main():
    check_exit_codes("calib_v3.main")


def test_exit_code_small_target():
    check_exit_codes("calib_v3.small_target")


def test_exit_code_small_target_main():
    code, _, log = run_cli("calib_v3.small_target.main", outliers=True, answers=["n", "n", "n"])
    assert code == 1, f"exit code {code}\n{log[-1500:]}"


def test_prompt_and_log_main():
    check_prompt_and_log("calib_v3.main")


def test_prompt_and_log_small_target():
    check_prompt_and_log("calib_v3.small_target")


def test_logger_release():
    check_logger_release()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(*sys.argv[2:6])
        sys.exit(0)  # reached only if the entry module did not call sys.exit
    failed = 0
    for name, fn in (("exit code calib_v3.main (normal, RMS>0.5 n, RMS>0.5 y)", lambda: check_exit_codes("calib_v3.main")),
                     ("exit code calib_v3.small_target (normal, RMS>0.5 n, RMS>0.5 y)", lambda: check_exit_codes("calib_v3.small_target")),
                     ("exit code calib_v3.small_target.main (RMS>0.5 n)", test_exit_code_small_target_main),
                     ("prompt/log calib_v3.main", lambda: check_prompt_and_log("calib_v3.main")),
                     ("prompt/log calib_v3.small_target", lambda: check_prompt_and_log("calib_v3.small_target")),
                     ("logger release (two runs, one process)", check_logger_release)):
        try:
            print(f"PASS  {name}: {fn()}", flush=True)
        except (AssertionError, OSError) as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)
