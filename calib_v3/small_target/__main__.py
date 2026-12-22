"""python -m calib_v3.small_target <src> <dst> -p <dot pitch um> -b <blob diameter px> [--flatfield] (see main.py).
Exit code: 0 = RMS reprojection error <= 0.5 px, 1 = otherwise (calib_v3.main.cli_exit_code)."""
import sys

from .main import run, cli_exit_code

if __name__ == '__main__':
    sys.exit(cli_exit_code(run()))
