"""python -m calib_v3.small_target <src> <dst> -p <dot pitch um> -b <blob diameter px> [--flatfield] (see main.py)."""
from .main import run

if __name__ == '__main__':
    run()
