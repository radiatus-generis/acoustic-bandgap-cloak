"""
Deterministic wrapper to regenerate baselines_submission.json.

Run under single-threaded BLAS for bit-exact reproducibility:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/build_baselines.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import main


if __name__ == "__main__":
    main()
