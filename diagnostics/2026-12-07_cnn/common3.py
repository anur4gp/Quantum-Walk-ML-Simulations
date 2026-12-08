"""CNN benchmark helpers; reuse the 12-01/12-02 helpers (same production data, probes, caches)."""
import sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-02_solutions"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import common2 as k  # noqa
c = k.c
