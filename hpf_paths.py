"""Filesystem settings. Relative overrides are resolved from this checkout."""
import os
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent


def location(name, default):
    value = Path(os.environ.get(name) or default).expanduser()
    return (CODE_ROOT / value).resolve()


RESULTS_ROOT = location("HPF_RESULTS_ROOT", CODE_ROOT / "output" / CODE_ROOT.name)
CACHE_ROOT = location("HPF_CACHE_ROOT", CODE_ROOT / ".cache")
MULTISCALE_ROOT = location("HPF_MULTISCALE_ROOT", RESULTS_ROOT / "pdr/1ha/multiscale")
REFERENCE_PYTHON = location("HPF_REFERENCE_PYTHON", sys.executable)

RUN_FINGERPRINT = os.environ.get("HPF_RUN_FINGERPRINT", "d8182bb11b7a35a6b8876fcdb9401a285215868a2ec59a09bfd1c6494c28b432")
