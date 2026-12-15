"""Find EDMORE (https://github.com/ben-mengz/EDMORE) and put its twins and emtwin on the Python path.

The challenge harnesses use EDMORE's own code: emtwin (vendor/emtwin), the TEM twin with its column oracle and
multiscale specimens (vendor/talos-twin/tem_twin3) and the GeminiSEM twin with its emtwin column
(vendor/sem-twin/sem_twin). Search order: the folder in the environment variable EDMORE; a folder EDMORE or edmore
next to this repository. Use EDMORE's main branch.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUBDIRS = ("vendor/emtwin", "vendor/talos-twin", "vendor/sem-twin")


def root() -> Path:
    for c in (os.environ.get("EDMORE"), REPO.parent / "EDMORE", REPO.parent / "edmore"):
        if c and (Path(c) / "vendor" / "emtwin" / "edmore_emtwin.py").is_file():
            return Path(c).resolve()
    raise ImportError(
        "EDMORE not found (with emtwin in vendor/emtwin). Clone it next to this repository or set EDMORE:\n"
        "  git clone https://github.com/ben-mengz/EDMORE\n"
        "  export EDMORE=/path/to/EDMORE")


def setup() -> Path:
    """Put EDMORE's emtwin, TEM twin and SEM twin packages on sys.path; returns the EDMORE folder."""
    r = root()
    for sub in SUBDIRS:
        p = str(r / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    return r
