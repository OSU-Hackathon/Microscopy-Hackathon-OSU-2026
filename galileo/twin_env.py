"""Links this folder to the TEM twin and the MLM3 challenge harness.

The challenge harness (mlm3.edmore) needs an EDMORE checkout (https://github.com/ben-mengz/EDMORE, main branch) with
vendor/emtwin and vendor/talos-twin. It is cloned at ../EDMORE; setup() points the harness at it through the EDMORE
environment variable and puts the harness and this folder on sys.path. Nothing in MLM3_Challenges-main is changed.

../TEM_Twin (the older twin bundled with the Microscopy Hackathon 3 desktop app) lacks twin.camlog, twin.lod and
twin.diffraction, which the challenge's test uses; it is not used here.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
EDMORE = PROJECT / "EDMORE"
MLM3 = PROJECT / "MLM3_Challenges-main" / "MLM3_Challenges-main"
CHALLENGE = MLM3 / "tem_zone_axis"

# The twin for this work runs on its own ports, next to the desktop app's twin (7524).
HOST, PORT = "127.0.0.1", 7534
TWIN_ARGS = ["--engine", "python", "--no-browser", "--port", str(PORT), "--link-port", "8787",
             "--workbench-port", "8790", "--page-port", "8771"]


def setup() -> None:
    for p in (EDMORE / "vendor" / "emtwin", EDMORE / "vendor" / "talos-twin"):
        if not p.is_dir():
            raise ImportError("missing folder: %s (clone https://github.com/ben-mengz/EDMORE to %s)" % (p, EDMORE))
    os.environ["EDMORE"] = str(EDMORE)
    for p in (MLM3, HERE):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from mlm3 import edmore
    edmore.setup()
