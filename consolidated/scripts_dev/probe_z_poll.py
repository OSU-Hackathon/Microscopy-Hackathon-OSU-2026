"""Development only (twin ground truth; never in a solution): follow the twin's true eucentric-height error while a
run goes on in another process. Prints a line whenever the height error, the stage z or the tilts change (and every
5 s), with seconds since this probe started. Reads twin.metrics and the stage position only; changes nothing.

    $PY scripts_dev/probe_z_poll.py --secs 400      (TWIN_PORT selects the twin)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from mlm3 import zone_axis as za  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--secs", type=float, default=400.0)
ap.add_argument("--dt", type=float, default=0.5)
a = ap.parse_args()
m = za.connect(port=int(os.environ.get("TWIN_PORT", 7525)))
cfg = m.service.autoscript.server.configuration
t0 = time.time()
last, last_t = None, -1e9
while time.time() - t0 < a.secs:
    try:
        met = json.loads(cfg.get_value("twin.metrics"))
        p = m.specimen.stage.position
        row = (round(1e3 * float(met.get("eucentricZ_um", 0.0)), 1), round(p.z * 1e9, 1),
               round(math.degrees(p.a), 2), round(math.degrees(p.b), 2),
               round(float(met.get("defocus_nm", 0.0)) - float(met.get("scherzer_nm", 0.0)), 1))
    except Exception as e:                       # the run may hold the server for a moment
        row = ("err", str(e)[:60])
    now = time.time() - t0
    if row != last or now - last_t > 5:
        print("%7.1fs (zE_nm, stage_z_nm, a_deg, b_deg, df_err_nm) = %s" % (now, row), flush=True)
        last, last_t = row, now
    time.sleep(a.dt)
