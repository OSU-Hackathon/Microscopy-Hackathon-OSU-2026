"""Dev test of stage 1 (column alignment) against ground truth. Changes the shared twin (za.prepare).
    source zone_axis/env.sh && SEED=11 $PY zone_axis/scripts/dev/aligntest.py [gun] [c2]
Controls that za.prepare leaves alone (gun tilt, gun shift, beam tilt, condenser stigmator) are zeroed first, like a
freshly started twin."""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
import numpy as np  # noqa: E402
from autoscript_tem_microscope_client.structures import Point  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.scope import Scope  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
seed = int(os.environ.get("SEED", 11))
steps = sys.argv[1:] or ["gun", "c2", "gshift", "stig"]
for k in ("beam_tilt", "beam_shift", "gun_tilt", "gun_shift"):
    setattr(m.optics.deflectors, k, Point(0, 0))
m.optics.stigmators.condenser_stigmator = Point(0, 0)
if os.environ.get("C2_RESET", "1") == "1":
    m.optics.aperture_mechanisms.C2.position = Point(0, 0)
za.prepare(m, os.environ.get("SAMPLE", za.DEMO_SAMPLE), seed=seed)
cfg.get_value("twin.lod=meso")
KEYS = ["gunTilt", "c2Aperture", "intensityWalk_nm", "beamShift", "gunShift", "c2Stig", "pivotX", "pivotY",
        "rotationCentre_mrad"]


def truth(tag):
    t = json.loads(cfg.get_value("twin.metrics"))
    print("TRUTH %-12s" % tag, {k: (round(t[k], 4) if isinstance(t[k], float) else t[k]) for k in KEYS})


sc = Scope(m, log=print)
S.safe_start(sc)
col = Column(sc)
truth("start")
t0 = time.time()
if "gun" in steps:
    col.gun_tilt()
    truth("gun tilt")
if "c2" in steps:
    col.c2_aperture()
    truth("C2 aperture")
    t1 = time.time() - t0
    # independent check with the camera: the beam centre on the Flucam at the two intensities and at a wide beam
    c = col.info["c2"]
    for v in (c["v_pair"][0], c["v_pair"][1], c["v_pair"][1] + 0.05):
        m.optics.intensity = float(v)
        d, px, n = col.look()
        if d is not None:
            print("CHECK Flucam v %.4f: beam centre (%+.0f, %+.0f) nm from the screen centre, radius %.0f nm%s" % (
                v, (d["col"] - (n - 1) / 2) * px * 1e9, (d["row"] - (n - 1) / 2) * px * 1e9,
                0.5 * (d["rmaj"] + d["rmin"]) * px * 1e9, " (cut)" if d["cut"] else ""))
    t0 = time.time() - t1
if "gshift" in steps:
    col.gun_shift()
    truth("gun shift")
if "stig" in steps:
    col.condenser_stig()
    truth("C2 stig")
print("stage 1 time %.1fs, flucam frames %d" % (time.time() - t0, col.n_flu))
print("INFO", json.dumps(col.info, default=float))
m.detectors.screen.retract()
