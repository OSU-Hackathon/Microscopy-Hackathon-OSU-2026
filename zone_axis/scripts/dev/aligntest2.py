"""Dev test of the whole column alignment around the height stage, against ground truth. Changes the shared twin.
    source zone_axis/env.sh && SEED=11 $PY zone_axis/scripts/dev/aligntest2.py"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
from autoscript_tem_microscope_client.structures import Point  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import AlignError, Column  # noqa: E402
from zalib.scope import Scope  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
seed = int(os.environ.get("SEED", 11))
for k in ("beam_tilt", "beam_shift", "gun_tilt", "gun_shift"):
    setattr(m.optics.deflectors, k, Point(0, 0))
m.optics.stigmators.condenser_stigmator = Point(0, 0)
m.optics.aperture_mechanisms.C2.position = Point(0, 0)
al = m.optics.alignments
for p in al.get_available_parameters():
    if "pivot" in p.element.lower():
        from autoscript_tem_microscope_client.structures import Variant
        al.write_parameter(p, Variant(value_double=0.0))
za.prepare(m, os.environ.get("SAMPLE", za.DEMO_SAMPLE), seed=seed)
cfg.get_value("twin.lod=meso")
KEYS = ["gunTilt", "intensityWalk_nm", "beamShift", "gunShift", "c2Stig", "pivotX", "pivotY", "rotationCentre_mrad",
        "eucentricZ_um"]


def truth(tag):
    t = json.loads(cfg.get_value("twin.metrics"))
    print("TRUTH %-14s" % tag, {k: (round(t[k], 4) if isinstance(t[k], float) else t[k]) for k in KEYS})


sc = Scope(m, log=print)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
truth("start")
t0 = time.time()
col.run()
truth("before height")
t1 = time.time()
S.eucentric_height(sc, cal)
truth("height")
t2 = time.time()
steps = sys.argv[1:] or ["refresh", "pivot", "rot"]
try:
    if "refresh" in steps:
        col.refresh(); truth("refresh")
    if "pivot" in steps:
        col.pivot_points(); truth("pivot points")
    if "rot" in steps:
        col._spread(0.75); col.rotation_centre(); truth("rotation centre")
except AlignError as e:
    print("ALIGN ERROR", e)
print("times: before height %.1fs, height %.1fs, after height %.1fs" % (t1 - t0, t2 - t1, time.time() - t2))
print("INFO", json.dumps(col.info, default=float))
m.detectors.screen.retract()
