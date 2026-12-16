"""Dev: after stages 0-3, list the true crystals near the frame centre (position, size, misorientation at zero
tilt). Shows whether the centred blob is one particle or a cluster. Changes the shared twin.
    source zone_axis/env.sh && SEED=2026 $PY zone_axis/scripts/dev/neighbours.py"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
import numpy as np  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, Variant  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.scope import Scope  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
seed = int(os.environ.get("SEED", 2026))
sample = os.environ.get("SAMPLE", za.DEMO_SAMPLE)
for k in ("beam_tilt", "beam_shift", "gun_tilt", "gun_shift", "image_shift"):
    setattr(m.optics.deflectors, k, Point(0, 0))
m.optics.stigmators.condenser_stigmator = Point(0, 0)
m.optics.aperture_mechanisms.C2.position = Point(0, 0)
for prm in m.optics.alignments.get_available_parameters():
    if "pivot" in prm.element.lower():
        m.optics.alignments.write_parameter(prm, Variant(value_double=0.0))
za.prepare(m, sample, seed=seed)
cfg.get_value("twin.lod=meso")
sc = Scope(m, log=lambda *a, **k: None)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
S.eucentric_height(sc, cal)
col.after_height()
print("centred:", S.find_and_centre(sc, cal), "particle_off_m", getattr(sc, "particle_off_m", None))
m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1)
last = json.loads(cfg.get_value("twin.mtruth"))["last"]
cx, cy = last["centre_nm"]
sp = za.ms.build(sample)
tt = sp.truth(cx - 80, cy - 80, cx + 80, cy + 80)
ps = [p for p in tt.get("particles") or [] if za.ms.material(p["material"]).kind == "crystal"]
print("view centre (%.1f, %.1f) nm, field %.0f nm; crystals within 80 nm:" % (cx, cy, last["field_nm"]))
for p in sorted(ps, key=lambda p: math.hypot(p["x_nm"] - cx, p["y_nm"] - cy)):
    R = p.get("orientation_matrix") or p.get("R")
    mis = za.zone_misorientation(np.array(R), za.ms.material(p["material"]).structure, 0.0, 0.0) if R is not None else (float("nan"), None)
    print("  dx %+6.1f dy %+6.1f nm (r %5.1f)  size %s  misorientation at zero tilt %.1f mrad %s" % (
        p["x_nm"] - cx, p["y_nm"] - cy, math.hypot(p["x_nm"] - cx, p["y_nm"] - cy), p.get("size_nm"), mis[0], mis[1]))
