"""Dev: nano-beam patterns on a tilt grid around the true zone axis of the centred particle, with the true crystal
tilt vector for each. For tuning the fine zone-axis estimator offline (scripts/dev/tiltgrid_eval.py).
Uses ground truth to place the grid. Changes the shared twin.
    source zone_axis/env.sh && SEED=11 OUT=~/mlm3/runs/tiltgrid/s11 $PY zone_axis/scripts/dev/tiltgrid.py"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
import numpy as np  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, Variant  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.nanobeam import NanoBeam  # noqa: E402
from zalib.scope import Scope  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
seed = int(os.environ.get("SEED", 11))
sample = os.environ.get("SAMPLE", za.DEMO_SAMPLE)
out = os.path.expanduser(os.environ.get("OUT", "~/mlm3/runs/tiltgrid/s%d" % seed))
os.makedirs(out, exist_ok=True)
N = int(os.environ.get("N", 3))                  # grid -N..N
STEP = float(os.environ.get("STEP", 0.4))        # deg
for k in ("beam_tilt", "beam_shift", "gun_tilt", "gun_shift", "image_shift"):
    setattr(m.optics.deflectors, k, Point(0, 0))
m.optics.stigmators.condenser_stigmator = Point(0, 0)
m.optics.aperture_mechanisms.C2.position = Point(0, 0)
for prm in m.optics.alignments.get_available_parameters():
    if "pivot" in prm.element.lower():
        m.optics.alignments.write_parameter(prm, Variant(value_double=0.0))
za.prepare(m, sample, seed=seed)
cfg.get_value("twin.lod=meso")
cfg.get_value("twin.diffraction=meso")
sc = Scope(m, log=print)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
S.eucentric_height(sc, cal)
col.after_height()
assert S.find_and_centre(sc, cal)
S.fine_height(sc, cal)
obj, dist = za.object_at_centre(m, sample)
R = np.asarray(obj["R"])
A = np.asarray(obj["structure"].A, float)
print("TRUTH particle %.3f field from centre, size %s" % (dist, obj["info"].get("size_nm")))


def zdir(a_deg, b_deg, uvw):
    d = za.fl.stage_rotation(a_deg, b_deg) @ R @ (A.T @ np.array(uvw, float))
    d = d / np.linalg.norm(d)
    return d * np.sign(d[2])


p = sc.pos
mis0, uvw = za.zone_misorientation(R, obj["structure"], 0.0, 0.0)
sol = least_squares(lambda v: zdir(v[0], v[1], uvw)[:2] * 1e3, [0.0, 0.0])
za_a, za_b = sol.x
print("TRUTH zone %s at alpha %.4f beta %.4f deg (residual %.4f mrad)" % (uvw, za_a, za_b, za.zone_misorientation(R, obj["structure"], za_a, za_b)[0]))

nb = NanoBeam(sc, col, recentre=lambda: S.recenter_fine(sc, cal, S.look_mag(sc), tol=0.12) is True)
nb.save()
nb.setup()
sc.tilt_to(a=math.radians(za_a), b=math.radians(za_b))
nb.relocate()
nb.reference_beam(setup=True)
nb.null_tau()
rows = []
k = 0
RELOC = int(os.environ.get("RELOC", 0))          # relocate the beam on the particle at the start of every row
for i in range(-N, N + 1):
    if RELOC:
        sc.tilt_to(a=math.radians(za_a + i * STEP), b=math.radians(za_b + (-N if i % 2 == 0 else N) * STEP))
        nb.relocate()
        nb.diffraction_mode()
    for j in (range(-N, N + 1) if i % 2 == 0 else range(N, -N - 1, -1)):       # serpentine
        a, b = za_a + i * STEP, za_b + j * STEP
        sc.tilt_to(a=math.radians(a), b=math.radians(b))
        pat = nb.pattern()
        pos = sc.pos
        c = zdir(math.degrees(pos.a), math.degrees(pos.b), uvw)[:2]
        np.savez_compressed("%s/g%03d.npz" % (out, k), pat=pat.data.astype(np.float32), rad_per_px=pat.rad_per_px,
                            lam=pat.lam, i=i, j=j, a=pos.a, b=pos.b, c=c, cb=np.array(nb.cb))
        rows.append((i, j, math.degrees(pos.a), math.degrees(pos.b), c[0] * 1e3, c[1] * 1e3))
        k += 1
print("saved %d patterns to %s" % (k, out))
print("TRUTH tau", json.loads(cfg.get_value("twin.metrics"))["fullsim"]["tilt_mrad"])
sc.tilt_to(a=math.radians(za_a), b=math.radians(za_b))
nb.relocate()
obj2, d2 = za.object_at_centre(m, sample)
print("TRUTH after the grid: particle %.3f field from centre" % d2)
nb.restore_imaging()
camlog = json.loads(cfg.get_value("twin.camlog"))["frames"]
print("camera: over %d damage %d max fw %.2f" % (sum(f["overexposed"] for f in camlog), sum(f["damage_risk"] for f in camlog), max(f["full_well_fraction"] for f in camlog)))
