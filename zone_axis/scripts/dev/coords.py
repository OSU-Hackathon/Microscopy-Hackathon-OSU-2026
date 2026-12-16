"""Dev: the coordinate mappings the final centring relies on, against ground truth.
  1 Ceta picture (col, row) against specimen (x, y): from where a truth particle is seen.
  2 beam shift against specimen (x, y): the truth centre of the illuminated disc in diffraction mode.
  3 the Flucam's view of the beam shift (Column.nano_beam's aim matrix).
  4 image shift against the truth view centre, at 94, 330 and 660 kx, and the calibrated response sc.J_is.
Changes the shared twin.   source zone_axis/env.sh && SEED=11 $PY zone_axis/scripts/dev/coords.py"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
import numpy as np  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, Variant  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.scope import Scope  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
sample = za.DEMO_SAMPLE
for k in ("beam_tilt", "beam_shift", "gun_tilt", "gun_shift", "image_shift"):
    setattr(m.optics.deflectors, k, Point(0, 0))
m.optics.stigmators.condenser_stigmator = Point(0, 0)
m.optics.aperture_mechanisms.C2.position = Point(0, 0)
for prm in m.optics.alignments.get_available_parameters():
    if "pivot" in prm.element.lower():
        m.optics.alignments.write_parameter(prm, Variant(value_double=0.0))
za.prepare(m, sample, seed=int(os.environ.get("SEED", 11)))
cfg.get_value("twin.lod=meso")
sc = Scope(m, log=lambda *a, **k: None)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
S.eucentric_height(sc, cal)
col.after_height()
assert S.find_and_centre(sc, cal)
defl = m.optics.deflectors


def view():
    m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1)
    return np.array(json.loads(cfg.get_value("twin.mtruth"))["last"]["centre_nm"])


def crystal():
    c = view()
    tt = za.ms.build(sample).truth(c[0] - 80, c[1] - 80, c[0] + 80, c[1] + 80)
    ps = [p for p in tt["particles"] if za.ms.material(p["material"]).kind == "crystal"]
    q = min(ps, key=lambda p: np.hypot(p["x_nm"] - c[0], p["y_nm"] - c[1]))
    return np.array([q["x_nm"], q["y_nm"]]), c


# 1: where the detector sees the particle against truth, with the picture displaced by image shift
print("1 Ceta picture against specimen: (col, row) nm seen by the detector | truth (x, y) nm of the crystal from the view centre")
i0 = np.array([defl.image_shift.x, defl.image_shift.y])
for e in ((0, 0), (100e-9, 0), (0, 100e-9)):
    defl.image_shift = Point(float(i0[0] + e[0]), float(i0[1] + e[1]))
    sc.particle_off_m = None
    S.recenter(sc, cal, 330000, tol=1.0)
    P, c = crystal()
    off = sc.particle_off_m
    print("   image shift (%+4.0f, %+4.0f) nm: detector (%+6.1f, %+6.1f) | truth (%+6.1f, %+6.1f)" % (
        e[0] * 1e9, e[1] * 1e9, off[0] * 1e9 if off else float("nan"), off[1] * 1e9 if off else float("nan"), P[0] - c[0], P[1] - c[1]))
defl.image_shift = Point(float(i0[0]), float(i0[1]))
# 4: image shift against the truth view centre
print("4 image shift: truth view-centre move (x, y) nm per 100 nm of image shift along x and along y; calibrated J_is (col, row per m):")
print("   J_is =", None if getattr(sc, "J_is", None) is None else np.round(sc.J_is, 3).tolist())
for mg in (94000, 330000, 660000):
    sc.set_mag(mg)
    c0 = view()
    out = []
    for e in ((100e-9, 0), (0, 100e-9)):
        defl.image_shift = Point(float(i0[0] + e[0]), float(i0[1] + e[1]))
        out.append(np.round(view() - c0, 2).tolist())
    defl.image_shift = Point(float(i0[0]), float(i0[1]))
    print("   %6d x: view centre moved %s (x step), %s (y step) nm" % (sc.mag, out[0], out[1]))
# 2, 3: beam shift against the truth beam centre, and the Flucam's view
sc.set_mag(330000)
nb = col.nano_beam(spot=9, radius_nm=12.0)
print("3 Flucam aim matrix (beam shift m per camera (col, row) m):", None if nb["aim"] is None else np.round(nb["aim"], 3).tolist(),
      " inverse (camera per beam shift):", None if nb["aim"] is None else np.round(np.linalg.inv(nb["aim"]), 3).tolist())
m.optics.projector_mode = ProjectorMode.DIFFRACTION
col.screen_in()


def beam_truth():
    m.acquisition.acquire_camera_image(CameraType.FLUCAM, 256, 0.01)
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]
    return np.array(last["centre_nm"])


c0 = col.bs()
b0 = beam_truth()
print("2 beam shift against specimen: truth beam-centre move (x, y) nm for +30 nm of beam shift along x, along y:")
for e in ((30e-9, 0), (0, 30e-9)):
    col.set_bs(c0 + np.array(e))
    print("   ", np.round(beam_truth() - b0, 2).tolist())
col.set_bs(c0)
print("   view centre %s, beam centre %s (nm)" % (np.round(view() if False else b0, 1).tolist(), np.round(b0, 1).tolist()))
m.optics.projector_mode = ProjectorMode.IMAGING
m.optics.spot_size_index = 3
m.optics.intensity = 0.75
m.detectors.screen.retract()
