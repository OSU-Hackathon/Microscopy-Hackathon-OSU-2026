"""Dev: peak dose rate of the central diffraction disc against the nano-beam radius (which beam allows a wide
pattern field within the camera's dose-rate limit). Changes the shared twin.
    source zone_axis/env.sh && SEED=11 $PY zone_axis/scripts/dev/rate_vs_beam.py"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
from autoscript_tem_microscope_client.enumerations import ProjectorMode  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, Variant  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.scope import NATIVE_PX, Scope, wavelength  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
for k in ("beam_tilt", "beam_shift", "gun_tilt", "gun_shift", "image_shift"):
    setattr(m.optics.deflectors, k, Point(0, 0))
m.optics.stigmators.condenser_stigmator = Point(0, 0)
m.optics.aperture_mechanisms.C2.position = Point(0, 0)
for prm in m.optics.alignments.get_available_parameters():
    if "pivot" in prm.element.lower():
        m.optics.alignments.write_parameter(prm, Variant(value_double=0.0))
za.prepare(m, za.DEMO_SAMPLE, seed=int(os.environ.get("SEED", 11)))
cfg.get_value("twin.lod=meso")
sc = Scope(m, log=lambda *a, **k: None)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
S.eucentric_height(sc, cal)
col.after_height()
sc.set_mag(330000)
lam = wavelength(300e3)
E = 1.602176634e-19
cls = sorted(v.nominal for v in m.optics.camera_length.available_values)
for r_nm in (20, 14, 10, 8, 6, 5):
    nb = col.nano_beam(spot=9, radius_nm=r_nm)
    m.optics.projector_mode = ProjectorMode.DIFFRACTION
    cl = m.optics.camera_length.value.nominal
    frac, px, n = col.peak_fraction()
    current = m.detectors.screen.measure_current()
    rate = current / E * frac / (NATIVE_PX / n) ** 2
    d, _, _ = col.look()
    print("beam radius %5.1f nm (asked %2d): CL %.0f mm, disc radius %.2f mrad, peak rate %.3g e/px/s -> at 380 mm %.3g, at 295 mm %.3g, at 235 mm %.3g" % (
        nb["r_nm"], r_nm, cl * 1e3, d["r"] * px * lam * 1e3 if d else float("nan"), rate, rate * (cl / 0.38) ** 2,
        rate * (cl / 0.295) ** 2, rate * (cl / 0.235) ** 2))
    m.optics.projector_mode = ProjectorMode.IMAGING
m.detectors.screen.retract()
