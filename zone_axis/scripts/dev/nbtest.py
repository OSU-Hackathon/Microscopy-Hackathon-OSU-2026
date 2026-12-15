"""Dev test of stages 5-6 (nanobeam) with ground-truth printouts. Changes the shared twin (za.prepare).
    source zone_axis/env.sh && SEED=11 $PY zone_axis/scripts/dev/nbtest.py"""
import os, sys, json, math, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
import numpy as np
from mlm3 import zone_axis as za
from zalib.scope import Scope
from zalib import stages as S
from zalib.nanobeam import NanoBeam
from autoscript_tem_microscope_client.enumerations import CameraType
m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524))); cfg = m.service.autoscript.server.configuration
seed = int(os.environ.get("SEED", 11)); sample = os.environ.get("SAMPLE", za.DEMO_SAMPLE)
from autoscript_tem_microscope_client.structures import Point
for k in ("beam_tilt", "beam_shift"): setattr(m.optics.deflectors, k, Point(0, 0))
m.optics.stigmators.condenser_stigmator = Point(0, 0)
za.prepare(m, sample, seed=seed); cfg.get_value("twin.lod=meso"); cfg.get_value("twin.diffraction=meso")
sc = Scope(m, log=print); cal = S.Calib(sc)
S.safe_start(sc); S.eucentric_height(sc, cal); print('centred:', S.find_and_centre(sc, cal))
obj, dist = za.object_at_centre(m, sample)
print("TRUTH centred %.3f field, size %s" % (dist, obj["info"].get("size_nm") if obj else None))
def mis():
    p = sc.pos; return za.zone_misorientation(obj["R"], obj["structure"], math.degrees(p.a), math.degrees(p.b))
def beam_truth():
    m.detectors.screen.insert(); m.acquisition.acquire_camera_image(CameraType.FLUCAM, 256, 0.01)
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]; return np.array(last["centre_nm"]), last.get("radius_nm")
q = obj["info"]; target = np.array([q["x_nm"], q["y_nm"]])
print("TRUTH start misorientation", mis())
nb = NanoBeam(sc, recentre=lambda: S.recenter_fine(sc, cal, 330000) is True); t0 = time.time()
nb.debug_dir = os.path.expanduser('~/mlm3/runs/nbdbg'); os.makedirs(nb.debug_dir, exist_ok=True); [os.remove(os.path.join(nb.debug_dir, f)) for f in os.listdir(nb.debug_dir)]
def particle_dist():
    obj2, d2 = za.object_at_centre(m, sample); return d2
orig_reloc = nb.relocate
def reloc():
    r = orig_reloc(); print("   TRUTH after relocate: particle %.3f field from centre, mis %.2f mrad" % (particle_dist(), mis()[0])); return r
nb.relocate = reloc
orig = nb.tilt_by
def tb(da, db):
    orig(da, db); print("   TRUTH after tilt: mis %.2f mrad %s" % mis())
nb.tilt_by = tb
nb.run()
print("TRUTH final misorientation", mis(), "time %.0fs patterns %d" % (time.time() - t0, nb.n_patterns))
print("TRUTH tau", json.loads(cfg.get_value("twin.metrics"))["fullsim"]["tilt_mrad"])
camlog = json.loads(cfg.get_value("twin.camlog"))["frames"]
print("camera: over %d damage %d max fw %.2f" % (sum(f["overexposed"] for f in camlog), sum(f["damage_risk"] for f in camlog), max(f["full_well_fraction"] for f in camlog)))
