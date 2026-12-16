"""Dev: measure the live nano-beam settings (truth used only to set up) and save a live pattern + the offline engine
pattern for the same particle, beam and tilt."""
import json, math, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np
from mlm3 import zone_axis as za
from devprep import fresh
from scope import Scope
from beam import BeamAligner, blob
from autoscript_tem_microscope_client.structures import StagePosition

OUT = HERE / "out"
m = za.connect(); cfg = m.service.autoscript.server.configuration
cfg.get_value("twin.lod=meso")
S = Scope(m)
sample = "MgO_small_cubes"
fresh(m, sample, 21)
truth = lambda: json.loads(cfg.get_value("twin.mtruth"))["last"]
met = lambda: json.loads(cfg.get_value("twin.metrics"))
p = S.pos; S.move_z(p.z - met()["eucentricZ_um"] * 1e-6)
S.set_mag(94000); S.image()
cx, cy = truth()["centre_nm"]
sp = za.ms.build(sample)
ps = [q for q in sp.truth(cx - 1500, cy - 1500, cx + 1500, cy + 1500)["particles"] if q["material"] == "MgO"]
# an isolated cube
def iso(q):
    return min([math.hypot(q["x_nm"] - o["x_nm"], q["y_nm"] - o["y_nm"]) for o in ps if o is not q] + [1e9])
ps2 = [q for q in ps if iso(q) > 60]
q = min(ps2, key=lambda q: math.hypot(q["x_nm"] - cx, q["y_nm"] - cy))
for _ in range(4):
    S.image(); cx, cy = truth()["centre_nm"]
    p = S.pos; m.specimen.stage.absolute_move(StagePosition(x=p.x + (q["x_nm"] - cx) * 1.1e-9, y=p.y + (q["y_nm"] - cy) * 1.1e-9))
S.image(); cx, cy = truth()["centre_nm"]
print("cube %.1f nm, %.1f nm from field centre, isolation %.0f nm" % (q["size_nm"]["a"], math.hypot(q["x_nm"] - cx, q["y_nm"] - cy), iso(q)))
B = BeamAligner(S, log=print)
v = B.condense()
S.diffraction()
res = {}
for spot in (9, 10, 11):
    m.optics.spot_size_index = spot
    for cl in (0.46, 0.59):
        S.set_cl(cl)
        rate, img, cur = S.predict_rate()
        d = img.data.astype(float); r = blob(d)
        recip = img.metadata.binary_result.pixel_size.x
        lam = 1.9687e-12
        mrad_px = recip * lam * 1e3
        tr = truth()
        print("spot %d CL %.0f mm: rate %.3g, current %.3g A, disc r %.1f px = %.2f mrad, field %.1f mrad, probe r_true %.2f nm at %.1f nm from cube" % (
            spot, cl * 1e3, rate, cur, r["r"] if r else -1, (r["r"] if r else 0) * mrad_px, mrad_px * d.shape[0],
            tr.get("radius_nm") or -1, math.hypot(tr["centre_nm"][0] - q["x_nm"], tr["centre_nm"][1] - q["y_nm"]) if tr.get("centre_nm") else -1))
        res[(spot, cl)] = (rate, r and r["r"] * mrad_px)
# a safe live pattern
best = min([k for k, (rt, _) in res.items() if rt < 2.5e4] or [(11, 0.59)], key=lambda k: (-k[1] < 0, k[0]))
m.optics.spot_size_index = best[0]; S.set_cl(best[1])
print("using spot %d CL %.0f" % (best[0], best[1] * 1e3))
pat = S.ceta(1024, 1.0, frames=18)
d = pat.data.astype(float)
recip = pat.metadata.binary_result.pixel_size.x
tr = truth()
st = S.pos
info = {"spot": best[0], "cl": best[1], "mrad_per_px": recip * 1.9687e-12 * 1e3, "sum": d.sum(), "max": d.max(),
        "centre_nm": tr["centre_nm"], "radius_nm": tr["radius_nm"], "alpha": math.degrees(st.a), "beta": math.degrees(st.b),
        "cube": q, "model": tr.get("model"), "current": m.detectors.screen.measure_current() if False else None}
print({k: v for k, v in info.items() if k != "cube"})
np.save(OUT / "live_pattern.npy", d)
json.dump(info, open(OUT / "live_pattern.json", "w"), default=float)
S.imaging()
print("camlog", za.camera_safety(m))
