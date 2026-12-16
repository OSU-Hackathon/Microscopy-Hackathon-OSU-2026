"""Exploration (dev only, uses ground truth for set-up): condensed beam on the Flucam, beam-shift response, dose
prediction and a safe nano-beam pattern, compared with the offline engine pattern."""
import json, math, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parent))
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mlm3 import zone_axis as za
from scope import Scope
from autoscript_tem_microscope_client.structures import StagePosition

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
m = za.connect(); cfg = m.service.autoscript.server.configuration
cfg.get_value("twin.lod=meso")
S = Scope(m)
sample = "MgO_small_cubes"
za.prepare(m, sample, seed=11)
truth = lambda: json.loads(cfg.get_value("twin.mtruth"))["last"]
met = lambda: json.loads(cfg.get_value("twin.metrics"))
# dev: eucentric height from truth
p = S.pos; S.move_z(p.z - met()["eucentricZ_um"] * 1e-6)
print("eucentric now %.3f um" % met()["eucentricZ_um"])
# dev: drive to the nearest cube with truth
S.set_mag(94000); S.image()
cx, cy = truth()["centre_nm"]
sp = za.ms.build(sample)
ps = [q for q in sp.truth(cx - 1500, cy - 1500, cx + 1500, cy + 1500)["particles"] if q["material"] == "MgO"]
q = min(ps, key=lambda q: math.hypot(q["x_nm"] - cx, q["y_nm"] - cy))
for _ in range(3):
    S.image(); cx, cy = truth()["centre_nm"]
    p = S.pos; m.specimen.stage.absolute_move(StagePosition(x=p.x + (q["x_nm"] - cx) * 1.1e-9, y=p.y + (q["y_nm"] - cy) * 1.1e-9))
S.set_mag(190000); im, px = S.image()
cx, cy = truth()["centre_nm"]
print("cube %.1f nm at (%.1f, %.1f) nm from centre; px %.3f nm" % (q["size_nm"]["a"], q["x_nm"] - cx, q["y_nm"] - cy, px * 1e9))
plt.imsave(OUT / "cube190.png", im, cmap="gray")
print("spread beam predicted rate %.3g" % S.predict_rate()[0])

# condensed beam: spot 9, intensity scan, spot size on the Flucam
m.optics.spot_size_index = 9
def spot(v):
    m.optics.intensity = float(v)
    img, cur = S.flucam(512, 0.02)
    d = img.data.astype(float); d -= np.median(d); d = np.clip(d, 0, None)
    mk = d > 0.5 * d.max(); ii, jj = np.nonzero(mk)
    return math.sqrt(mk.sum() / math.pi), ii.mean(), jj.mean(), cur, d
rows = []
for v in np.arange(0.40, 0.60, 0.01):
    r, i, j, cur, _ = spot(v); rows.append((v, r, i, j, cur))
v0, r0 = min(rows, key=lambda t: t[1])[:2]
for v in np.arange(v0 - 0.01, v0 + 0.0101, 0.001):
    r, i, j, cur, _ = spot(v); rows.append((v, r, i, j, cur))
v0, r0, i0, j0, cur0 = min(rows, key=lambda t: t[1])
print("crossover intensity %.3f: spot radius %.1f flucam px (%.2f nm), at (%.1f, %.1f) px, current %.3g A" % (
    v0, r0, r0 * px * 1e9, i0, j0, cur0))
print("truth beam:", {k: truth().get(k) for k in ("kind", "centre_nm", "radius_nm")})
m.optics.intensity = float(v0)
print("condensed beam predicted rate (imaging!) %.3g" % S.predict_rate()[0])
# beam shift response
b0 = S.beam_shift
for d in ((20e-9, 0), (0, 20e-9)):
    S.beam_shift = b0 + np.array(d); r, i, j, _, _ = spot(v0)
    print("beam shift +%s -> spot moved (%.1f, %.1f) px" % (d, i - i0, j - j0))
S.beam_shift = b0

# diffraction
S.diffraction()
for cl in (0.235, 0.46, 0.93, 2.05):
    S.set_cl(cl)
    rate, img, cur = S.predict_rate()
    print("CL %.0f mm: predicted peak %.3g e/px/s, flucam px %.4g (units?), current %.3g" % (
        cl * 1e3, rate, img.metadata.binary_result.pixel_size.x, cur))
S.set_cl(0.46)
t = time.time()
try:
    pat = S.ceta(1024, 1.0, frames=18)
    d = pat.data.astype(float)
    print("pattern ok in %.1fs, max %.0f, sum %.3g, px %.4g" % (time.time() - t, d.max(), d.sum(), pat.metadata.binary_result.pixel_size.x))
    np.save(OUT / "nbd_live.npy", d)
    plt.imsave(OUT / "nbd_live.png", np.log1p(d), cmap="inferno")
    tr = truth(); print("truth:", {k: tr.get(k) for k in ("kind", "centre_nm", "radius_nm", "spots", "model")})
except Exception as ex:
    print("pattern refused:", ex)
S.imaging()
print("camlog:", za.camera_safety(m))
st = S.pos
print("stage a %.3f b %.3f deg; cube orientation", math.degrees(st.a), math.degrees(st.b))
json.dump({"q": q, "alpha": math.degrees(st.a), "beta": math.degrees(st.b)}, open(OUT / "nbd_live.json", "w"), default=float)
