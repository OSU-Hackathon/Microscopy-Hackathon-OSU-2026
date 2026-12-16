"""Dev: the 46 kx search frame of a specimen next to the twin's class map (which pixels are particles), with the
blobs the detector finds and the one it would pick. Changes the shared twin.
    source zone_axis/env.sh && SAMPLE=Ag_nanoprisms $PY zone_axis/scripts/dev/look_search.py"""
import base64
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.imaging import find_particles  # noqa: E402
from zalib.scope import Scope  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
sample = os.environ.get("SAMPLE", "Ag_nanoprisms")
out = os.path.expanduser("~/mlm3/runs/look")
os.makedirs(out, exist_ok=True)
za.prepare(m, sample, seed=int(os.environ.get("SEED", 2026)))
cfg.get_value("twin.lod=meso")
sc = Scope(m, log=lambda *a, **k: None)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.select_c2()
col.gun_tilt()
col._spread(0.75)
S.eucentric_height(sc, cal)
t = json.loads(cfg.get_value("twin.metrics"))
print(sample, "eucZ %.3f um" % t["eucentricZ_um"])
MAG = int(os.environ.get("MAG", 46000))
if os.environ.get("GOTO"):                                   # dev: a known place of the specimen, "x_nm,y_nm"
    from autoscript_tem_microscope_client.structures import StagePosition
    gx, gy = (float(v) * 1e-9 for v in os.environ["GOTO"].split(","))
    m.specimen.stage.absolute_move(StagePosition(x=gx, y=gy))
if os.environ.get("TILT0"):
    sc.tilt_to(a=0.0, b=0.0)
sc.set_mag(MAG)
sc.defocus = S.particle_defocus(MAG)
f = sc.acquire(1024, float(os.environ.get("EXP", 0.5)))
n = f.data.shape[0]
r = json.loads(cfg.get_value("twin.classmap=%d" % n))
names = r.get("names")
cm = np.frombuffer(base64.b64decode(r["data"]), np.uint8).reshape(r["n"], r["n"])
print("class names", names, "pixels per class", {names[i]: int((cm == i).sum()) for i in range(len(names))})
blobs = find_particles(f.data, f.px * 1e9, dmax_nm=130.0)
b = S.pick_particle(blobs, n, f.px * 1e9, dmax_nm=110.0)
pi = names.index("particle") if "particle" in names else 3
on = [bool(cm[int(round(x.row)), int(round(x.col))] == pi) for x in blobs]
print("frame px %.2f nm; %d blobs, %d on a particle; pick %s on a particle: %s" % (
    f.px * 1e9, len(blobs), sum(on), None if b is None else (round(b.row), round(b.col), round(b.size_px * f.px * 1e9, 1), round(b.contrast, 1)),
    None if b is None else bool(cm[int(round(b.row)), int(round(b.col))] == pi)))
for x, o in list(zip(blobs, on))[:12]:
    print("   blob size %5.1f nm contrast %5.1f compact %.2f aspect %.1f on-particle %s" % (x.size_px * f.px * 1e9, x.contrast, x.compact, x.aspect, o))
import scipy.ndimage as ndi
lab, k = ndi.label(cm == pi)
sizes = ndi.sum(cm == pi, lab, index=np.arange(1, k + 1)) if k else []
print("truth: %d particle regions, equivalent diameters (nm): %s" % (k, np.round(np.sort(2 * np.sqrt(np.asarray(sizes) / np.pi) * f.px * 1e9)[::-1][:12], 0)))
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
lo, hi = np.percentile(f.data, [1, 99])
ax[0].imshow(f.data, cmap="gray", vmin=lo, vmax=hi)
for x, o in zip(blobs, on):
    ax[0].plot(x.col, x.row, "o", mfc="none", mec="lime" if o else "red", ms=8)
if b is not None:
    ax[0].plot(b.col, b.row, "s", mfc="none", mec="yellow", ms=16)
ax[0].set_title("%s, %.0f kx, defocus %.1f um" % (sample, MAG / 1e3, sc.defocus * 1e6))
ax[1].imshow(cm, cmap="tab10")
ax[1].set_title("class map %s" % names)
plt.tight_layout()
tag = os.environ.get("TAG", "")
plt.savefig("%s/%s%s.png" % (out, sample, tag), dpi=60)
np.savez_compressed("%s/%s%s.npz" % (out, sample, tag), img=f.data.astype(np.float32), cm=cm, px=f.px)
sc.defocus = 0.0
