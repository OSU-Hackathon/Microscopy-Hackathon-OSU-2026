"""Probe: load the demo specimen with seed 11 (as the test does), image at 5/46/94 kx, and measure the particle walk
for a +1 deg alpha tilt (-> eucentric height). Run:  source zone_axis/env.sh && $PY zone_axis/scripts/probe_search_and_walk.py
Result 2026-12-15: walk 495 nm/deg -> |z| 28.35 um vs hidden -28.51 um. NOTE: changes the twin's state."""
import os, sys, json, math, time
from pathlib import Path
sys.path.insert(0, os.environ["MLM3"])
import numpy as np
from mlm3 import zone_axis as za
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = str(Path(__file__).resolve().parents[1] / "runs")
m = za.connect(); cfg = m.service.autoscript.server.configuration
t0 = time.time()
truth = za.prepare(m, za.DEMO_SAMPLE, seed=11)
print("prepare %.1fs  truth:" % (time.time()-t0), {k: truth[k] for k in list(truth)[:12]})
print(cfg.get_value("twin.lod=meso"))
def set_mag(n):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / n)))
    return m.optics.magnification.value.nominal
def shot(n=512, t=0.2): return m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
p = m.specimen.stage.position
print("start x %.2f y %.2f um a %.2f b %.2f deg" % (p.x*1e6, p.y*1e6, math.degrees(p.a), math.degrees(p.b)))
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for k, mag in enumerate([5000, 46000, 94000]):
    set_mag(mag); t = time.time(); img = shot()
    px = img.metadata.binary_result.pixel_size.x
    d = img.data.astype(float)
    print("mag %d: %.1fs px %.2f nm field %.0f nm, counts min/med/max %.0f/%.0f/%.0f" % (mag, time.time()-t, px*1e9, px*1e9*d.shape[0], d.min(), np.median(d), d.max()))
    ax[k].imshow(d, cmap="gray"); ax[k].set_title("%d x, px %.2f nm" % (mag, px*1e9)); ax[k].axis("off")
plt.savefig(out + "/search.png", dpi=70, bbox_inches="tight")
# eucentric walk at 46 kx
set_mag(46000)
def xc(a, b):
    A = np.fft.fft2(a-a.mean()); B = np.fft.fft2(b-b.mean()); c = np.abs(np.fft.ifft2(A*np.conj(B)))
    i = np.unravel_index(np.argmax(c), c.shape); n = c.shape
    return np.array([(i[0]+n[0]//2)%n[0]-n[0]//2, (i[1]+n[1]//2)%n[1]-n[1]//2])
a0 = m.specimen.stage.position.a
im0 = shot().data.astype(float)
m.specimen.stage.absolute_move(StagePosition(a=a0 + math.radians(1)))
im1 = shot(); px = im1.metadata.binary_result.pixel_size.x
d = xc(im1.data.astype(float), im0) * px
print("walk %s nm for +1 deg -> |z| ~ %.2f um ; hidden truth %.2f um" % (np.round(d*1e9), np.hypot(*d)/math.sin(math.radians(1))*1e6, json.loads(cfg.get_value("twin.metrics"))["eucentricZ_um"]))
m.specimen.stage.absolute_move(StagePosition(a=a0))
try:
    print("camera safety:", za.camera_safety(m))
except ValueError:
    print("camera safety: twin.camlog not available on this twin build")
