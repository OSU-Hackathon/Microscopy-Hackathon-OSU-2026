"""Exploration: magnifications, pixel sizes, stage->image response, Flucam vs BM-Ceta geometry (dev only)."""
import json, math, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mlm3 import zone_axis as za
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
m = za.connect(); cfg = m.service.autoscript.server.configuration
cfg.get_value("twin.lod=meso")
za.prepare(m, "MgO_small_cubes", seed=11)
mags = list(m.optics.magnification.available_values)
print("mags:", [int(v.nominal) for v in mags])
print("CLs:", [round(v.nominal * 1e3) for v in m.optics.camera_length.available_values])
def set_mag(n):
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / n)))
def xcorr(a, b):
    A = np.fft.fft2(a - a.mean()); B = np.fft.fft2(b - b.mean())
    c = np.abs(np.fft.ifft2(A * np.conj(B))); i = np.unravel_index(np.argmax(c), c.shape)
    return np.array([(i[0] + c.shape[0] // 2) % c.shape[0] - c.shape[0] // 2, (i[1] + c.shape[1] // 2) % c.shape[1] - c.shape[1] // 2])
for mag in (46000, 94000, 195000, 410000):
    set_mag(mag)
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
    m.detectors.screen.insert(); fl = m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, 0.05); m.detectors.screen.retract()
    print("mag %d: ceta px %.3f nm, flucam px %.3f nm, flucam shape %s" % (
        m.optics.magnification.value.nominal, im.metadata.binary_result.pixel_size.x * 1e9,
        fl.metadata.binary_result.pixel_size.x * 1e9, fl.data.shape))
# stage response at 46 kx
set_mag(46000)
a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
px = a.metadata.binary_result.pixel_size.x
p = m.specimen.stage.position
for dx, dy in ((200e-9, 0), (0, 200e-9)):
    m.specimen.stage.absolute_move(StagePosition(x=p.x + dx, y=p.y + dy))
    b = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
    s = xcorr(b.data.astype(float), a.data.astype(float)) * px * 1e9
    print("stage +(%g,%g) nm -> image shift (row, col) nm:" % (dx * 1e9, dy * 1e9), s)
    m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y))
plt.imsave(OUT / "ceta46.png", a.data, cmap="gray")
m.detectors.screen.insert(); fl = m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, 0.05)
plt.imsave(OUT / "flu46.png", fl.data, cmap="gray")
print("screen current spread beam: %.3g A" % m.detectors.screen.measure_current())
