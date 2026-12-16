"""Dev: what the particle detector sees with and without the objective aperture, at the centring magnifications.
Changes the shared twin.
    source zone_axis/env.sh && SAMPLE=MgO_cubes_on_lacey SEED=2026 $PY zone_axis/scripts/dev/objlook.py"""
import json
import math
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
from zalib.scope import Scope  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
sample = os.environ.get("SAMPLE", "MgO_cubes_on_lacey")
seed = int(os.environ.get("SEED", 2026))
za.prepare(m, sample, seed=seed)
cfg.get_value("twin.lod=meso")
sc = Scope(m, log=print)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
print("TRUTH objective aperture offset mrad (aperture out)", json.loads(cfg.get_value("twin.metrics"))["objApertureOffset_mrad"])
S.eucentric_height(sc, cal)
col.after_height()
assert S.find_and_centre(sc, cal)
want = sc.particle_size_nm
obj, dist = za.object_at_centre(m, sample)
print("TRUTH particle %.3f field from centre, size %s; detector size %.1f nm" % (dist, obj["info"].get("size_nm"), want))
mags = [int(v) for v in os.environ.get("MAGS", "46000,94000,200000,330000").split(",")]
fig, ax = plt.subplots(4, len(mags), figsize=(5 * len(mags), 20))
for j, mag in enumerate(mags):
    sc.set_mag(mag)
    for i, (ap, df) in enumerate(((False, S.particle_defocus(mag)), (True, S.particle_defocus(mag)), (True, -0.3e-6), (True, 0.0))):
        sc.objective(ap)
        sc.defocus = df
        f = sc.acquire(512, 0.3)
        n = f.data.shape[0]
        res = []
        for mode in ("dark", "energy"):
            blobs = S.find_particles(f.data, f.px * 1e9, dmin_nm=3.0, dmax_nm=max(120.0, 3.0 * want), mode=mode, size_nm=float(np.clip(want, 8.0, 60.0)))
            c = [b for b in blobs if math.hypot(b.row - n / 2, b.col - n / 2) < 0.3 * n and b.size_px * f.px * 1e9 >= 5.0]
            b = min(c, key=lambda b: math.hypot(b.row - n / 2, b.col - n / 2)) if c else None
            res.append((mode, len(blobs), None if b is None else (round(b.row - n / 2, 1), round(b.col - n / 2, 1), round(b.size_px * f.px * 1e9, 1), round(b.contrast, 1))))
        b, mode = S.locate(f, mag, want, 0.3)
        print("mag %6d aperture %-3s defocus %5.2f um: locate -> %s %s | %s" % (
            mag, "in" if ap else "out", df * 1e6, mode,
            None if b is None else (round(b.row - n / 2, 1), round(b.col - n / 2, 1), round(b.size_px * f.px * 1e9, 1), round(b.contrast, 1)), res))
        lo, hi = np.percentile(f.data, [1, 99])
        ax[i, j].imshow(f.data, cmap="gray", vmin=lo, vmax=hi)
        if b is not None:
            ax[i, j].plot(b.col, b.row, "o", mfc="none", mec="lime", ms=14)
        ax[i, j].set_title("%d kx, aperture %s, df %.2f um" % (mag / 1e3, "in" if ap else "out", df * 1e6), fontsize=9)
sc.objective(False)
sc.defocus = 0.0
plt.tight_layout()
plt.savefig(os.path.expanduser("~/mlm3/runs/objap/look_%s_%d.png" % (sample, seed)), dpi=50)
