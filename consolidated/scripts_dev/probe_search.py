"""Development probe (uses ground truth; never part of run()): align the column, set the height, then take search
tiles and print every detected blob beside the true particles in the field. Changes the twin it runs on.

    source consolidated/env.sh headless && $PY consolidated/scripts_dev/probe_search.py --sample Ag_nanoprisms --seed 2032
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from mlm3 import zone_axis as za  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.imaging import find_particles  # noqa: E402
from zalib.scope import Scope  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sample", default="Ag_nanoprisms")
ap.add_argument("--seed", type=int, default=2032)
ap.add_argument("--mags", default="46000,23000,9500")
ap.add_argument("--tiles", type=int, default=6)
ap.add_argument("--out", default=str(Path.home() / "mlm3/runs/cons/probe"))
a = ap.parse_args()
out = Path(a.out) / ("%s_%d" % (a.sample, a.seed))
out.mkdir(parents=True, exist_ok=True)
m = za.connect(port=int(os.environ.get("TWIN_PORT", 7525)))
cfg = m.service.autoscript.server.configuration
za.prepare(m, a.sample, a.seed)
sc = Scope(m, log=lambda *x, **k: None)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
S.eucentric_height(sc, cal)
col.after_height()
print("aligned; height set")
sp = za.ms.build(a.sample)
for mag in [float(x) for x in a.mags.split(",")]:
    sc.set_mag(mag)
    df0 = sc.defocus
    sc.defocus = df0 + S.particle_defocus(mag)
    p0 = sc.pos
    spiral = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    for k, (i, j) in enumerate(spiral[:a.tiles]):
        f = sc.acquire(256, 0.05)
        step = 0.8 * 256 * f.px
        sc.move_xy(p0.x + i * step, p0.y + j * step)
        f = sc.acquire(1024, 0.5)
        n = f.data.shape[0]
        px_nm = f.px * 1e9
        blobs = find_particles(f.data, px_nm, dmax_nm=130.0)
        pick = S.pick_particle(blobs, n, px_nm, dmin_nm=5.0, dmax_nm=110.0)
        last = json.loads(cfg.get_value("twin.mtruth")).get("last") or {}
        cx, cy = last.get("centre_nm", (0, 0))
        field = last.get("field_nm", n * px_nm)
        tt = sp.truth(cx - field / 2, cy - field / 2, cx + field / 2, cy + field / 2)
        ps = [q for q in tt.get("particles") or []]
        np.savez_compressed(out / ("m%d_t%d.npz" % (mag, k)), a=f.data.astype(np.float32), px=f.px, cx=cx, cy=cy,
                            field=field)
        print("== mag %d tile %d: field %.0f nm, %d blobs, pick %s" % (
            mag, k, field, len(blobs), None if pick is None else (round(pick.row), round(pick.col),
                                                                   round(pick.size_px * px_nm, 1), round(pick.contrast, 1))))
        for q in ps:
            print("   TRUE %-5s size %s at (%+.0f, %+.0f) nm" % (q["material"], q.get("size_nm"), q["x_nm"] - cx,
                                                                q["y_nm"] - cy))
        for b in blobs[:8]:
            print("   blob (%4d, %4d) px  d %.1f nm  contrast %.1f  compact %.2f" % (
                b.row, b.col, b.size_px * px_nm, b.contrast, b.compact))
    sc.defocus = df0
    sc.move_xy(p0.x, p0.y)
