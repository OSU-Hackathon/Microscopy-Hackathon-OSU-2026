"""Development only (twin ground truth; never in a solution). Why does the Ag prism search miss most prisms?
Prepares Ag_nanoprisms (changes the twin), aligns the column and the height as the pipeline does, then takes the
wide search frames (23 kx, search defocus) of a spiral and, in each, compares the detector's blobs (dark and
outline/"energy" passes, all sizes and contrasts) with the true prism positions in the field. Prints per frame:
true prisms (size), the nearest blob to each (size, contrast) or "missed", and what pick_particle took.
Frames are saved to ~/mlm3/runs/cons/agdet/ for offline tuning.

    $PY scripts_dev/probe_ag_detect.py --seed 11 --tiles 9
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from mlm3 import zone_axis as za  # noqa: E402
from tem_twin3 import multiscale as ms  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.imaging import find_particles  # noqa: E402
from zalib.scope import Scope  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--tiles", type=int, default=9)
ap.add_argument("--mag", type=float, default=23000)
a = ap.parse_args()
sample = "Ag_nanoprisms"
out = Path.home() / "mlm3/runs/cons/agdet"
out.mkdir(parents=True, exist_ok=True)
m = za.connect(port=int(os.environ.get("TWIN_PORT", 7525)))
za.prepare(m, sample, a.seed)
sc = Scope(m, log=lambda *x, **k: None)
S.set_profile(sample)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
S.eucentric_height(sc, cal)
col.after_height()
cfg = m.service.autoscript.server.configuration
sp = ms.build(sample)

sc.set_mag(a.mag)
M = cal.get()
df0 = sc.defocus
sc.defocus = df0 + S.particle_defocus(a.mag)
p0 = sc.pos
spiral = S._spiral(a.tiles)
rows = []
for k, (i, j) in enumerate(spiral[:a.tiles]):
    if k:
        f = sc.acquire(256, 0.05)
        step = 0.8 * 256 * f.px
        sc.move_xy(p0.x + i * step, p0.y + j * step)
    f = sc.acquire(1024, 0.5)
    last = json.loads(cfg.get_value("twin.mtruth")).get("last") or {}
    cx, cy = last["centre_nm"]
    field = last["field_nm"]
    n = f.data.shape[0]
    px_nm = f.px * 1e9
    t = sp.truth(cx - field / 2, cy - field / 2, cx + field / 2, cy + field / 2)
    prisms = [p for p in t.get("particles") or [] if p["material"] == "Ag"]
    dark = find_particles(f.data, px_nm, dmax_nm=130.0)
    energy = find_particles(f.data, px_nm, dmin_nm=3.0, dmax_nm=200.0, mode="energy", size_nm=30.0)
    pick_d = S.pick_particle(dark, n, px_nm, dmin_nm=12.0, dmax_nm=110.0)
    pick_e = S.pick_particle(energy, n, px_nm, dmin_nm=30.0, dmax_nm=180.0, min_contrast=15.0)
    np.savez_compressed(out / ("s%d_t%d.npz" % (a.seed, k)), img=f.data.astype(np.float32), px=f.px, cx=cx, cy=cy,
                        field=field, M=M, prisms=np.array([[p["x_nm"], p["y_nm"]] for p in prisms]).reshape(-1, 2))
    # true prism -> pixel: try both signs of the stage-to-picture map, keep the one with more blob matches
    best = None
    for sgn in (1.0, -1.0):
        hits = []
        for p in prisms:
            d = sgn * (M @ np.array([(p["x_nm"] - cx), (p["y_nm"] - cy)]) * 1e-9) / f.px   # (row, col) px?
            r, c = n / 2 + d[0], n / 2 + d[1]
            bl = [(math.hypot(b.row - r, b.col - c), b, kind) for kind, bs in (("energy", energy), ("dark", dark))
                  for b in bs]
            near = min(bl, key=lambda x: x[0]) if bl else None
            hits.append((p, r, c, near))
        score = sum(1 for h in hits if h[3] is not None and h[3][0] * px_nm < 60)
        if best is None or score > best[0]:
            best = (score, sgn, hits)
    print("tile %d (%d,%d): %d prisms in field, %d energy blobs, %d dark blobs; pick dark=%s energy=%s (sign %+d)" % (
        k, i, j, len(prisms), len(energy), len(dark),
        None if pick_d is None else (round(pick_d.size_px * px_nm), round(pick_d.contrast, 1)),
        None if pick_e is None else (round(pick_e.size_px * px_nm), round(pick_e.contrast, 1)), best[1]))
    for p, r, c, near in best[2]:
        inside = 0.1 * n <= r <= 0.9 * n and 0.1 * n <= c <= 0.9 * n
        if near is not None and near[0] * px_nm < 60:
            b, kind = near[1], near[2]
            print("    prism d=%s at px (%.0f, %.0f)%s: %s blob size %.0f nm contrast %.1f compact %.2f" % (
                p.get("size_nm"), r, c, "" if inside else " [edge]", kind, b.size_px * px_nm, b.contrast,
                b.compact))
        else:
            print("    prism d=%s at px (%.0f, %.0f)%s: missed" % (p.get("size_nm"), r, c, "" if inside else " [edge]"))
sc.defocus = df0
