"""Development only (twin ground truth; never in a solution): which crystals are near the centre of the present field?
Takes one camera frame (as the harness does) and prints every crystalline object within --radius of the field
centre: its centre offset (nm and field fraction), size and, for rods, length and direction. Changes nothing else.

    $PY scripts_dev/probe_truth_here.py --sample needles_on_holey [--radius 600]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from mlm3 import zone_axis as za  # noqa: E402
from tem_twin3 import multiscale as ms  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sample", required=True)
ap.add_argument("--radius", type=float, default=600.0)
a = ap.parse_args()
m = za.connect(port=int(os.environ.get("TWIN_PORT", 7525)))
obj, frac = za.object_at_centre(m, a.sample)
cfg = m.service.autoscript.server.configuration
last = json.loads(cfg.get_value("twin.mtruth")).get("last") or {}
cx, cy = last["centre_nm"]
field = last["field_nm"]
print("field %.1f nm, centre (%.1f, %.1f) nm; nearest crystal at %.3f of the field" % (field, cx, cy, frac or -1))
sp = ms.build(a.sample)
r = a.radius
t = sp.truth(cx - r, cy - r, cx + r, cy + r)
rows = []
for p in t.get("particles") or []:
    if ms.material(p["material"]).kind != "crystal":
        continue
    d = math.hypot(p["x_nm"] - cx, p["y_nm"] - cy)
    extra = {k: p[k] for k in p if k not in ("x_nm", "y_nm", "orientation_matrix", "material")
             and not isinstance(p[k], (list, dict))}
    rows.append((d, p["material"], round(p["x_nm"] - cx, 1), round(p["y_nm"] - cy, 1), extra))
for d, mat, dx, dy, extra in sorted(rows)[:12]:
    print("  %7.1f nm (%.3f field)  %-8s dx=%7.1f dy=%7.1f  %s" % (d, d / field, mat, dx, dy, extra))
