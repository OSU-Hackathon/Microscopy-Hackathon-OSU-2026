"""Development only (twin ground truth; never in a solution): after a run, the crystals near the centre of a fresh
frame with their distance from the centre and their misorientation at the current tilt. Shows whether the crystal
the run aligned is the one the scorer takes (the nearest to the centre). Changes nothing but takes one frame.

    $PY scripts_dev/truth_neighbours.py Au_on_holey_carbon [--port 7524] [--radius 60]
"""
from __future__ import annotations

import argparse
import json
import math
import os

from autoscript_tem_microscope_client.enumerations import CameraType
from mlm3 import zone_axis as za

ap = argparse.ArgumentParser()
ap.add_argument("sample")
ap.add_argument("--port", type=int, default=int(os.environ.get("TWIN_PORT", 7524)))
ap.add_argument("--radius", type=float, default=60.0, help="nm around the frame centre")
a = ap.parse_args()
m = za.connect(port=a.port)
cfg = m.service.autoscript.server.configuration
m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1)
last = json.loads(cfg.get_value("twin.mtruth")).get("last") or {}
cx, cy = last["centre_nm"]
field = last["field_nm"]
al, be = math.degrees(m.specimen.stage.position.a), math.degrees(m.specimen.stage.position.b)
sp = za.ms.build(a.sample)
r = a.radius
t = sp.truth(cx - r, cy - r, cx + r, cy + r)
rows = []
for p in t.get("particles") or []:
    mat = za.ms.material(p["material"])
    if mat.kind != "crystal":
        continue
    mis, uvw = za.zone_misorientation(p["orientation_matrix"], mat.structure, al, be)
    rows.append((math.hypot(p["x_nm"] - cx, p["y_nm"] - cy), p["x_nm"] - cx, p["y_nm"] - cy, mis, uvw,
                 p.get("diameter_nm") or p.get("size_nm") or p.get("d_nm")))
rows.sort()
print("field %.0f nm  alpha %.2f beta %.2f  (offset as fraction of field; scorer takes the first row)" % (field, al, be))
for d, dx, dy, mis, uvw, size in rows:
    print("  dist %5.1f nm (%.3f)  at (%6.1f, %6.1f)  mis %7.2f mrad  zone %s  size %s" %
          (d, d / field, dx, dy, mis, uvw, size))
