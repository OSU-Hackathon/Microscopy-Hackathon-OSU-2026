"""Dev: why does the probe miss the particle? Map image pixels to specimen nm with the truth, then follow the probe."""
import json, math, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np
from mlm3 import zone_axis as za
from devprep import fresh
import my_solution as ms_
from vision import detect_particles

m = za.connect(); cfg = m.service.autoscript.server.configuration
cfg.get_value("twin.lod=meso")
fresh(m, "MgO_small_cubes", 32)
tr = lambda: json.loads(cfg.get_value("twin.mtruth"))["last"]
sol = ms_.Solver(m, "MgO_small_cubes", str(HERE / "out" / "run"), log=lambda *a: None)
S = sol.S
S.imaging(); S.spread_beam()
sol.measure_tau()
sol.eucentric()
sol.measure_tau()
print("tau px/um", sol.tau_px * 1e-6)
pos, img = sol.find_particle()
px = 2.523e-9
t = tr()
cx, cy = t["centre_nm"]
objs = t["objects"]["particles"]
P = detect_particles(img, px)
D = np.array([[p["row"], p["col"]] for p in P[:30]], float)
T = np.array([[o["x_nm"] - cx, o["y_nm"] - cy] for o in objs])
# fit pixel -> nm: nm = R s (px - c0) for rotations / flips, nearest-neighbour matching
best = None
c0 = np.array([255.5, 255.5])
for flip in (1, -1):
    for ang in np.radians(np.arange(0, 360, 1.0)):
        R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]) @ np.diag([1, flip])
        Q = (R @ ((D - c0) * px * 1e9).T).T
        d = np.min(np.linalg.norm(Q[:, None] - T[None], axis=2), axis=1)
        sc = np.mean(np.minimum(d, 30))
        if best is None or sc < best[0]:
            best = (sc, ang, flip, R)
sc, ang, flip, R = best
print("pixel->nm map: rotation %.0f deg flip %d, mean match %.1f nm (with defocus shift)" % (math.degrees(ang), flip, sc))
def to_nm(p):
    return (R @ ((np.asarray(p) - c0) * px * 1e9)) + np.array([cx, cy])
# the chosen particle
q_df = to_nm(pos)
target = sol.to_focus(pos, ms_.SEARCH_DF)
q_f = to_nm(target)
near = min(objs, key=lambda o: math.hypot(o["x_nm"] - q_f[0], o["y_nm"] - q_f[1]))
print("chosen px", pos, "-> in focus px", np.round(target, 1))
print("nearest truth particle to the in-focus position: %.1f nm away (to the defocused position: %.1f nm)" % (
    math.hypot(near["x_nm"] - q_f[0], near["y_nm"] - q_f[1]),
    min(math.hypot(o["x_nm"] - q_df[0], o["y_nm"] - q_df[1]) for o in objs)))
sol.B = ms_.BeamAligner(S, log=lambda *a: None)
sol.v_cross = sol.B.condense()
S.spread_beam()
# where is the field now (condense changes mags, the stage did not move)
S.set_mag(46000); S.defocus = 0; S.image(512, 0.1); t2 = tr()
print("field centre after condense: shift %.1f nm" % math.hypot(t2["centre_nm"][0] - cx, t2["centre_nm"][1] - cy))
r = sol.place_probe(target)
print("probe on flucam at", np.round(r["c"], 1), "target", np.round(target, 1))
S.diffraction(); S.set_cl(0.46); S.flucam(256, 0.01); b = tr(); S.imaging(); S.spread_beam()
print("beam truth at", np.round(b["centre_nm"], 1), "r %.1f" % b["radius_nm"], " target nm", np.round(q_f, 1),
      " particle", (near["x_nm"], near["y_nm"]), " beam-particle %.1f nm" % math.hypot(b["centre_nm"][0] - near["x_nm"], b["centre_nm"][1] - near["y_nm"]))
