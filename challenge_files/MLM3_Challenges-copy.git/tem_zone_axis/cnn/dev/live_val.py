"""Dev: live nano-beam patterns on a real particle at several tilts, with truth labels (for checking the CNN on the
real camera domain). Uses the solution's own steps for everything except the labels."""
import json, math, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np
from mlm3 import zone_axis as za
from devprep import fresh
import my_solution as ms_
import geometry as G

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 32
n_tilts = int(sys.argv[2]) if len(sys.argv) > 2 else 6
sample = "MgO_small_cubes"
m = za.connect(); cfg = m.service.autoscript.server.configuration
cfg.get_value("twin.lod=meso")
fresh(m, sample, seed)
sol = ms_.Solver(m, sample, str(HERE / "out" / "run"), log=lambda *a: None)
S = sol.S
S.imaging(); S.spread_beam()
sol.measure_tau()
pos, img = sol.find_particle(); sol.particle_pos_df, sol.particle_img = pos, img
sol.eucentric()
sol.particle_pos_df, sol.particle_img = sol.track(sol.particle_img, sol.particle_pos_df)
sol.measure_tau()
sol.B = ms_.BeamAligner(S, log=lambda *a: None)
sol.v_cross = sol.B.condense()
S.spread_beam()
sol.particle_pos_df, sol.particle_img = sol.track(sol.particle_img, sol.particle_pos_df)
axes = G.axis_set(2)
sp = za.ms.build(sample)
rng = np.random.default_rng(seed)
p0 = S.pos; a0, b0 = math.degrees(p0.a), math.degrees(p0.b)
X, Y, INFO = [], [], []
for k in range(n_tilts):
    if k:
        a, b = a0 + rng.uniform(-3, 3), b0 + rng.uniform(-3, 3)
        S.tilt(math.radians(a), math.radians(b))
        sol.particle_pos_df, sol.particle_img = sol.track(sol.particle_img, sol.particle_pos_df)
    target = sol.to_focus(sol.particle_pos_df, ms_.SEARCH_DF)
    pat = sol.nbd(target)
    # truth: the beam and the particle under it
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]   # the pattern frame itself
    bx, by = last["centre_nm"]
    print("   beam r %.1f nm at %s; probe r on flucam %.1f nm" % (last.get("radius_nm") or -1, np.round(last["centre_nm"], 1), sol.B.probe_r_nm))
    near = sp.truth(bx - 40, by - 40, bx + 40, by + 40).get("particles") or []
    p = S.pos; a, b = math.degrees(p.a), math.degrees(p.b)
    if not near:
        print("tilt %d: no particle under the beam" % k); continue
    q = min(near, key=lambda q: math.hypot(q["x_nm"] - bx, q["y_nm"] - by))
    mat = za.ms.material(q["material"])
    ang, uvw, t = G.nearest_axis(np.asarray(q["orientation_matrix"]), np.asarray(mat.structure.A), a, b, axes)
    dist = math.hypot(q["x_nm"] - bx, q["y_nm"] - by)
    try:
        tp, spread, c = ms_.predict_tilt(pat)
    except Exception as ex:
        tp, spread, c = np.array([np.nan, np.nan]), np.nan, None
    print("tilt %d: a %.2f b %.2f | beam %.1f nm from a %.1f nm %s | true t %s (%.1f mrad to %s) | CNN %s err %.1f" % (
        k, a, b, dist, q["equivalent_diameter_nm"], q["material"], np.round(t, 1), ang, uvw, np.round(tp, 1), np.linalg.norm(tp - t)))
    X.append(pat.astype(np.float32)); Y.append(t); INFO.append(dict(a=a, b=b, dist=dist, size=q["equivalent_diameter_nm"], spots=last.get("spots")))
np.savez_compressed(HERE / "out" / ("live_val_%d.npz" % seed), X=np.array(X), Y=np.array(Y), INFO=json.dumps(INFO))
print("camlog", za.camera_safety(m))
