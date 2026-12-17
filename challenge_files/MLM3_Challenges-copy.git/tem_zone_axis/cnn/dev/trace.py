"""Dev: the solution's sequence up to one nano-beam pattern, with the truth after each stage."""
import json, math, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np
from mlm3 import zone_axis as za
from devprep import fresh
import my_solution as ms_

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
m = za.connect(); cfg = m.service.autoscript.server.configuration
cfg.get_value("twin.lod=meso")
fresh(m, "MgO_small_cubes", seed)
tr = lambda: json.loads(cfg.get_value("twin.mtruth"))["last"]
met = lambda: json.loads(cfg.get_value("twin.metrics"))
sp = za.ms.build("MgO_small_cubes")
sol = ms_.Solver(m, "MgO_small_cubes", str(HERE / "out" / "run"), log=lambda *a: None)
S = sol.S
def beam(label):
    S.diffraction(); S.set_cl(0.46); S.flucam(256, 0.01); b = tr(); S.imaging()
    bx, by = b["centre_nm"]
    near = sp.truth(bx - 60, by - 60, bx + 60, by + 60).get("particles") or []
    d = min([math.hypot(q["x_nm"] - bx, q["y_nm"] - by) for q in near] or [-1])
    print("%-22s beam r %7.1f nm at (%8.1f, %8.1f), nearest particle %.1f nm | z err %.3f um, alpha %.2f" % (
        label, b["radius_nm"], bx, by, d, met()["eucentricZ_um"], math.degrees(S.pos.a)))
print("start z err %.2f um" % met()["eucentricZ_um"])
S.imaging(); S.spread_beam()
sol.eucentric()
print("after height: z err %.3f um" % met()["eucentricZ_um"])
sol.measure_tau()
pos, img = sol.find_particle(); sol.particle_pos_df, sol.particle_img = pos, img
sol.B = ms_.BeamAligner(S, log=lambda *a: None)
sol.v_cross = sol.B.condense()
print("condense: v %.4f, flucam probe r %.1f nm" % (sol.v_cross, sol.B.probe_r_nm))
beam("after condense")
S.spread_beam()
sol.particle_pos_df, sol.particle_img = sol.track(sol.particle_img, sol.particle_pos_df)
target = sol.to_focus(sol.particle_pos_df, ms_.SEARCH_DF)
sol.place_probe(target)
beam("probe on target")
# truth particle at the target pixel: map via the in-focus field
S.spread_beam(); S.defocus = 0; S.image(512, 0.1); f = tr()
cx, cy = f["centre_nm"]; px = 2.523
print("in-focus field centre (%.1f, %.1f); target px %s" % (cx, cy, np.round(target, 1)))
tx, ty = np.array([cx, cy]) + ms_._R_IMG @ ((np.asarray(target) - 255.5) * px)
near = sp.truth(tx - 60, ty - 60, tx + 60, ty + 60).get("particles") or []
print("target -> specimen (%.1f, %.1f): nearest particle %.1f nm" % (tx, ty, min([math.hypot(q["x_nm"] - tx, q["y_nm"] - ty) for q in near] or [-1])))
