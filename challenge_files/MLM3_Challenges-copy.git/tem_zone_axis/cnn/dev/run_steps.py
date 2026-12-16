"""Dev: run the solution's classical steps one by one and check each against the twin's truth."""
import json, math, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np
from mlm3 import zone_axis as za
from devprep import fresh
import my_solution as ms_

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 31
steps = sys.argv[2].split(",") if len(sys.argv) > 2 else ["tau", "find", "height"]
sample = "MgO_small_cubes"
m = za.connect(); cfg = m.service.autoscript.server.configuration
cfg.get_value("twin.lod=meso")
met0 = fresh(m, sample, seed)
met = lambda: json.loads(cfg.get_value("twin.metrics"))
print("start: eucentric %.2f um, rotation centre %.2f mrad" % (met0["eucentricZ_um"], met0["rotationCentre_mrad"]))
sol = ms_.Solver(m, sample, str(HERE / "out" / "run"))
S = sol.S
S.imaging(); S.spread_beam()
if "tau" in steps:
    sol.measure_tau()
if "find" in steps:
    pos, img = sol.find_particle()
    sol.particle_pos_df, sol.particle_img = pos, img
    # truth: which particle is that? image frame truth
    S.image(512, 0.1)
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]
    print("field centre", np.round(last["centre_nm"], 1), "field %.0f nm" % last["field_nm"])
if "height" in steps:
    t = time.time()
    sol.eucentric()
    print("height done in %.0fs: eucentric now %.3f um (defocus %.0f nm)" % (time.time() - t, met()["eucentricZ_um"], met()["defocus_nm"]))
if "tau2" in steps:
    sol.measure_tau()
print("camlog", za.camera_safety(m))
