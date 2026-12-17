"""Development probe (uses ground truth; never part of run()): does the indexed fit's model describe an FeOx
pattern? Finds and centres a particle, takes one nano-beam pattern, and compares the fit cost at the particle's
TRUE orientation (from the twin) for the FeO, Fe2O3 and composite lattices with the cost of a fit from scratch.
Changes the twin it runs on.

    source consolidated/env.sh headless && $PY consolidated/scripts_dev/probe_feox_fit.py --seed 11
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
from tem_twin3.multiscale import fields as fl  # noqa: E402
from zalib import index as X  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.nanobeam import NanoBeam  # noqa: E402
from zalib.scope import Scope  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sample", default="FeOx_core_shell")
ap.add_argument("--seed", type=int, default=11)
a = ap.parse_args()
m = za.connect(port=int(os.environ.get("TWIN_PORT", 7525)))
za.prepare(m, a.sample, a.seed)
sc = Scope(m, log=lambda *x, **k: print("   ", x[0] if x else "", {kk: v for kk, v in k.items()}) if x and x[0] in (
    "index fit",) else None)
S.set_profile(a.sample)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
S.eucentric_height(sc, cal)
col.after_height()
assert S.find_and_centre(sc, cal), "no particle"
S.fine_height(sc, cal)
obj, dist = za.object_at_centre(m, a.sample)
print("particle at centre: dist/field=%.3f" % dist, obj["info"].get("material"), obj["info"].get("size_nm"))
Rc = za.nearest_rotation(np.asarray(obj["R"], float))
nb = NanoBeam(sc, col, recentre=lambda: True)
nb.lattices = X.lattices_for(a.sample)
nb.save()
nb.reset_particle()
nb.setup()
nb.relocate()
nb.diffraction_mode()
nb.reference_beam(setup=nb.exposure is None)
lam = nb.lam * 1e9
t0 = float(sc.particle_size_nm or 16.0)
for k in range(2):
    v = nb.index_view()
    p = sc.pos
    al, be = math.degrees(p.a), math.degrees(p.b)
    Rtrue = fl.stage_rotation(al, be) @ Rc
    print("view %d: alpha %.2f beta %.2f spots %d; true nearest hematite axis %s" % (
        k, al, be, v["n_spots"], za.zone_misorientation(Rc, obj["structure"], al, be)))
    for name in ("FeO", "Fe2O3", "FeOx"):
        L = X._lattice(name)
        res = []
        for lab, R0 in (("true", Rtrue), ("true+mirror", X.MIRROR_Z @ Rtrue),
                        ("true,flipY", np.diag([1, -1, 1.0]) @ Rtrue), ("true,flipX", np.diag([-1, 1, 1.0]) @ Rtrue)):
            f = X.fit_orientation(L, lam, v["samp"], v["rmax"], [R0], t0, spots_th=v["sth"], sigma_mrad=v["sigma"],
                                  always=1, max_starts=0)
            if f is not None:
                ang = math.degrees(math.acos(np.clip((np.trace(f[1] @ R0.T) - 1) / 2, -1, 1)))
                res.append("%s cost %.3f (refined %.1f deg away)" % (lab, f[0], ang))
        r = X.fit_views([v], [L], lam, t0)
        print("  %-6s %s | from scratch: cost %s zone %s mis %s" % (
            name, "; ".join(res), None if r is None else round(r["cost"], 3), None if r is None else r["zone"],
            None if r is None else round(r["mis_mrad"], 1)))
    np.save(Path.home() / ("mlm3/runs/cons/feox_pattern_%d_%d.npy" % (a.seed, k)), nb.pattern().data)
    sc.tilt_to(a=p.a + math.radians(2.0), b=p.b)
    nb.relocate()
    nb.diffraction_mode()
nb.restore_imaging()
