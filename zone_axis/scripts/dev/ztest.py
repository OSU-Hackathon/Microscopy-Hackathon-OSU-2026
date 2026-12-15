"""Dev check (uses ground truth, changes the twin): eucentric_height from known starting errors.
   source zone_axis/env.sh && ZA=$PWD/zone_axis SEED=11 $PY zone_axis/scripts/dev/ztest.py"""
import os, sys, json, time
sys.path.insert(0, os.environ["MLM3"]); sys.path.insert(0, os.environ["ZA"])
from mlm3 import zone_axis as za
from zalib.scope import Scope
from zalib import stages as S
m = za.connect(port=int(os.environ["TWIN_PORT"])); cfg = m.service.autoscript.server.configuration
eu = lambda: json.loads(cfg.get_value("twin.metrics"))["eucentricZ_um"]
za.prepare(m, za.DEMO_SAMPLE, seed=int(os.environ.get("SEED", 11))); cfg.get_value("twin.lod=meso")
sc = Scope(m, log=lambda s, **k: None); S.safe_start(sc)
zfix = sc.pos.z - eu()*1e-6
for err in [100e-6, 45e-6, -30e-6, 25e-6, -60e-6, 2e-6, -1e-6, 0.3e-6]:
    sc.move_z(zfix + err); t = time.time()
    cal = S.Calib(sc)
    z = S.eucentric_height(sc, cal)
    walks = [h for h in sc.history if h["msg"] == "walk"][-12:]
    sc.history.clear()
    print("start %+7.1f um -> eucZ %+.3f um  (%.0fs, %d walks: %s)" % (err*1e6, eu(), time.time()-t, len(walks), " ".join("%.0fk/%.2f°:%+.2f(q%.0f)" % (w["mag"]/1e3, w["d_alpha"], w["z_um"], w["q"]) for w in walks)))
