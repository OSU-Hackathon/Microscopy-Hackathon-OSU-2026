"""Dev (uses ground truth, changes the twin): collect labelled search frames (twin.classmap) into ~/mlm3/runs/detect_ds.
   source zone_axis/env.sh && ZA=$PWD/zone_axis $PY zone_axis/scripts/dev/collect.py"""
import os, sys, json, base64, math
sys.path.insert(0, os.environ["MLM3"]); sys.path.insert(0, os.environ["ZA"])
import numpy as np
from mlm3 import zone_axis as za
from zalib.scope import Scope
from zalib import stages as S
m = za.connect(port=int(os.environ["TWIN_PORT"])); cfg = m.service.autoscript.server.configuration
cfg.get_value("twin.lod=meso")
eu = lambda: json.loads(cfg.get_value("twin.metrics"))["eucentricZ_um"]
sc = Scope(m, log=lambda s, **k: None)
sc.move_z(sc.pos.z - eu()*1e-6)        # dev: put the specimen at the eucentric height
out = os.path.expanduser("~/mlm3/runs/detect_ds"); os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0); p0 = sc.pos
for i in range(12):
    sc.move_xy(p0.x + rng.uniform(-3e-6, 3e-6), p0.y + rng.uniform(-3e-6, 3e-6))
    for mag, n, exp in [(46000, 1024, 0.5), (94000, 512, 0.5)]:
        sc.set_mag(mag); sc.defocus = S.particle_defocus(mag)
        f = sc.acquire(n, exp)
        c = json.loads(cfg.get_value("twin.classmap=%d" % n))
        lab = np.frombuffer(base64.b64decode(c["data"]), dtype=np.uint8).reshape(n, n)
        last = json.loads(cfg.get_value("twin.mtruth"))["last"]
        np.savez_compressed(f"{out}/f{i:02d}_{mag//1000}k.npz", img=f.data.astype(np.float32), lab=lab, px_nm=f.px*1e9,
                            names=np.array(c["names"]), particles=json.dumps(last["objects"]["particles"]))
        print(i, mag, "particle px:", int((lab == 3).sum()), "film frac %.2f" % (lab == 2).mean())
sc.defocus = 0
