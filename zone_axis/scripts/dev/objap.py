"""Dev: the objective aperture (SOP 16). Screen current against the aperture position, for its size and hidden
offset; then the contrast of a search frame with the aperture centred. Changes the shared twin.
    source zone_axis/env.sh && SAMPLE=Ag_nanoprisms $PY zone_axis/scripts/dev/objap.py"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
import numpy as np  # noqa: E402
from autoscript_tem_microscope_client.structures import Point  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402
from zalib import stages as S  # noqa: E402
from zalib.align import Column  # noqa: E402
from zalib.scope import Scope  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
cfg = m.service.autoscript.server.configuration
sample = os.environ.get("SAMPLE", "Ag_nanoprisms")
za.prepare(m, sample, seed=int(os.environ.get("SEED", 2026)))
cfg.get_value("twin.lod=meso")
sc = Scope(m, log=print)
cal = S.Calib(sc)
S.safe_start(sc)
col = Column(sc)
col.run()
S.eucentric_height(sc, cal)
col.after_height()
t = json.loads(cfg.get_value("twin.metrics"))
print("TRUTH obj aperture offset mrad", t["objApertureOffset_mrad"])
obj = m.optics.aperture_mechanisms.objective
sc.set_mag(23000)
col.screen_in()
I0 = col.current(3)
obj.insert()


def passes(q):
    obj.position = Point(float(q[0]), float(q[1]))
    return col.current(1) > 0.5 * I0


def edge(q_in, axis, sign, reach=150e-6, tol=0.5e-6):
    """The position along axis where the beam stops passing, from a point q_in where it passes."""
    lo, hi = 0.0, None
    d = 8e-6
    while d <= reach:
        q = np.array(q_in, float)
        q[axis] += sign * d
        if not passes(q):
            hi = d
            break
        lo = d
        d *= 1.6
    if hi is None:
        return None
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        q = np.array(q_in, float)
        q[axis] += sign * mid
        lo, hi = (mid, hi) if passes(q) else (lo, mid)
    return q_in[axis] + sign * 0.5 * (lo + hi)


def centre(name):
    t0 = time.time()
    obj.aperture = next(a for a in obj.apertures if a.name == name)
    p = obj.position
    q = np.array([p.x, p.y])
    if not passes(q):
        found = False
        for r in np.arange(10e-6, 130e-6, 10e-6):
            for th in np.arange(0, 2 * np.pi, np.pi / 6):
                q2 = q + r * np.array([np.cos(th), np.sin(th)])
                if passes(q2):
                    q, found = q2, True
                    break
            if found:
                break
        if not found:
            print("no pass position found for", name)
            return None
    for _ in range(2):
        for axis in (0, 1):
            e1, e2 = edge(q, axis, -1), edge(q, axis, +1)
            if e1 is None or e2 is None:
                print("no edge", name, axis)
                return None
            q[axis] = 0.5 * (e1 + e2)
            width = e2 - e1
    obj.position = Point(float(q[0]), float(q[1]))
    print("centred aperture %s at (%.1f, %.1f) um, chord %.1f um, %.2f s; TRUTH offset now %s mrad" % (
        name, q[0] * 1e6, q[1] * 1e6, width * 1e6, time.time() - t0, json.loads(cfg.get_value("twin.metrics"))["objApertureOffset_mrad"]))
    return q


pos = {}
for name in ("40", "20", "10"):
    pos[name] = centre(name)
m.detectors.screen.retract()
import base64
from autoscript_tem_microscope_client.structures import StagePosition
gx, gy = (float(v) * 1e-9 for v in os.environ.get("GOTO", "-400.5,-2003.6").split(","))
m.specimen.stage.absolute_move(StagePosition(x=gx, y=gy))
sc.tilt_to(a=0.0, b=0.0)
MAG = int(os.environ.get("MAG", 23000))
sc.set_mag(MAG)
out = os.path.expanduser("~/mlm3/runs/objap")
for ap in (None, "40", "20", "10"):
    if ap is None:
        obj.retract()
    else:
        obj.insert()
        obj.aperture = next(a for a in obj.apertures if a.name == ap)
        obj.position = Point(float(pos[ap][0]), float(pos[ap][1]))
    for df in (S.particle_defocus(MAG), -2e-6, -0.5e-6):
        sc.defocus = df
        f = sc.acquire(1024, 0.5)
        n = f.data.shape[0]
        r = json.loads(cfg.get_value("twin.classmap=%d" % n))
        cm = np.frombuffer(base64.b64decode(r["data"]), np.uint8).reshape(r["n"], r["n"])
        part = cm == r["names"].index("particle")
        med = np.median(f.data)
        import scipy.ndimage as ndi
        sm = ndi.gaussian_filter(f.data.astype(float), 3.0)
        sd = (np.percentile(sm, 84) - np.percentile(sm, 16)) / 2
        print("aperture %-4s defocus %5.1f um: counts %7.0f, particle px %4d, particle mean %+.3f of the median, smoothed (3 px) film sd %.4f, darkest 0.1%% of the smoothed frame %+.3f" % (
            ap, df * 1e6, med, part.sum(), (f.data[part].mean() / med - 1) if part.any() else float("nan"), sd / med,
            np.percentile(sm, 0.1) / med - 1))
        np.savez_compressed("%s/%s_ap%s_df%.1f.npz" % (out, sample, ap, df * 1e6), img=f.data.astype(np.float32), cm=cm, px=f.px)
sc.defocus = 0.0
obj.retract()
