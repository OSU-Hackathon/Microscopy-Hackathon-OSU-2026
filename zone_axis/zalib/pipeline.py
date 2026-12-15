"""The sequential pipeline. `checkpoint(name, scope)` is an optional development hook (dev_run.py uses it to print
the twin's ground truth after each stage); the solution passes none."""
from __future__ import annotations

import time

from . import stages as S
from .scope import Scope


def run_pipeline(m, sample: str, out_dir: str, log=print, checkpoint=None) -> dict:
    sc = Scope(m, log=log)
    cal = S.Calib(sc)
    cp = checkpoint or (lambda name, sc: None)
    res = {"images": [], "stages": {}}

    def stage(name, fn, *a, **k):
        t = time.time()
        out = fn(*a, **k)
        res["stages"][name] = round(time.time() - t, 1)
        cp(name, sc)
        return out

    stage("0_safe_start", S.safe_start, sc)
    # 2: height first. At the start the specimen can be tens of um from focus; the walk under tilt at 9.5 and 23 kx
    # (with contrast defocus) brings it to the eucentric height within a few tens of nm.
    stage("2_eucentric_height", S.eucentric_height, sc, cal)
    # 3: find a particle and centre it, then refine the centring at higher magnification
    b, f = stage("3_search", S.search_particle, sc, cal)
    if b is None:
        sc.log("no particle found")
    else:
        stage("3b_recenter_94k", S.recenter, sc, cal, 94000)
        stage("3c_recenter_200k", S.recenter, sc, cal, 200000)
        stage("3d_recenter_330k", S.recenter, sc, cal, 330000)
    # 4: fine height on the particle itself: not yet (the walk at 23 kx is within ~50 nm)
    # 5/6: orientation from nano-beam diffraction and the zone-axis tilt: not yet
    # 7: HRTEM at Scherzer defocus relative to eucentric focus
    path, _ = stage("7_hrtem", S.hrtem, sc, out_dir, sample)
    res["images"].append(path)
    res["frames"] = sc.n_frames
    res["log"] = sc.history
    return res
