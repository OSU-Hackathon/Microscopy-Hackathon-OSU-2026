"""The sequential pipeline. `checkpoint(name, scope)` is an optional development hook (dev_run.py uses it to print
the twin's ground truth after each stage); the solution passes none."""
from __future__ import annotations

import time

from . import stages as S
from .align import Column
from .nanobeam import NanoBeam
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
    # 1: column alignment by screen current: gun tilt (twice or more the current), C2 aperture (the beam no longer
    # walks with intensity) and beam shift. About 6 s.
    col = Column(sc)
    stage("1_align_column", col.run)
    # 2: height first. At the start the specimen can be tens of um from focus; the walk under tilt at 9.5 and 23 kx
    # (with contrast defocus) brings it to the eucentric height within a few tens of nm.
    stage("2_eucentric_height", S.eucentric_height, sc, cal)
    # off the eucentric height the beam landed elsewhere: centre it again now that the height is right
    stage("2b_recentre_beam", col.recentre)
    # 3: find a particle and centre it, refining at 94, 200 and 330 kx (search again elsewhere if it is lost)
    found = stage("3_find_and_centre", S.find_and_centre, sc, cal)
    if not found:
        sc.log("no particle centred")
    # 4: fine height on the particle itself: not yet (the walk at 23 kx is within ~50 nm)
    # 5/6: nano-beam diffraction on the particle and the zone-axis tilt (diffraction.py, nanobeam.py)
    if found:
        nb = NanoBeam(sc, recentre=lambda: S.recenter_fine(sc, cal, 330000) is True)
        res["zone_axis"] = stage("5_6_zone_axis", nb.run)
        res["patterns"] = nb.n_patterns
        stage("6b_recenter", S.recenter_fine, sc, cal, 330000)
    # 7: HRTEM at Scherzer defocus relative to eucentric focus
    path, _ = stage("7_hrtem", S.hrtem, sc, out_dir, sample)
    res["images"].append(path)
    res["frames"] = sc.n_frames
    res["log"] = sc.history
    return res
