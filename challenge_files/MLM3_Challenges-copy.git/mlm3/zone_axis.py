"""
Challenge 3.11, autonomous nanoparticle search and zone-axis alignment, on EDMORE's TEM twin (AutoScript, port 7524).

The solution is a Python file with a function

    run(microscope, sample: str, out_dir: str) -> dict

``microscope`` is a connected ``TemMicroscopeClient``, and the twin already holds the example specimen ``sample``
(one of SAMPLES: all the twin's particle examples, see ``SAMPLES``). The column has a hidden misalignment: eucentric
height, focus, beam tilt and so on. The function may only use vendor AutoScript calls, plus the twin's
``twin.holder`` / ``twin.msample`` configuration if it wants to reload. It must:

1. find a particle or crystal that is suitable for high-resolution imaging;
2. bring the specimen to the eucentric height, measured or learned from how the particle walks while tilting;
3. tilt (alpha, beta) to the nearest low-index zone axis, in steps small enough to keep the particle in the field of
   view. The goniometer has backlash: a reversing tilt loses 0.02-0.08 deg, and a reversing x/y move 7-17 nm;
4. leave the particle in the centre of the field at the zone axis, and save its HRTEM images (TIFF, PNG or .npy) in
   ``out_dir``.

It returns ``{"images": [paths], ...}`` with anything else it wants to report.

Diffraction: with the beam condensed on one particle (nano-beam diffraction), the twin gives the two-beam
(mesoscale) pattern at once and replaces it by the dynamical (multislice) pattern as soon as that has been computed in
the background (``twin.diffraction=progressive``, the default). ``twin.lod=meso`` keeps every computation at the fast
mesoscale level (no atoms: images, patterns), for development; the test runs with the default levels of detail.

The camera must never be over-exposed. Use the fluorescent screen and its camera (Flucam), the screen current and
the beam size to estimate the dose rate before the BM-Ceta sees the beam, and choose exposure, frame summing,
magnification or camera length, beam stop and illumination so that no pixel exceeds the full well. The twin logs
every BM-Ceta frame (``twin.camlog``): peak electrons per native pixel and frame against the full well
(2500 e in the twin), and the peak dose rate against the damage limit (1e5 e per native pixel and second).

Scoring (``evaluate``) per specimen, with the twin's ground truth:

* ``found``: after the run, the object nearest to the centre of a fresh camera frame (at the run's last
  magnification) is a crystalline particle or domain, and its centre lies within a quarter of the field from the
  frame centre;
* ``misorientation``: the angle between the beam and the nearest zone axis [uvw] with |u|, |v|, |w| <= 3 that the
  goniometer can reach (alpha within ±70 deg, beta within ±30 deg), in mrad;
* ``images``: at least one HRTEM image saved (pixel size <= 0.2 nm, as written by the run);
* ``focus``: max(0, 1 - |defocus - Scherzer defocus| / 100 nm) at the end of the run (true defocus of the twin);
* ``camera``: 0 if any BM-Ceta frame of the run exceeded the damage limit, otherwise 0.5 ** (number of over-exposed
  frames, i.e. frames with saturated pixels);
* score = found × images × max(0, 1 - misorientation / 10 mrad) × focus × camera / (1 + wall time / 1800 s).

The total is the mean over the specimens; a specimen that is not attempted scores 0.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from . import edmore

edmore.setup()
from tem_twin3 import multiscale as ms  # noqa: E402
from tem_twin3.multiscale import fields as fl  # noqa: E402

# all the twin's particle examples (particles on a support, powders); no single crystals, films or polycrystals
SAMPLES = [k for k, v in ms.EXAMPLES.items() if v.get("type") in ("particles_on_support", "powder")]
DEMO_SAMPLE = "MgO_small_cubes"           # MgO cubes of at most 20 nm: contrast, and little memory at the atomic level
ALPHA_LIM, BETA_LIM = 70.0, 30.0
MAX_INDEX = 3


def connect(host="127.0.0.1", port=7524):
    import contextlib
    import io
    from autoscript_tem_microscope_client import TemMicroscopeClient
    m = TemMicroscopeClient()
    with contextlib.redirect_stdout(io.StringIO()):
        m.connect(host, port)
    return m


def prepare(m, sample, seed):
    """Load the specimen, misalign the column (hidden eucentric height etc.) and go to a random start position and
    start tilt (alpha 2-6 deg, beta 1-4 deg, random signs)."""
    from autoscript_tem_microscope_client.structures import StagePosition
    cfg = m.service.autoscript.server.configuration
    cfg.get_value("twin.holdertype=DoubleTilt")               # alpha and beta
    cfg.get_value("twin.holder=in")
    t0 = time.time()
    while m.vacuum.state != "Ready" and time.time() - t0 < 180:
        time.sleep(2)
    cfg.get_value("twin.msample=" + sample)
    cfg.get_value("twin.randomize=%d" % seed)
    m.vacuum.column_valves.open()
    m.optics.unblank()
    from autoscript_tem_microscope_client.enumerations import ProjectorMode
    m.optics.projector_mode = ProjectorMode.IMAGING              # a clean start: imaging, beam stop out, screen up
    m.optics.beam_stopper.retract()
    m.detectors.screen.retract()
    from autoscript_tem_microscope_client.structures import Point
    m.optics.deflectors.beam_shift = Point(0.0, 0.0)            # the user settings of a previous run
    m.optics.spot_size_index = 3
    m.optics.intensity = 0.75
    c2 = m.optics.aperture_mechanisms.get_mechanism("C2")
    c2.aperture = next(a for a in c2.apertures if a.name == "150")
    cfg.get_value("twin.camlog=reset")                       # the run's camera frames are scored (camera safety)
    rng = np.random.default_rng(seed)
    r, th = 2000e-9 * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
    a0, b0 = rng.uniform(2, 6) * rng.choice([-1, 1]), rng.uniform(1, 4) * rng.choice([-1, 1])     # mounted off-axis
    m.specimen.stage.absolute_move(StagePosition(x=r * math.cos(th), y=r * math.sin(th), a=math.radians(a0),
                                                 b=math.radians(b0)))
    return json.loads(cfg.get_value("twin.metrics"))


# ------------------------------------------------------------------------------------------------ truth
def zone_misorientation(Rc, structure, alpha_deg, beta_deg):
    """(angle in mrad, [u, v, w]) between the beam and the nearest reachable low-index zone axis of a crystal with
    orientation Rc (crystal Cartesian -> specimen) at stage tilts alpha, beta."""
    A = np.asarray(structure.A, float)                        # direct lattice vectors (rows), Cartesian crystal frame
    beam = (fl.stage_rotation(alpha_deg, beta_deg) @ np.asarray(Rc)).T @ np.array([0.0, 0.0, 1.0])
    best = (math.pi, None)
    for uvw in itertools.product(range(-MAX_INDEX, MAX_INDEX + 1), repeat=3):
        if not any(uvw) or math.gcd(*[abs(v) for v in uvw]) != 1:
            continue
        d = A.T @ np.array(uvw, float)
        ang = math.acos(min(1.0, abs(float(d @ beam)) / np.linalg.norm(d)))
        if ang < best[0]:
            best = (ang, list(uvw))
    return best[0] * 1e3, best[1]


def object_at_centre(m, sample):
    """The crystalline object nearest the centre of a fresh camera frame: (dict, distance / field)."""
    from autoscript_tem_microscope_client.enumerations import CameraType
    cfg = m.service.autoscript.server.configuration
    m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1)
    last = json.loads(cfg.get_value("twin.mtruth")).get("last") or {}
    if not last or last.get("kind") != "image":              # the run must end in TEM imaging
        return None, None
    cx, cy = last["centre_nm"]
    field = last["field_nm"]
    sp = ms.build(sample)
    t = sp.truth(cx - field / 2, cy - field / 2, cx + field / 2, cy + field / 2)
    cands = []
    for p in t.get("particles") or []:
        mat = ms.material(p["material"])
        if mat.kind == "crystal":
            cands.append((math.hypot(p["x_nm"] - cx, p["y_nm"] - cy), p["orientation_matrix"], mat.structure, p))
    for comp in sp.components:                                 # crystal domains (wedge, ion-milled foil)
        for dom in getattr(comp, "domains", []) or []:
            mat = getattr(dom, "mat", None) or getattr(dom, "material", None)
            st = getattr(mat, "structure", None)
            if st is not None:
                cands.append((0.0, dom.R_c, st, {"domain": getattr(dom, "name", "domain")}))
    if not cands:
        return None, None
    d, R, st, info = min(cands, key=lambda c: c[0])
    return dict(R=R, structure=st, info=info), d / field


def camera_safety(m):
    """(factor, over-exposed frames, damage-risk frames) of the BM-Ceta frames since the last twin.camlog=reset."""
    log = json.loads(m.service.autoscript.server.configuration.get_value("twin.camlog"))
    over = sum(1 for f in log["frames"] if f.get("overexposed"))
    damage = sum(1 for f in log["frames"] if f.get("damage_risk"))
    return (0.0 if damage else 0.5 ** over), over, damage


def focus_factor(m):
    """max(0, 1 - |defocus - Scherzer| / 100 nm) from the twin's truth: (factor, defocus error in nm)."""
    t = json.loads(m.service.autoscript.server.configuration.get_value("twin.metrics"))
    err = float(t.get("defocus_nm", 0.0)) - float(t.get("scherzer_nm", 0.0))
    return max(0.0, 1.0 - abs(err) / 100.0), err


def score_sample(m, sample, result, seconds):
    a = math.degrees(m.specimen.stage.position.a)
    b = math.degrees(m.specimen.stage.position.b)
    cam, n_over, n_damage = camera_safety(m)                 # before the scoring's own frame
    foc, df_err = focus_factor(m)
    obj, dist = object_at_centre(m, sample)
    found = obj is not None and dist is not None and dist <= 0.25
    mis, uvw = zone_misorientation(obj["R"], obj["structure"], a, b) if obj else (None, None)
    imgs = [p for p in (result or {}).get("images", []) if Path(p).is_file()]
    s = float(found and imgs and mis is not None) * max(0.0, 1 - (mis or 1e9) / 10.0) * foc * cam / (1 + seconds / 1800.0)
    return dict(sample=sample, found=bool(found), centre_offset_fraction=dist, misorientation_mrad=mis,
                zone_axis=uvw, alpha_deg=a, beta_deg=b, n_images=len(imgs), defocus_error_nm=round(df_err, 1),
                focus=round(foc, 3), overexposed_frames=n_over, damage_risk_frames=n_damage, camera=cam,
                seconds=round(seconds, 1), score=s)


def load_solution(path):
    spec = importlib.util.spec_from_file_location("zone_axis_solution", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "run"):
        raise AttributeError("%s defines no function run(microscope, sample, out_dir)" % path)
    return mod


def evaluate(run, seed=2026, samples=None, out_root="zone_axis_runs", port=7524, log=print):
    m = connect(port=port)
    rows = []
    for i, s in enumerate(samples or SAMPLES):
        out = Path(out_root) / s
        out.mkdir(parents=True, exist_ok=True)
        truth0 = prepare(m, s, seed + i)
        t0 = time.time()
        try:
            res = run(m, s, str(out))
            err = None
        except Exception as ex:                                  # a failing run scores 0 for this specimen
            res, err = {}, repr(ex)
        r = score_sample(m, s, res, time.time() - t0)
        r.update(eucentric_error_start_um=truth0.get("eucentricZ_um"), error=err,
                 eucentric_error_end_um=json.loads(m.service.autoscript.server.configuration.get_value("twin.metrics"))
                 .get("eucentricZ_um"))
        rows.append(r)
        log(json.dumps(r, default=float))
    by = {r["sample"]: r["score"] for r in rows}
    total = float(np.mean([by.get(s, 0.0) for s in SAMPLES]))
    return {"score": total, "runs": rows, "seed": seed}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Score a challenge 3.11 solution (a .py file with run(microscope, sample, out_dir)).")
    ap.add_argument("solution")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--samples", nargs="*", help="only these specimens (practice; the others score 0)")
    ap.add_argument("--out", default="zone_axis_runs", help="folder for the runs' HRTEM images")
    ap.add_argument("--port", type=int, default=7524)
    a = ap.parse_args(argv)
    res = evaluate(load_solution(a.solution).run, a.seed, a.samples, a.out, a.port)
    print("\nscore %.4f" % res["score"])
    Path(a.out, "result.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
