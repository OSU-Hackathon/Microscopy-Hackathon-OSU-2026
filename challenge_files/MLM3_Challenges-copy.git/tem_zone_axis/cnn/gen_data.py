"""Training data for the zone-axis CNN: nano-beam diffraction patterns from the TEM twin's own mesoscale diffraction
engine, computed offline (no server), with exact labels from the twin's ground truth.

Each sample: a random crystalline particle of the specimen, a probe of ~4 nm radius near its centre, random stage
tilts around the particle's nearest low-index zone axis. Label: the beam-frame tilt t (mrad, 2 values) of the nearest
zone axis with indices <= MAX_INDEX (geometry.nearest_axis, the scorer's convention).

The pattern is stored noiseless (fraction of the incident beam per pixel, 128 x 128 over FIELD_MRAD, centred on the
transmitted beam); Poisson noise is added at training time.

  python gen_data.py --samples MgO_small_cubes MgO_cubes_on_lacey --n 40000 --workers 14
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))

N_PIX = 128
FIELD_MRAD = 43.48          # camera length 460 mm (2e4 / 460)
PROBE_NM = 4.24             # measured on the twin (stigmated crossover, spot 9)
MAX_INDEX = 2
KV = 300.0


def psf_image(n, mrad_per_px, scale=1.0):
    prof = np.load(HERE / "models" / "psf_profile.npy")          # (2, k): mrad, normalised intensity
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(yy - n // 2, xx - n // 2) * mrad_per_px / scale
    return np.interp(r, prof[0], prof[1], right=0.0)


def worker(args):
    wid, samples, n_target, out, seed = args
    import warnings; warnings.filterwarnings("ignore")
    from mlm3 import zone_axis as za
    from tem_twin3.multiscale.engine import Engine
    import geometry as G
    rng = np.random.default_rng(seed)
    axes = G.axis_set(MAX_INDEX)
    pxm = FIELD_MRAD / N_PIX
    specs = {}
    for s in samples:
        sp = za.ms.build(s)
        specs[s] = (sp, Engine(sp))
    X = np.zeros((n_target, N_PIX, N_PIX), np.float32)
    Y = np.zeros((n_target, 2), np.float32)
    META = np.zeros((n_target, 6), np.float32)               # misorientation, alpha, beta, probe r, offset, particle id
    k = 0
    t0 = time.time()
    while k < n_target:
        s = samples[rng.integers(len(samples))]
        sp, eng = specs[s]
        x0, y0 = rng.uniform(-3000, 3000, 2)
        parts = sp.truth(x0, y0, x0 + 600, y0 + 600).get("particles") or []
        parts = [p for p in parts if za.ms.material(p["material"]).kind == "crystal"]
        if not parts:
            continue
        p = parts[rng.integers(len(parts))]
        mat = za.ms.material(p["material"])
        A = np.asarray(mat.structure.A, float)
        Rc = np.asarray(p["orientation_matrix"], float)
        size = float(p.get("equivalent_diameter_nm", 10.0))
        # the particle's nearest low-index axis at zero tilt, and the tilts that align it
        _, uvw, t0v = G.nearest_axis(Rc, A, 0.0, 0.0, axes)
        a_spec = Rc @ (A.T @ np.array(uvw, float))
        al0, be0 = G.tilts_aligning(a_spec)
        if abs(al0) > 25 or abs(be0) > 25:
            continue
        u = rng.uniform()
        if u < 0.35:
            mag = 10 ** rng.uniform(math.log10(0.3), math.log10(30.0))
        elif u < 0.75:
            mag = rng.uniform(0, 120)
        else:
            mag = rng.uniform(120, 200)
        ph = rng.uniform(0, 2 * math.pi)
        al = al0 + math.degrees(mag * 1e-3) * math.cos(ph)
        be = be0 + math.degrees(mag * 1e-3) * math.sin(ph)
        ang, uvw2, t = G.nearest_axis(Rc, A, al, be, axes)
        if ang > 230:
            continue
        r_probe = PROBE_NM * rng.uniform(0.7, 1.4)
        off = rng.uniform(0, 0.3) * size
        oph = rng.uniform(0, 2 * math.pi)
        centre = (p["x_nm"] + off * math.cos(oph), p["y_nm"] + off * math.sin(oph))
        psf = psf_image(N_PIX, pxm, rng.uniform(0.85, 1.2))
        try:
            d = eng.diffraction({"ht_kv": KV, "tau_mrad": (0.0, 0.0)}, centre, r_probe, N_PIX, FIELD_MRAD, (al, be), psf=psf)
        except Exception:
            continue
        if d["spots"] == 0:
            continue
        X[k] = d["pattern"]
        Y[k] = t
        META[k] = (ang, al, be, r_probe, off, float(p.get("id", 0)) % 1e6)
        k += 1
        if k % 200 == 0:
            print("worker %d: %d/%d (%.1f/s)" % (wid, k, n_target, k / (time.time() - t0)), flush=True)
    np.savez(out, X=X.astype(np.float32), Y=Y, META=META)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", default=["MgO_small_cubes", "MgO_cubes_on_lacey"])
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--tag", default="mgo")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out_dir = HERE / "data"; out_dir.mkdir(exist_ok=True)
    per = a.n // a.workers
    jobs = [(w, a.samples, per, str(out_dir / ("%s_%02d.npz" % (a.tag, w))), a.seed * 1000 + w) for w in range(a.workers)]
    from multiprocessing import Pool
    t = time.time()
    with Pool(a.workers) as pool:
        for f in pool.imap_unordered(worker, jobs):
            print("done", f, "%.0fs" % (time.time() - t), flush=True)


if __name__ == "__main__":
    main()
