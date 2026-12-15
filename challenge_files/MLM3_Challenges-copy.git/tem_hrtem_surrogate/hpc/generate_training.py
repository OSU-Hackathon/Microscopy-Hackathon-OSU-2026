#!/usr/bin/env python3
"""
Training data for challenge 2.5 (specimen description -> atomic-resolution TEM image), for HPC batch runs.

Every frame (1024 x 1024 px at 660 000x, pixel 0.0874 nm) is cut into 4 x 4 patches of 256 x 256 px, and every patch is
one NeXus file (NXem, see mlm3/hrtem_nxs.py) with
  the target            the TEM twin's multislice image of the patch (relative intensity, vacuum = 1)
  the fast image        the twin's mesoscale image of the patch
  everything the mesoscale model uses for it:
                        the exit wave (complex, on the twin's computation window around the patch), the incoherent
                        intensity, projected thickness, class and instance maps, the objects (particles with
                        material, shape, size, 3-D orientation, beam direction, position; grains; defects) and the
                        optics (kV, Cs, Cc, dE, convergence, defocus)
  the frame             frame id, patch position (i0, j0), sample, specimen spec with seed: the 16 patches of a frame
                        reassemble it
--extra-patches K adds K patches per frame at random positions (overlapping the grid), e.g. to train generators
that use overlapping patches.

Jobs are (sample, specimen seed, field): all 17 example specimens of EDMORE's TEM twin, by default 20 specimen seeds
(seed index 0: the specimen exactly as in the twin; the others: further realisations of the same type) x 10 fields
each, at random positions (particle centres where the specimen has particles, else random points where it is 5-150 nm
thick), defocus Scherzer +- 25 nm, 300 kV (and 200 kV with --kv 300 200). Each patch is computed on its own (256 px:
1-3 GB). Runs resume: existing files are skipped; a file is written as .tmp and renamed when complete.

    python generate_training.py --out data --task-id $SLURM_ARRAY_TASK_ID --n-tasks $SLURM_ARRAY_TASK_COUNT
    python generate_training.py --out data --samples Au_on_holey_carbon --seeds 1 --fields 1     # a quick test
    python generate_training.py --list                                                         # the jobs
"""
import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for c in (HERE.parent.parent, HERE / "mlm3_src"):                 # MLM3 repository root, or the packed copy
    if (c / "mlm3" / "hrtem_desc.py").is_file():
        sys.path.insert(0, str(c))
        break

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402


def jobs(samples, seeds, fields, kvs, base_seed):
    out = []
    for s in samples:
        for k in range(seeds):
            for f in range(fields):
                for kv in kvs:
                    # seed 0: the specimen exactly as in the twin; others: further realisations of the same type
                    out.append(dict(sample=s, specimen_seed=None if k == 0 else base_seed + 1000 * k + 1, field=f, kv=kv))
    return out


def run_job(hd, nx, job, out_dir, n, defocus_range, base_seed, extra, patch=256):
    s, sseed, f, kv = job["sample"], job["specimen_seed"], job["field"], job["kv"]
    frame_id = "%s_s%s_f%03d_%dkV" % (s, "twin" if sseed is None else "%05d" % sseed, f, kv)
    d = out_dir / s
    rng = np.random.default_rng([base_seed, sseed or 0, f, kv])
    x, y = hd.find_position(s, rng, sseed)
    df = float(hd.ms.scherzer_nm(kv, hd.CS_MM) + rng.uniform(-defocus_range, defocus_range))
    grid = [(i0, j0) for i0 in range(0, n, patch) for j0 in range(0, n, patch)]
    rand = [(int(rng.integers(0, n - patch + 1)), int(rng.integers(0, n - patch + 1))) for _ in range(extra)]
    todo = [(i0, j0, d / ("%s_p%04d_%04d.nxs" % (frame_id, i0, j0))) for i0, j0 in grid + rand]
    todo = [t for t in todo if not t[2].is_file()]
    if not todo:
        return None
    d.mkdir(parents=True, exist_ok=True)
    desc = hd.frame_description(s, x, y, n=n, specimen_seed=sseed, kv=kv, cs_mm=hd.CS_MM, defocus_nm=df)
    rows = []
    for i0, j0, path in todo:
        pin = hd.patch_input(desc, i0, j0, patch, atomic=True)
        timing = dict(meso_s=pin["meso_seconds"], multislice_s=pin["multislice_seconds"],
                      peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
        tmp = path.with_suffix(".tmp")
        nx.write_patch(tmp, pin, desc, frame_id, timing)
        os.replace(tmp, path)
        rows.append(dict(path=str(path), frame_id=frame_id, sample=s, specimen_seed=sseed, field=f, kv=kv, i0=i0, j0=j0,
                         x_nm=x, y_nm=y, defocus_nm=df, **timing))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="hrtem_desc_data")
    ap.add_argument("--samples", nargs="*", help="example specimens (default: all 17)")
    ap.add_argument("--seeds", type=int, default=20, help="specimen seeds per sample")
    ap.add_argument("--fields", type=int, default=10, help="frames per specimen seed")
    ap.add_argument("--kv", type=int, nargs="*", default=[300])
    ap.add_argument("--n", type=int, default=1024, help="frame size in px (pixel 0.0874 nm)")
    ap.add_argument("--extra-patches", type=int, default=0, help="patches per frame at random positions")
    ap.add_argument("--defocus-range", type=float, default=25.0, help="nm around Scherzer")
    ap.add_argument("--base-seed", type=int, default=2026)
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--list", action="store_true", help="print the jobs and exit")
    a = ap.parse_args(argv)
    from mlm3 import hrtem_desc as hd
    from mlm3 import hrtem_nxs as nx
    samples = a.samples or hd.SAMPLES
    js = jobs(samples, a.seeds, a.fields, a.kv, a.base_seed)
    mine = js[a.task_id::a.n_tasks]
    if a.list:
        print(len(js), "jobs;", len(mine), "for task %d of %d" % (a.task_id, a.n_tasks))
        for j in mine[:20]:
            print(j)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / ("index_task%04d.jsonl" % a.task_id)
    for k, j in enumerate(mine):
        t0 = time.time()
        try:
            rows = run_job(hd, nx, j, out, a.n, a.defocus_range, a.base_seed, a.extra_patches)
        except Exception as ex:                                    # log and go on with the next frame
            rows = [dict(j, error=repr(ex))]
        if rows:
            with open(log, "a") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            print("[%d/%d] %s: %d patches  %.0f s%s" % (k + 1, len(mine), rows[0].get("frame_id", j["sample"]), len(rows),
                  time.time() - t0, ("  " + rows[0]["error"]) if "error" in rows[0] else ""), flush=True)


if __name__ == "__main__":
    main()
