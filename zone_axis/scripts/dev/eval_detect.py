"""Dev, offline: score the particle detector against the labelled frames from collect.py.
   source zone_axis/env.sh && cd zone_axis/scripts/dev && ZA=../.. $PY eval_detect.py   (sweep: $PY -c 'import eval_detect as e; e.sweep()')"""
import os, sys, glob, json
sys.path.insert(0, os.environ["ZA"])
import numpy as np
from scipy import ndimage as ndi
from zalib.imaging import find_particles
from zalib import stages as S
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
files = sorted(glob.glob(os.path.expanduser("~/mlm3/runs/detect_ds/*.npz")))
def evaluate(detect, pick, show=None):
    tot = dict(top_ok=0, n=0, tp=0, fp=0, parts=0, found=0)
    for fn in files:
        z = np.load(fn); img, lab, px = z["img"], z["lab"], float(z["px_nm"])
        part = ndi.binary_dilation(lab == 3, iterations=3)
        comp, npart = ndi.label(lab == 3)
        bl = detect(img, px); n = img.shape[0]
        hit = [part[int(round(b.row)) % n, int(round(b.col)) % n] for b in bl]
        tot["tp"] += sum(hit); tot["fp"] += len(hit) - sum(hit); tot["parts"] += npart
        found = set(comp[int(round(b.row)), int(round(b.col))] for b, h in zip(bl, hit) if h) - {0}
        tot["found"] += len(found)
        pk = pick(bl, n, px)
        if pk is not None:
            tot["n"] += 1; tot["top_ok"] += int(part[int(round(pk.row)), int(round(pk.col))])
        if show and os.path.basename(fn) == show:
            lo, hi = np.percentile(img, [1, 99.5]); plt.figure(figsize=(9, 9)); plt.imshow(img, cmap="gray", vmin=lo, vmax=hi)
            plt.contour(lab == 3, [0.5], colors="cyan", linewidths=0.8)
            for b, h in zip(bl, hit): plt.plot(b.col, b.row, "o", mfc="none", mec="lime" if h else "r", ms=9)
            if pk: plt.plot(pk.col, pk.row, "s", mfc="none", mec="yellow", ms=20, mew=2)
            plt.axis("off"); plt.savefig(os.path.expanduser("~/mlm3/runs/explore/eval_%s.png" % show[:-4]), dpi=60, bbox_inches="tight")
    return tot
if __name__ == "__main__":
    r = evaluate(lambda img, px: find_particles(img, px), S.pick_particle, show="f00_46k.npz")
    print("current detector:", r)

def sweep():
    from zalib.imaging import find_particles
    for dmin in [3, 5, 7, 9]:
        for k in [3.5, 4.0, 5.0]:
            r = evaluate(lambda img, px: find_particles(img, px, k_sigma=k), lambda bl, n, px: S.pick_particle(bl, n, px, dmin_nm=dmin))
            print("pick dmin %d k %.1f -> top %d/%d  tp %d fp %d found %d/%d" % (dmin, k, r["top_ok"], r["n"], r["tp"], r["fp"], r["found"], r["parts"]))
