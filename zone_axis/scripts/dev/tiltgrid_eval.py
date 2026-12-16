"""Dev: evaluate zone-axis estimators offline on a tilt grid recorded by tiltgrid.py (true crystal tilt known).
    $PY zone_axis/scripts/dev/tiltgrid_eval.py ~/mlm3/runs/tiltgrid/s11"""
import glob
import itertools
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from zalib import diffraction as D  # noqa: E402

folder = os.path.expanduser(sys.argv[1])
G = {}
for fn in sorted(glob.glob(folder + "/g*.npz")):
    z = np.load(fn)
    nd = D.pattern_nodes(D.Pattern(z["pat"].astype(float), float(z["rad_per_px"]), float(z["lam"])))
    G[(int(z["i"]), int(z["j"]))] = dict(nd=nd, a=float(z["a"]), b=float(z["b"]), c=z["c"] * 1e3)
N = max(i for i, _ in G)
step = math.degrees(G[(1, 0)]["a"] - G[(0, 0)]["a"])
print("grid -%d..%d, step %.2f deg, %d patterns, %d without a lattice" % (N, N, step, len(G), sum(g["nd"] is None for g in G.values())))


def joint(base, offs, **kw):
    keys = [base] + [(base[0] + di, base[1] + dj) for di, dj in offs]
    if any(k not in G or G[k]["nd"] is None for k in keys):
        return None
    nds = [G[k]["nd"] for k in keys]
    d = np.array([[G[k]["a"] - G[base]["a"], G[k]["b"] - G[base]["b"]] for k in keys])
    c, sc, T, per = D.fit_joint(nds, d, **kw)
    return c * 1e3, sc, T * 1e9


DESIGNS = {
    "star5 d=1": [(1, 0), (-1, 0), (0, 1), (0, -1)],
    "star5 d=2": [(2, 0), (-2, 0), (0, 2), (0, -2)],
    "star9 d=1,2": [(1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)],
    "box9 d=1": [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)],
    "diag5 d=1": [(1, 1), (-1, -1), (1, -1), (-1, 1)],
    "tri3 d=1": [(1, 0), (0, 1)],
}
for name, offs in DESIGNS.items():
    errs, near = [], []
    for base in itertools.product(range(-N, N + 1), repeat=2):
        r = joint(base, offs)
        if r is None:
            continue
        c, sc, T = r
        e = c - G[base]["c"]
        errs.append((np.hypot(*G[base]["c"]), np.hypot(*e), e[0], e[1], sc))
    E = np.array(errs)
    if len(E) == 0:
        print("%-12s no complete sets" % name)
        continue
    for lo, hi in ((0, 4), (4, 10), (10, 30)):
        mk = (E[:, 0] >= lo) & (E[:, 0] < hi)
        if mk.any():
            print("%-12s true |c| %2d-%2d mrad: n %2d  error mean %.2f  max %.2f mrad  bias (%+.2f, %+.2f)  fit score %.2f" % (
                name, lo, hi, mk.sum(), E[mk, 1].mean(), E[mk, 1].max(), E[mk, 2].mean(), E[mk, 3].mean(), E[mk, 4].mean()))
