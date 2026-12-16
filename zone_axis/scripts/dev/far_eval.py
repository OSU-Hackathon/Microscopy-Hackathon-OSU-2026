"""Dev: zone-axis estimators far from the axis and on thick crystals, offline on a wide tilt grid recorded by
tiltgrid.py (true crystal tilt known for every pattern). Compares rocking-curve models in the joint fit:
  sinc     |sinc(T s)|                         kinematic, one thickness (the fit used so far)
  env      1 / sqrt(1 + (pi T s)^2)            the same curve without its thickness fringes
  twobeam  |sin(pi t s_eff)| / (xi s_eff)      two-beam dynamical, thickness t and extinction distance xi
    $PY zone_axis/scripts/dev/far_eval.py ~/mlm3/runs/tiltgrid/lacey2026 [stride]"""
import glob
import itertools
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from zalib import diffraction as D  # noqa: E402

folder = os.path.expanduser(sys.argv[1])
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 2
MODELS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["sinc", "env", "twobeam"]
USE_CB = os.environ.get("USE_CB", "1") == "1"   # the transmitted beam known (0: the brightest disc of each pattern)


def load():
    raw = {}
    for fn in sorted(glob.glob(folder + "/g*.npz")):
        z = np.load(fn)
        raw[(int(z["i"]), int(z["j"]))] = z
    # the transmitted beam: where most patterns have their brightest disc (far from the axis it is the beam), with
    # the strength it has there
    cbs = np.array([D.central_beam(z["pat"].astype(float)) for k, z in raw.items() if max(abs(k[0]), abs(k[1])) % 4 == 0])
    row, col, r = np.median(cbs, 0)
    far = max(raw, key=lambda k: abs(k[0]) + abs(k[1]))
    tot = np.median([D.beam_total(raw[k]["pat"].astype(float), row, col, r) for k in raw if abs(k[0]) + abs(k[1]) > 0.7 * (abs(far[0]) + abs(far[1]))])
    cb = (row, col, r, tot)
    print("transmitted beam at (%.1f, %.1f) px, radius %.1f px" % (row, col, r))
    ref = tau = None
    for k in sorted(raw, key=lambda k: abs(k[0]) + abs(k[1])):       # the lattice from the pattern nearest the axis that shows it
        z = raw[k]
        nd0 = D.pattern_nodes(D.Pattern(z["pat"].astype(float), float(z["rad_per_px"]), float(z["lam"])), cb=cb if USE_CB else None)
        if nd0 is not None and nd0.n_spots >= 5:
            ref, tau = nd0.basis, nd0.tau
            print("lattice from pattern", k, "spots", nd0.n_spots, "basis mrad", np.round(ref * 1e3, 2).tolist(), "tau mrad", np.round(tau * 1e3, 2))
            break
    G = {}
    for k, z in raw.items():
        nd = D.pattern_nodes(D.Pattern(z["pat"].astype(float), float(z["rad_per_px"]), float(z["lam"])), ref=ref, o_guess=tau,
                             cb=cb if USE_CB else None)
        G[k] = dict(nd=nd, a=float(z["a"]), b=float(z["b"]), c=z["c"] * 1e3)
    return G


def fit(nodes, d_ab, model, c_max=0.15):
    dc = D.stage_to_c(np.asarray(d_ab, float))
    ys = []
    for nd in nodes:
        y = np.sqrt(np.clip(nd.I, 0, None))
        ys.append((y - y.mean()) / (y.std() + 1e-12))
    lam = nodes[0].lam
    pm = max(float(np.hypot(*nd.phi.T).max()) for nd in nodes)

    def curve(S, prm):
        if model == "sinc":
            return np.abs(np.sinc(prm[0] * S))
        if model == "env":
            return 1.0 / np.sqrt(1.0 + (math.pi * prm[0] * S) ** 2)
        t, xi = prm
        se = np.sqrt(S * S + 1.0 / xi ** 2)
        return np.abs(np.sin(math.pi * t * se)) / (xi * se)

    def scores(cc, prm):
        out = []
        for nd, y, d in zip(nodes, ys, dc):
            t = nd.tau[None, :] - (cc + d[None, :])
            S = -(nd.phi @ t.T + 0.5 * (nd.phi * nd.phi).sum(1)[:, None]) / lam
            M = curve(S, prm)
            M = M - M.mean(0)
            sd = M.std(0)
            out.append((M * y[:, None]).mean(0) / np.where(sd < 1e-9, np.inf, sd))
        return np.array(out)

    if model == "twobeam":
        prms = [(t * 1e-9, xi * 1e-9) for t in (8, 14, 20, 28, 40, 55) for xi in (40, 80, 160)]
    else:
        prms = [(t * 1e-9,) for t in (5, 10, 20, 40)]
    best = None
    for prm in prms:
        step = min(2e-3, 0.4 * lam / (prm[0] * pm))
        g = np.arange(-c_max, c_max + step / 2, step)
        CX, CY = np.meshgrid(g, g)
        cc = np.stack([CX.ravel(), CY.ravel()], 1)
        sc = np.concatenate([scores(cc[k:k + 20000], prm).mean(0) for k in range(0, len(cc), 20000)])
        k = int(np.argmax(sc))
        if best is None or sc[k] > best[0]:
            best = (float(sc[k]), cc[k].copy(), prm, step)
    sc0, c, prm, step = best
    prm = list(prm)
    for _ in range(60):
        moved = False
        for dv in ((step, 0), (-step, 0), (0, step), (0, -step)):
            s1 = float(scores((c + np.array(dv))[None], prm).mean())
            if s1 > sc0:
                sc0, c, moved = s1, c + np.array(dv), True
        for q in range(len(prm)):
            for f in (0.85, 1.18):
                p2 = list(prm)
                p2[q] *= f
                if not 4e-9 <= p2[q] <= (80e-9 if q == 0 else 300e-9):
                    continue
                s1 = float(scores(c[None], p2).mean())
                if s1 > sc0:
                    sc0, prm, moved = s1, p2, True
        if not moved:
            step /= 2
            if step < 5e-5:
                break
    return c, sc0, prm


BINS = ((0, 2.5), (2.5, 6), (6, 10), (10, 20), (20, 40), (40, 70), (70, 130))
DESIGNS = {"d=1": [(1, 0), (-1, 0), (0, 1), (0, -1)], "d=2": [(2, 0), (-2, 0), (0, 2), (0, -2)],
           "d=4": [(4, 0), (-4, 0), (0, 4), (0, -4)],
           "d=1,2": [(1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)]}


def job(a):
    model, name, base = a
    offs = DESIGNS[name]
    keys = [base] + [(base[0] + di, base[1] + dj) for di, dj in offs]
    if any(k not in G or G[k]["nd"] is None for k in keys):
        return None
    nds = [G[k]["nd"] for k in keys]
    d = np.array([[G[k]["a"] - G[base]["a"], G[k]["b"] - G[base]["b"]] for k in keys])
    c, sc, prm = fit(nds, d, model)
    e = c * 1e3 - G[base]["c"]
    return model, name, float(np.hypot(*G[base]["c"])), float(np.hypot(*e)), sc, prm[0] * 1e9, nds[0].n_spots


G = load()
if __name__ == "__main__":
    N = max(i for i, _ in G)
    step = math.degrees(G[(1, 0)]["a"] - G[(0, 0)]["a"])
    print("grid -%d..%d, step %.3f deg, %d patterns, %d without nodes" % (N, N, step, len(G), sum(g["nd"] is None for g in G.values())))
    sp = np.array([[np.hypot(*g["c"]), g["nd"].n_spots] for g in G.values() if g["nd"] is not None])
    for lo, hi in BINS:
        mk = (sp[:, 0] >= lo) & (sp[:, 0] < hi)
        if mk.any():
            print("  true |c| %3d-%3d mrad: %3d patterns, indexed spots median %d (min %d, max %d)" % (lo, hi, mk.sum(), np.median(sp[mk, 1]), sp[mk, 1].min(), sp[mk, 1].max()))
    NEAR = int(os.environ.get("NEAR", 0))                 # only bases within this many grid steps of the axis
    bases = [b for b in itertools.product(range(-N, N + 1, stride), repeat=2)]
    if NEAR:
        bases = [b for b in itertools.product(range(-NEAR, NEAR + 1), repeat=2)]
    jobs = [(m, n, b) for m in MODELS for n in DESIGNS for b in bases]
    with Pool(6) as pool:
        res = [r for r in pool.map(job, jobs, chunksize=8) if r is not None]
    for model in MODELS:
        for name in DESIGNS:
            E = np.array([r[2:] for r in res if r[0] == model and r[1] == name], float)
            if len(E) == 0:
                continue
            for lo, hi in BINS:
                mk = (E[:, 0] >= lo) & (E[:, 0] < hi)
                if mk.any():
                    e = E[mk, 1]
                    print("%-8s %-6s true |c| %3d-%3d mrad: n %3d  error median %6.2f  mean %6.2f  within 20%% of |c|: %3.0f%%  score %.2f  T %.0f nm" % (
                        model, name, lo, hi, mk.sum(), np.median(e), e.mean(), 100 * np.mean(e < 0.2 * np.maximum(E[mk, 0], 2.5)),
                        E[mk, 2].mean(), np.median(E[mk, 3])))
