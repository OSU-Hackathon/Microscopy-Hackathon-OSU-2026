"""Orientation indexing of a nano-beam pattern: beam direction b (crystal frame) + in-plane rotation + mirror."""
import json, math, itertools
import numpy as np
from scipy import ndimage as ndi

LAM_NM = 0.0019687

def cubic_ops():
    ops = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, p in enumerate(perm):
                M[i, p] = sg[i]
            ops.append(M)
    return np.array(ops)
OPS = cubic_ops()

class Refl:
    def __init__(self, tab):
        A = np.array(tab["A"], float) / 10.0                  # nm
        B = np.linalg.inv(A).T                                # reciprocal (rows) 1/nm
        self.hkl = np.array(tab["hkl"], float)
        self.G = self.hkl @ B.T if False else self.hkl @ np.linalg.inv(A)  .T * 0 + self.hkl @ B.T
        self.g = np.linalg.norm(self.G, axis=1)
        self.q = np.array(tab["q"], float)
        self.A = A

def spots(pat, mrad_px, g_min=2.5, k_noise=6.0):
    """Central beam (row, col) and spots [(x mrad, y mrad, weight)] relative to it."""
    sm = ndi.gaussian_filter(pat.astype(float), 1.2)
    n = pat.shape[0]
    c0 = np.array(np.unravel_index(int(np.argmax(ndi.gaussian_filter(pat.astype(float), 4))), pat.shape), float)
    w0 = max(2, int(round(1.0 / mrad_px)))
    i0, j0 = int(c0[0]), int(c0[1])
    win = sm[max(0, i0 - w0):i0 + w0 + 1, max(0, j0 - w0):j0 + w0 + 1]
    yy, xx = np.indices(win.shape)
    wt = np.clip(win - np.median(sm), 0, None)
    c0 = np.array([(yy * wt).sum() / wt.sum() + max(0, i0 - w0), (xx * wt).sum() / wt.sum() + max(0, j0 - w0)])
    bg = ndi.median_filter(sm[::4, ::4], size=7)
    bg = ndi.zoom(bg, n / bg.shape[0], order=1)[:n, :n]
    res = sm - bg
    yy, xx = np.indices(pat.shape)
    rr = np.hypot(yy - c0[0], xx - c0[1]) * mrad_px
    ring = (rr > g_min) & (rr < 0.47 * n * mrad_px)
    noise = 1.4826 * np.median(np.abs(res[ring])) + 1e-9
    size = max(5, int(1.2 / mrad_px)) | 1
    pk = (res == ndi.maximum_filter(res, size=size)) & ring & (res > k_noise * noise)
    out = []
    w = max(2, int(round(0.5 / mrad_px)))
    for i, j in zip(*np.nonzero(pk)):
        I = res[max(0, i - w):i + w + 1, max(0, j - w):j + w + 1].sum()
        out.append(((j - c0[1]) * mrad_px, -(i - c0[0]) * mrad_px, max(I, 0)))
    return c0, np.array(out).reshape(-1, 3), noise

def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)

def frame(b):
    b = b / np.linalg.norm(b)
    a = np.array([1.0, 0, 0]) if abs(b[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(a, b); e1 /= np.linalg.norm(e1); e2 = np.cross(b, e1)
    return e1, e2, b

def predict(R, b, t=14.0, thresh=0.03):
    e1, e2, b = frame(b)
    gz = R.G @ b
    s = -(gz + 0.5 * LAM_NM * R.g ** 2)
    gam = np.sqrt(s * s + R.q ** 2)
    I = R.q ** 2 * np.sin(math.pi * gam * t) ** 2 / gam ** 2
    k = I > thresh * I.max()
    P = np.stack([R.G[k] @ e1, R.G[k] @ e2], 1) * LAM_NM * 1e3
    return P, I[k], k

def score(P, I, obs, psi, flip, sig=0.8, scale=1.0):
    c, s = math.cos(psi), math.sin(psi)
    Q = P @ np.array([[c, s], [-s, c]]) * scale
    if flip:
        Q = Q * np.array([1, -1])
    O = obs[:, :2]
    d2 = ((Q[:, None, :] - O[None, :, :]) ** 2).sum(-1)
    a = np.sqrt(I / I.sum()); bw = np.sqrt(obs[:, 2] / obs[:, 2].sum())
    return float((a[:, None] * bw[None, :] * np.exp(-d2 / (2 * sig * sig))).sum())

def score_psis(P, I, obs, psis, flip, sig=0.8):
    a = np.sqrt(I / I.sum()); bw = np.sqrt(obs[:, 2] / obs[:, 2].sum())
    c, s = np.cos(psis), np.sin(psis)
    qx = P[:, 0][None] * c[:, None] - P[:, 1][None] * s[:, None]
    qy = P[:, 0][None] * s[:, None] + P[:, 1][None] * c[:, None]
    if flip: qy = -qy
    d2 = (qx[:, :, None] - obs[None, None, :, 0]) ** 2 + (qy[:, :, None] - obs[None, None, :, 1]) ** 2
    return (a[None, :, None] * bw[None, None, :] * np.exp(-d2 / (2 * sig * sig))).sum((1, 2))

def index(R, obs, n_dirs=60000, t=14.0, top=8, cone=None):
    D = fib_sphere(n_dirs); D = D[D[:, 2] > 0]
    if cone is not None:                                      # prior: beam within `cone` rad of [001]
        D = D[D[:, 2] >= math.cos(cone)]
    else:                                                     # fundamental sector 0 <= x <= y <= z
        D = D[(D[:, 0] >= -0.02) & (D[:, 0] <= D[:, 1] + 0.02) & (D[:, 1] <= D[:, 2] + 0.02)]
    psis = np.radians(np.arange(0, 360, 1.0))
    res = []
    for b in D:
        P, I, _ = predict(R, b, t)
        if len(P) == 0: continue
        for fl in (0, 1):
            sc = score_psis(P, I, obs, psis, fl)
            k = int(np.argmax(sc)); res.append((sc[k], b, psis[k], fl))
    res.sort(key=lambda r: -r[0])
    best = []
    for sc, b, psi, fl in res[:top * 5]:
        best.append(refine(R, obs, b, psi, fl, t))
    best.sort(key=lambda r: -r[0])
    return best[:top]

def refine(R, obs, b, psi, fl, t, iters=3):
    from scipy.optimize import minimize
    e1, e2, b0 = frame(b)
    def f(x):
        bb = b0 + x[0] * e1 + x[1] * e2
        P, I, _ = predict(R, bb, t)
        if len(P) == 0: return 0.0
        return -score(P, I, obs, psi + x[2], fl, scale=1 + x[3])
    r = minimize(f, [0, 0, 0, 0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-5, initial_simplex=np.array([[0,0,0,0],[.01,0,0,0],[0,.01,0,0],[0,0,.02,0],[0,0,0,.02]])))
    x = r.x; bb = b0 + x[0] * e1 + x[1] * e2
    return (-r.fun, bb / np.linalg.norm(bb), psi + x[2], fl, 1 + x[3])

def sym_angle(b, ref):
    return min(math.acos(min(1, abs(float((Op @ b) @ ref)))) for Op in OPS)

def zones(A, nmax=3):
    out = []
    for uvw in itertools.product(range(-nmax, nmax + 1), repeat=3):
        if not any(uvw) or math.gcd(*[abs(v) for v in uvw]) != 1: continue
        d = A.T @ np.array(uvw, float); out.append((uvw, d / np.linalg.norm(d)))
    return out

def nearest_zone(A, b):
    best = None
    for uvw, d in zones(A):
        ang = math.acos(min(1, abs(float(d @ b))))
        if best is None or ang < best[0]: best = (ang, uvw, d * np.sign(d @ b))
    return best

if __name__ == "__main__":
    import sys, time
    R = Refl(json.load(open("refl_MgO.json")))
    rows = json.load(open("pats2/" + (sys.argv[1] if len(sys.argv) > 1 else "index_partial.json")))
    for row in rows:
        pat = np.load(row["file"].replace("\\", "/")); mp = row["mrad_px"]
        c0, obs, nz = spots(pat, mp)
        t0 = time.time()
        best = index(R, obs)
        tb = np.array(row["beam_crystal"])
        sc, b, psi, fl, scl = best[0]
        z = nearest_zone(R.A, b)
        print("%s nobs %d  err %.1f mrad  [2nd %.1f sc %.3f/%.3f]  psi %.1f fl %d scale %.3f  zone %s %.1f mrad  truth mis %.1f  (%.0fs)" % (
            row["file"][-18:], len(obs), sym_angle(b, tb) * 1e3, sym_angle(best[1][1], tb) * 1e3, sc, best[1][0],
            math.degrees(psi) % 360, fl, scl, z[1], z[0] * 1e3, row["mis"], time.time() - t0), flush=True)
