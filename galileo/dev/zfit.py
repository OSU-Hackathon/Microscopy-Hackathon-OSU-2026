"""Near-[001] tilt estimation for cubic (fcc) particles from nano-beam patterns: lattice rotation psi, intensities at
every ZOLZ lattice point, two-beam fit of the crystal tilt tau (mrad, crystal frame); joint fit over stage tilts."""
import math, json
import numpy as np
from scipy import ndimage as ndi

LAM = 0.0019687            # nm, 300 kV

def prep(pat, mrad_px):
    sm = ndi.gaussian_filter(pat.astype(float), 1.0)
    n = pat.shape[0]
    bg = ndi.median_filter(sm[::4, ::4], size=9)
    bg = ndi.zoom(bg, n / bg.shape[0], order=1)[:n, :n]
    res = sm - bg
    c0 = np.array(np.unravel_index(int(np.argmax(ndi.gaussian_filter(pat.astype(float), 4))), pat.shape), float)
    w0 = max(2, int(round(1.0 / mrad_px)))
    i0, j0 = int(c0[0]), int(c0[1])
    win = res[i0 - w0:i0 + w0 + 1, j0 - w0:j0 + w0 + 1]
    yy, xx = np.indices(win.shape); wt = np.clip(win, 0, None)
    c0 = np.array([(yy * wt).sum() / wt.sum() + i0 - w0, (xx * wt).sum() / wt.sum() + j0 - w0])
    I0 = res[i0 - w0:i0 + w0 + 1, j0 - w0:j0 + w0 + 1].clip(0).sum()
    return res, c0, I0

def sample(res, c0, mrad_px, pts, w_mrad=0.6):
    """Summed residual in a disc around each point (x, y mrad from c0); nan outside the frame."""
    n = res.shape[0]; w = max(2, int(round(w_mrad / mrad_px)))
    yy, xx = np.mgrid[-w:w + 1, -w:w + 1]; disc = (yy ** 2 + xx ** 2) <= w * w
    out = []
    for x, y in pts:
        i, j = int(round(c0[0] - y / mrad_px)), int(round(c0[1] + x / mrad_px))
        if w <= i < n - w and w <= j < n - w:
            out.append(res[i - w:i + w + 1, j - w:j + w + 1][disc].sum())
        else:
            out.append(np.nan)
    return np.array(out)

def lattice(a_nm, gmax_mrad):
    """(h, k) of fcc [001] ZOLZ reflections (h, k even) and g vectors (1/nm, crystal x, y)."""
    hk = [(h, k) for h in range(-12, 13, 2) for k in range(-12, 13, 2) if (h, k) != (0, 0)]
    G = np.array(hk, float) / a_nm
    keep = np.hypot(G[:, 0], G[:, 1]) * LAM * 1e3 <= gmax_mrad
    return np.array(hk)[keep], G[keep]

def find_psi(res, c0, mp, origin, a_nm, gmax):
    hk, G = lattice(a_nm, gmax)
    best = None
    for psi in np.radians(np.arange(0, 90, 0.25)):
        c, s = math.cos(psi), math.sin(psi)
        P = (G @ np.array([[c, s], [-s, c]])) * LAM * 1e3 + origin
        v = np.nansum(np.clip(sample(res, c0, mp, P, 0.4), 0, None))
        if best is None or v > best[0]:
            best = (v, psi)
    return best[1]

def measure(pat, mp, origin, a_nm=0.42117, gmax=None, psi=None):
    res, c0, I0 = prep(pat, mp)
    gmax = gmax or 0.45 * pat.shape[0] * mp
    if psi is None:
        psi = find_psi(res, c0, mp, origin, a_nm, gmax)
    hk, G = lattice(a_nm, gmax)
    c, s = math.cos(psi), math.sin(psi)
    P = (G @ np.array([[c, s], [-s, c]])) * LAM * 1e3 + origin
    I = sample(res, c0, mp, P, 0.6)
    nz = sample(res, c0, mp, P + np.array([2.3, -1.7]), 0.6); noise = 1.4826 * np.nanmedian(np.abs(nz)) + 1e-9
    ok = ~np.isnan(I)
    return dict(G=G[ok], hk=hk[ok], I=I[ok], noise=noise, psi=psi, I0=I0)

def model(G, tau_mrad, t, q):
    g2 = (G ** 2).sum(1)
    s = -(G @ (np.asarray(tau_mrad) * 1e-3) + 0.5 * LAM * g2)
    gam = np.sqrt(s * s + q * q)
    return q * q * np.sin(np.pi * gam * t) ** 2 / gam ** 2

def qof(G):                     # |q| (1/nm) of MgO by |g| (from the twin's table, structure-factor magnitude)
    g = np.hypot(G[:, 0], G[:, 1])
    tab = QTAB
    return np.interp(g, tab[:, 0], tab[:, 1])

def load_qtab(path="refl_MgO.json"):
    d = json.load(open(path)); A = np.array(d["A"]) / 10
    G = np.array(d["hkl"], float) @ np.linalg.inv(A).T
    g = np.linalg.norm(G, axis=1); q = np.array(d["q"])
    u, idx = np.unique(g.round(3), return_index=True)
    return np.stack([u, q[idx]], 1)
QTAB = load_qtab()

def cost_single(meas, tau, t):
    G, I = meas["G"], meas["I"]
    m = model(G, tau, t, qof(G))
    w = 1.0 / (meas["noise"] + 0.05 * np.abs(I))
    A = (m * I * w * w).sum() / max((m * m * w * w).sum(), 1e-30)
    A = max(A, 0)
    return float((((A * m - I) * w) ** 2).mean())

def fit_single(meas, tmax=60.0, step=1.0, ts=(8, 11, 14, 17, 20)):
    ax = np.arange(-tmax, tmax + 1e-9, step)
    best = None
    for t in ts:
        for x in ax:
            for y in ax:
                c = cost_single(meas, (x, y), t)
                if best is None or c < best[0]:
                    best = (c, x, y, t)
    return best

def _costs(meas, taus, t):
    """cost_single for many tau (C, 2) at once."""
    G, I = meas["G"], meas["I"]
    q = qof(G)
    g2 = (G ** 2).sum(1)
    s = -(taus * 1e-3) @ G.T - 0.5 * LAM * g2[None, :]
    gam = np.sqrt(s * s + q[None, :] ** 2)
    m = q[None, :] ** 2 * np.sin(np.pi * gam * t) ** 2 / gam ** 2
    w = 1.0 / (meas["noise"] + 0.05 * np.abs(I))
    A = np.clip((m * (I * w * w)[None, :]).sum(1) / np.maximum((m * m * (w * w)[None, :]).sum(1), 1e-30), 0, None)
    return (((A[:, None] * m - I[None, :]) * w[None, :]) ** 2).mean(1)

def fit_joint(meas_list, tilts_deg, ref=0, tmax=110.0, step=2.0, ts=(10, 14, 18), k_deg=17.45, thetas=np.arange(0, 360, 4.0)):
    """tau_k = tau0 + k_deg * R(theta) F (tilt_k - tilt_ref). Returns best (cost, tau0, theta, flip, t) and the sorted
    list of distinct candidates."""
    ax = np.arange(-tmax, tmax + 1e-9, step)
    TX, TY = np.meshgrid(ax, ax); T0 = np.stack([TX.ravel(), TY.ravel()], 1)
    D = np.array(tilts_deg, float) - np.array(tilts_deg[ref], float)
    best = []
    for t in ts:
        for fl in (1, -1):
            for th in np.radians(thetas):
                c, s = math.cos(th), math.sin(th)
                Mx = k_deg * np.array([[c, -s], [s, c]]) @ np.diag([1, fl])
                tot = np.zeros(len(T0))
                for mk, dk in zip(meas_list, D):
                    tot += _costs(mk, T0 + Mx @ dk, t)
                i = int(np.argmin(tot))
                best.append((float(tot[i]), T0[i].copy(), math.degrees(th), fl, t))
    best.sort(key=lambda r: r[0])
    return best

def refine_joint(meas_list, tilts_deg, b, ref=0, k_deg=17.45):
    from scipy.optimize import minimize
    D = np.array(tilts_deg, float) - np.array(tilts_deg[ref], float)
    _, tau0, th0, fl, t = b
    def f(x):
        th = math.radians(th0 + x[2]); c, s = math.cos(th), math.sin(th)
        Mx = k_deg * np.array([[c, -s], [s, c]]) @ np.diag([1, fl])
        return sum(_costs(mk, (np.array([tau0[0] + x[0], tau0[1] + x[1]]) + Mx @ dk)[None, :], t + x[3])[0] for mk, dk in zip(meas_list, D))
    r = minimize(f, [0, 0, 0, 0], method="Nelder-Mead", options=dict(xatol=0.05, fatol=1e-6, initial_simplex=np.array([[0,0,0,0],[2,0,0,0],[0,2,0,0],[0,0,4,0],[0,0,0,2.]])))
    x = r.x
    return (float(r.fun), tau0 + x[:2], th0 + x[2], fl, t + x[3])

def zone_move(tau0, theta_deg, fl, k_deg=17.45):
    """Stage move (d alpha, d beta) in degrees that brings tau to 0."""
    th = math.radians(theta_deg); c, s = math.cos(th), math.sin(th)
    Mx = k_deg * np.array([[c, -s], [s, c]]) @ np.diag([1, fl])
    return -np.linalg.solve(Mx, np.asarray(tau0, float))
