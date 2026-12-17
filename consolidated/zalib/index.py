"""Indexed whole-pattern orientation fit (ported from Xiangchao's solution.py, 13:27 version, with credit).

Josh's zone-axis loop measures the crystal tilt c without indexing (Laue-circle fit of the lattice nodes, five or
nine patterns). It is fast and accurate near an axis, but far from one (> ~30 mrad) it has no lattice to lock and
gives up, and it can converge on a high-index axis (|uvw| > 3, which the score does not count). Xiangchao's method
indexes the pattern against the known phase of the specimen: it fits the crystal orientation R (and thickness) to
the whole pattern (every predicted reflection, seen or not), and so names every low-index zone axis and the stage
tilt that brings it onto the beam, from one pattern however far the crystal is from it.

Here it is the fallback: used when josh's loop reports far / no axis within reach / poor / sparse. The code below
the adapter (Lattice ... start_orientations, zone_cs, stage_R, tilt_for_zone) is Xiangchao's, unchanged except
for names; the adapter (fit_josh_pattern) feeds it josh's patterns.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

# fractional positions (element Z, x, y, z) and cell (a, b, c in nm, alpha, beta, gamma in deg)
_FCC = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
CELLS = {
    "Au": ((0.40782, 0.40782, 0.40782, 90, 90, 90), [(79,) + p for p in _FCC]),
    "Ag": ((0.40853, 0.40853, 0.40853, 90, 90, 90), [(47,) + p for p in _FCC]),
    "MgO": ((0.42117, 0.42117, 0.42117, 90, 90, 90),
            [(12,) + p for p in _FCC] + [(8, (x + .5) % 1, y, z) for x, y, z in _FCC]),
    "FeO": ((0.4307, 0.4307, 0.4307, 90, 90, 90),
            [(26,) + p for p in _FCC] + [(8, (x + .5) % 1, y, z) for x, y, z in _FCC]),
    "ZnO": ((0.32498, 0.32498, 0.52066, 90, 90, 120),
            [(30, 1 / 3, 2 / 3, 0), (30, 2 / 3, 1 / 3, .5), (8, 1 / 3, 2 / 3, .382), (8, 2 / 3, 1 / 3, .882)]),
}
SAMPLE_PHASES = {
    "Au_on_holey_carbon": ["Au"], "Ag_nanoprisms": ["Ag"], "MgO_cubes_on_lacey": ["MgO"],
    "MgO_small_cubes": ["MgO"], "FeOx_core_shell": ["FeO"], "needles_on_holey": ["ZnO"],
    "MgO_Au_ZnO_powder": ["MgO", "Au", "ZnO"],
}


class Lattice:
    def __init__(self, name, g_max=13.0, f_rel_min=0.0):
        (a, b, c, al, be, ga), atoms = CELLS[name]
        al, be, ga = map(math.radians, (al, be, ga))
        ax = np.array([a, 0, 0])
        bx = np.array([b * math.cos(ga), b * math.sin(ga), 0])
        cx_ = c * math.cos(be)
        cy_ = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
        cxv = np.array([cx_, cy_, math.sqrt(max(c * c - cx_ * cx_ - cy_ * cy_, 0))])
        self.name = name
        self.A = np.array([ax, bx, cxv])                 # rows: direct basis (nm)
        self.B = np.linalg.inv(self.A).T                 # rows: reciprocal basis (1/nm)
        hmax = int(math.ceil(g_max / min(np.linalg.norm(self.B, axis=1)))) + 1
        hkl, G, F = [], [], []
        Z = np.array([t[0] for t in atoms], float)
        X = np.array([t[1:] for t in atoms], float)
        for h in itertools.product(range(-hmax, hmax + 1), repeat=3):
            if h == (0, 0, 0):
                continue
            g = np.array(h) @ self.B
            if np.linalg.norm(g) > g_max:
                continue
            f = abs(np.sum(Z * np.exp(2j * math.pi * X @ np.array(h))))
            if f > 0.05 * Z.sum():
                hkl.append(h); G.append(g); F.append(f)
        if f_rel_min > 0:                                # (consolidation) drop the weakest (hematite: speed)
            keep = np.array(F) >= f_rel_min * max(F)
            hkl, G, F = [x for x, k in zip(hkl, keep) if k], [x for x, k in zip(G, keep) if k], list(np.array(F)[keep])
        self.hkl, self.G, self.F = np.array(hkl), np.array(G), np.array(F)
        self.g = np.linalg.norm(self.G, axis=1)
        uvw = [u for u in itertools.product(range(-3, 4), repeat=3) if u != (0, 0, 0)
               and math.gcd(math.gcd(abs(u[0]), abs(u[1])), abs(u[2])) == 1]
        self.uvw = np.array(uvw)
        Ud = self.uvw @ self.A
        self.Ud = Ud / np.linalg.norm(Ud, axis=1)[:, None]


def _triad(a1, a2, b1, b2):
    """Rotation R with R a1 || b1 and R (a1 x a2) || (b1 x b2)."""
    def frame(u, v):
        e1 = u / np.linalg.norm(u)
        e3 = np.cross(u, v); e3 /= np.linalg.norm(e3)
        return np.column_stack([e1, np.cross(e3, e1), e3])
    return frame(b1, b2) @ frame(a1, a2).T


def zone_of(L, R):
    Ub = L.Ud @ R.T                                     # unit zone axes in the beam frame
    Ub = Ub * np.sign(Ub[:, 2:3] + 1e-12)
    ang = np.arccos(np.clip(Ub[:, 2], -1, 1))
    k = int(np.argmin(ang))
    u = Ub[k]
    return dict(beam=R.T @ np.array([0, 0, 1.0]), zone=L.uvw[k].tolist(), mis_mrad=float(ang[k] * 1e3),
                c=np.array([u[0] / u[2], u[1] / u[2]]) * 1e3)


# ------------------------------------------------------------------------------------------- whole-pattern fit
# The positions alone are not enough for small particles: a 5-15 nm crystal has reciprocal-lattice rods 1/t long,
# so reflections of many Laue zones are visible at once and several orientations explain the same positions. The
# intensities decide: the pattern is fitted with the kinematic (thin crystal) two-beam intensity of every
# reflection, sampled in the pattern at the predicted position (so absent reflections count as well):
#     I_g = K exp(-B g^2) |F_g|^2 t^2 sinc^2(t s_g),      s_g = -(g_z + lambda g^2 / 2)
# parameters: orientation (small rotation of a start orientation), thickness t, scale K, envelope B. Residual per
# reflection: sqrt(I_obs) - sqrt(I_pred) (counts: roughly uniform noise). Start orientations: the triad pairs of
# the strongest spots (positions); the best few are refined (least squares), the lowest cost wins.

def _rotvec(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class PatternSampler:
    """Box sums of the background-subtracted pattern at given angles (mrad): integral image."""

    def __init__(self, res, centre, mpp, box, valid):
        self.n = res.shape[0]
        r = np.where(valid, res, 0.0)
        self.S = np.pad(r.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        self.V = valid
        self.centre, self.mpp, self.h = np.asarray(centre, float), mpp, box // 2

    def __call__(self, th):
        row = self.centre[0] - th[:, 1] / self.mpp
        col = self.centre[1] + th[:, 0] / self.mpp
        r0 = np.round(row).astype(int) - self.h
        c0 = np.round(col).astype(int) - self.h
        ok = (r0 >= 0) & (c0 >= 0) & (r0 + 2 * self.h + 1 <= self.n) & (c0 + 2 * self.h + 1 <= self.n)
        out = np.full(len(th), np.nan)
        r0, c0 = np.clip(r0, 0, self.n - 2 * self.h - 1), np.clip(c0, 0, self.n - 2 * self.h - 1)
        r1, c1 = r0 + 2 * self.h + 1, c0 + 2 * self.h + 1
        v = self.S[r1, c1] - self.S[r0, c1] - self.S[r1, c0] + self.S[r0, c0]
        good = ok & self.V[np.clip(np.round(row).astype(int), 0, self.n - 1), np.clip(np.round(col).astype(int), 0, self.n - 1)]
        out[good] = v[good]
        return out


def predicted(L, R, lam, t, B, q0=None):
    """Reflection positions (mrad, beam frame) and intensities.
    q0 None: kinematic, thickness t:  I = exp(-B g^2) |F|^2 t^2 sinc^2(t s).
    q0 given: dynamical two-beam per reflection (Howie-Whelan, no absorption) averaged over the columns of a sphere
    of diameter t (chord u t, u in [0, 1] with weight 2u - a uniformly illuminated sphere):
        q_g = 1/xi_g = q0 (F_g / F_max) exp(-B g^2 / 2),  gamma = sqrt(s^2 + q^2),
        I = q^2 <sin^2(pi gamma u t)> / gamma^2,  <sin^2(a u)>_{2u} = 1/2 - sin(b)/b - (cos(b) - 1)/b^2, b = 2a.
    The strong reflections saturate near s = 0 and the tails fall as 1/s^2 without the sinc oscillations (which a
    sphere averages out) - the kinematic form overweights both and flattens the orientation cost far from a zone."""
    Gb = L.G @ R.T
    s = -(Gb[:, 2] + 0.5 * lam * L.g ** 2)
    if q0 is None:
        I = np.exp(-B * L.g ** 2) * L.F ** 2 * t * t * np.sinc(t * s) ** 2
    else:
        q = q0 * (L.F / L.F.max()) * np.exp(-0.5 * B * L.g ** 2)
        gam = np.sqrt(s * s + q * q)
        b = 2 * math.pi * gam * t
        bs = np.maximum(b, 1e-6)
        avg = np.where(b < 1e-3, b * b / 8, 0.5 - np.sin(bs) / bs - (np.cos(bs) - 1) / bs ** 2)
        I = q * q * avg / (gam * gam)
    return Gb[:, :2] * lam * 1e3, I, s


def _cost_terms(L, R, lam, t, B, samp, rmax_mrad, with_pos=False, q0=None):
    th, I, _ = predicted(L, R, lam, t, B, q0)
    inside = np.hypot(th[:, 0], th[:, 1]) < rmax_mrad
    obs = samp(th)
    ok = inside & np.isfinite(obs)
    if with_pos:
        return obs[ok], I[ok], th[ok]
    return obs[ok], I[ok]


def pattern_item(samp, rmax_mrad, spots_th=None, T=None):
    """One pattern of a (joint) fit: its sampler, radius, detected spots (mrad) and T, the rotation from the frame
    in which the orientation is fitted (the beam frame of the newest pattern) to this pattern's beam frame
    (S(tilt_j) S(tilt_new)^T; identity for the newest)."""
    if spots_th is not None and len(spots_th):
        sth = np.asarray(spots_th, float)
        sth = sth[np.hypot(sth[:, 0], sth[:, 1]) < rmax_mrad]
        so_s = np.sqrt(np.clip(samp(sth), 0, None))
        keep = np.isfinite(so_s)
        sth, so_s = sth[keep], so_s[keep]
    else:
        sth, so_s = np.zeros((0, 2)), np.zeros(0)
    return dict(samp=samp, rmax=rmax_mrad, sth=sth, so_s=so_s, T=np.eye(3) if T is None else np.asarray(T, float),
                norm=float(np.sqrt(np.mean(so_s ** 2))) if len(so_s) else None)


def _resid_item(L, lam, R, t, B, it, sigma_mrad, q0=None):
    o, I, thp = _cost_terms(L, R, lam, t, B, it["samp"], it["rmax"], with_pos=True, q0=q0)
    # a sampled box holds every reflection that falls in it (near a zone axis the whole column h k l of each spot
    # projects onto it): compared with the sum of the predicted intensities around each place, and the reflections
    # sharing a box share its weight (one box, one residual)
    Wp = np.exp(-((thp[:, None, :] - thp[None, :, :]) ** 2).sum(-1) / (2 * sigma_mrad ** 2))
    mult = Wp.sum(1)
    so, sp = np.sqrt(np.clip(o, 0, None) / mult), np.sqrt((Wp @ I) / mult)
    # the detected spots as well: a reflection seen but not predicted is a residual too (without this term an
    # orientation that predicts only a few reflections, each on a bright spot, fits well and the rest is ignored)
    if len(it["sth"]):
        th, Ip, _ = predicted(L, R, lam, t, B, q0)
        near = np.hypot(th[:, 0], th[:, 1]) < it["rmax"] + 2 * sigma_mrad
        th, Ip = th[near], Ip[near]
        d2 = ((it["sth"][:, None, :] - th[None, :, :]) ** 2).sum(-1)
        sp_s = np.sqrt((np.exp(-d2 / (2 * sigma_mrad ** 2)) * Ip[None, :]).sum(1))
        so, sp = np.concatenate([so, it["so_s"]]), np.concatenate([sp, sp_s])
    K = (so @ sp) / max(sp @ sp, 1e-30)                         # scale of this pattern (amplitudes): linear
    r = so - K * sp
    # normalised by a fixed scale of the pattern (its detected spots), not by the samples at the predicted places:
    # a denominator that depends on the orientation rewards hitting bright spots twice
    nrm = it["norm"] if it["norm"] else max(np.sqrt(np.mean(so ** 2)), 1e-9)
    # fixed length (consolidation): least squares needs the same number of residuals at every orientation, and the
    # number of reflections inside the field changes with it (Xiangchao's 200 was enough for Au/MgO, not hematite)
    n_fix = max(200, len(L.g) + len(it["sth"]))
    return np.concatenate([r, np.zeros(max(0, n_fix - len(r)))]) / nrm


def fit_orientation(L, lam, samp, rmax_mrad, R0s, t0, n_refine=5, log=None, always=0, spots_th=None, sigma_mrad=0.6,
                    grid_deg=12.0, grid_step=3.0, fine_step=1.0, max_starts=40, extra=()):
    """Least-squares fit of (orientation, t, B) of one crystal to one pattern (samp, spots_th) and the `extra`
    pattern items of the same crystal at other tilts (pattern_item with T): one orientation explains them all, which
    removes the ambiguities of a single pattern (a systematic row, the 180 deg mirror). Starts R0s (beam frame of
    this pattern); the first `always` refined in any case. Intensities: the dynamical sphere model of predicted()
    (t = diameter, q0 fitted). Returns (cost, R, t, B, q0) or None."""
    from scipy.optimize import least_squares
    items = [pattern_item(samp, rmax_mrad, spots_th)] + list(extra)

    def resid(p, R0):
        R = _rotvec(p[:3]) @ R0
        t, B, q0 = math.exp(p[3]), p[4], math.exp(p[5])
        return np.concatenate([_resid_item(L, lam, it["T"] @ R, t, B, it, sigma_mrad, q0) for it in items])

    if not R0s:
        return None
    lq = math.log(1 / 30.0)                                  # 1/xi of the strongest reflection, start (Au 111 ~ 1/26 nm at 300 kV)
    p0 = np.array([0, 0, 0, math.log(t0), 0.01, lq])
    pre = sorted(((float(np.sum(resid(p0, R0) ** 2)), i) for i, R0 in enumerate(R0s)))
    # symmetry-equivalent starts predict the same patterns (the same cost to rounding): one of each
    distinct, seen = [], set()
    for c0, i in pre:
        key = round(c0, 6)
        if i >= always and key not in seen:
            seen.add(key); distinct.append((c0, i))
    # coarse search around every distinct start: the triads assume s = 0 for both spots, but a small crystal shows
    # reflections up to s ~ 1/nm off the Ewald sphere, so a start can be several degrees off - more than the basin
    # of the local fit. Grid of tilts about the beam-frame x and y (+-grid_deg, grid_step) with a thinner crystal
    # (broader rods: a smoother cost), the best point of each start kept; the n_refine best are refined
    # two levels: grid_step over +-grid_deg, then fine_step around the best coarse point
    gs = np.arange(-grid_deg, grid_deg + 1e-9, grid_step) * math.pi / 180
    gf = np.arange(-grid_step + fine_step, grid_step - fine_step + 1e-9, fine_step) * math.pi / 180
    pc = np.array([0, 0, 0, math.log(0.5 * t0), 0.01, lq])

    def grid(R0, xs, ys, best):
        for gx in xs:
            for gy in ys:
                q = pc.copy(); q[0], q[1] = gx, gy
                c = float(np.sum(resid(q, R0) ** 2))
                if best is None or c < best[0]:
                    best = (c, gx, gy)
        return best
    cand = []
    for c0, i in distinct[:max_starts]:
        bestg = grid(R0s[i], gs, gs, None)
        if fine_step < grid_step:
            bestg = grid(R0s[i], bestg[1] + gf, bestg[2] + gf, bestg)
        cand.append((bestg[0], i, bestg[1], bestg[2]))
    cand.sort()
    sel = [(None, i, 0.0, 0.0) for c0, i in pre if i < always] + cand[:n_refine]
    best = None
    for c0, i, gx, gy in sel:
        R0 = R0s[i]
        p1 = np.array([gx, gy, 0, math.log(t0), 0.01, lq])
        r = least_squares(resid, p1, args=(R0,), x_scale=[0.02, 0.02, 0.02, 0.3, 0.005, 0.3],
                          bounds=([-0.3] * 3 + [math.log(2.0), 0.0, math.log(0.01)],
                                  [0.3] * 3 + [math.log(60.0), 0.1, math.log(0.125)]))
        c = float(np.sum(r.fun ** 2)) / len(items)
        if log:
            log("   fit from start %d: cost %s -> %.3f, t %.1f nm" % (i, c0, c, math.exp(r.x[3])))
        if best is None or c < best[0]:
            best = (c, _rotvec(r.x[:3]) @ R0, math.exp(r.x[3]), r.x[4], math.exp(r.x[5]))
    return best


def start_orientations(spots, lam_nm, L, n_strong=6, tol_len=0.05, tol_ang=4.0):
    """Triad orientations from pairs of the strongest spots (Ewald: s = 0), with their 180 deg partners; one per
    distinct orientation (crystal symmetry not reduced: duplicates are harmless)."""
    obs = np.array([[s_[0], s_[1]] for s_ in spots[:n_strong]], float) * 1e-3 / lam_nm
    Rz = np.diag([-1.0, -1.0, 1.0])
    out = []
    for i, j in itertools.combinations(range(len(obs)), 2):
        p1, p2 = obs[i], obs[j]
        n1, n2 = np.hypot(*p1), np.hypot(*p2)
        ang = math.degrees(math.acos(np.clip(p1 @ p2 / (n1 * n2), -1, 1)))
        if ang < 15 or ang > 165:
            continue
        b1 = np.array([p1[0], p1[1], -0.5 * lam_nm * n1 ** 2])
        b2 = np.array([p2[0], p2[1], -0.5 * lam_nm * n2 ** 2])
        c1 = np.nonzero(np.abs(L.g - n1) < tol_len * n1)[0]
        c2 = np.nonzero(np.abs(L.g - n2) < tol_len * n2)[0]
        for a in c1:
            angs = np.degrees(np.arccos(np.clip(L.G[c2] @ L.G[a] / (L.g[c2] * L.g[a]), -1, 1)))
            for b in c2[np.abs(angs - ang) < tol_ang]:
                R = _triad(L.G[a], L.G[b], b1, b2)
                out += [R, Rz @ R]
    return out

def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(b):
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def stage_R(t):
    """Specimen -> beam frame for goniometer tilts (alpha about x, beta about y): used only to carry the last
    orientation through a tilt as a start of the next fit (the control itself uses the measured response J)."""
    return _rot_y(t[1]) @ _rot_x(t[0])


def zone_cs(L, R):
    """Pattern-frame tilt c (mrad) to every low-index zone axis within 0.5 rad of the beam: (uvw list, c array)."""
    Ub = L.Ud @ R.T
    Ub = Ub * np.sign(Ub[:, 2:3] + 1e-12)
    ok = Ub[:, 2] > math.cos(0.5)
    return L.uvw[ok], (Ub[ok, :2] / Ub[ok, 2:3]) * 1e3


J_MODEL = np.array([[0.0, 1.0], [-1.0, 0.0]])    # mrad of c per mrad of (alpha, beta): alpha about x, beta about y
MIRROR_Z = np.diag([-1.0, -1.0, 1.0])             # 180 deg about the beam
TILT_LIMIT = (math.radians(35.0), math.radians(25.0))
# (consolidation) the goniometer's own range is alpha +-70, beta +-30 deg (challenge README; the score counts any
# zone reachable there). Used only for the core-shell cube axes (index.CORE_SHELL), with a margin
WIDE_TILT_LIMIT = (math.radians(65.0), math.radians(28.0))

def tilt_for_zone(L, Rs, t, iters=30):
    """Stage tilts that put the zone axis nearest the beam at tilts t (crystal orientation Rs in the specimen frame)
    along the beam, from the goniometer model stage_R (Newton steps with J_MODEL). Returns (tilts, zone)."""
    z = zone_of(L, stage_R(t) @ Rs)
    k = [list(u) for u in L.uvw.tolist()].index(z["zone"])
    u = L.Ud[k] * np.sign((stage_R(t) @ Rs @ L.Ud[k])[2] + 1e-12)
    t = np.array(t, float)
    for _ in range(iters):
        ub = stage_R(t) @ Rs @ u
        c = ub[:2] / ub[2] * 1e3
        if np.hypot(*c) < 0.01:
            break
        t = t - np.linalg.solve(J_MODEL, c) * 1e-3
    return t, z["zone"]



# ====================================================================================================================
# Consolidation additions (josh): hematite, phase map for all eight challenge specimens, adapter for josh's patterns
# ====================================================================================================================
# alpha-Fe2O3 (R-3c, hexagonal setting, the twin's CIF expanded): the 10 nm core of the FeOx particles; FeO is
# the 3 nm shell
CELLS["Fe2O3"] = ((0.50356, 0.50356, 1.37489, 90, 90, 120), [
    (26, 0.0, 0.0, 0.3553), (26, 0.0, 0.0, 0.1447), (26, 0.6667, 0.3333, 0.6886), (26, 0.6667, 0.3333, 0.4780),
    (26, 0.3333, 0.6667, 0.0220), (26, 0.3333, 0.6667, 0.8114), (26, 0.0, 0.0, 0.6447), (26, 0.0, 0.0, 0.8553),
    (26, 0.6667, 0.3333, 0.9780), (26, 0.6667, 0.3333, 0.1886), (26, 0.3333, 0.6667, 0.3114),
    (26, 0.3333, 0.6667, 0.5220),
    (8, 0.3059, 0.0, 0.25), (8, 0.0, 0.3059, 0.25), (8, 0.6941, 0.6941, 0.25), (8, 0.9726, 0.3333, 0.5833),
    (8, 0.6667, 0.6392, 0.5833), (8, 0.3608, 0.0274, 0.5833), (8, 0.6392, 0.6667, 0.9167),
    (8, 0.3333, 0.9726, 0.9167), (8, 0.0274, 0.3608, 0.9167), (8, 0.6941, 0.0, 0.75), (8, 0.0, 0.6941, 0.75),
    (8, 0.3059, 0.3059, 0.75), (8, 0.3608, 0.3333, 0.0833), (8, 0.6667, 0.0274, 0.0833),
    (8, 0.9726, 0.6392, 0.0833), (8, 0.0274, 0.6667, 0.4167), (8, 0.3333, 0.3608, 0.4167),
    (8, 0.6392, 0.9726, 0.4167)])
SAMPLE_PHASES["MgO_small_cubes"] = ["MgO"]
# FeOx: the twin grows the FeO shell epitaxially, with the core's orientation matrix (Cartesian frames equal), and
# scores the Fe2O3 core. The FeO reflections are the strong ones (76 % of the particle's volume): josh's lattice
# lock aligns to an FeO axis, and FeO [110] or [111] is no low-index hematite axis (86-194 mrad from one in the
# sweep). One composite lattice: both phases' reflections with one orientation, zone axes those of hematite.
# Tried in the sweep fixes and NOT used: with only 3-7 spots per pattern the fit from scratch does not find the
# orientation, and even the true orientation (ground-truth probe, scripts_dev/probe_feox_fit.py) costs 1.2, above
# the 0.8 trust limit, while each composite fit took 50-230 s. The separate phases are used instead.
SAMPLE_PHASES["FeOx_core_shell"] = ["Fe2O3", "FeO"]
COMPOSITES = {"FeOx": dict(zones="Fe2O3", parts=(("FeO", 0.76), ("Fe2O3", 0.24)))}
SAMPLE_PHASES["nanotubes_on_lacey"] = []             # graphite tubes: no point-pattern indexing (josh's loop only)


class CompositeLattice:
    """Phases grown on one another with one orientation (an epitaxial shell): the reflections of all of them (the
    amplitude of each scaled by its volume fraction per unit-cell volume), the zone axes of one (the scored core).
    hkl is None: zone_from_basis (exact indexing of a locked lattice) does not apply to a mixture."""
    composite = True

    def __init__(self, name, zones, parts):
        zl = _lattice(zones)
        self.name, self.A, self.B, self.uvw, self.Ud = name, zl.A, zl.B, zl.uvw, zl.Ud
        G, F = [], []
        for n, frac in parts:
            L = _lattice(n)
            w = frac / abs(float(np.linalg.det(L.A)))
            G.append(L.G); F.append(L.F * w)
        self.G = np.concatenate(G)
        self.F = np.concatenate(F)
        self.F = self.F / self.F.max() * 100.0
        self.g = np.linalg.norm(self.G, axis=1)
        self.hkl = None
        # starting orientations from the strong phase alone (few pairs of matching reflections; every one of its
        # symmetry-equivalent settings is a different orientation of the other phase and is tried)
        self.start = _lattice(parts[0][0])


_LAT: dict = {}


def _lattice(n):
    if n not in _LAT:
        if n in COMPOSITES:
            _LAT[n] = CompositeLattice(n, **COMPOSITES[n])
        else:
            _LAT[n] = Lattice(n, f_rel_min=0.2 if n == "Fe2O3" else 0.0)
    return _LAT[n]


def lattices_for(sample: str | None):
    """The phases of a specimen (by its name), built once."""
    return [_lattice(n) for n in SAMPLE_PHASES.get(sample or "", [])]


def pattern_view(data, cb, rad_per_px, tau=None, tilt=(0.0, 0.0)):
    """One of josh's patterns made ready for the fit: background-subtracted pattern sampled around the lattice origin
    (the transmitted beam plus tau, the beam tilt), the detected spots in mrad from that origin (brightest first),
    the usable radius. cb: josh's transmitted beam (row, col, r, total) from beside the particle."""
    from . import diffraction as D
    xy, I, (row0, col0, r0), d = D.find_spots(data, cb=cb)
    n = data.shape[0]
    mpp = rad_per_px * 1e3
    t = np.zeros(2) if tau is None else np.asarray(tau, float) * 1e3      # mrad
    centre = (row0 - t[1] / mpp, col0 + t[0] / mpp)
    yy, xx = np.mgrid[0:n, 0:n]
    R = np.hypot(yy - row0, xx - col0)
    valid = (R > 2.2 * r0) & (np.hypot(yy - n / 2, xx - n / 2) < 0.48 * n)
    box = max(5, int(round(2 * r0)) | 1)
    samp = PatternSampler(d, centre, mpp, box, valid)
    order = np.argsort(-I)
    spots = [(float(xy[k, 0] * mpp - t[0]), float(xy[k, 1] * mpp - t[1]), float(I[k])) for k in order]
    rmax = 0.46 * n * mpp
    return dict(samp=samp, rmax=rmax, spots=spots, sth=np.array([s[:2] for s in spots]) if spots else None,
                tilt=np.asarray(tilt, float), n_spots=len(spots), sigma=max(0.6, 1.2 * r0 * mpp))


def fit_views(views, lattices, lam_nm, t0_nm, log=None, carry=()):
    """Joint orientation fit of patterns of one crystal at different stage tilts (views[0] the newest: the fit's
    frame). Returns dict(cost, R (beam frame of views[0]), Rs (specimen frame), L, t, zone, mis_mrad, c) or None."""
    if not views or not lattices:
        return None
    v0 = views[0]
    Sn = stage_R(v0["tilt"])
    extra, Ts = [], []
    for v in views[1:]:
        T = stage_R(v["tilt"]) @ Sn.T
        Ts.append(T)
        extra.append(pattern_item(v["samp"], v["rmax"], v["sth"], T))
    best = None
    for L in lattices:
        carried = [Sn @ Rs for L_, Rs in carry if L_ is L]        # orientations known from before (specimen frame)
        starts = list(carried)
        for v, T in [(v0, np.eye(3))] + list(zip(views[1:], Ts)):
            sp = v["spots"]
            SL = getattr(L, "start", L)
            s_ = start_orientations(sp, lam_nm, SL) or start_orientations(sp, lam_nm, SL, n_strong=8, tol_len=0.08,
                                                                           tol_ang=6.0)
            starts += [T.T @ R for R in s_]
        if not starts:
            continue
        f = fit_orientation(L, lam_nm, v0["samp"], v0["rmax"], starts, t0_nm, spots_th=v0["sth"], extra=extra,
                            sigma_mrad=v0["sigma"], max_starts=24, n_refine=4, always=len(carried))
        if f is not None and (best is None or f[0] < best[0]):
            best = f + (L,)
    if best is None:
        return None
    cost, R, t, B, q0, L = best
    z = zone_of(L, R)
    out = dict(cost=cost, R=R, Rs=Sn.T @ R, L=L, t=t, B=B, q0=q0, extra=extra, **z)
    # its 180 deg partner about the beam, refined on the same patterns: far from an axis the two explain a small
    # crystal's pattern almost equally well (Ewald curvature is all that tells them apart)
    f2 = fit_orientation(L, lam_nm, v0["samp"], v0["rmax"], [MIRROR_Z @ R], t0_nm, spots_th=v0["sth"], extra=extra,
                         sigma_mrad=v0["sigma"], always=1, max_starts=0)
    hs = [(cost, L, Sn.T @ R)]
    if f2 is not None:
        hs.append((f2[0], L, Sn.T @ f2[1]))
    hs.sort(key=lambda h: h[0])
    out["hypotheses"] = hs
    if log:
        log("index fit", phase=L.name, cost=round(cost, 3), mirror_cost=None if f2 is None else round(f2[0], 3),
            thickness_nm=round(t, 1), zone=z["zone"], mis_mrad=round(z["mis_mrad"], 1), c_mrad=np.round(z["c"], 1),
            spots=[v["n_spots"] for v in views])
    return out


_WIDE_GRID = {}


def _wide_target(Rs, ud, t, lim):
    """(consolidation) Stage tilt putting direction ud (crystal frame, unit) on the beam anywhere within lim: a 1 deg
    grid over the whole range (the small-angle Newton below fails beyond ~25 deg), then Newton with a numerical
    Jacobian. Returns the tilt (closest to t among equal solutions) or None."""
    key = (round(lim[0], 4), round(lim[1], 4))
    if key not in _WIDE_GRID:
        A = np.radians(np.arange(-math.degrees(lim[0]), math.degrees(lim[0]) + 1e-6, 1.0))
        B = np.radians(np.arange(-math.degrees(lim[1]), math.degrees(lim[1]) + 1e-6, 1.0))
        T = np.array([(x, y) for x in A for y in B])
        _WIDE_GRID[key] = (T, np.stack([stage_R(tt) for tt in T]))
    T, S = _WIDE_GRID[key]
    v = S @ (Rs @ ud)                                    # beam-frame direction for every grid tilt
    c = v[:, 2]
    if c.max() < math.cos(math.radians(1.5)):
        return None
    good = np.where(c >= math.cos(math.radians(1.5)))[0]
    tt = T[good[np.argmin(np.hypot(*(T[good] - t).T))]].copy()
    f = lambda x: (lambda u: u[:2] / u[2])(stage_R(x) @ Rs @ ud)
    for _ in range(20):
        r = f(tt)
        if np.hypot(*r) < 1e-6:
            break
        h = 1e-5
        J = np.column_stack([(f(tt + np.array([h, 0.0])) - r) / h, (f(tt + np.array([0.0, h])) - r) / h])
        tt = tt - np.linalg.solve(J, r)
    if np.hypot(*f(tt)) > 1e-3 or abs(tt[0]) > lim[0] or abs(tt[1]) > lim[1]:
        return None
    return tt


def targets(hs, tilt_now, max_dev_rad=math.radians(25.0), limits=None):
    """Stage tilts (a, b) that put a low-index zone axis (|uvw| <= 3) on the beam, for each orientation hypothesis:
    [(a, b, zone, hypothesis index)], nearest first, within the goniometer limits and max_dev of the present tilt."""
    out = []
    t = np.asarray(tilt_now, float)
    for j, (cost, L, Rs) in enumerate(hs):
        uvw, cs = zone_cs(L, stage_R(t) @ Rs)
        if limits is not None:                             # (consolidation) wide tilts: every axis, not only those
            uvw, cs = L.uvw, [None] * len(L.uvw)           # within 0.5 rad of the beam
        for u, c in zip(uvw, cs):
            # Newton from here onto that axis (the goniometer model; J_MODEL is the small-angle response)
            k = [list(x) for x in L.uvw.tolist()].index(list(u))
            ud = L.Ud[k] * np.sign((stage_R(t) @ Rs @ L.Ud[k])[2] + 1e-12)
            if limits is not None:                         # (consolidation) wide tilts: whole-range solve
                tt = _wide_target(Rs, ud, t, limits)
                if tt is None:
                    continue
                if np.hypot(*(tt - t)) > max_dev_rad:
                    continue
                out.append((float(tt[0]), float(tt[1]), list(map(int, u)), j, float(np.hypot(*(tt - t)))))
                continue
            tt = t.copy()
            for _ in range(30):
                ub = stage_R(tt) @ Rs @ ud
                cc = ub[:2] / ub[2] * 1e3
                if np.hypot(*cc) < 0.01:
                    break
                tt = tt - np.linalg.solve(J_MODEL, cc) * 1e-3
            lim = TILT_LIMIT if limits is None else limits
            if abs(tt[0]) > lim[0] or abs(tt[1]) > lim[1] or np.hypot(*(tt - t)) > max_dev_rad:
                continue
            out.append((float(tt[0]), float(tt[1]), list(map(int, u)), j, float(np.hypot(*(tt - t)))))
    out.sort(key=lambda o: (o[3], o[4]))
    return out


def zone_from_basis(L, basis_rad, lam_nm, tol_len=0.04, tol_ang=3.0, match_slack=0.015):
    """The zone axis [uvw] of a locked 2-D lattice (josh's reduced basis, two rows in rad from the lattice origin):
    the reflections of the phase matching both lengths and the angle, zone = h1 x h2 (direct-lattice indices),
    reduced. Returns (uvw, max |index|) with the lowest-index match, or None. Exact at a zone axis, no fit."""
    if getattr(L, "hkl", None) is None:
        return None
    b = np.asarray(basis_rad, float) * 1e-0
    g1, g2 = (np.hypot(*b[0]) / (lam_nm * 1e-9)) * 1e-9, (np.hypot(*b[1]) / (lam_nm * 1e-9)) * 1e-9   # 1/nm
    ang = math.degrees(math.acos(np.clip(b[0] @ b[1] / (np.hypot(*b[0]) * np.hypot(*b[1])), -1, 1)))
    c1 = np.nonzero(np.abs(L.g - g1) < tol_len * g1)[0]
    c2 = np.nonzero(np.abs(L.g - g2) < tol_len * g2)[0]
    cands = []
    for i in c1:
        a = np.degrees(np.arccos(np.clip(L.G[c2] @ L.G[i] / (L.g[c2] * L.g[i]), -1, 1)))
        for j in c2[np.abs(a - ang) < tol_ang]:
            u = np.cross(L.hkl[i], L.hkl[j]).astype(int)
            gcd = math.gcd(math.gcd(abs(int(u[0])), abs(int(u[1]))), abs(int(u[2])))
            if gcd == 0:
                continue
            u = u // gcd
            # the basis must be a primitive cell of that zone's reflections (josh's basis is reduced): every
            # reflection of the zone plane at integer coordinates of (h_i, h_j); else it is a sub-lattice of another zone
            Gi, Gj = L.G[i], L.G[j]
            n_ = np.cross(Gi, Gj)
            inplane = np.abs(L.G @ n_) < 1e-6 * np.linalg.norm(n_) * L.g
            if inplane.any():
                M = np.stack([Gi, Gj], 1)
                cf = np.linalg.lstsq(M, L.G[inplane].T, rcond=None)[0]
                if np.max(np.abs(cf - np.round(cf))) > 0.05:
                    continue
            k = int(np.max(np.abs(u)))
            e = max(abs(L.g[i] - g1) / g1, abs(L.g[j] - g2) / g2)
            cands.append((u.tolist(), k, e))
    if not cands:
        return None
    # (consolidation) the lowest index among the matches that fit about as well as the best one: the locked
    # lengths are good to ~1 % (0.02-1.2 % on sweeps 6-8), and tol_len lets in a lower-index zone 2-4 % off. Au seed
    # 11: 220 + 313 at 0.05 % ([334], not scored) was named [221] by 220 + 024 at 2.65 %; the run stopped 59 mrad
    # from a scored axis
    e0 = min(c[2] for c in cands)
    best = min((c for c in cands if c[2] <= e0 + match_slack), key=lambda c: (c[1], c[2]))
    return best[0], best[1]


def orientations_from_basis(L, basis_rad, lam_nm, zone=None, max_mrad=15.0):
    """Crystal orientations (beam frame) that put the locked 2-D lattice on the beam: triads of the basis vectors
    and their sum and difference (Ewald s = 0, exact at the axis), with the 180 deg partners. zone: keep only those
    that put this axis (zone_from_basis) within max_mrad of the beam (a pair of reflections also matches
    sub-lattices of other zones)."""
    b = np.asarray(basis_rad, float) * 1e3                                  # mrad
    sp = [(b[0][0], b[0][1], 4.0), (b[1][0], b[1][1], 3.0), (*(b[0] + b[1]), 2.0), (*(b[0] - b[1]), 1.0)]
    Rs = start_orientations(sp, lam_nm, L, n_strong=4, tol_len=0.04, tol_ang=3.0)
    if zone is None:
        return Rs
    ud = np.asarray(zone, float) @ L.A
    ud = ud / np.linalg.norm(ud)
    return [R for R in Rs if abs((R @ ud)[2]) > math.cos(max_mrad * 1e-3)]


# ------------------------------------------------------------------ (consolidation) epitaxial core under a shell
# FeOx core-shell on the twin: the FeO (rock salt) shell and the Fe2O3 (hematite) core share one orientation matrix
# (specimen.py, epitaxial=True: the two Cartesian frames are the same, a along x, c along z). The shell gives the
# strong pattern and josh's loop locks its zone axes, but the score counts the core's. A locked shell zone fixes the
# shell orientation up to the 24 rotations of the cube; each is a different core orientation (12 after the core's own
# symmetry). Their costs against the pattern (shell + core reflections, index.CompositeLattice) differ only by the
# core's weak reflections: the best one names the core's axes.
CORE_SHELL = {"FeOx_core_shell": dict(core="Fe2O3", shell="FeO", both="FeOx")}


def _cubic_rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for i, p in enumerate(perm):
                M[i, p] = signs[i]
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def _trigonal_rotations():
    """Proper rotations of -3m with c along z and a 2-fold axis along a (x): hematite (R-3c)."""
    out = []
    for k in range(3):
        c, s = math.cos(2 * math.pi * k / 3), math.sin(2 * math.pi * k / 3)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        out += [Rz, Rz @ np.diag([1.0, -1.0, -1.0])]
    return out


def core_for(sample):
    return CORE_SHELL.get(sample or "")


def core_variants(R_shell, shell_zone, Lsh, Lco):
    """Distinct core orientations (beam frame) for one shell orientation R_shell (known up to the cube's
    rotations): R g for the 24 cube rotations g, one of each set the core's own rotations make equal. With each,
    the angle (mrad) from the beam to the nearest core axis, exact from the indexed shell zone (the beam is along
    it): g^T u against the core's axes. Returns [(V, mis_mrad, uvw)]."""
    C, H = _cubic_rotations(), _trigonal_rotations()
    u = np.asarray(shell_zone, float) @ Lsh.A
    u = u / np.linalg.norm(u)
    out, gs = [], []
    for g in C:
        if any(min(np.abs(g0.T @ g - h).max() for h in H) < 1e-6 for g0 in gs):
            continue
        gs.append(g)
        cosang = np.abs(Lco.Ud @ (g.T @ u))
        k = int(np.argmax(cosang))
        out.append((R_shell @ g, float(np.arccos(min(1.0, cosang[k])) * 1e3), Lco.uvw[k].tolist()))
    return out


def variant_costs(Lboth, lam_nm, view, Rs, t_nm):
    """Cost of each orientation in Rs against one pattern view (pattern_item terms, no refinement; the thickness
    the better of t and t/2)."""
    it = pattern_item(view["samp"], view["rmax"], view.get("sth"))
    sig = view.get("sigma", 0.6)
    out = []
    for R in Rs:
        out.append(min(float(np.sum(_resid_item(Lboth, lam_nm, R, t, 0.01, it, sig, 1 / 30.0) ** 2))
                       for t in (0.5 * t_nm, t_nm)))
    return out


def cube_axes(Lsh):
    """The shell lattice with only its cube axes <100> as zone axes: each is a core axis whatever the variant
    (x, y, z of the shared frame: hematite [100], [120], [001]), so a target there needs no variant choice."""
    import copy
    L = copy.copy(Lsh)
    L.uvw = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)])
    Ud = L.uvw @ Lsh.A
    L.Ud = Ud / np.linalg.norm(Ud, axis=1)[:, None]
    return L
