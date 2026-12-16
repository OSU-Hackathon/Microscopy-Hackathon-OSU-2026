"""Nano-beam diffraction analysis: the crystal's tilt from its nearest zone axis, from one pattern, for any crystal.

Coordinates: theta = (x, y) scattering angle in rad, x along camera columns, y up (= minus rows), measured from the
transmitted (central) beam.

Physics (two-beam / kinematic, as the twin renders it, multiscale/engine.py + beams.py). The zero-order spots of the
zone form a 2-D lattice; on the twin its origin sits at tau (the beam tilt off the objective axis) from the central
beam: theta_g = lambda g + tau. A reflection's excitation error is s = -(g_z + tau . g + lambda g^2 / 2) with g_z =
-c . g for a zone axis tilted by c (rad) from the optic axis. With phi = lambda g (angle from the lattice origin):

    s * lambda = -((tau - c) . phi + |phi|^2 / 2),

so the excited spots lie on the Laue circle through the lattice origin centred at -(tau - c). Fitting t = tau - c to
the intensities at all lattice nodes in view (excited or not) and reading tau from the lattice origin gives the crystal
tilt c = tau - t, the quantity the stage must null. No indexing or structure is needed.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi


@dataclass
class Pattern:
    data: np.ndarray
    rad_per_px: float
    lam: float                               # electron wavelength (m)


@dataclass
class Orientation:
    ok: bool
    c: np.ndarray | None = None              # crystal (zone axis) tilt from the optic axis, rad, (x, y-up) pattern frame
    tau: np.ndarray | None = None            # beam tilt (lattice origin from the central beam), rad
    t: np.ndarray | None = None              # Laue-circle parameter tau - c, rad
    score: float = 0.0                       # model / data correlation of the Laue fit
    n_spots: int = 0
    basis: np.ndarray | None = None          # lattice basis (2 x 2, rows), rad
    thickness_nm: float | None = None
    why: str = ""
    extra: dict = field(default_factory=dict)


def central_beam(p: np.ndarray, near=None) -> tuple[float, float, float]:
    """(row, col, radius px) of the transmitted beam: the brightest smooth blob, its half-maximum disc.
    near = (row, col, radius[, total]): where the transmitted beam is known to be (from a pattern beside the
    particle). Near a zone axis a thick crystal's reflections are brighter than its transmitted beam, so the
    brightest disc is then a reflection: with near, the beam is looked for only within 1.5 radii of that place, with
    the known radius, and when it is extinguished there the known place is returned."""
    s = ndi.gaussian_filter(p, 3)
    if near is not None:
        ra, ca, rr0 = int(round(near[0])), int(round(near[1])), float(near[2])
        w = int(max(12, 1.5 * rr0))
        r_lo, c_lo = max(0, ra - w), max(0, ca - w)
        sub = s[r_lo:ra + w + 1, c_lo:ca + w + 1]
        edge = np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]])
        if sub.size == 0 or sub.max() < 3.0 * max(float(np.median(edge)), 1e-9):
            return float(near[0]), float(near[1]), rr0
        r0, c0 = np.unravel_index(np.argmax(sub), sub.shape)
        r0, c0 = r0 + r_lo, c0 + c_lo
    else:
        r0, c0 = np.unravel_index(np.argmax(s), s.shape)
    win = 60
    sl = (slice(max(0, r0 - win), r0 + win), slice(max(0, c0 - win), c0 + win))
    sub = s[sl]
    mk = sub > 0.5 * sub.max()
    lab, _ = ndi.label(mk)
    mk = lab == lab[r0 - sl[0].start, c0 - sl[1].start]
    rr, cc = np.nonzero(mk)
    w = sub[mk]
    row = sl[0].start + float((rr * w).sum() / w.sum())
    col = sl[1].start + float((cc * w).sum() / w.sum())
    if near is not None:
        if math.hypot(row - near[0], col - near[1]) > 1.5 * float(near[2]):
            return float(near[0]), float(near[1]), float(near[2])
        return row, col, float(near[2])
    return row, col, max(2.0, math.sqrt(mk.sum() / math.pi))


def _background(p, row0, col0):
    """Radial median around the central beam (diffuse halo of film and particle)."""
    yy, xx = np.indices(p.shape)
    rb = np.hypot(yy - row0, xx - col0).astype(int)
    med = np.asarray(ndi.median(p, labels=rb, index=np.arange(rb.max() + 1)))
    return med[rb], rb


def beam_total(p: np.ndarray, row0, col0, r0) -> float:
    """Integrated counts of the disc at (row0, col0) above its surroundings."""
    hc = int(3 * r0)
    ra, ca = int(round(row0)), int(round(col0))
    win = p[max(0, ra - hc):ra + hc + 1, max(0, ca - hc):ca + hc + 1]
    edge = np.concatenate([win[0], win[-1], win[:, 0], win[:, -1]])
    return float((win - np.median(edge)).sum())


def find_spots(p: np.ndarray, k_sigma=6.0, rel_min=2e-4, min_cb=2.5e-4, cb=None):
    """Bragg spots: (xy (n, 2) px (x, y-up) from the central beam, integrated intensities (n,), central beam
    (row, col, r), background-subtracted pattern). cb: the transmitted beam known from a pattern beside the particle,
    (row, col, radius, total counts); see central_beam."""
    p = p.astype(np.float64)
    row0, col0, r0 = central_beam(p, near=cb)
    bg, rb = _background(p, row0, col0)
    d = p - bg
    sm = ndi.gaussian_filter(d, max(1.0, 0.4 * r0))
    out = rb > 2.2 * r0
    noise = 1.4826 * np.median(np.abs(sm[out] - np.median(sm[out]))) + 1e-9
    win = int(2 * r0) | 1
    pk = (sm == ndi.maximum_filter(sm, win)) & out & (sm > k_sigma * noise)
    pts = np.argwhere(pk)
    h = int(math.ceil(1.2 * r0))
    I = np.array([np.clip(d[max(0, r - h):r + h + 1, max(0, c - h):c + h + 1], 0, None).sum() for r, c in pts])
    if len(I):
        # real spots against noise peaks: a spot must hold at least min_cb of the central beam (measured: real spots
        # >= 5e-4, noise peaks ~6e-5 at the exposure used) and stand four times above the noise-peak level, which
        # is the median of all peaks when there are many (most of them are then noise)
        # (the undepleted beam when it is known: a thick crystal near its zone axis empties the transmitted beam)
        total = float(cb[3]) if cb is not None and len(cb) > 3 else beam_total(p, row0, col0, r0)
        floor = min_cb * max(total, 0.0)
        if len(I) >= 15:
            floor = max(floor, 4.0 * float(np.median(I)))
        keep = (I > rel_min * max(I.max(), 1)) & (I > floor)
    else:
        keep = np.zeros(0, bool)
    pts, I = pts[keep], I[keep]
    xy = np.stack([pts[:, 1] - col0, -(pts[:, 0] - row0)], 1).astype(float) if len(pts) else np.zeros((0, 2))
    return xy, I, (row0, col0, r0), d


def _reduce(u, v):
    """Lagrange-Gauss reduction of a 2-D basis."""
    for _ in range(20):
        if u @ u > v @ v:
            u, v = v, u
        m = round(float(u @ v) / float(u @ u))
        if m == 0:
            break
        v = v - m * u
    return u, v


def fit_lattice(xy: np.ndarray, I: np.ndarray, min_len: float, tol: float):
    """2-D lattice (basis u, v and origin o, px) through the spots: the basis from the difference vectors between
    the stronger spots, refined by least squares on all spots that index. Returns (B (2x2 rows u, v), o, n_indexed)
    or None."""
    if len(xy) < 3:
        return None
    order = np.argsort(-I)[:25]
    P = xy[order]
    D = (P[:, None, :] - P[None, :, :]).reshape(-1, 2)
    D = D[np.hypot(*D.T) > min_len]
    D = np.where((D[:, :1] < 0) | ((D[:, :1] == 0) & (D[:, 1:] < 0)), -D, D)     # one half plane
    if len(D) < 2:
        return None
    cnt = np.array([(np.hypot(*(D - d).T) < tol).sum() for d in D])
    cand = D[np.lexsort((np.hypot(*D.T), -cnt))]
    best = None
    w = np.sqrt(I)
    for i in range(min(len(cand), 30)):
        for j in range(i + 1, min(len(cand), 30)):
            u, v = cand[i], cand[j]
            if abs(u[0] * v[1] - u[1] * v[0]) < 0.3 * np.hypot(*u) * np.hypot(*v):   # nearly parallel
                continue
            u, v = _reduce(u.copy(), v.copy())
            B = np.array([u, v])
            if abs(np.linalg.det(B)) < min_len ** 2:
                continue
            f = xy @ np.linalg.inv(B)
            ang = 2 * math.pi * f
            fo = np.array([math.atan2((w * np.sin(ang[:, k])).sum(), (w * np.cos(ang[:, k])).sum())
                           for k in (0, 1)]) / (2 * math.pi)
            res = (f - fo) - np.round(f - fo)
            err = np.hypot(*(res @ B).T)
            n = int((err < tol).sum())
            sc = (n, -float(abs(np.linalg.det(B))))
            if best is None or sc > best[0]:
                best = (sc, B, fo)
    if best is None:
        return None
    _, B, fo = best
    f = xy @ np.linalg.inv(B)
    hk = np.round(f - fo)
    err = np.hypot(*((f - fo - hk) @ B).T)
    ok = err < tol
    if ok.sum() >= 3 and np.linalg.matrix_rank(np.column_stack([hk[ok], np.ones(ok.sum())])) == 3:
        A = np.column_stack([hk[ok], np.ones(ok.sum())])
        sol, *_ = np.linalg.lstsq(A, xy[ok], rcond=None)
        B, o = sol[:2], sol[2]
    else:
        o = fo @ B
    o = o - np.round(o @ np.linalg.inv(B)) @ B      # the lattice origin nearest the central beam
    return B, o, int(ok.sum())


# Only reflections whose opposite (-g) is also on the camera take part in the fit. The pattern sits 7-19 mrad off the
# camera centre, so the reflections in view are not symmetric about the beam, and whatever the rocking-curve model
# gets wrong then pulls the fitted axis to one side; with Friedel pairs it cancels.
FRIEDEL = os.environ.get("ZA_FRIEDEL", "1") == "1"


def node_intensities(d, B, o, row0, col0, r0, max_r_px, friedel=None, min_pairs=10):
    """Integrated intensity at every lattice node within max_r_px of the central beam (origin excluded):
    (phi_px (n, 2) from the lattice origin, I (n,)). friedel (default FRIEDEL): only nodes whose opposite node is
    in view too, when at least min_pairs nodes are left (with the beam far off the camera centre few are: then all
    nodes in view are used, as before)."""
    friedel = FRIEDEL if friedel is None else friedel
    n = int(max_r_px / min(np.hypot(*B[0]), np.hypot(*B[1]))) + 2
    h = int(math.ceil(1.2 * r0))

    def in_view(phi):
        x, y = phi + o
        if math.hypot(x, y) > max_r_px:
            return False
        r, c = int(round(row0 - y)), int(round(col0 + x))
        return not (r - h < 0 or c - h < 0 or r + h >= d.shape[0] or c + h >= d.shape[1])

    phis, Is, pair = [], [], []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if i == 0 and j == 0:
                continue
            phi = i * B[0] + j * B[1]
            if not in_view(phi):
                continue
            x, y = phi + o
            r, c = int(round(row0 - y)), int(round(col0 + x))
            phis.append(phi)
            Is.append(float(np.clip(d[r - h:r + h + 1, c - h:c + h + 1], 0, None).sum()))
            pair.append(in_view(-phi))
    phis, Is, pair = np.array(phis, float).reshape(-1, 2), np.array(Is, float), np.array(pair, bool)
    if friedel and pair.sum() >= min_pairs:
        phis, Is = phis[pair], Is[pair]
    return phis, Is


def laue_model(phi, t, lam, T):
    s = -(phi @ t + 0.5 * (phi * phi).sum(1)) / lam
    return np.sinc(T * s) ** 2                         # np.sinc(x) = sin(pi x) / (pi x)


def fit_laue(phi, I, lam, t_max=0.12, thickness_nm=(5, 10, 20, 40)):
    """t (rad) and thickness (m) that best correlate the Laue-circle model with the node intensities (both
    square-rooted, so that structure-factor differences matter less). Grid search, then local refinement."""
    y = np.sqrt(np.clip(I, 0, None))
    y = (y - y.mean()) / (y.std() + 1e-12)
    pm = float(np.hypot(*phi.T).max())

    def score(t, T):
        m = np.sqrt(laue_model(phi, t, lam, T))
        sd = m.std()
        return -1.0 if sd < 1e-9 else float(((m - m.mean()) / sd * y).mean())

    best = None
    for Tn in thickness_nm:
        T = Tn * 1e-9
        step = min(2e-3, 0.4 * lam / (T * pm))          # a fraction of the excitation width at the largest phi
        g = np.arange(-t_max, t_max + step / 2, step)
        TX, TY = np.meshgrid(g, g)
        tt = np.stack([TX.ravel(), TY.ravel()], 1)
        sc = np.empty(len(tt))
        for k0 in range(0, len(tt), 20000):
            blk = tt[k0:k0 + 20000]
            S = -(phi @ blk.T + 0.5 * (phi * phi).sum(1)[:, None]) / lam
            M = np.abs(np.sinc(T * S))
            M = M - M.mean(0)
            sd = M.std(0)
            sc[k0:k0 + 20000] = (M * y[:, None]).mean(0) / np.where(sd < 1e-9, np.inf, sd)
        k = int(np.argmax(sc))
        if best is None or sc[k] > best[0]:
            best = (float(sc[k]), tt[k].copy(), T, step)
    sc0, t, T, step = best
    for _ in range(60):
        moved = False
        for dvec in ((step, 0), (-step, 0), (0, step), (0, -step)):
            s1 = score(t + np.array(dvec), T)
            if s1 > sc0:
                sc0, t, moved = s1, t + np.array(dvec), True
        for f in (0.85, 1.18):
            s1 = score(t, T * f)
            if s1 > sc0:
                sc0, T, moved = s1, T * f, True
        if not moved:
            step /= 2
            if step < 5e-5:
                break
    return t, sc0, T


def orientation(p: Pattern, min_score=0.5) -> Orientation:
    """Crystal tilt c from its zone axis in one nano-beam pattern (see module docstring)."""
    xy, I, (row0, col0, r0), d = find_spots(p.data)
    if len(xy) < 3:
        return Orientation(False, n_spots=len(xy), why="%d spots" % len(xy))
    lat = fit_lattice(xy, I, min_len=2.5 * r0, tol=max(3.0, 0.5 * r0))
    if lat is None:
        return Orientation(False, n_spots=len(xy), why="no lattice")
    B, o, n_idx = lat
    if n_idx < 3:
        return Orientation(False, n_spots=len(xy), why="lattice indexes %d spots" % n_idx)
    max_r = 0.5 * min(p.data.shape) - 1.5 * r0
    phi_px, In = node_intensities(d, B, o, row0, col0, r0, max_r)
    if len(In) < 6:
        return Orientation(False, n_spots=len(xy), why="%d nodes in view" % len(In))
    rpp = p.rad_per_px
    t, sc, T = fit_laue(phi_px * rpp, In, p.lam)
    tau = o * rpp
    return Orientation(bool(sc >= min_score), c=tau - t, tau=tau, t=t, score=sc, n_spots=n_idx, basis=B * rpp,
                       thickness_nm=T * 1e9, why="" if sc >= min_score else "weak fit %.2f" % sc,
                       extra={"nodes": len(In), "centre_px": (row0, col0, r0)})


# ---------------------------------------------------------------------------------------------- several patterns
T_MIN, T_MAX = 4e-9, 80e-9                  # crystal thickness range of the Laue fit (m)

@dataclass
class Nodes:
    """Lattice-node intensities of one pattern, for joint fits."""
    phi: np.ndarray                          # (n, 2) rad from the lattice origin
    I: np.ndarray
    tau: np.ndarray                          # rad
    lam: float
    n_spots: int                             # spots indexed on the lattice
    basis: np.ndarray | None = None          # lattice basis (2 x 2, rows), rad
    n_extra: int = 0                         # significant spots that are not on the lattice (another crystal)
    extra_frac: float = 0.0                  # their intensity relative to the indexed spots
    n_found: int = 0                         # all spots found


def lock_lattice(xy, I, B, tol, o_guess=None):
    """Index spots on a known lattice basis B (px, 2 x 2 rows): (B, origin, n indexed). With three or more indexed
    spots the basis and origin are refined (the basis by at most a few percent: the projection changes a little with
    tilt); with fewer the basis is kept, and the origin is o_guess when given."""
    B = np.asarray(B, float)
    if len(xy) == 0:
        return B, (np.zeros(2) if o_guess is None else np.asarray(o_guess, float)), 0
    f = xy @ np.linalg.inv(B)
    w = np.sqrt(np.clip(I, 0, None)) + 1e-9
    ang = 2 * math.pi * f
    fo = np.array([math.atan2((w * np.sin(ang[:, k])).sum(), (w * np.cos(ang[:, k])).sum()) for k in (0, 1)]) / (2 * math.pi)
    hk = np.round(f - fo)
    err = np.hypot(*((f - fo - hk) @ B).T)
    ok = err < tol
    o = fo @ B
    if ok.sum() >= 3 and np.linalg.matrix_rank(np.column_stack([hk[ok], np.ones(ok.sum())])) == 3:
        sol, *_ = np.linalg.lstsq(np.column_stack([hk[ok], np.ones(ok.sum())]), xy[ok], rcond=None)
        if np.abs(sol[:2] - B).max() < 0.04 * np.abs(B).max():
            B, o = sol[:2], sol[2]
    elif ok.sum() < 3 and o_guess is not None:
        o = np.asarray(o_guess, float)
    o = o - np.round(o @ np.linalg.inv(B)) @ B
    return B, o, int(ok.sum())


def pattern_nodes(p: Pattern, ref=None, o_guess=None, cb=None) -> Nodes | None:
    """Lattice nodes of a pattern. ref: a known lattice basis (rad) to follow (one crystal across many patterns,
    also where it shows fewer than three spots); o_guess: its origin (tau, rad) for patterns with too few spots;
    cb: the transmitted beam known from a pattern beside the particle (see central_beam)."""
    xy, I, (row0, col0, r0), d = find_spots(p.data, cb=cb)
    tol = max(3.0, 0.5 * r0)
    rpp = p.rad_per_px
    if ref is None:
        if len(xy) < 3:
            return None
        lat = fit_lattice(xy, I, min_len=2.5 * r0, tol=tol)
        if lat is None or lat[2] < 3:
            return None
        B, o, n_idx = lat
    else:
        B, o, n_idx = lock_lattice(xy, I, np.asarray(ref) / rpp, tol, None if o_guess is None else np.asarray(o_guess) / rpp)
    n_extra, extra_frac = 0, 0.0
    if len(xy):
        f = (xy - o) @ np.linalg.inv(B)
        on = np.hypot(*((f - np.round(f)) @ B).T) < tol
        if on.any():
            strong = (~on) & (I > 0.03 * I[on].max())
            n_extra = int(strong.sum())
            extra_frac = float(I[strong].sum() / max(I[on].sum(), 1e-9))
    phi_px, In = node_intensities(d, B, o, row0, col0, r0, 0.5 * min(p.data.shape) - 1.5 * r0)
    if len(In) < 6:
        return None
    return Nodes(phi_px * rpp, In, o * rpp, p.lam, n_idx, basis=B * rpp, n_extra=n_extra, extra_frac=extra_frac,
                 n_found=len(xy))


def stage_to_c(d_ab_rad, theta=0.0, hand=1):
    """Change of the crystal tilt c (pattern frame, rad) for stage tilt changes (dalpha, dbeta) (rad), (k, 2):
    alpha about x moves c along -y, beta about y moves c along +x (twin geometry), then the pattern rotation theta
    and handedness."""
    d = np.atleast_2d(d_ab_rad)
    v = np.stack([d[:, 1], -d[:, 0] * hand], 1)
    cs, sn = math.cos(theta), math.sin(theta)
    return v @ np.array([[cs, sn], [-sn, cs]])


XI_MIN, XI_MAX = 25e-9, 400e-9              # extinction-distance range of the two-beam fit (m)


def fit_joint(nodes: list[Nodes], d_ab: np.ndarray, c_max=0.15, thickness_nm=(5, 10, 20, 40), theta=0.0, hand=1,
              grid=None, model="sinc"):
    """Crystal tilt c0 (rad) at the stage tilt of the first pattern, from patterns taken at stage offsets d_ab
    (k, 2, rad) from it: maximise the mean Laue-model correlation over all patterns with c_k = c0 + stage_to_c(d_k).
    The rocking curve of a reflection with excitation error s:
      model "sinc"     |sinc(T s)|: kinematic, one thickness T. Right for thin crystals and, far from the axis, for
                       any (there only the place of the Laue circle counts).
      model "twobeam"  |sin(pi t s_eff)| / (xi s_eff), s_eff^2 = s^2 + 1/xi^2: dynamical two-beam, thickness t and
                       one extinction distance xi for all reflections. A crystal as thick as its extinction distance
                       has a dip, not a peak, at s = 0, which the kinematic curve cannot follow (tilt grid on a
                       40 nm MgO cube, nine patterns: 0.07 mrad against 0.2-0.3 mrad).
    Returns (c0, score, T, per-pattern scores)."""
    dc = stage_to_c(np.asarray(d_ab, float), theta, hand)
    ys = []
    for nd in nodes:
        y = np.sqrt(np.clip(nd.I, 0, None))
        ys.append((y - y.mean()) / (y.std() + 1e-12))
    lam = nodes[0].lam
    pm = max(float(np.hypot(*nd.phi.T).max()) for nd in nodes)

    def curve(S, prm):
        if model == "sinc":
            return np.abs(np.sinc(prm[0] * S))
        t, xi = prm
        se = np.sqrt(S * S + 1.0 / xi ** 2)
        return np.abs(np.sin(math.pi * t * se)) / (xi * se)

    def scores(cc, prm):                        # cc (G, 2) candidate c0 -> (k, G)
        out = []
        for nd, y, d in zip(nodes, ys, dc):
            t = nd.tau[None, :] - (cc + d[None, :])
            S = -(nd.phi @ t.T + 0.5 * (nd.phi * nd.phi).sum(1)[:, None]) / lam
            M = curve(S, prm)
            M = M - M.mean(0)
            sd = M.std(0)
            out.append((M * y[:, None]).mean(0) / np.where(sd < 1e-9, np.inf, sd))
        return np.array(out)

    if model == "sinc":
        prms = [(Tn * 1e-9,) for Tn in thickness_nm]
        bounds = [(T_MIN, T_MAX)]
    else:
        prms = [(t * 1e-9, xi * 1e-9) for t in (8, 14, 20, 28, 40, 55, 75) for xi in (40, 80, 160)]
        bounds = [(T_MIN, T_MAX), (XI_MIN, XI_MAX)]
    best = None
    for prm in prms:
        step = grid or min(2e-3, 0.4 * lam / (prm[0] * pm))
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
                if not bounds[q][0] <= p2[q] <= bounds[q][1]:
                    continue                                # keep it physical (a flat model fits anything)
                s1 = float(scores(c[None], p2).mean())
                if s1 > sc0:
                    sc0, prm, moved = s1, p2, True
        if not moved:
            step /= 2
            if step < 5e-5:
                break
    return c, sc0, prm[0], scores(c[None], prm)[:, 0]


