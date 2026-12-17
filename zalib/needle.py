"""Needles and rods (ZnO needles 25 nm x 900 nm): find one, centre its midpoint, and the zone-axis search that suits
a crystal lying on its long axis.

A needle is a straight dark line many times longer than wide. The compact-particle search finds nothing on such a
specimen; this module is its fallback.
  find_needles / pick_needle   straight dark lines in a 23 kx frame (2.8 um field: a whole needle fits)
  centre_needle                the needle's midpoint to the centre of the field with the stage; its direction in
                               specimen coordinates
  across                       the nano-beam onto the needle: the diffraction signal across it
  row_search                   the needle's long axis (c for ZnO) lies in the film, so the beam is perpendicular to
                               it whatever the rotation about that axis: zone axes follow one another every 10-20
                               degrees along that rotation. The crystal is rotated about the needle axis in steps
                               and left where the pattern is richest; NanoBeam.zone_axis takes it from there.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from scipy import ndimage as ndi

from . import diffraction as D
from . import stages as S
from .imaging import flatten
from .scope import Scope

NEEDLE_MAG = 23000


def find_needles(a: np.ndarray, px_nm: float, k_sigma=3.0, smooth_nm=8.0) -> list[dict]:
    """Dark elongated objects of a frame: for each the two ends and the midpoint (row, col), the unit vector along
    it, length, mean width, the rms deviation of its centre line from a straight line (nm), whether it touches the
    frame edge, and its darkness in noise units."""
    n = a.shape[0]
    f = flatten(a, sigma_frac=max(1 / 12, 200.0 / px_nm / n))
    s = -ndi.gaussian_filter(f, sigma=max(1.0, smooth_nm / px_nm))
    med = np.median(s)
    mad = 1.4826 * np.median(np.abs(s - med)) + 1e-12
    mask = ndi.binary_closing(s > med + k_sigma * mad, iterations=2)
    lab, _ = ndi.label(mask, structure=np.ones((3, 3)))
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        rr, cc = np.nonzero(lab[sl] == k)
        if len(rr) < 30:
            continue
        rr, cc = rr + sl[0].start, cc + sl[1].start
        P = np.stack([rr, cc], 1).astype(float)
        c0 = P.mean(0)
        _, evec = np.linalg.eigh(np.cov((P - c0).T))
        u = evec[:, 1]
        t, v = (P - c0) @ u, (P - c0) @ evec[:, 0]
        L = float(t.max() - t.min())
        if L < 20:
            continue
        idx = np.digitize(t, np.linspace(t.min(), t.max(), max(4, int(L / 12))))
        mid = np.array([v[idx == i].mean() for i in np.unique(idx)])
        e1, e2 = c0 + t.min() * u, c0 + t.max() * u
        edge = min(e1.min(), e2.min(), (n - 1 - e1).min(), (n - 1 - e2).min()) < 4
        out.append(dict(mid=0.5 * (e1 + e2), e1=e1, e2=e2, u=u, L_nm=L * px_nm, W_nm=len(rr) / L * px_nm,
                        dev_nm=float(np.sqrt(np.mean(mid ** 2))) * px_nm, edge=bool(edge),
                        contrast=float((s[rr, cc].mean() - med) / mad)))
    return out


def is_needle(o: dict, min_len_nm=300.0, w_nm=(8.0, 80.0), min_contrast=6.0) -> bool:
    return (o["L_nm"] >= min_len_nm and w_nm[0] <= o["W_nm"] <= w_nm[1] and o["L_nm"] >= 8 * o["W_nm"]
            and o["dev_nm"] < 0.5 * o["W_nm"] and o["contrast"] >= min_contrast)


def _same(o: dict, t: dict) -> bool:
    """o is probably needle t seen again (same direction and length)."""
    return abs(math.log(o["L_nm"] / t["L_nm"])) < 0.1 and abs(float(o["u"] @ t["u"])) > 0.995


def pick_needle(needles: list[dict], n: int, like: dict | None = None, avoid=()) -> dict | None:
    """The whole needle (both ends in the frame) nearest the centre; with like, only one of about the same length
    and direction (the needle already chosen, seen again); without, none of the needles in avoid (tried before)."""
    c = [o for o in needles if is_needle(o) and not o["edge"]]
    if like is None and avoid:
        c = [o for o in c if not any(_same(o, t) for t in avoid)]
    if like is not None:
        c = [o for o in c if abs(math.log(o["L_nm"] / like["L_nm"])) < 0.2 and abs(float(o["u"] @ like["u"])) > 0.985]
    return min(c, key=lambda o: math.hypot(o["mid"][0] - n / 2, o["mid"][1] - n / 2)) if c else None


def centre_needle(sc: Scope, cal: S.Calib, like: dict | None = None, tol_nm=10.0, max_iter=4, size=1024,
                  exposure=0.5, confirm=False, avoid=()) -> dict | None:
    """Bring a needle's midpoint to the centre of the field with the stage (23 kx; the stage moves 0.5-1.0 of what
    it is asked, so it is looked at again until the midpoint is within tol_nm). Returns the needle with its
    direction in specimen coordinates ('dir', unit vector) and what is left of the offset ('off_nm'), or None."""
    sc.set_mag(NEEDLE_MAG)
    M = cal.get(size)
    df0 = sc.defocus
    sc.defocus = df0 + S.particle_defocus(NEEDLE_MAG)
    best = None
    prev_ok = False
    if like is None:
        sc.needle_ref = None                     # a new needle: the frame of the last one is no reference
    try:
        for it in range(max_iter):
            f = sc.acquire(size, exposure)
            n = f.data.shape[0]
            px_nm = f.px * 1e9
            nd = find_needles(f.data, px_nm)
            o = pick_needle(nd, n, like, avoid)
            if o is not None and like is not None and math.hypot(o["mid"][0] - n / 2, o["mid"][1] - n / 2) * px_nm \
                    > max(400.0, 0.6 * like["L_nm"]):
                # (consolidation) the chosen needle was near the centre; one like it far off is a neighbour (a run
                # centred a parallel needle 1.3 um away after the zone-axis tilts and imaged the wrong one)
                sc.log("needle: a needle like the chosen one, but far off; not taken", look=it,
                       off_nm=round(math.hypot(o["mid"][0] - n / 2, o["mid"][1] - n / 2) * px_nm))
                o = None
            if o is None and like is not None and os.environ.get("ZA_DEBUG_DIR"):     # dev: keep the frame
                np.savez_compressed("%s/needle_lost_%d.npz" % (os.environ["ZA_DEBUG_DIR"], sc.n_frames),
                                    img=f.data.astype(np.float32), px=f.px, ref=getattr(sc, "needle_ref", None),
                                    L=like["L_nm"], u=like["u"])
            piece = False
            if o is None and like is not None:
                # the chosen needle not recognised (after the zone-axis tilts it can look shorter, or broken up by
                # diffraction contrast). (consolidation) First the whole field against the frame kept when the
                # needle was centred (holes and other needles move with it): move by how far the picture moved
                ref = getattr(sc, "needle_ref", None)
                if ref is not None and ref.shape == f.data.shape and it < max_iter - 1:
                    from .imaging import shift as _shift
                    dd, q = _shift(ref, f.data)
                    if q >= 6:
                        # where the needle is now: where it was in the reference frame, moved with the picture
                        rm = getattr(sc, "needle_ref_mid", (n / 2, n / 2))
                        tgt = (rm[0] + dd[0], rm[1] + dd[1])
                        if math.hypot(tgt[0] - n / 2, tgt[1] - n / 2) * px_nm <= tol_nm:
                            sc.log("needle: not recognised; by the picture shift it is centred", look=it,
                                   q=round(float(q), 1))
                            return best
                        sc.log("needle: not recognised; moved by the picture shift", look=it,
                               shift_nm=np.round(np.array(dd) * px_nm, 1),
                               to_nm=np.round((np.array(tgt) - n / 2) * px_nm, 1), q=round(float(q), 1))
                        S.center_blob(sc, M, _Pt(*tgt), n, f.px)
                        continue
                # else a piece along the same direction close to the centre (< 50 nm: a piece's midpoint is not the
                # needle's, and chasing pieces walked a run off its needle). Otherwise nothing moves (the needle
                # was centred before the tilts)
                c = [x for x in nd if is_needle(x, min_len_nm=120.0, min_contrast=4.0)
                     and abs(float(x["u"] @ like["u"])) > 0.97
                     and math.hypot(x["mid"][0] - n / 2, x["mid"][1] - n / 2) * px_nm < 50.0]
                o = min(c, key=lambda x: math.hypot(x["mid"][0] - n / 2, x["mid"][1] - n / 2)) if c else None
                if o is None:
                    sc.log("needle: the chosen one not recognised; left where it was centred", look=it,
                           objects=len(nd))
                    return best
                piece = True
                sc.log("needle: the chosen one not recognised; a piece along it near the centre", look=it,
                       length_nm=round(o["L_nm"]))
            if o is None and like is None and it == 0:
                # none whole: go to the longest piece first, the next look has all of it
                c = [x for x in nd if is_needle(x, min_len_nm=200.0) and not any(_same(x, t) for t in avoid)]
                o = max(c, key=lambda x: x["L_nm"]) if c else None
                if o is not None:
                    S.center_blob(sc, M, _Pt(*o["mid"]), n, f.px)
                    sc.log("needle: a piece at the frame edge; moved to it", length_nm=round(o["L_nm"]))
                    continue
            if o is None:
                sc.log("needle: none in the field", objects=len(nd), look=it)
                return best
            off = np.array([o["mid"][0] - n / 2, o["mid"][1] - n / 2]) * px_nm
            d = S.picture_to_specimen(M, (float(o["u"][1]), float(o["u"][0])))
            o["dir"] = d / np.linalg.norm(d)
            o["off_nm"] = float(np.hypot(*off))
            sc.log("needle", look=it, length_nm=round(o["L_nm"]), width_nm=round(o["W_nm"], 1), off_nm=np.round(off, 1),
                   dir_xy=np.round(o["dir"], 3))
            if not piece:
                best, like = o, o                # (a piece is not the needle: keep looking for the whole one)
                # (consolidation) the last frame it was recognised in, and where it was there, for re-finding it
                # by the picture shift later (kept on every look: a run whose centring ended 16 nm off had none)
                sc.needle_ref = np.asarray(f.data, dtype=np.float32)
                sc.needle_ref_mid = (float(o["mid"][0]), float(o["mid"][1]))
            if o["off_nm"] <= tol_nm:
                if not confirm or (it > 0 and prev_ok):
                    break
                # (consolidation) the final centring: a second look after a pause (the stage may still be
                # settling from the last move: once a needle ended 50 nm off after a 5 nm look)
                prev_ok = True
                time.sleep(1.5)
                continue
            prev_ok = False
            S.center_blob(sc, M, _Pt(*o["mid"]), n, f.px)
    finally:
        sc.defocus = df0
    return best


class _Pt:
    def __init__(self, row, col):
        self.row, self.col = float(row), float(col)


# ------------------------------------------------------------------------------------------------ diffraction
def _signal(nb) -> tuple[float, int]:
    """Summed spot intensity of a pattern relative to the undepleted beam, and the number of spots."""
    xy, I, _, _ = D.find_spots(nb.pattern().data, cb=nb.cb)
    tot = float(nb.cb[3]) if nb.cb is not None and len(nb.cb) > 3 else 1.0
    return (float(I.sum()) / max(tot, 1e-9) if len(I) else 0.0), len(I)


def across(nb, needle: dict, half_nm=40.0, step_nm=8.0) -> bool:
    """Put the nano-beam on the needle: its diffraction signal at positions across the needle (perpendicular to it,
    beam shift = specimen coordinates), the beam goes to the centre of the part above half the maximum."""
    col, sc = nb.col, nb.sc
    perp = np.array([-needle["dir"][1], needle["dir"][0]])
    c0 = col.bs()
    ks = np.arange(-half_nm, half_nm + 0.1, step_nm)
    sig = []
    for k in ks:
        col.set_bs(c0 + k * 1e-9 * perp)
        sig.append(_signal(nb)[0])
    sig = np.array(sig)
    if sig.max() <= 0:
        col.set_bs(c0)
        sc.log("needle: no diffraction signal across it")
        return False
    on = sig >= 0.5 * sig.max()
    k0 = float((ks[on] * sig[on]).sum() / sig[on].sum())
    col.set_bs(c0 + k0 * 1e-9 * perp)
    nb.delta_bs = nb.delta_bs + k0 * 1e-9 * perp
    sc.log("needle: beam across it", offset_nm=round(k0, 1), signal=np.round(sig / sig.max(), 2))
    return True


def row_search(nb, needle: dict, span_deg=10.0, step_deg=2.0):
    """Rotate the crystal about the needle axis, in steps over +-span, and leave it where the pattern is richest
    (reflections off the row along the needle axis: a zone axis is near). The row direction in the pattern is the
    needle's direction in specimen coordinates (pattern x, y = specimen x, y on this column). Returns the angle
    chosen (deg) or None when no pattern shows anything."""
    sc = nb.sc
    g = np.asarray(needle["dir"], float)
    nrm = np.array([-g[1], g[0]])
    A = D.stage_to_c(np.eye(2)).T
    p = sc.pos
    a0, b0 = p.a, p.b
    rows = []
    for th in np.arange(-span_deg, span_deg + 0.01, step_deg):
        dab = np.linalg.solve(A, math.radians(th) * nrm)
        sc.tilt_to(a=a0 + float(dab[0]), b=b0 + float(dab[1]))
        xy, I, _, _ = D.find_spots(nb.pattern().data, cb=nb.cb)
        if len(xy):
            perp = np.abs(xy @ nrm)                                  # px from the row through the transmitted beam
            off = perp > 0.25 * float(np.median(np.hypot(*xy.T)) if len(xy) else 1.0)
            tot = float(nb.cb[3]) if nb.cb is not None and len(nb.cb) > 3 else 1.0
            rows.append((float(th), int(off.sum()), float(I[off].sum()) / tot, len(xy)))
        else:
            rows.append((float(th), 0, 0.0, 0))
    best = max(rows, key=lambda r: (r[2], r[1], r[3]))
    sc.log("needle: rotation about its axis", angle_deg=[r[0] for r in rows], off_row_spots=[r[1] for r in rows],
           off_row_signal=[round(r[2], 4) for r in rows], best_deg=best[0])
    if best[3] == 0:
        sc.tilt_to(a=a0, b=b0)
        return None
    dab = np.linalg.solve(A, math.radians(best[0]) * nrm)
    sc.tilt_to(a=a0 + float(dab[0]), b=b0 + float(dab[1]))
    return best[0]


def needle_height(sc: Scope, cal: S.Calib, needle: dict, d_deg=5.0, size=1024, exposure=0.5, z_max=400e-9,
                  apply=True):
    """Eucentric height on the centred needle (the fine height of stages.fine_height, for a needle). Frames at
    alpha - d, + d, - d, + d at 23 kx, where the whole needle is seen. A straight line has a sharp position only
    across itself (a twentieth of a pixel), so the walk is read across the needle and divided by the cosine between
    that direction and the walk's (the direction a height error moves the picture). Two drift-compensated estimates
    must agree. Returns the height found (m) or None."""
    import time
    sc.set_mag(NEEDLE_MAG)
    M = cal.get(size)
    nrm = np.array([-needle["u"][1], needle["u"][0]])        # across the needle, picture (row, col)
    # alpha walks the picture along the stage y direction, beta along x (same sign and size, measured on the twin:
    # 56 and 60 nm for +-5 deg at 300 nm). (consolidation) the tilt whose walk is more across the needle: a needle
    # along the alpha walk was skipped and imaged 33 nm out of focus
    ka = float(M[:, 1] / np.linalg.norm(M[:, 1]) @ nrm)
    kb = float(M[:, 0] / np.linalg.norm(M[:, 0]) @ nrm)
    ax, k = ("a", ka) if abs(ka) >= abs(kb) else ("b", kb)
    if abs(k) < 0.25:
        sc.log("needle height: the needle lies along the walk; skipped", cos=round(k, 2))
        return None
    df0 = sc.defocus
    sc.defocus = df0 + S.particle_defocus(NEEDLE_MAG)
    a0 = getattr(sc.pos, ax)
    d = math.radians(d_deg)
    pts = []
    try:
        for a in (a0 - d, a0 + d, a0 - d, a0 + d):
            sc.tilt_to(**{ax: a})
            f = sc.acquire(size, exposure)
            n = f.data.shape[0]
            o = pick_needle(find_needles(f.data, f.px * 1e9), n, needle)
            if o is None:
                pts = None
                break
            pts.append((float((o["mid"] - n / 2) @ nrm) * f.px, time.time()))
    finally:
        sc.tilt_to(**{ax: a0})
        sc.defocus = df0
    if not pts:
        sc.log("needle height: needle not seen at every tilt")
        return None
    (p1, t1), (p2, t2), (p3, t3), (p4, t4) = pts
    span = math.sin(a0 + d) - math.sin(a0 - d)
    w_a = (p2 - p1) - (p3 - p1) / max(t3 - t1, 1e-3) * (t2 - t1)
    w_b = -((p3 - p2) - (p4 - p2) / max(t4 - t2, 1e-3) * (t3 - t2))
    za_, zb_ = S.WALK_SIGN * w_a / k / span, S.WALK_SIGN * w_b / k / span
    z = 0.5 * (za_ + zb_)
    ok = abs(za_ - zb_) < max(8e-9, 0.4 * abs(z)) and abs(z) < z_max
    sc.log("needle height", z_nm=round(z * 1e9, 1), estimates_nm=(round(za_ * 1e9, 1), round(zb_ * 1e9, 1)),
           cos=round(k, 2), tilt=ax, applied=ok)
    if not ok:
        return None
    if apply:
        sc.move_z(sc.pos.z - z)
    return z
