"""Pipeline stages for challenge 3.11 (see docs/zone_axis_plan.md, section 5). Vendor AutoScript calls only.

Implemented: 0 safe start, 2 eucentric height (walk under alpha tilt at 9.5 and 23 kx, objective defocused for
contrast), 3 particle search (46 kx) and centring (94, 200, 330 kx), 7 HRTEM at Scherzer.
Not yet: 1 beam/condenser alignment, 5 orientation from nano-beam diffraction, 6 tilt to the zone axis.
autofocus() (vendor beam-tilt autofocus) is kept but unused: on the twin it refuses fields with little contrast
(holes of lacey/holey carbon) and was unreliable far from focus.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType, FocusMethod
from autoscript_tem_microscope_client.structures import RunBeamTiltAutoFocusSettings

from .imaging import find_particles, lit_fraction, shift
from .scope import Scope

# Sign of the height from the walk: z_above_axis = WALK_SIGN * (walk along stage y) / sin(d_alpha).
# Measured on the twin (2026-12-15, seed 11): a +1 deg alpha tilt walked the image by about -530 nm along stage y
# for a specimen 28.5 um BELOW the eucentric height (metrics eucentricZ_um = -28.5). The sign is verified at run
# time (the second measurement must be smaller), so a wrong constant costs one iteration, not the run.
WALK_SIGN = +1.0
IMAGING_SPOT = 1


# ---------------------------------------------------------------- 0 safe start
def safe_start(sc: Scope):
    """Imaging mode, screen up, beam stop out, beam spread well above crossover, objective at eucentric focus."""
    m = sc.m
    sc.ensure_imaging()
    try:
        m.optics.beam_stopper.retract()
    except Exception:
        pass
    try:
        m.detectors.screen.retract()
    except Exception:
        pass
    try:                                              # a picture displaced by a previous run's image shift
        from autoscript_tem_microscope_client.structures import Point
        m.optics.deflectors.image_shift = Point(0.0, 0.0)
    except Exception:
        pass
    try:
        # The beam tilt is this run's rotation-centre correction, found from the first crystal's pattern. A value
        # left by a run on another specimen (the harness keeps it, and gives the column a new misalignment) adds to
        # the new error: up to 6 mrad off the objective axis, where the lattice origin of a sparse pattern can be
        # taken a reflection off.
        m.optics.deflectors.beam_tilt = Point(0.0, 0.0)
    except Exception:
        pass
    try:                                              # imaging at spot 1: 3.3 x the current of spot 3. With the
        m.optics.spot_size_index = IMAGING_SPOT       # 70 um C2 aperture (stage 1) spot 3 leaves the search images
    except Exception:                                 # too noisy (hundreds of false blobs at 46 kx)
        pass
    if m.optics.intensity < 0.7:
        m.optics.intensity = 0.75
    sc.defocus = 0.0
    m.optics.unblank()
    sc.log("safe start", intensity=m.optics.intensity, spot=m.optics.spot_size_index)


# ---------------------------------------------------------------- stage -> image calibration
OBJ_DF_LIMIT = 29e-6          # the twin's objective defocus range is about +-30 um (larger values are clipped)


def structure(a: np.ndarray) -> float:
    """Specimen contrast in a frame: std of the flattened, lightly smoothed image (noise is the same for frames of
    equal dose, so this compares settings)."""
    from scipy import ndimage as ndi
    from .imaging import flatten
    return float(ndi.gaussian_filter(flatten(a), 1.5).std())


def default_contrast_df(mag: float) -> float:
    """Objective defocus for contrast: the full range (28 um) up to 23 kx, smaller above (2 um at 330 kx)."""
    return float(np.clip(28e-6 * 23000 / mag, 0.5e-6, 28e-6))


def contrast_defocus(sc: Scope, base=0.0, amount=None) -> float:
    """Set the objective defocus (base +- amount) that shows the most specimen contrast and return it. In focus a
    thin support is nearly invisible; Fresnel contrast appears with defocus, and the height error adds to the
    objective defocus, so one sign can cancel it. amount: default_contrast_df(magnification)."""
    if amount is None:
        amount = default_contrast_df(sc.mag)
    best = (-1.0, base)
    for s in (-1.0, 1.0):
        df = float(np.clip(base + s * amount, -OBJ_DF_LIMIT, OBJ_DF_LIMIT))
        sc.defocus = df
        v = structure(sc.acquire(256, 0.1).data)
        if v > best[0]:
            best = (v, df)
    sc.defocus = best[1]
    return best[1]


def calibrate_stage(sc: Scope, step=150e-9, size=512, exposure=0.5):
    """2x2 matrix M (dimensionless: image metres per stage metre) with image displacement [rows, cols] (in metres at
    the specimen, i.e. pixels x pixel size) = M @ [stage dx, stage dy], at the current magnification, and the weaker
    of the two correlation qualities. Independent of the frame size used later. Two forward moves (+x, then +y), so no
    backlash enters."""
    p = sc.pos
    sc.move_xy(p.x - 1e-9, p.y - 1e-9)       # a real approach of the start from -x/-y (move_xy pre-loads when the
    sc.move_xy(p.x, p.y)                     # target is behind), so backlash cannot shorten the first step
    f0 = sc.acquire(size, exposure)
    sc.move_xy(p.x + step, p.y)
    f1 = sc.acquire(size, exposure)
    sc.move_xy(p.x + step, p.y + step)
    f2 = sc.acquire(size, exposure)
    dx, qx = shift(f0.data, f1.data)
    dy, qy = shift(f1.data, f2.data)
    M = np.column_stack([dx, dy]) * f0.px / step
    sc.move_xy(p.x, p.y)
    sc.log("stage calibration", mag=sc.mag, px_nm=f0.px * 1e9, x_moves_px=dx, y_moves_px=dy, q=(qx, qy),
           scale=float(np.sqrt(abs(np.linalg.det(M)))), obj_df_um=sc.defocus * 1e6)
    return M, min(qx, qy)


def plausible_calibration(M: np.ndarray) -> bool:
    """A stage calibration must look like a rotation times the stage's gain: two columns of similar length
    (0.5-1.2 of the commanded move), nearly perpendicular. A correlation that locked onto the wrong thing fails this
    (seen: a 94 kx matrix with one column a third of the other and 60 deg off, which then lost every particle)."""
    n = np.linalg.norm(M, axis=0)
    if not (0.5 < n[0] < 1.2 and 0.5 < n[1] < 1.2):
        return False
    return abs(float(M[:, 0] @ M[:, 1])) / (n[0] * n[1]) < 0.35


STAGE_GAIN = 0.8              # the stage moves the specimen by about this much of what it is asked (0.5-1.0, varying)


class Calib:
    """Stage calibration: how the picture moves for a stage move, per magnification, measured once per run with
    contrast-giving defocus.

    What is kept from a measurement is its rotation (the stage's gain varies from move to move, 0.5-1.0 of what it
    is asked, differently along x and y; the picture's rotation is stable and changes by only a few degrees between
    46 and 330 kx). get() returns that rotation times a nominal gain, so a centring move is right in direction and
    roughly right in length, and the centring is repeated anyway. A measurement must be plausible (two nearly
    perpendicular columns of similar length); when the one at this magnification is not, the best one from another
    magnification is used."""

    def __init__(self, sc: Scope, q_min=8.0):
        self.sc = sc
        self.q_min = q_min
        self.M: dict[float, tuple[np.ndarray, float]] = {}

    def _good(self, mag) -> bool:
        return mag in self.M and self.M[mag][1] >= self.q_min and plausible_calibration(self.M[mag][0])

    @staticmethod
    def _effective(M):
        return STAGE_GAIN * _picture_rotation(M)

    def _best_other(self, mag):
        good = [k for k in self.M if self._good(k)]
        if not good:
            return None
        return min(good, key=lambda k: abs(math.log(k / mag)))       # the nearest magnification

    def get(self, size=512, reuse_above=94000) -> np.ndarray:
        """Above reuse_above no new measurement is made (its stage moves would disturb a centred particle): the
        nearest good one is used."""
        sc, mag = self.sc, self.sc.mag
        if self._good(mag):
            return self._effective(self.M[mag][0])
        other = self._best_other(mag)
        if (mag > reuse_above or mag in self.M) and other is not None:
            return self._effective(self.M[other][0])
        df0 = sc.defocus
        try:
            best = None
            for attempt in range(3):
                a0 = default_contrast_df(mag)
                contrast_defocus(sc, base=0.0, amount=a0 if attempt == 0 else 0.4 * a0)
                M, q = calibrate_stage(sc, step=_step_for(sc), size=size)
                ok = q >= self.q_min and plausible_calibration(M)
                if best is None or (ok, plausible_calibration(M), q) > (best[2], plausible_calibration(best[0]), best[1]):
                    best = (M, q, ok)
                if ok:
                    break
            self.M[mag] = (best[0], best[1])
            if not best[2]:
                other = self._best_other(mag)
                sc.log("stage calibration not usable", mag=mag, q=best[1], plausible=plausible_calibration(best[0]),
                       fallback_mag=other)
                if other is not None:
                    return self._effective(self.M[other][0])
                if not plausible_calibration(best[0]):
                    return best[0]
            return self._effective(best[0])
        finally:
            sc.defocus = df0


def field_width(sc: Scope) -> float:
    """(consolidation) Width of the camera field (m) at the current magnification, from a small frame's own size:
    the twin returns 512 px for a 256 px request, so 256 x pixel size was half the field (search tiles overlapped
    by ~70% and a "whole field" move was half of one)."""
    f = sc.acquire(256, 0.05)
    return float(f.data.shape[0] * f.px)


def _step_for(sc: Scope) -> float:
    """A stage step of about 15% of the field (512 px frames)."""
    f = sc.acquire(256, 0.05)
    return float(np.clip(0.15 * 256 * f.px, 20e-9, 2e-6))


# ---------------------------------------------------------------- 2 coarse eucentric height
def measure_walk(sc: Scope, M: np.ndarray, d_alpha_deg: float, size=512, exposure=0.2):
    """Tilt alpha by +d_alpha and back. Returns (height above the tilt axis in m, walk in image nm, quality).
    The walk's length comes from the image pixel size (specimen nm); only its direction is taken from the stage
    calibration M (the component along the image direction of +stage y, perpendicular to the alpha axis)."""
    a0 = sc.pos.a
    f0 = sc.acquire(size, exposure)
    sc.tilt_to(a=a0 + math.radians(d_alpha_deg))
    f1 = sc.acquire(size, exposure)
    sc.tilt_to(a=a0)
    d_img, q = shift(f0.data, f1.data)
    uy = M[:, 1] / np.linalg.norm(M[:, 1])
    along = float(d_img @ uy) * f0.px
    z = WALK_SIGN * along / math.sin(math.radians(d_alpha_deg))
    return z, d_img * f0.px, q


def measure_beta_walk(sc: Scope, d_deg: float, size=512, exposure=0.2):
    """Tilt beta by +d_deg and back. Returns (picture walk (rows, cols) m, quality, change of sin(beta))."""
    b0 = sc.pos.b
    f0 = sc.acquire(size, exposure)
    sc.tilt_to(b=b0 + math.radians(d_deg))
    f1 = sc.acquire(size, exposure)
    sc.tilt_to(b=b0)
    d_img, q = shift(f0.data, f1.data)
    return np.asarray(d_img, float) * f0.px, q, math.sin(b0 + math.radians(d_deg)) - math.sin(b0)


BETA_COMP_MIN = 0.6e-6        # beta axis this far (m) from the eucentric height or more: beta tilts are compensated


def beta_axis(sc: Scope, cal: Calib, mag=23000, q_min=10.0):
    """(consolidation) Height of the beta-tilt axis against the eucentric height (alpha), right after
    eucentric_height. On many double-tilt holders beta is not eucentric: a beta tilt then moves the view by
    h_beta x d(sin beta) (10 um and 10 deg: 1.7 um) and lowers the specimen by h_beta x (1 - cos beta) (0.15 um, out
    of focus). The walk under beta gives both: the stage move per unit sin(beta) that holds the view (sc.beta_comp,
    applied by Scope.tilt_to; checked once with it on and corrected by what is left) and the height (sc.beta_z,
    which stages.hrtem takes off the defocus). A small tilt first (a 30 um axis stays in the field), then one that
    makes the walk ~1/6 of the field. Below BETA_COMP_MIN nothing is compensated (both axes eucentric)."""
    sc.set_mag(mag)
    M = cal.get()
    ux = M[:, 0] / np.linalg.norm(M[:, 0])
    inten0, df0 = sc.m.optics.intensity, sc.defocus
    sc.m.optics.intensity = HEIGHT_INTENSITY
    sc.beta_comp, sc.beta_spec, sc.beta_z = None, None, 0.0
    try:
        contrast_defocus(sc)
        field = field_width(sc)
        h, comp, d = None, None, 0.5
        for k in range(2):
            w, q, ds = measure_beta_walk(sc, d, exposure=HEIGHT_EXPOSURE)
            hk = WALK_SIGN * float(w @ ux) / ds                  # (height of the view) - (beta axis height)
            sc.log("beta walk", d_beta=d, walk_nm=w * 1e9, h_um=hk * 1e6, q=round(q, 1))
            if q < q_min:
                break
            h, comp, pic = hk, np.linalg.solve(M, -w) / ds, w / ds
            spec = picture_to_specimen(M, (w[1], w[0])) / ds       # where the view-centre point goes
            if abs(h) < BETA_COMP_MIN:
                break
            d2 = float(np.clip(math.degrees(math.asin(min(1.0, field / 6 / abs(h)))), 0.5, 3.0))
            if k == 0 and d2 > 1.5 * d:
                d = d2
                continue
            break
        if h is None or abs(h) < BETA_COMP_MIN:
            sc.log("beta axis eucentric", h_um=None if h is None else round(h * 1e6, 3))
            return 0.0
        sc.beta_comp, sc.beta_spec, sc.beta_z, sc.beta_ref = comp, spec, -h, sc.pos.b
        sc.beta_pic, sc.beta_M = pic, M
        sc.beta_hook = lambda mv, dsin: _beta_catch_up_checked(sc, mv, dsin)
        # with the compensation on, what is left of the walk corrects it (the stage's gain and backlash)
        w, q, ds = measure_beta_walk(sc, d, exposure=HEIGHT_EXPOSURE)
        if q >= q_min:
            sc.beta_comp = comp + np.linalg.solve(M, -w) / ds
        sc.log("beta axis", height_um=round(sc.beta_z * 1e6, 3), comp_um_per_sin=sc.beta_comp * 1e6,
               walk_um_per_sin=sc.beta_spec * 1e6, left_nm=w * 1e9, q=round(q, 1))
        return sc.beta_z
    finally:
        sc.m.optics.intensity = inten0
        sc.defocus = df0


def _beta_catch_up_checked(sc: Scope, mv, dsin, mag=23000, size=512, exposure=0.3):
    """(consolidation) The stage catch-up for beta tilts made in diffraction, checked against the picture: the
    stage moves 0.6-1.0 of what it is asked (and differently each time), the view's displacement is exact geometry
    (sc.beta_pic per unit sin(beta), measured by beta_axis). A 23 kx frame before and after the move (a 2.8 um field:
    the whole support correlates), what is left is moved once more. Leaves magnification and defocus as they were."""
    mag0, df0 = sc.mag, sc.defocus
    M = sc.beta_M
    try:
        sc.set_mag(mag)
        sc.defocus = df0 + particle_defocus(mag)
        f0 = sc.acquire(size, exposure)
        sc.move_xy_rel(float(mv[0]), float(mv[1]))
        f1 = sc.acquire(size, exposure)
        d, q = shift(f0.data, f1.data)
        want = -np.asarray(sc.beta_pic, float) * dsin                # the picture moves back by the view's walk
        left = want - np.asarray(d, float) * f0.px
        fix = None
        if q >= 8 and np.hypot(*left) > 10e-9:
            fix = np.linalg.solve(M, left)
            sc.move_xy_rel(float(fix[0]), float(fix[1]))
        sc.log("beta catch-up", move_nm=np.round(np.asarray(mv) * 1e9), left_nm=np.round(left * 1e9, 1),
               q=round(float(q), 1), fixed=fix is not None)
    finally:
        sc.set_mag(mag0)
        sc.defocus = df0


HEIGHT_INTENSITY = 0.95       # beam spread over the whole field at 9.5-23 kx
HEIGHT_EXPOSURE = 0.5         # s; more counts help on supports with little contrast


def eucentric_height(sc: Scope, cal: Calib, schedule=((9500, 30e-6), (23000, 0.3e-6)), max_iter=12, q_min=12.0,
                     q_weak=6.0):
    """Bring the specimen to the eucentric height from the walk under alpha tilt, applied with stage Z
    (z_new = z - estimate; on the twin a stage-Z move changes the height 1:1).

    The objective is defocused for contrast while measuring (contrast_defocus: in focus the support is nearly
    invisible). Objective defocus does not move the specimen, so the walk still measures only the height.
    schedule: (magnification, tolerance) steps, coarse to fine. The tilt grows as the height shrinks so the walk stays
    about 1/6 of the field (0.25-3 deg). A weak correlation (q < q_min) is applied only when the next measurement
    with the same tilt agrees within 10% (supports with little contrast give consistent but weak peaks); otherwise
    the defocus is chosen again and the tilt increased. Returns the last height estimate (m), or None."""
    inten0, df0 = sc.m.optics.intensity, sc.defocus
    sc.m.optics.intensity = HEIGHT_INTENSITY
    est, last = 100e-6, None
    it = 0
    try:
        for mag, tol in schedule:
            sc.set_mag(mag)
            sc.defocus = 0.0
            M = cal.get()
            field = 512 * sc.acquire(256, 0.05).px * 2
            contrast_defocus(sc)
            weak, prev = 0, None
            while it < max_iter:
                it += 1
                dA = float(np.clip(math.degrees(math.asin(min(1.0, field / 6 / max(abs(est), 1e-8)))), 0.25, 3.0))
                z, w, q = measure_walk(sc, M, dA, exposure=HEIGHT_EXPOSURE)
                sc.log("walk", mag=mag, d_alpha=round(dA, 2), walk_nm=w * 1e9, z_um=z * 1e6, q=q,
                       obj_df_um=sc.defocus * 1e6)
                ok = q >= q_min
                if not ok and q >= q_weak and prev is not None and prev[1] == dA and \
                        abs(z - prev[0]) < max(0.15e-6, 0.1 * abs(z)):
                    z, ok = 0.5 * (z + prev[0]), True          # two weak but agreeing measurements: accept
                    sc.log("walk: two weak estimates agree", z_um=z * 1e6)
                if not ok:
                    prev = (z, dA) if q >= q_weak else None
                    weak += 1
                    if weak % 3 == 2:
                        contrast_defocus(sc)                  # the height changed: choose the defocus again
                    elif weak % 3 == 0:
                        est = abs(est) / 4                     # walk too small to see: larger tilt next time
                    if dA >= 3.0 and weak >= 5:
                        break
                    continue
                prev = None
                last = z
                sc.move_z(sc.pos.z - z)                       # a good estimate is always applied
                est = z
                if abs(z) < tol:
                    break                                     # good enough at this magnification: refine at the next
                if abs(z) > 3e-6:
                    contrast_defocus(sc)                      # a large move changes the total defocus
        sc.log("eucentric height", stage_z_um=sc.pos.z * 1e6, last_estimate_um=None if last is None else last * 1e6)
        return last
    finally:
        sc.m.optics.intensity = inten0
        sc.defocus = df0


# ---------------------------------------------------------------- 4 fine height / focus (beam-tilt autofocus)
def autofocus(sc: Scope, stage_z=True, size=512, exposure=1.0, max_change=20e-6) -> float | None:
    """Vendor beam-tilt autofocus. stage_z=True moves the stage height (eucentric focus, objective at defocus 0)."""
    s = RunBeamTiltAutoFocusSettings(camera_detector=CameraType.BM_CETA, size=size, exposure_time=exposure,
                                     focus_method=FocusMethod.STAGE_Z if stage_z else FocusMethod.OBJECTIVE_LENS,
                                     maximum_iterations=6, maximum_focus_change=max_change)
    try:
        r = sc.m.auto_functions.run_beam_tilt_auto_focus(s)
    except Exception as ex:
        sc.log("autofocus failed", err=str(ex)[:120])
        return None
    df = getattr(r, "defocus", None)
    sc.log("autofocus", stage_z=stage_z, mag=sc.mag, last_measured_nm=(df or 0) * 1e9, stage_z_um=sc.pos.z * 1e6)
    return df


# ---------------------------------------------------------------- 3 particle search and centring
# (consolidation) Search profiles by specimen name (the run() argument; as Xiangchao's phase table): what a particle
# of that specimen looks like in a search frame. Only specimens whose particles the default (dark compact blob, 5-110
# nm) misses are listed. Ag_nanoprisms: 60 nm plates 8 nm thick lying flat, sparse (3 per um^2), on lacey carbon
# whose knots are dark 8-14 nm blobs: only the outline shows the plates.
SEARCH_PROFILES = {
    "Ag_nanoprisms": dict(outline=True, dmin_nm=30.0, dmax_nm=180.0, min_contrast=15.0, no_needles=True,
                          wide_tiles=49),     # (consolidation) ~4% of wide tiles hold a visible prism group
    # a needle specimen: its pieces and crossings look like compact particles to the blob search (seed 11 spent
    # 250 s on two of them); the needle search comes first, the compact search only if no needle is found
    "needles_on_holey": dict(needle_first=True),
}
PROFILE: dict = {}


def set_profile(sample):
    PROFILE.clear()
    PROFILE.update(SEARCH_PROFILES.get(sample, {}))


def pick_particle(blobs, n, px_nm, dmin_nm=5.0, dmax_nm=60.0, edge=0.1, min_contrast=8.5):
    """The best compact, isolated blob of a plausible size, not at the frame edge, preferring the centre and larger
    particles. A real particle stands at least min_contrast noise levels above the film at imaging spot 1 (measured:
    particles 13-17, noise blobs up to 7.4); without that floor a noise blob ends the search in an empty field.
    Larger particles are preferred (up to 2.5 x for 37 nm and more): they give stronger patterns, and in a mixed
    powder the large faceted ones lie flat with a zone axis near the film normal."""
    best, best_s = None, -np.inf
    for b in blobs:
        d_nm = b.size_px * px_nm
        if not (dmin_nm <= d_nm <= dmax_nm) or b.contrast < min_contrast:
            continue
        if min(b.row, b.col, n - b.row, n - b.col) < edge * n:
            continue
        iso = min(b.isolation_px / max(b.size_px, 1.0), 6.0)
        r = math.hypot(b.row - n / 2, b.col - n / 2) / n
        s = b.contrast * b.compact * (0.5 + iso / 6.0) * (1.2 - r) * float(np.clip(d_nm / 15.0, 0.6, 2.5))
        if s > best_s:
            best, best_s = b, s
    return best


def center_blob(sc: Scope, M: np.ndarray, b, n: int, px: float):
    """Stage move that brings blob b (pixel position in an n x n frame of pixel size px) to the field centre."""
    d_img = np.array([n / 2 - b.row, n / 2 - b.col]) * px
    d_stage = np.linalg.solve(M, d_img)
    sc.move_xy_rel(*d_stage)
    return d_stage


def _picture_rotation(M: np.ndarray) -> np.ndarray:
    """The orthonormal part of the stage calibration: picture displacement (rows, cols) per true displacement of the
    view along specimen x and y. M's columns also carry the stage's gain (it moves 0.7-1.0 of what it is asked,
    differently along x and y), which is divided out; the picture's pixel size is true."""
    return M / np.linalg.norm(M, axis=0)


def picture_to_specimen(M: np.ndarray, off_colrow) -> np.ndarray:
    """Specimen offset (x, y) m from the view centre of a point seen at off_colrow = (col, row) m from the picture
    centre (the view would have to move by this to centre the point)."""
    return np.linalg.solve(_picture_rotation(M), -np.array([off_colrow[1], off_colrow[0]], float))


def specimen_to_picture(M: np.ndarray, d_xy) -> np.ndarray:
    """Inverse of picture_to_specimen: picture offset (col, row) m of a point at specimen offset d_xy (x, y) m."""
    p = -_picture_rotation(M) @ np.asarray(d_xy, float)
    return np.array([p[1], p[0]])


def particle_defocus(mag: float) -> float:
    """Underfocus that makes small particles visible (Fresnel contrast; near focus a 15 nm MgO cube is invisible at
    46-94 kx on the twin): -5 um at 46 kx, scaling ~1/mag, at least -0.8 um."""
    return -float(np.clip(5e-6 * 46000 / mag, 0.8e-6, 8e-6))


def _spiral(n):
    """The first n fields of a square spiral about (0, 0): (0,0), (1,0), (1,1), (0,1), (-1,1), (-1,0), ..."""
    out, (x, y), (dx, dy), leg, k = [(0, 0)], (0, 0), (1, 0), 1, 0
    while len(out) < n:
        for _ in range(2):
            for _ in range(leg):
                x, y = x + dx, y + dy
                out.append((x, y))
            dx, dy = -dy, dx
        leg += 1
    # (the order above turns the other way at the first corner; keep the original 3x3 order for the first nine)
    first = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    rest = [t for t in out if t not in first]
    return (first + rest)[:n]


def _search_at(sc: Scope, cal: Calib, mag, size, exposure, tiles, dmin_nm, want_nm=None, needles_stop=False):
    """Spiral of fields at mag: the first field with a plausible particle; that particle is centred with the stage.
    want_nm: only a particle of about this size near the centre (the second look after a wide-field find).
    needles_stop: a field with no particle but a whole straight needle in it ends the search (zalib.needle takes
    over)."""
    sc.set_mag(mag)
    M = cal.get()
    df0 = sc.defocus
    sc.defocus = df0 + particle_defocus(mag)
    spiral = _spiral(tiles)
    p0 = sc.pos
    try:
        for k, (i, j) in enumerate(spiral[:tiles]):
            if k:
                # (consolidation) 0.9 of the field asked; the stage moves ~0.8 of that: tiles overlap by ~25%
                step = 0.9 * f.data.shape[0] * f.px      # f: the last search frame (the full field)
                sc.move_xy(p0.x + i * step, p0.y + j * step)
            f = sc.acquire(size, exposure)
            n = f.data.shape[0]
            px_nm = f.px * 1e9
            if want_nm is None:
                if PROFILE.get("outline"):
                    blobs, b = [], None                   # the dark-blob pass would take carbon knots
                else:
                    blobs = find_particles(f.data, px_nm, dmax_nm=130.0)
                    b = pick_particle(blobs, n, px_nm, dmin_nm=dmin_nm, dmax_nm=110.0)
                if b is None:
                    # (consolidation) thin plates lying flat (Ag prisms, 8 nm) hardly darken their interior: only
                    # their outline shows. The outline detector, with a high floor (prisms ~40, hBN flakes and
                    # noise <= 6) and a size range that takes a small group of prisms (centring picks one later)
                    eb = find_particles(f.data, px_nm, dmin_nm=3.0, dmax_nm=200.0, mode="energy", size_nm=30.0)
                    b = pick_particle(eb, n, px_nm, dmin_nm=max(dmin_nm, PROFILE.get("dmin_nm", 15.0)),
                                      dmax_nm=PROFILE.get("dmax_nm", 180.0),
                                      min_contrast=PROFILE.get("min_contrast", 15.0))
                    blobs = blobs or eb
                    if b is not None:
                        sc.log("search: particle by its outline", size_nm=round(b.size_px * px_nm, 1),
                               contrast=round(b.contrast, 1))
            else:
                blobs = []
                b, _ = locate(f, mag, want_nm, max_r_frac=0.35)
            if os.environ.get("ZA_DEBUG_DIR"):                   # dev: keep the search frames
                np.savez_compressed("%s/search_%d_%d_%d.npz" % (os.environ["ZA_DEBUG_DIR"], mag, i, j),
                                    img=f.data.astype(np.float32), px=f.px)
            sc.log("search tile", mag=mag, tile=(i, j), blobs=len(blobs),
                   pick=None if b is None else (round(b.row), round(b.col), round(b.size_px * px_nm, 1), round(b.contrast, 1)))
            if needles_stop:
                # (before a compact pick: in a field of needles the blob detector takes a crossing or a needle's
                # end for a particle)
                from .needle import find_needles, is_needle
                whole = [o for o in find_needles(f.data, px_nm)
                         if is_needle(o, min_contrast=8.0) and not o["edge"] and o["dev_nm"] <= max(4.0, 0.2 * o["W_nm"])]
                if whole:
                    sc.log("search: needles in the field", needles=len(whole))
                    sc.move_xy(p0.x, p0.y)
                    return None, None
            if b is not None:
                sc.particle_size_nm = float(b.size_px * px_nm)
                center_blob(sc, M, b, n, f.px)
                return b, f
    finally:
        sc.defocus = df0
    return None, None


def search_particle(sc: Scope, cal: Calib, mag=46000, size=1024, search_defocus=None, max_tiles=4, exposure=0.5,
                    wide_mag=23000, wide_tiles=9):
    """Look for a particle: a few fields at mag; when they are empty (sparse specimens: prisms, needles), a spiral of
    fields four times as large at wide_mag for particles of 12 nm and more, then back at mag on what was found.
    Returns (blob, frame) or (None, None)."""
    sc.particle_size_nm = None
    sc.look_fixed = None
    b, f = _search_at(sc, cal, mag, size, exposure, max_tiles, dmin_nm=5.0)
    if b is None and wide_mag:
        # a sparse specimen (Ag prisms: 0.2 per um2 found in places) may need more than the 3x3 wide fields; a
        # specimen with no needles does not stop at a straight edge (an hBN flake's edge passed for a needle)
        bw, fw = _search_at(sc, cal, wide_mag, size, exposure, PROFILE.get("wide_tiles", wide_tiles), dmin_nm=12.0,
                            needles_stop=not PROFILE.get("no_needles"))
        if bw is not None:
            b, f = _search_at(sc, cal, mag, size, exposure, 1, dmin_nm=5.0, want_nm=sc.particle_size_nm)
    return b, f


def locate(f, mag, want_nm, max_r_frac=0.3):
    """The particle near the centre of frame f: (blob, mode) or (None, None). want_nm: its size when known (from the
    search or the last dark-blob detection); blobs of about that size are preferred over anything nearer the centre.
    Below 150 kx a particle is a dark blob. Above, a small one (< 18 nm) shows mainly as an outline of Fresnel
    fringes (local high-pass power, "energy"); a larger one is still a dark blob. The other detector is the
    fallback."""
    n = f.data.shape[0]
    px_nm = f.px * 1e9
    if PROFILE.get("outline"):
        modes = ["energy", "dark"]          # (consolidation) thin plates: the outline first at every magnification
    elif mag < 150000:
        modes = ["dark", "energy"]          # (consolidation) energy: a thin plate shows only its outline
    else:
        modes = ["dark", "energy"] if (want_nm or 0) >= 18 else ["energy", "dark"]
    for mode in modes:
        blobs = find_particles(f.data, px_nm, dmin_nm=3.0, dmax_nm=max(120.0, 3.0 * (want_nm or 12.0)), mode=mode,
                               size_nm=float(np.clip(want_nm or 12.0, 8.0, 60.0)))
        cands = [b for b in blobs
                 if math.hypot(b.row - n / 2, b.col - n / 2) < max_r_frac * n and b.size_px * px_nm >= 5.0]
        if want_nm and mode == "dark":
            cands = [b for b in cands if 0.5 * want_nm <= b.size_px * px_nm <= 2.5 * want_nm]
        if cands:
            def key(b):
                like = 1.0 + (abs(math.log(b.size_px * px_nm / want_nm)) if want_nm and mode == "dark" else 0.0)
                return (math.hypot(b.row - n / 2, b.col - n / 2) + 0.02 * n) / max(b.contrast, 1e-3) ** 0.5 * like
            return min(cands, key=key), mode
    return None, None


def recenter(sc: Scope, cal: Calib, mag, size=512, exposure=0.3, search_defocus=None, max_r_frac=0.3, tol=0.0):
    """At magnification mag: find the particle nearest the centre again and centre it (no move when it is within tol
    of the field from the centre). Returns True (within tol), its offset before the move (field fraction), or False."""
    sc.set_mag(mag)
    M = cal.get(size)
    df0 = sc.defocus
    sc.defocus = df0 + (particle_defocus(mag) if search_defocus is None else search_defocus)
    try:
        f = sc.acquire(size, exposure)
        n = f.data.shape[0]
        b, mode = locate(f, mag, getattr(sc, "particle_size_nm", None), max_r_frac)
        if b is None:
            sc.log("recenter: nothing near the centre", mag=mag)
            if os.environ.get("ZA_DEBUG_DIR"):                       # dev: keep the frame
                np.savez_compressed("%s/recenter_fail_%d.npz" % (os.environ["ZA_DEBUG_DIR"], sc.n_frames),
                                    img=f.data.astype(np.float32), px=f.px, want=getattr(sc, "particle_size_nm", None) or 0.0)
            return False
        d_nm = float(b.size_px * f.px * 1e9)
        want = getattr(sc, "particle_size_nm", None)
        if mode == "dark" and mag < 150000 and (want is None or 0.6 * want <= d_nm <= 1.7 * want):
            sc.particle_size_nm = d_nm                               # the dark blob's size is the particle's (at high
                                                                     # magnification a large particle reads small)
        off = math.hypot(b.row - n / 2, b.col - n / 2) / n
        sc.log("recenter", mag=mag, off_px=(round(b.row - n / 2, 1), round(b.col - n / 2, 1)),
               size_nm=round(b.size_px * f.px * 1e9, 1), off_field=round(off, 3))
        # the residual offset (m, camera frame: +col, +row) for anything that aims at the particle (nano-beam)
        sc.particle_off_m = ((b.col - n / 2) * f.px, (b.row - n / 2) * f.px)
        sc.particle_spec_m = picture_to_specimen(M, sc.particle_off_m)   # the same in specimen (x, y)
        if off < tol:
            return True
        sc.particle_off_m = sc.particle_spec_m = None
        center_blob(sc, M, b, n, f.px)
        return off
    finally:
        sc.defocus = df0


LOOK_MAGS = (330000, 200000, 94000)


def look_mag(sc: Scope, small=330000, large=200000, limit_nm=11.0, largest=94000, limit2_nm=34.0) -> float:
    """The magnification for locating the particle. Without an objective aperture a particle shows mainly as an
    outline of Fresnel fringes, which the detector merges into one blob while the particle spans up to about 50
    pixels of a 512-pixel frame: 330 kx for the smallest particles (8 nm spheres), 200 kx from 11 nm, 94 kx from
    34 nm. (15-17 nm cubes were lost at 330 kx in one run out of three; a 53 nm cube on a carbon strand at 330 kx
    and, when tilted, at 200 kx.) Once a particle has been centred, the magnification that worked is kept."""
    fixed = getattr(sc, "look_fixed", None)
    if fixed:
        return fixed
    want = getattr(sc, "particle_size_nm", None) or 0.0
    return small if want < limit_nm else (large if want < limit2_nm else largest)


def recenter_fine(sc: Scope, cal: Calib, mag=330000, tol=0.03, max_iter=3, accept=0.2):
    """Repeat the centring at mag until the particle is within tol of the field from the centre. Stage moves of
    ~10 nm are not reliable at this magnification, so the last look only measures: a particle within accept is
    taken as found, its residual offset kept in sc.particle_off_m (the nano-beam aims at it)."""
    for i in range(max_iter):
        last = i == max_iter - 1
        r = recenter(sc, cal, mag, tol=accept if last else tol)
        if r is True or r is False:
            return r
        if r > 0.3:                                    # lost it
            return False
    return False


def find_and_centre(sc: Scope, cal: Calib, attempts=3, mags=(94000, 200000), final_mag=330000, tol=0.03):
    """Stage 3: search (46 kx), centre at increasing magnification, finish within tol of the field at final_mag.
    When the particle is lost on the way, move about a 46 kx field away and search again."""
    for k in range(attempts):
        b, f = search_particle(sc, cal)
        if b is None:
            return False
        n0 = f.data.shape[0]
        off0 = math.hypot(b.row - n0 / 2, b.col - n0 / 2) / n0
        if off0 * mags[0] / sc.mag > 0.27:
            # (consolidation) farther off than the first recentre looks (0.3 of its field): centred here first.
            # Ag seed 42: a prism group picked 209 nm off at 46 kx was "nothing near the centre" at 94 kx every time
            sc.log("search: centred at the search magnification first", mag=sc.mag, off_field=round(off0, 3))
            center_blob(sc, cal.get(n0), b, n0, f.px)
        for mg in mags:                                # an intermediate miss is not fatal: the next one looks again
            if mg > look_mag(sc, small=final_mag) and mg != mags[0]:
                continue                                 # a large particle: not above the magnification it shows at
            recenter(sc, cal, mg)
            if mg == mags[0] and getattr(sc, "J_is", None) is None:
                calibrate_image_shift(sc, mg)             # for the final centring; needs contrast, so here
        lm = look_mag(sc, small=final_mag)
        for cand in [mg for mg in LOOK_MAGS if mg <= lm][:2]:        # lost there: once more one step lower
            if recenter_fine(sc, cal, cand, tol=tol) is True:
                sc.look_fixed = cand
                return True
        sc.log("particle lost while centring; searching elsewhere", attempt=k)
        sc.set_mag(46000)
        sc.move_xy_rel(1.3 * field_width(sc), 0.0)      # a whole field away (see the pipeline's particle loop)
    return False


# ---------------------------------------------------------------- 4 fine height on the particle (SOP 17)
def fine_height(sc: Scope, cal: Calib, mag=330000, d_deg=5.0, size=512, exposure=0.3, q_min=8.0, z_max=650e-9,
                apply=True):
    """Eucentric height (= focus) on the centred particle at high magnification, where a few nm of height show.
    Frames at alpha - d, + d, - d, + d: the walk between a pair is z x (sin(a + d) - sin(a - d)). The specimen
    settles after stage moves, so each of the two estimates takes the drift out with the frame at the same tilt on
    the other side of it. The correction (stage Z) is applied only when the two estimates agree and the walk is
    along the direction a height error gives. Returns the height found (m) or None.
    (consolidation) z_max 650 nm (was 400): a 23 kx walk that correlated on the wrong feature can leave the
    specimen ~0.4 um off (Au seed 77, beta axis 10 um: 436 nm, read here to 2.6 nm and not applied); 650 nm is a
    113 nm walk, still well inside the 174 nm field."""
    sc.set_mag(mag)
    M = cal.get(size)
    uy = M[:, 1] / np.linalg.norm(M[:, 1])
    df0 = sc.defocus
    sc.defocus = df0 + particle_defocus(mag)
    a0 = sc.pos.a
    d = math.radians(d_deg)
    try:
        frames = []
        for a in (a0 - d, a0 + d, a0 - d, a0 + d):
            sc.tilt_to(a=a)
            f = sc.acquire(size, exposure)
            frames.append((f, time.time()))
        sc.tilt_to(a=a0)
    finally:
        sc.defocus = df0
    (f1, t1), (f2, t2), (f3, t3), (f4, t4) = frames
    px = f1.px
    d12, q12 = shift(f1.data, f2.data)
    d13, q13 = shift(f1.data, f3.data)
    d23, q23 = shift(f2.data, f3.data)
    d24, q24 = shift(f2.data, f4.data)
    span = math.sin(a0 + d) - math.sin(a0 - d)
    w_a = (np.asarray(d12) - np.asarray(d13) / max(t3 - t1, 1e-3) * (t2 - t1)) * px          # - to +
    w_b = -(np.asarray(d23) - np.asarray(d24) / max(t4 - t2, 1e-3) * (t3 - t2)) * px         # + to -, reversed
    za_, zb_ = WALK_SIGN * float(w_a @ uy) / span, WALK_SIGN * float(w_b @ uy) / span
    z = 0.5 * (za_ + zb_)
    walk = 0.5 * (w_a + w_b)
    perp = float(np.hypot(*(walk - (walk @ uy) * uy)))
    q = min(q12, q13, q23, q24)
    agree = abs(za_ - zb_) < max(6e-9, 0.4 * abs(z))
    ok = (q >= (q_min if abs(za_ - zb_) > 0.15 * abs(z) else 0.6 * q_min) and abs(z) < z_max and agree
          and perp < max(0.4e-9, 0.6 * abs(float(walk @ uy))))
    sc.log("fine height", mag=mag, z_nm=round(z * 1e9, 1), estimates_nm=(round(za_ * 1e9, 1), round(zb_ * 1e9, 1)),
           walk_nm=walk * 1e9, off_axis_nm=round(perp * 1e9, 2), q=round(q, 1), applied=ok)
    if not ok:
        return None
    if apply:
        sc.move_z(sc.pos.z - z)
    return z


# ---------------------------------------------------------------- image shift: response and use
def calibrate_image_shift(sc: Scope, mag=94000, size=512, exposure=0.3, step=300e-9):
    """2x2 response of the picture to the image shift (camera (col, row) m per m of image shift; on the twin about
    0.2 with a rotation), from how the whole picture moves for one step along each axis (phase correlation), at a
    magnification with plenty of contrast. Kept in sc.J_is. The image shift is left as it was."""
    from autoscript_tem_microscope_client.structures import Point
    sc.set_mag(mag)
    defl = sc.m.optics.deflectors
    df0 = sc.defocus
    sc.defocus = df0 + particle_defocus(mag)
    i0 = np.array([defl.image_shift.x, defl.image_shift.y], float)
    try:
        f0 = sc.acquire(size, exposure)
        cols, qs = [], []
        for e in ((step, 0.0), (0.0, step)):
            defl.image_shift = Point(float(i0[0] + e[0]), float(i0[1] + e[1]))
            f1 = sc.acquire(size, exposure)
            d, q = shift(f0.data, f1.data)                       # (row, col) px the picture moved
            cols.append(np.array([d[1], d[0]]) * f0.px / step)
            qs.append(q)
    finally:
        defl.image_shift = Point(float(i0[0]), float(i0[1]))
        sc.defocus = df0
    J = np.array(cols).T
    gain = math.sqrt(abs(np.linalg.det(J)))
    ok = min(qs) >= 8 and 0.03 < gain < 3 and np.linalg.cond(J) < 2
    sc.J_is = J if ok else None
    sc.log("image shift response", gain=round(float(gain), 3), q=np.round(qs, 1), ok=ok)
    return ok


def shift_image(sc: Scope, offset_m, max_m=80e-9):
    """Move the picture so that the point now at offset_m = (col, row) m from the frame centre comes to the
    centre, with the image shift (response sc.J_is). True when done."""
    from autoscript_tem_microscope_client.structures import Point
    J = getattr(sc, "J_is", None)
    off = np.array(offset_m, float)
    if J is None or not np.isfinite(off).all() or np.hypot(*off) > max_m:
        sc.log("image shift: not applied", offset_nm=off * 1e9, calibrated=J is not None)
        return False
    defl = sc.m.optics.deflectors
    d = -np.linalg.solve(J, off)
    defl.image_shift = Point(float(defl.image_shift.x + d[0]), float(defl.image_shift.y + d[1]))
    sc.log("image shift: crystal to the centre", offset_nm=off * 1e9, image_shift_nm=d * 1e9)
    return True


# ---------------------------------------------------------------- 6c final centring with image shift
def centre_with_image_shift(sc: Scope, mag=330000, size=512, exposure=0.3, step=60e-9, tol_nm=2.0, max_iter=3,
                            max_r_frac=0.35, target_m=(0.0, 0.0)):
    """Bring the particle onto the frame centre (or to target_m = (col, row) m from it) with the image shift: stage
    moves of 10-20 nm do not settle, the image shift is exact. Its 2x2 response (picture m per m of image shift; on
    the twin about 0.2 with a rotation) is measured with one step along each axis from how the whole picture moves
    (phase correlation). Returns the particle's last offset from the target (m) or None."""
    from autoscript_tem_microscope_client.structures import Point
    sc.set_mag(mag)
    defl = sc.m.optics.deflectors
    df0 = sc.defocus
    sc.defocus = df0 + particle_defocus(mag)
    tgt = np.array(target_m, float)

    def where(f):
        n = f.data.shape[0]
        b, _ = locate(f, mag, getattr(sc, "particle_size_nm", None), max_r_frac)
        if b is None:
            return None
        return np.array([(b.col - n / 2) * f.px, (b.row - n / 2) * f.px])

    try:
        f0 = sc.acquire(size, exposure)
        p0 = where(f0)
        if p0 is None:
            sc.log("image-shift centring: no particle")
            return None
        i0 = np.array([defl.image_shift.x, defl.image_shift.y], float)
        cols, qs = [], []
        for e in ((step, 0.0), (0.0, step)):
            defl.image_shift = Point(float(i0[0] + e[0]), float(i0[1] + e[1]))
            f1 = sc.acquire(size, exposure)
            d, q = shift(f0.data, f1.data)                       # (row, col) px the picture moved
            cols.append(np.array([d[1], d[0]]) * f0.px / step)
            qs.append(q)
        defl.image_shift = Point(float(i0[0]), float(i0[1]))
        J = np.array(cols).T                                     # picture (col, row) m per m of image shift
        gain = math.sqrt(abs(np.linalg.det(J)))
        if min(qs) < 6 or not 0.03 < gain < 3 or np.linalg.cond(J) > 5:
            sc.log("image-shift centring: no clear response", J=np.round(J, 3), q=np.round(qs, 1))
            return p0 - tgt
        ish, p = i0.copy(), p0
        best = (np.hypot(*(p0 - tgt)), i0.copy(), p0)            # (consolidation) keep the best measured position
        for _ in range(max_iter):
            ish = ish - np.linalg.solve(J, p - tgt)
            defl.image_shift = Point(float(ish[0]), float(ish[1]))
            p_new = where(sc.acquire(size, exposure))
            if p_new is None:
                break
            r_new = np.hypot(*(p_new - tgt))
            if r_new > best[0] + 3e-9:                           # worse: another particle was picked up, or the
                sc.log("image-shift centring: farther than before, back", off_nm=round(r_new * 1e9, 1),
                       best_nm=round(best[0] * 1e9, 1))         # move went wrong: back to the best one
                break
            p = p_new
            best = (r_new, ish.copy(), p)
            if r_new * 1e9 < tol_nm:
                break
        ish, p = best[1], best[2]
        defl.image_shift = Point(float(ish[0]), float(ish[1]))
        sc.log("image-shift centring", start_nm=p0 * 1e9, end_nm=p * 1e9, target_nm=tgt * 1e9,
               image_shift_nm=(ish - i0) * 1e9, gain=round(float(gain), 3))
        return p - tgt
    finally:
        sc.defocus = df0


def verify_centre(sc: Scope, size=512, exposure=0.3, max_r_frac=0.35):
    """After the crystal was brought to the centre (image shift to where the beam found it): one frame at the look
    magnification. A particle within half its size (at least 8 nm) of the centre: done (the crystal may sit off the
    blob's centre in a cluster, so the blob is not re-centred). Otherwise, or no particle near: False, and the
    caller centres the blob. Returns the offset (m) or False."""
    mag = look_mag(sc)
    sc.set_mag(mag)
    df0 = sc.defocus
    sc.defocus = df0 + particle_defocus(mag)
    try:
        f = sc.acquire(size, exposure)
    finally:
        sc.defocus = df0
    want = getattr(sc, "particle_size_nm", None)
    b, _ = locate(f, mag, want, max_r_frac)
    if b is None:
        sc.log("centre check: no particle near the centre")
        return False
    n = f.data.shape[0]
    off = math.hypot(b.col - n / 2, b.row - n / 2) * f.px
    lim = max(8e-9, 0.5 * (want or 12.0) * 1e-9)
    sc.log("centre check", offset_nm=round(off * 1e9, 1), limit_nm=round(lim * 1e9, 1))
    return off if off <= lim else False


# ---------------------------------------------------------------- 7 HRTEM
def hrtem(sc: Scope, out_dir: str, sample: str, mag=330000, size=1024, exposure=0.5, tag="final"):
    """HRTEM frame at Scherzer defocus (objective set relative to eucentric focus, which autofocus set to 0).
    330 kx (340 kx actual) with 1024 px: a 0.17 nm pixel (the score asks <= 0.2 nm) over a 174 nm field. The run
    ends at this magnification, so the particle may sit up to ~43 nm (a quarter of the field) from the centre
    instead of 22 nm at 660 kx: a whole needle or a 40 nm cube still counts as centred. 1024 instead of 2048 px:
    the frame takes ~2-10 s instead of 8-77 s (the frame is the proof image; the alignment does not use it)."""
    sc.set_mag(mag)
    sc.ensure_imaging()
    # (consolidation) a non-eucentric beta axis lowers the specimen by beta_z (1 - cos beta): taken off the defocus
    bz_df = sc.beta_z * (1 - math.cos(sc.pos.b))
    sc.defocus = sc.scherzer() - bz_df
    if bz_df:
        sc.log("hrtem: beta-axis focus term", beta_z_um=round(sc.beta_z * 1e6, 3), df_nm=round(bz_df * 1e9, 1))
    t = time.time()
    f = sc.acquire(size, exposure)
    p = sc.pos
    path = Path(out_dir) / ("%s_%s_a%.2f_b%.2f_%d.npy" % (sample, tag, math.degrees(p.a), math.degrees(p.b),
                                                          int(time.time())))
    np.save(path, f.data.astype(np.float32))
    sc.log("hrtem", mag=sc.mag, defocus_nm=sc.defocus * 1e9, px_nm=f.px * 1e9, secs=time.time() - t, path=path.name)
    return str(path), f
