"""Thin wrapper around the AutoScript TemMicroscopeClient: magnification, safe BM-Ceta frames, stage moves without
backlash, logging. Vendor AutoScript calls only (no twin.* ground truth): usable inside a solution's run()."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import StagePosition

# BM-Ceta limits (challenge README; the twin's camlog reports the same): electrons per native pixel and frame, and
# electrons per native pixel and second
FULL_WELL = 2500.0
DAMAGE_RATE = 1e5
NATIVE_PX = 4096
SAFE_INTENSITY_MIN = 0.55      # imaging guard: stay well above crossover (~0.45-0.48 on the twin) unless told otherwise

# Stage moves: the last approach to every target is in +x / +y (and +alpha / +beta), so the goniometer's backlash
# (7-17 nm in x/y, 0.02-0.08 deg in tilt when the direction reverses) does not shift the final position.
XY_PRELOAD = 60e-9             # m, approach distance
# Stage settling (consolidation). absolute_move returns when the command is done; a real goniometer still creeps and
# rings for a while after it (piezo/motor settling, drift right after a tilt). After every move the read-back is
# polled until it is at the target and stops changing, with a timeout; on the twin the read-back is final at once
# and this costs one or two reads. ZA_SETTLE_XY_S / ZA_SETTLE_TILT_S add a fixed wait per move for a real column
# (e.g. 0.5 and 1.0 s); ZA_SETTLE_TIMEOUT_S bounds the polling.
import os as _os
SETTLE_XY_S = float(_os.environ.get("ZA_SETTLE_XY_S", "0"))
SETTLE_TILT_S = float(_os.environ.get("ZA_SETTLE_TILT_S", "0"))
SETTLE_TIMEOUT_S = float(_os.environ.get("ZA_SETTLE_TIMEOUT_S", "5"))
SETTLE_POLL_S = 0.05
XY_TOL = 5e-9                  # m: read-back at the target and steady to this
TILT_TOL = math.radians(0.02)
TILT_PRELOAD = math.radians(0.3)


@dataclass
class Frame:
    data: np.ndarray           # float64 counts
    px: float                  # m per pixel at the specimen
    mag: float                 # nominal magnification
    exposure: float


class Scope:
    def __init__(self, m, log=print):
        self.m = m
        self.log_fn = log
        self.t0 = time.time()
        self.mags = sorted(m.optics.magnification.available_values, key=lambda v: v.nominal)
        self.n_frames = 0
        self.history: list[dict] = []
        # (consolidation) a beta axis off the eucentric height (stages.beta_axis): the stage move (x, y) m per unit
        # of sin(beta) that keeps the view in place when beta tilts (None: not needed), and the axis height (m)
        self.beta_comp = None
        self.beta_spec = None        # where the view-centre point goes, specimen (x, y) m per unit sin(beta)
        self.beta_ref = 0.0          # the beta the stage compensation is up to date with
        self.beta_z = 0.0
        self.beta_hook = None        # stages: the stage catch-up checked against the picture (set by beta_axis)

    # ---------------------------------------------------------------- bookkeeping
    def log(self, msg, **kv):
        t = time.time() - self.t0
        self.history.append(dict(t=round(t, 1), msg=msg, **{k: _plain(v) for k, v in kv.items()}))
        extra = " ".join("%s=%s" % (k, _fmt(v)) for k, v in kv.items())
        self.log_fn("[%6.1fs] %s %s" % (t, msg, extra))

    # ---------------------------------------------------------------- objective aperture
    def objective(self, inserted: bool) -> bool:
        """Insert the centred objective aperture (Column.objective_aperture found its place) or retract it. In: for
        looking at particles (mass-thickness and diffraction contrast: a particle is a solid dark blob, not just an
        outline of Fresnel fringes). Out: for diffraction (it would cut the pattern) and for the lattice image (it
        would cut the reflections). Does nothing when the aperture has not been centred."""
        o = getattr(self, "obj", None)
        if not o:
            return False
        try:
            mech = self.m.optics.aperture_mechanisms.objective
            if inserted:
                if not o.get("in"):
                    mech.insert()
                    mech.aperture = next(a for a in mech.apertures if a.name == o["name"])
                    mech.position = Point(float(o["pos"][0]), float(o["pos"][1]))
                    o["in"] = True
            elif o.get("in") is not False:
                mech.retract()
                o["in"] = False
        except Exception as e:                               # noqa: BLE001
            self.log("objective aperture: could not move it", error=repr(e))
            return False
        return True

    # ---------------------------------------------------------------- optics
    def set_mag(self, nominal: float) -> float:
        v = min(self.mags, key=lambda v: abs(math.log(v.nominal / nominal)))
        if self.m.optics.magnification.value.nominal != v.nominal:
            self.m.optics.magnification.value = v
        return v.nominal

    @property
    def mag(self) -> float:
        return self.m.optics.magnification.value.nominal

    @property
    def defocus(self) -> float:
        return self.m.optics.focusing.tem.defocus

    @defocus.setter
    def defocus(self, v: float):
        self.m.optics.focusing.tem.defocus = float(v)

    def scherzer(self) -> float:
        """Scherzer defocus (m, negative = underfocus) from Cs and the high tension in the last frame's metadata."""
        cs = getattr(self, "_cs", None) or 1.3e-3
        ht = getattr(self, "_ht", None) or 300e3
        return -1.2 * math.sqrt(cs * wavelength(ht))

    def ensure_imaging(self):
        if self.m.optics.projector_mode != ProjectorMode.IMAGING:
            self.m.optics.projector_mode = ProjectorMode.IMAGING

    # ---------------------------------------------------------------- camera
    def acquire(self, size=512, exposure=0.2, check=True) -> Frame:
        """A BM-Ceta frame, guarded: imaging mode with a spread beam only (the converged beam and diffraction need
        the Flucam / screen-current estimate first, see dose_rate_estimate)."""
        if self.beta_comp is not None and self.m.optics.projector_mode == ProjectorMode.IMAGING:
            self.beta_catch_up()                 # beta tilts made in diffraction: the stage follows now
        if check:
            mode = self.m.optics.projector_mode
            inten = self.m.optics.intensity
            if mode != ProjectorMode.IMAGING or inten < SAFE_INTENSITY_MIN:
                raise RuntimeError("acquire guard: BM-Ceta frame refused (mode %s, intensity %.3f); "
                                   "use the Flucam or a dose estimate first" % (mode, inten))
        img = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(size), float(exposure))
        self.n_frames += 1
        md = img.metadata
        try:
            self._cs = float(md.optics.spherical_aberration) or None
            self._ht = float(md.optics.acceleration_voltage) or None
        except Exception:
            pass
        px = float(md.binary_result.pixel_size.x)
        return Frame(np.asarray(img.data, dtype=np.float64), px, self.mag, exposure)

    def flucam(self, size=512, exposure=0.05):
        """Fluorescent-screen camera: safe for any beam."""
        img = self.m.acquisition.acquire_camera_image(CameraType.FLUCAM, int(size), float(exposure))
        return np.asarray(img.data, dtype=np.float64)

    # ---------------------------------------------------------------- stage
    @property
    def pos(self):
        return self.m.specimen.stage.position

    def settle(self, target: dict, tol: float, extra_s: float = 0.0):
        """Wait until the stage read-back is at target (keys x, y, z, a, b) within tol and steady (two reads in a row
        agree within tol), or SETTLE_TIMEOUT_S. extra_s: a fixed wait first (real column). Returns the seconds
        waited; a timeout is logged, not raised (the read-back may be offset on a real stage: the loops that follow
        measure where things are anyway)."""
        t0 = time.time()
        if extra_s > 0:
            time.sleep(extra_s)
        last = None
        while True:
            p = self.pos
            v = {k: float(getattr(p, k)) for k in target}
            at = all(abs(v[k] - target[k]) <= tol for k in target)
            steady = last is not None and all(abs(v[k] - last[k]) <= tol for k in target)
            if (at and extra_s <= 0) or steady:
                break                                    # steady off target: a read-back offset, not motion
            if time.time() - t0 > SETTLE_TIMEOUT_S:
                self.log("stage not settled", target=target, read_back=v)
                break
            last = v
            time.sleep(SETTLE_POLL_S)
        dt = time.time() - t0
        self.settle_s = getattr(self, "settle_s", 0.0) + dt
        return dt

    def move_xy(self, x: float, y: float):
        """Absolute x/y move whose last approach is in +x and +y (no backlash at the target), then settled."""
        p = self.pos
        if x < p.x or y < p.y:
            self.m.specimen.stage.absolute_move(StagePosition(x=min(x, p.x) - XY_PRELOAD, y=min(y, p.y) - XY_PRELOAD))
        self.m.specimen.stage.absolute_move(StagePosition(x=x, y=y))
        self.settle({"x": x, "y": y}, XY_TOL, SETTLE_XY_S)

    def move_xy_rel(self, dx: float, dy: float):
        p = self.pos
        self.move_xy(p.x + dx, p.y + dy)

    def move_z(self, z: float):
        self.m.specimen.stage.absolute_move(StagePosition(z=z))
        self.settle({"z": z}, 20e-9, SETTLE_XY_S)

    def tilt_to(self, a: float | None = None, b: float | None = None):
        """Absolute tilt (rad) whose last approach is in +alpha / +beta. With beta_comp set (a non-eucentric beta
        axis), a beta change is followed by the stage move that keeps the view where it was."""
        p = self.pos
        b_old = p.b
        pre = {}
        if a is not None and a < p.a:
            pre["a"] = a - TILT_PRELOAD
        if b is not None and b < p.b:
            pre["b"] = b - TILT_PRELOAD
        if pre:
            self.m.specimen.stage.absolute_move(StagePosition(**pre))
        tgt = {}
        if a is not None:
            tgt["a"] = a
        if b is not None:
            tgt["b"] = b
        if tgt:
            self.m.specimen.stage.absolute_move(StagePosition(**tgt))
            self.settle(tgt, TILT_TOL, SETTLE_TILT_S)
        if b is not None and self.beta_comp is not None:
            if self.m.optics.projector_mode == ProjectorMode.DIFFRACTION:
                # a pattern series: the beam follows the crystal (beam shift is exact; the stage moves 0.6-1.0 of
                # what it is asked, and the nano-beam is ~24 nm wide); the stage catches up in imaging
                d = self.beta_spec * (math.sin(b) - math.sin(b_old))
                bs = self.m.optics.deflectors.beam_shift
                self.m.optics.deflectors.beam_shift = Point(float(bs.x + d[0]), float(bs.y + d[1]))
            else:
                self.beta_catch_up()

    def beta_pending_m(self) -> float:
        """How far (m) the view will move when the stage catches up with the beta tilts made in diffraction."""
        if self.beta_comp is None:
            return 0.0
        return float(np.hypot(*self.beta_spec)) * abs(math.sin(self.pos.b) - math.sin(self.beta_ref))

    def beta_catch_up(self):
        """Stage move for the beta change since the stage compensation was last applied (non-eucentric beta)."""
        if self.beta_comp is None:
            return
        b = self.pos.b
        ds = math.sin(b) - math.sin(self.beta_ref)
        mv = self.beta_comp * ds
        self.beta_ref = b                    # first: the frames the hook takes do not catch up again
        if math.hypot(*mv) > 100e-9 and self.beta_hook is not None:
            self.beta_hook(mv, ds)
        elif math.hypot(*mv) > 1e-9:
            self.move_xy_rel(float(mv[0]), float(mv[1]))


def wavelength(ht: float) -> float:
    """Relativistic electron wavelength (m) for an accelerating voltage ht (V)."""
    h, m0, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
    return h / math.sqrt(2 * m0 * e * ht * (1 + e * ht / (2 * m0 * c * c)))


def _plain(v):
    """JSON-friendly copy of a log value."""
    if isinstance(v, np.ndarray):
        return [float(x) for x in v.ravel()]
    if isinstance(v, (np.floating, np.integer)):
        return float(v)
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return v


def _fmt(v):
    if isinstance(v, float):
        return "%.4g" % v
    if isinstance(v, (tuple, list, np.ndarray)):
        return "(" + ", ".join(_fmt(float(x)) if isinstance(x, (float, np.floating)) else str(x) for x in v) + ")"
    return str(v)
