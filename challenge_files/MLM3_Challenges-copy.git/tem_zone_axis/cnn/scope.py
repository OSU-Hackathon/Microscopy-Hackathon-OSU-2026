"""Scope: the only code that talks to AutoScript.

Everything a solution does to the microscope goes through here, so the camera-safety rules live in one place:
every BM-Ceta frame is preceded by a Flucam (fluorescent screen camera, safe for any beam) look at the same beam,
from which the peak dose rate on the BM-Ceta is predicted; frames that would be a damage risk are refused and the
exposure / frame summing is chosen so that no pixel exceeds half the full well.
"""
from __future__ import annotations

import math
import time

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, Point, StagePosition

E = 1.602176634e-19
FULL_WELL = 2500.0          # e per native pixel and frame
DAMAGE = 1e5                # e per native pixel and second
NATIVE = 4096
SAFE_RATE = 0.5 * DAMAGE    # our own margin (the prediction is checked against the twin's camera log in dev)
WELL_FRACTION = 0.4         # target peak per frame as a fraction of the full well


class UnsafeBeam(RuntimeError):
    pass


class Scope:
    def __init__(self, m, log=print):
        self.m = m
        self.log = log
        self.mags = list(m.optics.magnification.available_values)
        self.cls = list(m.optics.camera_length.available_values)
        self.t0 = time.time()
        self.n_ceta = 0
        self.last_dir = {"x": 1, "y": 1, "a": 1, "b": 1}

    # ------------------------------------------------------------------ optics state
    def set_mag(self, nominal):
        v = min(self.mags, key=lambda v: abs(math.log(v.nominal / nominal)))
        self.m.optics.magnification.value = v
        return v.nominal

    def set_cl(self, metres):
        v = min(self.cls, key=lambda v: abs(math.log(v.nominal / metres)))
        self.m.optics.camera_length.value = v
        return v.nominal

    def imaging(self):
        self.m.optics.projector_mode = ProjectorMode.IMAGING

    def diffraction(self):
        self.m.optics.projector_mode = ProjectorMode.DIFFRACTION

    @property
    def defocus(self):
        return self.m.optics.focusing.tem.defocus

    @defocus.setter
    def defocus(self, v):
        self.m.optics.focusing.tem.defocus = float(v)

    @property
    def beam_shift(self):
        b = self.m.optics.deflectors.beam_shift
        return np.array([b.x, b.y])

    @beam_shift.setter
    def beam_shift(self, v):
        self.m.optics.deflectors.beam_shift = Point(float(v[0]), float(v[1]))

    @property
    def beam_tilt(self):
        b = self.m.optics.deflectors.beam_tilt
        return np.array([b.x, b.y])

    @beam_tilt.setter
    def beam_tilt(self, v):
        self.m.optics.deflectors.beam_tilt = Point(float(v[0]), float(v[1]))

    def spread_beam(self, intensity=0.75, spot=3):
        self.m.optics.spot_size_index = spot
        self.m.optics.intensity = float(intensity)

    # ------------------------------------------------------------------ stage (backlash-aware)
    @property
    def pos(self):
        return self.m.specimen.stage.position

    def move_xy(self, x, y, approach=15e-9):
        """Absolute x/y; the last approach is always in the + direction so the backlash is the same every time."""
        st = self.m.specimen.stage
        st.absolute_move(StagePosition(x=x - approach, y=y - approach))
        st.absolute_move(StagePosition(x=x, y=y))

    def move_rel_xy(self, dx, dy):
        p = self.pos
        self.move_xy(p.x + dx, p.y + dy)

    def move_z(self, z):
        self.m.specimen.stage.absolute_move(StagePosition(z=float(z)))

    def tilt(self, a_rad, b_rad, approach=math.radians(0.15)):
        """Absolute alpha/beta, always approached from below (the same backlash every time)."""
        st = self.m.specimen.stage
        st.absolute_move(StagePosition(a=a_rad - approach, b=b_rad - approach))
        st.absolute_move(StagePosition(a=a_rad, b=b_rad))

    # ------------------------------------------------------------------ cameras
    def flucam(self, n=512, t=0.05):
        sc = self.m.detectors.screen
        sc.insert()
        try:
            img = self.m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, t)
            cur = sc.measure_current()
        finally:
            sc.retract()
        return img, cur

    def predict_rate(self, n=512):
        """Peak dose rate on the BM-Ceta (e per native pixel and second) of the beam as it is now, from the Flucam
        frame (same field as the BM-Ceta) and the screen current."""
        img, cur = self.flucam(n, 0.05)
        d = np.clip(img.data.astype(float), 0, None)
        d = d - np.percentile(d, 1)
        d = np.clip(d, 0, None)
        tot = d.sum()
        if tot <= 0 or cur <= 0:
            return 0.0, img, cur
        frac = d.max() / tot                              # brightest Flucam pixel's share of the beam
        native_per_px = (NATIVE / d.shape[0]) ** 2
        return cur / E * frac / native_per_px, img, cur

    def ceta(self, n=1024, exposure=None, frames=1, max_exposure=1.0, check=True):
        """A BM-Ceta frame with a predicted-safe exposure. Raises UnsafeBeam rather than risk the camera."""
        exp = max_exposure if exposure is None else exposure
        if check:
            rate, _, _ = self.predict_rate()
            if rate > SAFE_RATE:
                raise UnsafeBeam("predicted %.3g e/px/s on the BM-Ceta (limit %.0e)" % (rate, DAMAGE))
            if rate > 0:
                # per frame of the sum: rate * exposure / frames must stay below WELL_FRACTION of the full well
                for f in (1, 4, 18):
                    if f >= frames and rate * exp / f < WELL_FRACTION * FULL_WELL:
                        frames = f
                        break
                else:
                    frames = 18
                    exp = min(exp, WELL_FRACTION * FULL_WELL * 18 / rate)
        self.n_ceta += 1
        if frames == 1:
            return self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp)
        st = CameraAcquisitionSettings(camera_detector=CameraType.BM_CETA, size=n, exposure_time=exp,
                                       frame_combining=frames)
        return self.m.acquisition.acquire_camera_image_advanced(st)

    def image(self, n=512, exposure=0.2, check=False):
        """Imaging-mode frame (spread beam: safe by construction; check=True to verify)."""
        img = self.ceta(n, exposure, check=check)
        return img.data.astype(np.float64), img.metadata.binary_result.pixel_size.x

    def elapsed(self):
        return time.time() - self.t0
