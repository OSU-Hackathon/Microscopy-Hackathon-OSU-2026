"""Stages 5-6: nano-beam diffraction on the centred particle, then the zone-axis tilt. Vendor AutoScript calls only.

5  converge:   spot 9, Flucam (screen in) at the imaging magnification: find crossover, open the beam to a disc of
               ~20 nm radius, centre it on the screen centre (= the particle, centred by stage 3) with beam shift.
   diffraction: projector to diffraction; screen current and the Flucam disc give the BM-Ceta dose rate per native
               pixel at each camera length; pick the longest camera length that shows the whole zero-order zone
               (field >= 40 mrad) below 45 % of the damage rate; exposure per frame at half the full well.
   beam tilt:  the spot lattice's origin sits tau (beam tilt off the objective axis) from the central beam; null it
               with the beam-tilt deflector, so a symmetric pattern means a zone axis along the optic axis.
6  zone axis:  three patterns (base, +d alpha, +d beta) fitted jointly (diffraction.fit_joint) give the crystal tilt
               c0; tilt by the stage to null it; repeat with smaller d until the correction is below ~0.5 mrad.

The camera is only ever exposed in diffraction after the dose-rate estimate; the Flucam takes every look at the beam.
"""
from __future__ import annotations

import math

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, Point
from scipy import ndimage as ndi

from . import diffraction as D
from .scope import DAMAGE_RATE, FULL_WELL, NATIVE_PX, Scope, wavelength

E_CHARGE = 1.602176634e-19


class NanoBeamError(RuntimeError):
    pass


def disc(a: np.ndarray):
    """The beam disc on a Flucam frame: dict(row, col, r (area radius), rmaj, rmin (from second moments; = R for a
    round disc of radius R), peak, cut (touches the edge of the round screen)), all in px, or None."""
    n = a.shape[0]
    s = ndi.gaussian_filter(a.astype(np.float64), 1.5)
    s = s - np.median(s)
    pk = float(s.max())
    if pk < 15:                                   # Flucam read noise is ~2 counts
        return None
    mk = s > 0.5 * pk
    lab, k = ndi.label(mk)
    if k == 0:
        return None
    j = int(np.argmax(ndi.sum(s, lab, index=np.arange(1, k + 1)))) + 1
    rr, cc = np.nonzero(lab == j)
    if len(rr) < 3:
        return None
    r0, c0 = float(rr.mean()), float(cc.mean())
    ev = np.linalg.eigvalsh(np.cov(np.stack([rr, cc])) + np.eye(2) / 12)
    rmaj, rmin = 2 * math.sqrt(max(ev[1], 0)), 2 * math.sqrt(max(ev[0], 0))
    cut = bool(np.hypot(rr - n / 2, cc - n / 2).max() > 0.48 * n)
    return dict(row=r0, col=c0, r=math.sqrt(len(rr) / math.pi), rmaj=rmaj, rmin=rmin, peak=pk, cut=cut)


class NanoBeam:
    BS_MAX = 3e-6                     # m: total beam shift kept within the deflector's useful range

    def __init__(self, sc: Scope, recentre=None, spot=9, target_r_nm=20.0, rate_frac=0.45, min_field_mrad=40.0,
                 frames=4, fw_frac=0.5, size=1024):
        """recentre: callable that centres the particle with the stage in imaging with the spread beam (stage 3's
        recenter_fine); returns True when it is centred."""
        self.sc, self.m = sc, sc.m
        self.recentre = recentre
        self.v_work = None
        self.spot, self.target_r_nm = spot, target_r_nm
        self.rate_frac, self.min_field_mrad = rate_frac, min_field_mrad
        self.frames, self.fw_frac, self.size = frames, fw_frac, size
        self.flu_exp = 0.05
        self.saved = None
        self.lam = wavelength(getattr(sc, "_ht", None) or 300e3)
        self.J_bs = None                             # Flucam px per m of beam shift, at the present magnification
        self.J_bt = None                             # tau change (rad) per rad of beam tilt
        self.exposure = None
        self.n_patterns = 0
        self.debug_dir = None                        # development: save every pattern here
        # the joint fit models tau (c = tau - t), so nulling it is not needed for the orientation (measured: 0.35
        # mrad from the zone with tau = 3.2 mrad left in); its calibration also moves the beam off the particle
        # through misaligned pivot points
        self.do_null_tau = False

    # ------------------------------------------------------------------ state
    def save(self):
        m = self.m
        self.saved = dict(intensity=m.optics.intensity, spot=m.optics.spot_size_index, mag=self.sc.mag)

    def restore_imaging(self):
        """Imaging mode with the saved spread beam at the saved magnification, screen up (the BM-Ceta needs it)."""
        m = self.m
        m.optics.projector_mode = ProjectorMode.IMAGING
        if self.saved:
            m.optics.spot_size_index = self.saved["spot"]
            m.optics.intensity = self.saved["intensity"]
            self.sc.set_mag(self.saved["mag"])
        try:
            m.detectors.screen.retract()
        except Exception:
            pass

    # ------------------------------------------------------------------ Flucam
    def flu(self, n=512):
        """Flucam frame with the screen in; exposure adapted so a disc peak is well above the noise (a frame
        the beam may sit on thick film: up to 1 s)."""
        m = self.m
        if "insert" not in str(m.detectors.screen.position).lower():
            m.detectors.screen.insert()
        for _ in range(4):
            img = m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, self.flu_exp)
            a = np.asarray(img.data, dtype=np.float64)
            pk = float(ndi.gaussian_filter(a, 1.5).max() - np.median(a))
            if pk < 300 and self.flu_exp < 1.0:
                self.flu_exp = min(1.0, self.flu_exp * 4)
                continue
            if pk > 30000 and self.flu_exp > 0.002:
                self.flu_exp = max(0.002, self.flu_exp / 4)
                continue
            break
        return a, float(img.metadata.binary_result.pixel_size.x)

    def look(self):
        a, px = self.flu()
        self._px = px
        return disc(a), px, a.shape[0]

    def beam_disc(self):
        """A whole disc (not cut by the screen edge) or an error."""
        d, px, n = self.look()
        if d is None or d["cut"]:
            raise NanoBeamError("no whole beam disc on the Flucam")
        return d, px, n

    # ------------------------------------------------------------------ beam shift
    target_m = None                   # (col, row) m from the Flucam centre to aim at (the particle's residual offset)

    def _err(self, d, n, px=None):
        tc = tr = 0.0
        if self.target_m is not None and px:
            tc, tr = self.target_m[0] / px, self.target_m[1] / px
        return np.array([n / 2 - 0.5 + tc - d["col"], n / 2 - 0.5 + tr - d["row"]])

    def _calibrate_bs(self, d, px):
        m = self.m
        step = float(np.clip(0.6 * d["r"] * px, 50 * px, 90 * px))   # well above the centroid noise (specimen under the beam)
        b0 = m.optics.deflectors.beam_shift
        cols = []
        for dx, dy in ((step, 0.0), (0.0, step)):
            m.optics.deflectors.beam_shift = Point(b0.x + dx, b0.y + dy)
            d1, _, _ = self.look()
            if d1 is None:
                m.optics.deflectors.beam_shift = b0
                raise NanoBeamError("beam shift calibration: beam lost")
            cols.append([(d1["col"] - d["col"]) / step, (d1["row"] - d["row"]) / step])
        m.optics.deflectors.beam_shift = b0
        J = np.array(cols).T                                         # [dcol, drow] = J @ [dx, dy]
        scale = math.sqrt(abs(np.linalg.det(J))) * px                # specimen m per m of beam shift
        self.sc.log("beam shift calibration", mag=self.sc.mag, scale=round(scale, 3), step_px=round(step / px, 1))
        if scale < 0.02:
            raise NanoBeamError("beam shift calibration: no clear response (scale %.3g)" % scale)
        self.J_bs = J

    def _step_centre(self, d, n, max_frac=0.35):
        """One beam-shift step towards the Flucam centre, at most max_frac of the frame, total shift clamped."""
        err = self._err(d, n, getattr(self, '_px', None))
        e = err * min(1.0, max_frac * n / max(np.hypot(*err), 1e-9))
        dd = np.linalg.solve(self.J_bs, e)
        b = self.m.optics.deflectors.beam_shift
        self.m.optics.deflectors.beam_shift = Point(float(np.clip(b.x + dd[0], -self.BS_MAX, self.BS_MAX)),
                                                    float(np.clip(b.y + dd[1], -self.BS_MAX, self.BS_MAX)))

    def centre_beam(self, tol_px=1.5, max_iter=6):
        """Beam shift until the disc is on the Flucam centre (stage 3 centred the particle on the camera centre).
        The Flucam sees the beam through the specimen, so a small disc's centroid jitters by a few px with what lies
        under it: best effort, keeping the best position; a step that moves the disc away triggers one
        recalibration. Raises only when the beam is lost."""
        d, px, n = self.look()
        if d is None:
            raise NanoBeamError("centre_beam: no beam at %g x" % self.sc.mag)
        if self.J_bs is None:
            self._calibrate_bs(d, px)
        err = self._err(d, n, px)
        best = (np.hypot(*err), self.m.optics.deflectors.beam_shift, d)
        recal = False
        for _ in range(max_iter):
            if best[0] < tol_px:
                break
            self._step_centre(d, n)
            d1, px, n = self.look()
            if d1 is None:
                self.m.optics.deflectors.beam_shift = best[1]
                d = best[2]
                if recal:
                    break
                recal = True
                self._calibrate_bs(d, px)
                continue
            e1 = np.hypot(*self._err(d1, n, px))
            if e1 < best[0]:
                best = (e1, self.m.optics.deflectors.beam_shift, d1)
            elif e1 > 0.8 * best[0] and not recal and best[0] > 4 * tol_px:
                recal = True
                self.m.optics.deflectors.beam_shift = best[1]
                d1, px, n = self.look()
                self._calibrate_bs(d1, px)
            d = d1
        self.m.optics.deflectors.beam_shift = best[1]
        d = best[2]
        self.sc.log("beam centred", mag=self.sc.mag, off_px=round(float(best[0]), 1), rmaj_nm=round(d["rmaj"] * px * 1e9, 1))
        return d, px, n

    def find_beam(self, mags=(11500, 46000), work_mag=None):
        """Bring the beam onto the Flucam centre: look at low magnification first (the beam walks by microns with
        intensity, and with beam tilt about misaligned pivot points), centre it there, then again at each higher
        magnification up to work_mag. The beam-shift response is calibrated at every magnification."""
        sc = self.sc
        work_mag = work_mag or sc.mag
        found = False
        for mg in sorted(mags):
            if mg >= work_mag:
                break
            sc.set_mag(mg)
            d, px, n = self.look()
            if d is None and not found:
                continue
            if d is None:
                raise NanoBeamError("beam lost at %g x" % mg)
            found = True
            self.J_bs = None
            self.centre_beam()
        sc.set_mag(work_mag)
        self.J_bs = None
        return self.centre_beam()

    def beam_size(self, v=None, max_off=0.15):
        """Major radius (nm) of the beam at intensity v, from one Flucam frame, re-centring first when the beam has
        walked off (nan: no whole disc)."""
        if v is not None:
            self.m.optics.intensity = float(v)
        for _ in range(3):
            d, px, n = self.look()
            if d is None:
                return float("nan")
            if self.J_bs is not None and np.hypot(*self._err(d, n, px)) > max_off * n:
                self._step_centre(d, n)
                continue
            break
        return float("nan") if d is None or d["cut"] else d["rmaj"] * px * 1e9

    def beam_shape(self):
        """(rmaj, rmin) nm of the beam now (re-centred first if it walked off), or None."""
        self.beam_size()
        d, px, n = self.look()
        if d is None or d["cut"]:
            return None
        return d["rmaj"] * px * 1e9, d["rmin"] * px * 1e9

    def stigmate_round(self, step=0.03, min_step=0.002, max_evals=40):
        """Condenser stigmator just off crossover: a residual astigmatism makes the beam an ellipse there (ellipticity
        ~ 2 dz / zc, very sensitive); pattern search for the roundest beam."""
        st = self.m.optics.stigmators

        def ell():
            sh = self.beam_shape()
            return 9.0 if sh is None else sh[0] / max(sh[1], 0.3)
        best = ell()
        e0, evals = best, 0
        while step >= min_step and evals < max_evals and best > 1.05:
            improved = False
            for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
                p = st.condenser_stigmator
                st.condenser_stigmator = Point(p.x + dx, p.y + dy)
                e = ell(); evals += 1
                if e < best * 0.98:
                    best, improved = e, True
                    break
                st.condenser_stigmator = p
            if not improved:
                step /= 2
        p = st.condenser_stigmator
        self.sc.log("stigmator (round beam)", stig=(round(p.x, 4), round(p.y, 4)), rmaj_over_rmin=(round(e0, 2), round(best, 2)),
                    evals=evals)

    # ------------------------------------------------------------------ 5a converge (imaging)
    def _crossover(self, centre, half, step):
        vs = np.arange(centre + half, centre - half - 1e-9, -step)
        rs = np.array([self.beam_size(v) for v in vs])
        if not np.isfinite(rs).any():
            return None, None
        k = int(np.nanargmin(rs))
        return float(vs[k]), float(rs[k])

    def stigmate(self, step=0.2, min_step=0.01, max_evals=40):
        """Condenser stigmator at crossover: with astigmatism the smallest round beam is the circle of least
        confusion between two line foci, of radius ~ alpha dz; pattern search on the stigmator for the smallest
        major radius."""
        st = self.m.optics.stigmators
        best = self.beam_size()
        best = best if best == best else 1e9
        r_start, evals = best, 0
        while step >= min_step and evals < max_evals:
            improved = False
            for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
                p = st.condenser_stigmator
                st.condenser_stigmator = Point(p.x + dx, p.y + dy)
                r = self.beam_size(); evals += 1
                if r == r and r < best * 0.97:
                    best, improved = r, True
                    break
                st.condenser_stigmator = p
            if not improved:
                step /= 2
        p = st.condenser_stigmator
        self.sc.log("condenser stigmator", stig=(round(p.x, 3), round(p.y, 3)), rmaj_nm=(round(r_start, 1), round(best, 1)),
                    evals=evals)
        return best

    def converge(self, v_start=0.56, v_stop=0.40, step=0.01, find_mag=11500, stig_mag=46000, fine_mag=140000,
                 round_dv=0.004, up_step=0.0002):
        """Spot 9 nano-beam on the Flucam:
        1 crossover search at low magnification (the beam walks by microns with intensity; kept centred on the way);
        2 condenser stigmator at crossover (smallest major radius: the circle of least confusion shrinks with the
          astigmatism);
        3 condenser stigmator for a round beam just off crossover (crossover + round_dv, where the residual
          astigmatism makes a clear ellipse, monotonic in it);
        4 crossover again, finely, then up the over-focus branch in small steps to the target radius at the working
          magnification, beam centred."""
        m, sc = self.m, self.sc
        work_mag = sc.mag
        m.optics.projector_mode = ProjectorMode.IMAGING
        m.optics.spot_size_index = self.spot
        sc.set_mag(find_mag)
        self.J_bs = None
        vs, rs = [], []
        v = v_start
        while v >= v_stop - 1e-9:                                    # 1 coarse sweep down through crossover
            m.optics.intensity = float(v)
            if self.J_bs is None:
                d, px, n = self.look()
                if d is not None and d["r"] < 0.3 * n:
                    try:
                        self._calibrate_bs(d, px)
                    except NanoBeamError:
                        self.J_bs = None
            r = self.beam_size() if self.J_bs is not None else float("nan")
            vs.append(v); rs.append(r)
            ok = [x for x in rs if x == x]
            if len(ok) >= 3 and ok[-1] > min(ok) * 1.5 and ok[-2] > min(ok) * 1.2:
                break
            v -= step
        rs = np.array(rs)
        if not np.isfinite(rs).any():
            raise NanoBeamError("crossover search: no beam disc at %g x" % find_mag)
        v0 = float(vs[int(np.nanargmin(rs))])
        m.optics.intensity = v0                                      # 2 stigmator at crossover
        self.find_beam(mags=(find_mag,), work_mag=stig_mag)
        v0 = self._crossover(v0, step, step / 4)[0] or v0
        m.optics.intensity = v0
        self.stigmate()
        v0 = self._crossover(v0, step / 2, step / 10)[0] or v0
        m.optics.intensity = v0 + round_dv                           # 3 round beam just off crossover
        self.find_beam(mags=(stig_mag,), work_mag=fine_mag)
        self.stigmate_round()
        v0, r0 = self._crossover(v0, 0.003, 0.0003)                  # 4 fine crossover, then the target radius
        if v0 is None:
            raise NanoBeamError("crossover lost after stigmation")
        m.optics.intensity = v0
        self.find_beam(mags=(fine_mag,), work_mag=work_mag)
        prev = (v0, self.beam_size(v0))
        v, r = prev
        for _ in range(60):
            if r == r and r >= self.target_r_nm:
                break
            v = v + up_step
            r = self.beam_size(v)
            if r == r and r < self.target_r_nm:
                prev = (v, r)
        if r == r and prev[1] == prev[1] and r > prev[1] and v > prev[0]:
            v = prev[0] + (v - prev[0]) * (self.target_r_nm - prev[1]) / (r - prev[1])
        m.optics.intensity = float(v)
        d, px, n = self.centre_beam()
        self.v_work = float(v)
        self.J_work = self.J_bs
        sc.log("converge", crossover=round(v0, 5), r_min_nm=round(r0, 1), intensity=round(v, 5),
               rmaj_nm=round(d["rmaj"] * px * 1e9, 1), rmin_nm=round(d["rmin"] * px * 1e9, 1))
        return v, d["rmaj"] * px * 1e9

    # ------------------------------------------------------------------ 5b diffraction and camera settings
    def to_diffraction(self):
        m, sc = self.m, self.sc
        m.optics.projector_mode = ProjectorMode.DIFFRACTION
        cl0 = m.optics.camera_length.value.nominal
        d, px, n = self.beam_disc()
        field0 = px * self.lam * n * 1e3                     # mrad across (pixel size is 1/m in diffraction)
        current = float(m.detectors.screen.measure_current())
        r_nat = max(d["r"], 1.0) * NATIVE_PX / n
        rate0 = current / E_CHARGE / (math.pi * r_nat ** 2)  # e / native px / s in the central disc at cl0
        avail = list(m.optics.camera_length.available_values)
        safe = [v for v in avail if rate0 * (cl0 / v.nominal) ** 2 < self.rate_frac * DAMAGE_RATE]
        if not safe:
            raise NanoBeamError("no camera length keeps the central disc below %.0f%% of the damage rate (%.3g e/px/s at %g mm)"
                                % (100 * self.rate_frac, rate0, cl0 * 1e3))
        wide = [v for v in safe if field0 * cl0 / v.nominal >= self.min_field_mrad]
        cl = max(wide, key=lambda v: v.nominal) if wide else min(safe, key=lambda v: v.nominal)
        m.optics.camera_length.value = cl
        # re-measure at the chosen camera length (the disc in px and the rate change with it)
        d, px, n = self.beam_disc()
        r_nat = max(d["r"], 1.0) * NATIVE_PX / n
        rate = current / E_CHARGE / (math.pi * r_nat ** 2)
        if rate >= self.rate_frac * DAMAGE_RATE * 1.3:
            raise NanoBeamError("dose rate %.3g at %g mm above the limit" % (rate, cl.nominal * 1e3))
        self.rate = rate
        self.exposure = float(np.clip(self.fw_frac * FULL_WELL * self.frames / rate, 0.005, 2.0))
        self.field_mrad = px * self.lam * n * 1e3
        sc.log("diffraction", cl_mm=round(cl.nominal * 1e3), field_mrad=round(self.field_mrad, 1),
               current_nA=round(current * 1e9, 4), rate=round(rate), exposure=round(self.exposure, 3), frames=self.frames)
        m.detectors.screen.retract()

    def pattern(self) -> D.Pattern:
        m = self.m
        if m.optics.projector_mode != ProjectorMode.DIFFRACTION or self.exposure is None:
            raise NanoBeamError("pattern(): not set up for diffraction")
        try:
            m.detectors.screen.retract()
        except Exception:
            pass
        st = CameraAcquisitionSettings(camera_detector=CameraType.BM_CETA, size=self.size,
                                       exposure_time=self.exposure, frame_combining=self.frames)
        img = m.acquisition.acquire_camera_image_advanced(st)
        self.n_patterns += 1
        px = float(img.metadata.binary_result.pixel_size.x)
        data = np.asarray(img.data, dtype=np.float64)
        if self.debug_dir:
            p = self.sc.pos
            np.savez_compressed("%s/pat%03d.npz" % (self.debug_dir, self.n_patterns), pat=data.astype(np.float32),
                                px=px, a=p.a, b=p.b)
        return D.Pattern(data, px * self.lam, self.lam)

    def nodes(self) -> D.Nodes | None:
        return D.pattern_nodes(self.pattern())

    # ------------------------------------------------------------------ 5c beam tilt: null tau
    def null_tau(self, tol=0.2e-3, step=1.5e-3, max_iter=3, tau_max=6e-3, min_spots=5):
        """Null the beam tilt off the objective axis (tau, the spot lattice's origin from the central beam) with
        the beam-tilt deflector. Guarded: a clean single-crystal lattice, a plausible tau, a well-conditioned
        response, and every correction must reduce |tau| (else it is undone)."""
        m, sc = self.m, self.sc
        nd = self.nodes()
        if nd is None or nd.n_spots < min_spots or np.hypot(*nd.tau) > tau_max:
            sc.log("beam tilt: skipped (no clean lattice)", spots=None if nd is None else nd.n_spots,
                   tau_mrad=None if nd is None else nd.tau * 1e3)
            return None
        tau = nd.tau
        b_start = m.optics.deflectors.beam_tilt
        if self.J_bt is None:
            cols = []
            for dx, dy in ((step, 0.0), (0.0, step)):
                m.optics.deflectors.beam_tilt = Point(b_start.x + dx, b_start.y + dy)
                n1 = self.nodes()
                m.optics.deflectors.beam_tilt = b_start
                if n1 is None or n1.n_spots < min_spots:
                    sc.log("beam tilt: lattice lost during calibration")
                    return tau
                cols.append((n1.tau - tau) / step)
            J = np.array(cols).T
            sv = np.linalg.svd(J, compute_uv=False)
            if not (0.3 < sv[1] and sv[0] < 3.0):
                sc.log("beam tilt: calibration not usable", J=np.round(J, 2))
                return tau
            self.J_bt = J
        tau0 = tau.copy()
        for _ in range(max_iter):
            if np.hypot(*tau) < tol:
                break
            d = -np.linalg.solve(self.J_bt, tau)
            d = d * min(1.0, 5e-3 / max(np.hypot(*d), 1e-12))
            b = m.optics.deflectors.beam_tilt
            m.optics.deflectors.beam_tilt = Point(b.x + float(d[0]), b.y + float(d[1]))
            nd = self.nodes()
            if nd is None or np.hypot(*nd.tau) > 0.8 * np.hypot(*tau):
                m.optics.deflectors.beam_tilt = b
                break
            tau = nd.tau
        sc.log("beam tilt", tau0_mrad=tau0 * 1e3, tau_mrad=tau * 1e3, J=np.round(self.J_bt, 2))
        return tau

    # ------------------------------------------------------------------ relocate
    def relocate(self):
        """Put the nano-beam back on the particle: the specimen drifts after magnification changes (thermal) and
        moves when the stage tilts. Spread beam in imaging, stage recentring on the particle, then the nano-beam at
        the working intensity centred on the Flucam (= camera) centre. Leaves imaging mode."""
        m, sc = self.m, self.sc
        m.optics.projector_mode = ProjectorMode.IMAGING
        ok = True
        if self.recentre is not None:
            try:
                m.detectors.screen.retract()
            except Exception:
                pass
            m.optics.spot_size_index = self.saved["spot"]
            m.optics.intensity = self.saved["intensity"]
            ok = bool(self.recentre())
            # aim at the particle where the last 330 kx frame saw it (same view as the Flucam at that magnification)
            self.target_m = getattr(sc, "particle_off_m", None)
        m.optics.spot_size_index = self.spot
        m.optics.intensity = self.v_work
        self.J_bs = getattr(self, "J_work", None)
        self.centre_beam()
        sc.log("relocated", particle_centred=ok)
        return ok

    def diffraction_mode(self):
        self.m.optics.projector_mode = ProjectorMode.DIFFRACTION
        try:
            self.m.detectors.screen.retract()
        except Exception:
            pass

    # ------------------------------------------------------------------ 6 zone axis
    def tilt_by(self, da, db):
        p = self.sc.pos
        self.sc.tilt_to(a=p.a + da, b=p.b + db)

    def measure_c(self, d_deg, both=True):
        """Patterns at the present tilt and at offsets of d_deg in alpha and beta (both signs with both), fitted
        jointly: (c0 rad, score, info)."""
        p = self.sc.pos
        a0, b0 = p.a, p.b
        d = math.radians(d_deg)
        offs = [(0.0, 0.0), (d, 0.0), (0.0, d)] + ([(-d, 0.0), (0.0, -d)] if both else [])
        nds, used = [], []
        for da, db in offs:
            if (da, db) != (0.0, 0.0):
                self.sc.tilt_to(a=a0 + da, b=b0 + db)
            nd = self.nodes()
            if nd is not None:
                nds.append(nd)
                used.append((da, db))
        self.sc.tilt_to(a=a0, b=b0)
        if len(nds) < 3 or used[0] != (0.0, 0.0):
            return None, 0.0, {"patterns": len(nds)}
        c, sc_, T, per = D.fit_joint(nds, np.array(used))
        return c, sc_, {"T_nm": round(T * 1e9, 1), "per": np.round(per, 2), "tau_mrad": nds[0].tau * 1e3,
                        "spots": [n.n_spots for n in nds]}

    def zone_axis(self, max_iter=8, done_mrad=0.8, min_score=0.6, relocate_deg=0.4, prior_zero=True):
        """Tilt the crystal onto its zone axis.
        Prior: the specimen is mounted a few degrees off axis and faceted particles lie flat on the film, so a
        low-index zone is usually near the film normal: start at alpha = beta = 0 (prior_zero).
        Loop: measure c (joint fit of five patterns: +-d in alpha and beta), tilt to null it, relocate the beam on
        the particle after larger tilts. Trust region: the first step up to 8 deg, later ones up to max(1 deg, twice
        the last estimate); a step after which |c| grows is undone and the trust region halved. The best tilt seen
        (smallest |c| with a good fit) is kept."""
        sc = self.sc
        A = D.stage_to_c(np.eye(2)).T                       # columns: c change per rad of alpha, of beta
        if prior_zero:
            p = sc.pos
            if math.degrees(math.hypot(p.a, p.b)) > relocate_deg:
                sc.tilt_to(a=0.0, b=0.0)
                self.relocate()
                self.diffraction_mode()
        best = None                                          # (|c|, a, b, c)
        last, retried, shrink = None, False, 1.0
        for it in range(max_iter):
            d_deg = 1.5 if last is None or last > 30e-3 else (0.8 if last > 8e-3 else 0.4)
            c, score, info = self.measure_c(d_deg)
            p = sc.pos
            if c is None or score < min_score:
                sc.log("zone axis: weak fit", it=it, score=round(score, 3), **{k: v for k, v in info.items() if k != "per"})
                if retried:
                    if best is not None:
                        sc.tilt_to(a=best[1], b=best[2])
                    break
                retried = True
                self.relocate()
                self.diffraction_mode()
                continue
            retried = False
            mag = float(np.hypot(*c))
            sc.log("zone axis", it=it, d_deg=d_deg, c_mrad=c * 1e3, mis_mrad=round(mag * 1e3, 2), score=round(score, 3),
                   alpha_deg=round(math.degrees(p.a), 3), beta_deg=round(math.degrees(p.b), 3),
                   **{k: v for k, v in info.items() if k != "per"})
            if best is not None and mag > 1.2 * best[0] and mag > 2e-3:
                # the last step made it worse: back to the best tilt, smaller steps from there
                shrink *= 0.5
                sc.log("zone axis: step made it worse; back to the best tilt", shrink=shrink)
                sc.tilt_to(a=best[1], b=best[2])
                self.relocate()
                self.diffraction_mode()
                c, mag = best[3], best[0]
                p = sc.pos
            elif best is None or mag < best[0]:
                best = (mag, p.a, p.b, c)
            if mag < done_mrad * 1e-3:
                break
            dab = np.linalg.solve(A, -c)
            lim = (math.radians(8.0) if last is None else max(math.radians(1.0), 2 * last)) * shrink
            s = min(1.0, lim / max(np.hypot(*dab), 1e-12))
            self.tilt_by(float(dab[0] * s), float(dab[1] * s))
            last = mag
            if math.degrees(np.hypot(*dab) * s) > relocate_deg:
                self.relocate()
                self.diffraction_mode()
        if best is not None:
            p = sc.pos
            if abs(p.a - best[1]) > 1e-5 or abs(p.b - best[2]) > 1e-5:
                c, score, _ = self.measure_c(0.4)
                if c is None or score < min_score or np.hypot(*c) > best[0]:
                    sc.tilt_to(a=best[1], b=best[2])
            sc.log("zone axis done", best_mis_mrad=round(best[0] * 1e3, 2), alpha_deg=round(math.degrees(sc.pos.a), 3),
                   beta_deg=round(math.degrees(sc.pos.b), 3))
        return best is not None

    # ------------------------------------------------------------------ everything
    def run(self):
        """Stages 5-6 from a particle centred at the imaging magnification. Leaves the microscope in imaging with
        the saved spread beam."""
        self.save()
        ok = False
        try:
            self.converge()
            self.relocate()
            self.to_diffraction()
            if self.do_null_tau:
                self.null_tau()
                self.relocate()                              # beam tilt about misaligned pivots moves the beam
                self.diffraction_mode()
            ok = self.zone_axis()
        except NanoBeamError as e:
            self.sc.log("nano-beam stopped", error=str(e))
        finally:
            self.restore_imaging()
        self.sc.log("nano-beam done", patterns=self.n_patterns, ok=ok)
        return ok
