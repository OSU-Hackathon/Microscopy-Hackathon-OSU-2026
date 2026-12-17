"""Stages 5-6: nano-beam diffraction on the centred particle, then the zone-axis tilt. Vendor AutoScript calls only.

5  nano-beam:  spot 9 at the imaging magnification. The column alignment (align.Column) has left a round beam that
               does not move with intensity or spot size, and knows its crossover and growth, so the intensity for a
               ~20 nm beam is set directly and trimmed by screen current (a few seconds). The beam is aimed at the
               particle where the last camera frame saw it.
   diffraction: projector to diffraction; screen current and the Flucam disc give the BM-Ceta dose rate per native
               pixel at each camera length; pick the longest camera length that shows the whole zero-order zone
               (field >= 40 mrad) below 45 % of the damage rate; exposure per frame at half the full well.
   beam tilt:  (rotation centre, SOP step 14) the spot lattice's origin sits tau (beam tilt off the objective axis)
               from the central beam: read to ~0.02 mrad and nulled with the beam-tilt deflector.
6  zone axis:  five patterns (base, +-d alpha, +-d beta) fitted jointly (diffraction.fit_joint) give the crystal tilt
               c0; tilt by the stage to null it; repeat with smaller d until the correction is below ~1 mrad.

The camera is only ever exposed in diffraction after the dose-rate estimate.
"""
from __future__ import annotations

import math
import time

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, Point

from . import diffraction as D
from . import index as X
from .align import AlignError, Column
from .scope import DAMAGE_RATE, FULL_WELL, NATIVE_PX, Scope, wavelength

E_CHARGE = 1.602176634e-19


class NanoBeamError(RuntimeError):
    pass


class ClusterError(NanoBeamError):
    """More than one crystal under the beam."""


class NanoBeam:
    def __init__(self, sc: Scope, col: Column, recentre=None, spot=9, target_r_nm=12.0, rate_frac=0.45,
                 min_field_mrad=50.0, frames=4, fw_frac=0.4, size=1024):
        """col: the aligned column (align.Column). recentre: callable that centres the particle with the stage in
        imaging with the spread beam (stage 3's recenter_fine); returns True when it is centred."""
        self.sc, self.m, self.col = sc, sc.m, col
        self.recentre = recentre
        self.spot, self.target_r_nm = spot, target_r_nm
        self.spot_max = 11
        self.rate_frac, self.min_field_mrad = rate_frac, min_field_mrad
        self.frames, self.fw_frac, self.size = frames, fw_frac, size
        self.saved = None
        self.lam = wavelength(getattr(sc, "_ht", None) or 300e3)
        self.nb = None                               # the nano-beam (Column.nano_beam)
        self.J_bt = None                             # tau change (rad) per rad of beam tilt
        self.exposure = None
        self.cb = None                               # transmitted beam on the camera (row, col, radius, total)
        self.diff_is = None                          # image-shift value that centres the pattern (diffraction)
        self.n_patterns = 0
        self.debug_dir = None                        # development: save every pattern here
        self.do_null_tau = True
        self.lattices = []                           # phases of the specimen (index.lattices_for): the indexed fallback
        self.core = None                             # (consolidation) index.core_for: an epitaxial core whose axes count
        self.core_hyps = None
        self.reset_particle()

    ok_mrad = 4.0          # a zone-axis estimate above this is "poor"
    ok_idx_mrad = 2.5      # the indexed loop's own estimate accepted up to this (its error ~1-2 mrad)
    rescue_s = 90.0        # time limit of one indexed rescue (then the next particle is the better bet)
    big_nm = 30.0          # from this size the particle's own centre is used for the final centring
    # A zone axis fit for a lattice image has a dense pattern. The fit converges just as well on a high-index axis
    # ([114], [125] of Au: five or six reflections of 0.14 and 0.12 nm spacing, which no image resolves): fewer than
    # min_nodes lattice points inside zolz_mrad (the cell of the locked lattice) and another particle is taken.
    # (Also a ZnO needle axis with reflections of 0.148 and 0.138 nm, 9.2 points.)
    min_nodes = 9.5
    zolz_mrad = 23.6        # radius within which reflections are counted (not self.field_mrad, the camera's field)
    # SOP 15, centre the pattern on the camera with the image-shift coils: off. On this column the coils also move
    # the illuminated area (image-beam shift), so the beam leaves the particle; it needs a compensating beam shift.
    do_centre_pattern = False
    last_attempt = False   # set by the caller: no further particle will be tried

    def reset_particle(self):
        """Forget what belongs to one particle (its lattice, where the crystal sits in the blob)."""
        self.ref_basis = None                        # the crystal's lattice basis (rad), followed in every pattern
        self.tau_last = None
        self.delta_bs = np.zeros(2)                  # beam shift from the blob centre to the crystal
        self.status = "none"                         # ok | cluster | failed
        self.sc.crystal_spec_m = None                # the crystal from the view centre at the end, specimen (x, y) m

    # ------------------------------------------------------------------ state
    def save(self):
        m = self.m
        self.saved = dict(intensity=m.optics.intensity, spot=m.optics.spot_size_index, mag=self.sc.mag)
        i = m.optics.deflectors.image_shift
        self.sc.img_is = (float(i.x), float(i.y))            # the image shift of the imaging mode

    def _shift_for(self, diffraction: bool):
        """The image-shift coils move the picture in imaging and the pattern in diffraction (one value on this
        column): each mode gets its own back when it is entered."""
        v = self.diff_is if diffraction else getattr(self.sc, "img_is", None)
        if v is not None:
            self.m.optics.deflectors.image_shift = Point(float(v[0]), float(v[1]))

    def restore_imaging(self):
        """Imaging mode with the saved spread beam at the saved magnification, screen up (the BM-Ceta needs it)."""
        m = self.m
        m.optics.projector_mode = ProjectorMode.IMAGING
        self._shift_for(False)
        if self.saved:
            m.optics.spot_size_index = self.saved["spot"]
            m.optics.intensity = self.saved["intensity"]
            self.sc.set_mag(self.saved["mag"])
        try:
            m.detectors.screen.retract()
        except Exception:
            pass

    # ------------------------------------------------------------------ 5a nano-beam on the particle
    def setup(self):
        self.nb = self.col.nano_beam(spot=self.spot, radius_nm=self.target_r_nm, mag=330000)
        return self.nb

    def relocate(self):
        """Put the nano-beam on the particle: the specimen drifts after magnification changes (thermal) and moves
        when the stage tilts. Spread beam in imaging, stage recentring on the particle; then the nano-beam again
        (spot and intensity: the aligned beam comes back to the same place, checked on its flanks by screen
        current) and aimed at the particle where the last camera frame saw it. Leaves imaging mode."""
        m, sc, col, nb = self.m, self.sc, self.col, self.nb
        m.optics.projector_mode = ProjectorMode.IMAGING
        self._shift_for(False)
        ok, target = True, None
        if self.recentre is not None:
            try:
                m.detectors.screen.retract()
            except Exception:
                pass
            m.optics.spot_size_index = self.saved["spot"]
            m.optics.intensity = self.saved["intensity"]
            sc.particle_spec_m = None
            ok = bool(self.recentre())
            target = getattr(sc, "particle_spec_m", None)        # the particle from the view centre, specimen (x, y)
        m.optics.spot_size_index = self.spot
        m.optics.intensity = nb["v"]
        if abs(sc.mag - nb["mag"]) < 1:
            # same magnification as the beam's flank tables: check where the beam is by screen current. (After a
            # look at another magnification the check is skipped: going back would kick the specimen thermally.)
            col.screen_in()
            col.Rs = nb["Rs"]
            col.set_bs(nb["c"])
            try:
                nb["c"] = nb["track"].measure()
            except AlignError:
                col.set_bs(nb["c"])
        c = nb["c"]
        if target is not None:
            c = c + np.asarray(target, float)                    # beam shift moves the beam along specimen x, y
        col.set_bs(c + self.delta_bs)
        sc.log("relocated", particle_centred=ok,
               aimed_nm=None if target is None else np.round(np.asarray(target) * 1e9, 1))
        return ok

    def diffraction_mode(self):
        self.m.optics.projector_mode = ProjectorMode.DIFFRACTION
        self._shift_for(True)
        try:
            self.m.detectors.screen.retract()
        except Exception:
            pass

    # ------------------------------------------------------------------ 5b diffraction and camera settings
    def to_diffraction(self):
        """Diffraction mode with safe camera settings. The peak dose rate on the BM-Ceta follows from the screen
        current (total) and a Flucam frame (profile): rate per native pixel at the brightest point. It scales with
        1 / camera length^2. Wanted: a field of at least min_field_mrad (all the zero-order spots the twin renders,
        to 23.6 mrad, with their flanks) below rate_frac of the damage rate; else the widest field that is safe.
        The exposure puts the peak at fw_frac of the full well per frame; the first pattern checks it."""
        m, sc = self.m, self.sc
        m.optics.projector_mode = ProjectorMode.DIFFRACTION
        self._shift_for(True)
        cl0 = m.optics.camera_length.value.nominal
        frac, px, n = self.col.peak_fraction()
        current = float(m.detectors.screen.measure_current())
        rate0 = current / E_CHARGE * frac / (NATIVE_PX / n) ** 2     # e / native px / s at the peak, at cl0
        field0 = px * self.lam * n * 1e3                             # mrad across (pixel size is 1/m in diffraction)
        limit = self.rate_frac * DAMAGE_RATE
        avail = list(m.optics.camera_length.available_values)
        safe = [v for v in avail if rate0 * (cl0 / v.nominal) ** 2 < limit]
        if not safe:
            raise NanoBeamError("no camera length keeps the peak below %.0f%% of the damage rate (%.3g e/px/s at %g mm)"
                                % (100 * self.rate_frac, rate0, cl0 * 1e3))
        wide = [v for v in safe if field0 * cl0 / v.nominal >= self.min_field_mrad]
        # too bright for the wide field: a higher spot number (less current; the central disc keeps its size, so
        # the peak rate falls with the current). The aligned gun shift keeps the beam where it is.
        while not wide and int(m.optics.spot_size_index) < self.spot_max:
            sp = int(m.optics.spot_size_index) + 1
            try:
                m.optics.spot_size_index = sp
            except Exception:
                break
            if int(m.optics.spot_size_index) != sp:             # the column has no higher spot number
                break
            c_new = float(m.detectors.screen.measure_current())
            if c_new <= 0:
                m.optics.spot_size_index = sp - 1
                break
            rate0, current = rate0 * c_new / current, c_new
            self.spot = sp
            safe = [v for v in avail if rate0 * (cl0 / v.nominal) ** 2 < limit]
            wide = [v for v in safe if field0 * cl0 / v.nominal >= self.min_field_mrad]
        if not safe:
            raise NanoBeamError("no safe camera length")
        cl = max(wide, key=lambda v: v.nominal) if wide else min(safe, key=lambda v: v.nominal)
        if cl.nominal != cl0 or self.spot != self.nb["spot"]:
            self.nb["spot"] = self.spot
            m.optics.camera_length.value = cl
            frac, px, n = self.col.peak_fraction()                   # measured again at the camera length used
        rate = current / E_CHARGE * frac / (NATIVE_PX / n) ** 2
        if rate >= 1.5 * limit:
            raise NanoBeamError("dose rate %.3g at %g mm above the limit" % (rate, cl.nominal * 1e3))
        self.rate = rate
        self.exposure = float(np.clip(self.fw_frac * FULL_WELL * self.frames / rate, 0.005, 2.0))
        self.field_mrad = px * self.lam * n * 1e3
        self._check_exposure = True
        sc.log("diffraction", cl_mm=round(cl.nominal * 1e3), field_mrad=round(self.field_mrad, 1), wide=bool(wide),
               spot=self.spot,
               current_nA=round(current * 1e9, 4), rate=round(rate), exposure=round(self.exposure, 3), frames=self.frames)
        m.detectors.screen.retract()

    def run_needle(self, needle: dict):
        """Stages 5-6 on a needle whose midpoint is centred (zalib.needle.centre_needle): the beam across the needle
        by its diffraction signal, rotation about the needle axis to the richest pattern, then the zone-axis loop.
        The crystal is followed by its lattice only (an image of a needle says nothing about where along it the
        beam is). self.status as in run()."""
        from . import needle as N
        self.save()
        self.reset_particle()
        ok = False
        rec, self.recentre = self.recentre, None
        try:
            if self.nb is None:
                self.setup()
            self.sc.particle_size_nm = float(needle["W_nm"])
            self.relocate()                                  # the nano-beam at the centre of the view
            if self.exposure is not None:
                self.diffraction_mode()
            self.reference_beam(setup=self.exposure is None)
            if not N.across(self, needle):
                raise NanoBeamError("no diffraction signal on the needle")
            self.tau_nulled = False
            N.row_search(self, needle)
            N.across(self, needle, half_nm=24.0)             # the rotation may have moved it a little
            ok = self.zone_axis(prior_zero=False)
            poor = ok and ((self.best_mis is not None and self.best_mis > self.ok_mrad * 1e-3) or self.sparse_axis()
                           or self.composite_off_axis() or self.core_off_axis())
            if not ok or poor:
                ok, poor = self.rescue(ok, poor)
            if ok:
                self.follow()
                if self.do_null_tau and not self.tau_nulled:
                    # at the axis the pattern is rich enough for the rotation centre. It matters for the centring
                    # that follows: the needle is looked at 8 um out of focus, where a beam 3.6 mrad off the axis
                    # shows it 29 nm from where it is (one run ended with the midpoint 32 nm off for this).
                    self.null_tau()
                self.status = "poor" if poor else "ok"
            elif self.status != "far":
                self.status = "failed"
        except ClusterError as e:
            self.status = "cluster"
            self.sc.log("nano-beam: cluster", error=str(e))
        except (NanoBeamError, AlignError) as e:
            self.status = "failed"
            self.sc.log("nano-beam stopped", error=str(e))
        finally:
            self.recentre = rec
            self.restore_imaging()
        self.sc.log("nano-beam done", patterns=self.n_patterns, status=self.status)
        return ok

    def indexed_zone(self):
        """The zone axis of the locked lattice from the specimen's phases (index.zone_from_basis): ([uvw], max
        index, phase) with the lowest index over the phases, or None (no phase, or no match)."""
        if not self.lattices or self.ref_basis is None:
            return None
        best = None
        for L in self.lattices:
            z = X.zone_from_basis(L, self.ref_basis, self.lam * 1e9)
            if z is not None and (best is None or z[1] < best[1]):
                best = (z[0], z[1], L)
        return best

    def composite_off_axis(self, max_cost=0.8) -> bool:
        """For a specimen with an epitaxial shell (index.CompositeLattice): josh's loop locks the strong shell
        lattice, whose axes need not be axes of the scored core. A fit of the pattern here with both phases (one
        orientation) gives the nearest core axis: True when it is more than ok_mrad away."""
        Ls = [L for L in self.lattices if getattr(L, "composite", False)]
        if not Ls or self.ref_basis is None:
            return False
        sc = self.sc
        t0_nm = float(getattr(sc, "particle_size_nm", None) or 12.0)
        try:
            r = X.fit_views([self.index_view()], Ls, self.lam * 1e9, t0_nm, log=sc.log)
        except Exception as e:                               # a fit that fails says nothing either way
            sc.log("composite check failed", error=str(e))
            return False
        if r is None or r["cost"] > max_cost:
            return False
        off = r["mis_mrad"] > self.ok_mrad
        sc.log("composite check", zone=r["zone"], mis_mrad=round(r["mis_mrad"], 1), off_axis=off)
        self.composite_fit = r
        return off

    def core_off_axis(self, top=2) -> bool:
        """(consolidation) A core-shell specimen (index.CORE_SHELL): when the locked lattice is a zone of the shell,
        the core orientations it allows (index.core_variants) are scored against this pattern; True (and
        self.core_hyps, best first, for the rescue) when the best one puts no core axis within ok_mrad of the beam."""
        self.core_hyps = None
        cs = self.core
        if cs is None or self.ref_basis is None:
            return False
        sc, lam = self.sc, self.lam * 1e9
        try:
            Lsh, Lco, Lboth = X._lattice(cs["shell"]), X._lattice(cs["core"]), X._lattice(cs["both"])
            zs = X.zone_from_basis(Lsh, self.ref_basis, lam)
            if zs is None:
                return False                                 # not a shell zone: the usual checks decide
            Rsh = X.orientations_from_basis(Lsh, self.ref_basis, lam, zone=zs[0])
            if not Rsh:
                return False
            V = X.core_variants(Rsh[0], zs[0], Lsh, Lco)
            v = self.index_view()
            t_nm = float(getattr(sc, "particle_size_nm", None) or 16.0)
            costs = X.variant_costs(Lboth, lam, v, [x[0] for x in V], t_nm)
        except Exception as e:                               # noqa: BLE001  a failed check says nothing
            sc.log("core check failed", error="%s: %s" % (type(e).__name__, e))
            return False
        order = np.argsort(costs)
        p = sc.pos
        Sn = X.stage_R((p.a, p.b))
        best = V[order[0]]
        # a cube axis of the shell is a core axis whatever the variant ([100], [120] or [001] of hematite)
        off = best[1] > self.ok_mrad
        sc.log("core check", shell_zone=zs[0], variants=len(V), costs=[round(float(costs[k]), 3) for k in order[:4]],
               core_zone=best[2], core_mis_mrad=round(best[1], 1), off_axis=off)
        if off:
            # (consolidation, wide tilt) only a cube axis of the shell: it is a core axis whatever the variant, while
            # the variants' costs hardly differ (0 of 12 runs scored by them). Within the goniometer's own range
            # (index.WIDE_TILT_LIMIT) every crystal has one: none is more than 54.7 deg from the beam
            self.core_hyps = [(0.0, X.cube_axes(Lsh), Sn.T @ Rsh[0])]
        return off

    def sparse_axis(self) -> bool:
        """True when the locked lattice is that of a high-index zone axis (see min_nodes): its cell leaves fewer
        than min_nodes lattice points in the field."""
        if self.ref_basis is None:
            return False
        z = self.indexed_zone()
        if z is not None:
            # the phase is known: the zone itself decides (the score counts every axis with |u|,|v|,|w| <= 3,
            # sparse or not, e.g. Au [113]; the lattice-point count below would reject those)
            if z[1] > 3:
                self.sc.log("zone axis: high-index axis (indexed)", zone=z[0])
            return z[1] > 3
        basis = np.asarray(self.ref_basis, float)
        cell = abs(float(np.linalg.det(basis)))
        nodes = math.pi * (self.zolz_mrad * 1e-3) ** 2 / max(cell, 1e-12)
        if nodes >= self.min_nodes:
            return False
        self.sc.log("zone axis: sparse pattern, a high-index axis", lattice_points_in_field=round(nodes, 1),
                    basis_mrad=np.round(basis * 1e3, 2))
        return True

    def reference_beam(self, setup=False):
        """The transmitted beam with no crystal in it. The beam is moved beside the particle (a few beam radii), and
        a pattern there gives the central beam's place and size on the camera and its undepleted strength. A thick
        crystal near its zone axis empties the transmitted beam into reflections that are then the brightest discs
        of the pattern: the lattice origin (rotation centre) and every excitation error are measured from the beam's
        known place instead. With setup the dose measurement and the first-pattern exposure check are done there
        too, on the undepleted beam. The side with the fewest spots is used (another particle may lie there)."""
        col, sc = self.col, self.sc
        c = col.bs()
        size = float(getattr(sc, "particle_size_nm", None) or 20.0)
        d = max(60.0, 1.5 * size + 3.0 * float(self.nb["r_nm"])) * 1e-9
        best = None
        for k, e in enumerate(((d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d))):
            col.set_bs(c + np.array(e))
            if setup and k == 0:
                self.to_diffraction()
            pat = self.pattern()
            if k == 0 and setup:
                pat = self.pattern()                         # at the checked exposure
            xy, I, (row0, col0, r0), _ = D.find_spots(pat.data)
            if best is None or len(xy) < best[0]:
                best = (len(xy), (row0, col0, r0, D.beam_total(pat.data, row0, col0, r0)))
            if len(xy) <= 1:
                break
        self.cb = best[1]
        if self.do_centre_pattern and self.diff_is is None and best[0] <= 1:
            self.centre_pattern()                            # once, here where nothing but the beam is in the pattern
        col.set_bs(c)
        sc.log("transmitted beam", row_col=np.round(self.cb[:2], 1), radius_px=round(self.cb[2], 1),
               beside_nm=round(d * 1e9), spots_there=best[0])

    def centre_pattern(self, tol_frac=0.03, step=300e-9, max_m=4e-6):
        """Centre the diffraction pattern on the camera (SOP 15). The transmitted beam can sit 10-20 mrad from the
        camera centre (projector misalignment), which puts one side of a 26 mrad half-field off the camera: fewer
        reflections, weaker fits. The image-shift coils move the pattern: two test shifts give the response, one
        move centres the beam. Called beside the particle (the beam is the brightest disc there).
        Not used yet (do_centre_pattern): the pattern is centred to a pixel, but with the shift applied no pattern
        of the particle shows its lattice any more; the coils move the illuminated area too."""
        m, sc = self.m, self.sc
        defl = m.optics.deflectors
        n = self.size
        row0, col0, r0 = self.cb[:3]
        i0 = np.array([defl.image_shift.x, defl.image_shift.y], float)
        off = np.array([n / 2 - row0, n / 2 - col0])
        if np.hypot(*off) < tol_frac * n:
            self.diff_is = (float(i0[0]), float(i0[1]))
            return
        J = np.zeros((2, 2))
        for k, e in enumerate((np.array([step, 0.0]), np.array([0.0, step]))):
            defl.image_shift = Point(float(i0[0] + e[0]), float(i0[1] + e[1]))
            r, c, _ = D.central_beam(self.pattern().data)
            J[:, k] = (np.array([r, c]) - np.array([row0, col0])) / step
        if abs(np.linalg.det(J)) < 1e-3 * float(np.abs(J).max()) ** 2 or not np.isfinite(J).all():
            defl.image_shift = Point(float(i0[0]), float(i0[1]))
            self.diff_is = (float(i0[0]), float(i0[1]))
            sc.log("pattern centring: no response of the pattern to the image shift")
            return
        dlt = np.linalg.solve(J, off)
        dlt *= min(1.0, max_m / max(float(np.hypot(*dlt)), 1e-12))
        v = i0 + dlt
        defl.image_shift = Point(float(v[0]), float(v[1]))
        pat = self.pattern()
        r, c, _ = D.central_beam(pat.data)
        self.diff_is = (float(v[0]), float(v[1]))
        self.cb = (r, c, r0, D.beam_total(pat.data, r, c, r0))
        sc.log("pattern centred", moved_mrad=np.round(off * pat.rad_per_px * 1e3, 1), image_shift_nm=np.round(dlt * 1e9),
               left_px=(round(r - n / 2, 1), round(c - n / 2, 1)))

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
        if getattr(self, "_check_exposure", False):
            # the first pattern: the real peak against the full well, from the camera's gain and binning
            self._check_exposure = False
            try:
                det = img.metadata.imaging_detectors[0]
                per_native = float(det.gain) * float(det.binning.x) * float(det.binning.y)
                fw = float(data.max()) / per_native / self.frames / FULL_WELL
                rate = float(data.max()) / per_native / self.exposure
                if fw > 1.4 * self.fw_frac:
                    # only ever shorter: a central beam weaker than predicted is one a thick crystal has depleted,
                    # and it is back at full strength as soon as the beam is on a thinner one or beside it
                    self.exposure = float(np.clip(self.exposure * self.fw_frac / max(fw, 1e-3), 0.005, 2.0))
                self.sc.log("first pattern", full_well_fraction=round(fw, 2), rate=round(rate),
                            exposure=round(self.exposure, 3))
            except Exception:
                pass
        else:
            # every later pattern: a peak near the full well (the beam came off a thick crystal, a strong reflection)
            # shortens the exposure for the next ones
            try:
                det = img.metadata.imaging_detectors[0]
                per_native = float(det.gain) * float(det.binning.x) * float(det.binning.y)
                fw = float(data.max()) / per_native / self.frames / FULL_WELL
                if fw > 0.75:
                    self.exposure = float(np.clip(self.exposure * self.fw_frac / fw, 0.005, 2.0))
                    self.sc.log("pattern near the full well: shorter exposure", full_well_fraction=round(fw, 2),
                                exposure=round(self.exposure, 3))
            except Exception:
                pass
        if self.debug_dir:
            p = self.sc.pos
            np.savez_compressed("%s/pat%03d.npz" % (self.debug_dir, self.n_patterns), pat=data.astype(np.float32),
                                px=px, a=p.a, b=p.b)
        return D.Pattern(data, px * self.lam, self.lam)

    def nodes(self) -> D.Nodes | None:
        """Lattice nodes of a new pattern. The first pattern with a clear lattice (five or more indexed spots) fixes
        the crystal's lattice, which is then followed in every later pattern, also where it shows hardly any spot.
        If that pattern has a second set of spots off the lattice, there is more than one crystal under the beam."""
        nd = D.pattern_nodes(self.pattern(), ref=self.ref_basis, o_guess=self.tau_last, cb=self.cb)
        if nd is None:
            return None
        if nd.n_spots >= 3:
            self.tau_last = nd.tau
        if self.ref_basis is None and nd.n_spots >= 5:
            if nd.n_extra >= 3 and nd.extra_frac > 0.15:
                raise ClusterError("a second lattice in the pattern: %d spots off the lattice with %.0f%% of its intensity"
                                   % (nd.n_extra, 100 * nd.extra_frac))
            self.ref_basis = nd.basis
            self.sc.log("lattice locked", spots=nd.n_spots, off_lattice=nd.n_extra,
                        basis_mrad=np.round(nd.basis * 1e3, 2))
        return nd

    # ------------------------------------------------------------------ 5c beam tilt: null tau
    def null_tau(self, tol=0.1e-3, max_iter=3, tau_max=5.5e-3, min_spots=7):
        """Rotation centre (SOP 14): null the beam tilt off the objective axis. tau is read from the pattern (the
        spot lattice's origin from the central beam, to ~0.02 mrad) and the beam-tilt deflector moved by minus that:
        the lattice origin follows the beam tilt one to one. With the pivot points aligned the beam stays on the
        particle. Every move must reduce |tau|, else it is undone. Returns the remaining tau, or None."""
        m, sc = self.m, self.sc
        nd = self.nodes()
        few = nd is not None and nd.n_spots < min_spots      # five or six spots: only an error of the usual size
        if nd is None or nd.n_spots < 5 or np.hypot(*nd.tau) > (4.0e-3 if few else tau_max):
            # (only from a rich pattern, and no more than the largest error seen on this column, 4.5 mrad: on a
            # sparse pattern the lattice may be a sublattice and its origin one reflection off, and moving the beam
            # tilt by that spoils every later pattern of the run)
            sc.log("beam tilt: skipped (no clean lattice)", spots=None if nd is None else nd.n_spots,
                   tau_mrad=None if nd is None else nd.tau * 1e3)
            return None
        tau = nd.tau
        tau0 = tau.copy()
        for _ in range(max_iter):
            if np.hypot(*tau) < tol:
                break
            b = m.optics.deflectors.beam_tilt
            cb_before = self.cb
            m.optics.deflectors.beam_tilt = Point(b.x - float(tau[0]), b.y - float(tau[1]))
            if self.cb is not None:
                self.reference_beam()                        # a tilted beam may land elsewhere on the camera
            nd = self.nodes()
            if nd is None or nd.n_spots < 3 or np.hypot(*nd.tau) > 0.7 * np.hypot(*tau):
                m.optics.deflectors.beam_tilt = b
                self.cb = cb_before
                self.tau_last = tau
                sc.log("beam tilt: a move did not reduce tau; undone")
                break
            tau = nd.tau
        self.tau_nulled = bool(np.hypot(*tau) < 0.5e-3)
        sc.log("beam tilt", tau0_mrad=tau0 * 1e3, tau_mrad=tau * 1e3, nulled=self.tau_nulled)
        return tau

    # ------------------------------------------------------------------ 6 zone axis
    def tilt_by(self, da, db):
        p = self.sc.pos
        self.sc.tilt_to(a=p.a + da, b=p.b + db)

    def measure_c(self, d_deg, c_max=0.15):
        """Patterns at the present tilt and at +-d in alpha and in beta for every d of d_deg (a number or several:
        a five- or nine-pattern star), fitted jointly: (c0 rad, score, info)."""
        p = self.sc.pos
        a0, b0 = p.a, p.b
        ds = [math.radians(d) for d in np.atleast_1d(d_deg)]
        offs = [(0.0, 0.0)] + [o for d in ds for o in ((d, 0.0), (0.0, d), (-d, 0.0), (0.0, -d))]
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
        # near the axis the dynamical two-beam curve (thick crystals); far away the kinematic one, which is as good
        # there and much faster over the wide search
        c, sc_, T, per = D.fit_joint(nds, np.array(used), c_max=c_max, model="twobeam" if c_max <= 0.05 else "sinc")
        return c, sc_, {"T_nm": round(T * 1e9, 1), "per": np.round(per, 2), "tau_mrad": nds[0].tau * 1e3,
                        "spots": [n.n_spots for n in nds]}

    def far_search(self, step_deg=3.0, rounds=3):
        """No lattice at this tilt: the crystal is far from a zone axis (a particle that does not lie flat). The few
        spots that are excited lie on a line through the central beam, perpendicular to the direction of the zone
        axis: step the stage by step_deg to either side of that line (around a ring when there is no spot at all)
        and keep the side that shows more of a lattice. True once a lattice with four or more spots is in view."""
        sc = self.sc
        A = D.stage_to_c(np.eye(2)).T
        step = math.radians(step_deg)
        u_prev = None
        for rnd in range(rounds):
            xy, I, _, _ = D.find_spots(self.pattern().data, cb=self.cb)
            p = sc.pos
            base = (p.a, p.b)
            if len(xy):
                g = xy[int(np.argmax(I))]
                n = np.array([-g[1], g[0]]) / max(float(np.hypot(*g)), 1e-9)
                cands = [n, -n]
            else:
                cands = [np.array([math.cos(t), math.sin(t)]) for t in np.arange(6) * math.pi / 3]
            if u_prev is not None:
                cands = [u for u in cands if float(u @ u_prev) > -0.5] or cands     # not straight back
            best = None
            for u in cands:
                dab = np.linalg.solve(A, -u * step)
                sc.tilt_to(a=base[0] + float(dab[0]), b=base[1] + float(dab[1]))
                self.relocate()
                self.diffraction_mode()
                nd = self.nodes()
                found = 0 if nd is None else nd.n_found
                idx = 0 if nd is None else nd.n_spots
                if nd is None:
                    found = len(D.find_spots(self.pattern().data, cb=self.cb)[0])
                sc.log("far search", round=rnd, direction=np.round(u, 2), spots=found, indexed=idx,
                       alpha_deg=round(math.degrees(sc.pos.a), 2), beta_deg=round(math.degrees(sc.pos.b), 2))
                if idx >= 4:
                    return True
                if best is None or (idx, found) > best[0]:
                    best = ((idx, found), (sc.pos.a, sc.pos.b), u)
            if abs(sc.pos.a - best[1][0]) > 1e-5 or abs(sc.pos.b - best[1][1]) > 1e-5:
                sc.tilt_to(a=best[1][0], b=best[1][1])
                self.relocate()
                self.diffraction_mode()
            u_prev = best[2]
        return False

    def tilt_survey(self, step_deg=5.0, n_dir=6, min_indexed=4):
        """(consolidation) No lattice here, and one pattern of a few spots does not name the orientation (the
        indexed fit from it succeeded once in 54 tries). Patterns on a ring of n_dir stage tilts step_deg away
        (about 4 s each): the first one that shows a lattice (min_indexed spots on it) is kept and True returned;
        otherwise back to the start and False: another particle is cheaper than a fit without information."""
        sc = self.sc
        A = D.stage_to_c(np.eye(2)).T
        p0 = sc.pos
        lim = X.TILT_LIMIT
        t0 = time.time()
        for k in range(n_dir):
            th = 2 * math.pi * k / n_dir
            u = np.array([math.cos(th), math.sin(th)])
            dab = np.linalg.solve(A, -u * math.radians(step_deg))
            a, b = p0.a + float(dab[0]), p0.b + float(dab[1])
            if abs(a) > lim[0] or abs(b) > lim[1]:
                continue
            sc.tilt_to(a=a, b=b)
            self.relocate()
            self.diffraction_mode()
            nd = self.nodes()
            idx = 0 if nd is None else nd.n_spots
            sc.log("tilt survey", k=k, alpha_deg=round(math.degrees(a), 2), beta_deg=round(math.degrees(b), 2),
                   indexed=idx)
            if idx >= min_indexed:
                sc.log("tilt survey: lattice found", secs=round(time.time() - t0, 1))
                return True
        sc.tilt_to(a=p0.a, b=p0.b)
        self.relocate()
        self.diffraction_mode()
        sc.log("tilt survey: no lattice on the ring", secs=round(time.time() - t0, 1))
        return False

    def on_crystal(self, min_spots=3):
        """Is the beam on the crystal whose lattice is followed? (a pattern with spots indexed on that lattice)"""
        if self.ref_basis is None:
            return False
        nd = self.nodes()
        return nd is not None and nd.n_spots >= min_spots

    def follow(self, radii_nm=(16.0, 32.0, 48.0), n_dir=8):
        """After a tilt step: keep the beam on the crystal by its own diffraction signal. The particle hardly moves
        at the eucentric height, so the first look is a pattern where the beam is: spots on the crystal's lattice
        mean it is still there. If not, the beam is stepped around on rings and stops on the first ring that shows
        the lattice, at the position with the strongest signal, and is centred there. An image cannot tell the
        crystal from a neighbour 50 nm away; its lattice can. Returns False when the lattice is nowhere (the caller
        falls back on the image)."""
        col, sc = self.col, self.sc
        if self.on_crystal():
            return True
        c0 = col.bs()
        for r_nm in radii_nm:
            best = (0.0, None)
            for k in range(n_dir):
                th = 2 * math.pi * (k + 0.5 * (radii_nm.index(r_nm) % 2)) / n_dir
                pos = c0 + r_nm * 1e-9 * np.array([math.cos(th), math.sin(th)])
                col.set_bs(pos)
                nd = self.nodes()
                if nd is not None and nd.n_spots >= 3 and float(nd.I.sum()) > best[0]:
                    best = (float(nd.I.sum()), pos)
            if best[1] is not None:
                col.set_bs(best[1])
                self.delta_bs = self.delta_bs + (best[1] - c0)
                sc.log("crystal found again by its lattice", moved_nm=np.round((best[1] - c0) * 1e9, 1))
                self.centre_on_crystal()
                return True
        col.set_bs(c0)
        sc.log("crystal's lattice not found around the beam", searched_nm=radii_nm[-1])
        return False

    def centre_on_crystal(self, d_nm=8.0, max_steps=5, gain=1.08):
        """Put the beam on the crystal whose lattice is followed, from its Bragg signal (the summed intensity at
        its lattice nodes). The blob seen in the image can hold two particles, with the beam between them: the
        signal is read at the present beam position and at d_nm to either side along both beam-shift axes, the beam
        moves to the best of them while that is clearly better, and at the top the vertex of the parabola through
        the last readings gives the centre. Returns the total move (beam-shift m)."""
        col, sc = self.col, self.sc
        d = d_nm * 1e-9
        c = col.bs()
        c_start = c.copy()

        def signal(pos):
            col.set_bs(pos)
            nd = self.nodes()
            return 0.0 if nd is None else float(nd.I.sum())

        steps = [np.array([d, 0.0]), np.array([-d, 0.0]), np.array([0.0, d]), np.array([0.0, -d])]
        s0 = signal(c)
        ss = [0.0] * 4
        for _ in range(max_steps):
            ss = [signal(c + e) for e in steps]
            k = int(np.argmax(ss))
            if ss[k] > gain * s0:
                c, s0 = c + steps[k], ss[k]
                continue
            break
        fine = np.zeros(2)
        for ax in (0, 1):
            sp, sm = ss[2 * ax], ss[2 * ax + 1]
            curv = sp + sm - 2 * s0
            if s0 > 0 and curv < -0.05 * s0:
                fine[ax] = float(np.clip(-d * (sp - sm) / (2 * curv), -d / 2, d / 2))
        c = c + fine
        col.set_bs(c)
        moved = c - c_start
        self.delta_bs = self.delta_bs + moved
        sc.log("beam on the crystal", moved_nm=np.round(moved * 1e9, 1), crystal_from_blob_nm=np.round(self.delta_bs * 1e9, 1))
        return moved

    def zone_axis(self, max_iter=10, done_mrad=0.5, min_score=0.72, relocate_deg=0.4, prior_zero=True, far_ok=True):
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
        last, retried, shrink, searched, tau_tried, d_scale = None, False, 1.0, False, False, 1.0
        zs, averaged = [], False                             # zone-axis stage tilts from nine-pattern measurements
        p_start, n_edge = sc.pos, 0
        for it in range(max_iter):
            # far: five patterns at +-1.5 deg; closer: +-0.8 deg; near the axis: nine patterns at +-0.4 and +-0.8 deg
            # (error against ground truth on a tilt grid: 0.3-0.4 mrad, five patterns: 0.4-1.4 mrad)
            d_deg = 1.5 if last is None or last > 30e-3 else (0.8 if last > 8e-3 else (0.4, 0.8))
            d_deg = tuple(np.atleast_1d(d_deg) * d_scale) if not np.isscalar(d_deg) else d_deg * d_scale
            # near the axis the fit only looks around the last estimate (a thin crystal's rocking curves are broad
            # and a far-away solution can fit a few patterns as well)
            c_max = 0.15 if last is None else float(np.clip(3 * last, 0.02, 0.15))
            c, score, info = self.measure_c(d_deg, c_max=c_max)
            p = sc.pos
            sp_n = [int(x) for x in (info.get("spots") or [])]
            if c is not None and sp_n and (sp_n[0] < 2 or sum(x >= 2 for x in sp_n) < 0.6 * len(sp_n)):
                # (consolidation) most patterns without the crystal's spots: the beam has left it (the fit of the
                # transmitted beam alone still scores well, and a run "converged" 3 mrad off on such patterns)
                sc.log("zone axis: crystal not in most patterns", it=it, spots=sp_n)
                score = 0.0
            if c is None or score < min_score:
                sc.log("zone axis: weak fit", it=it, score=round(score, 3), **{k: v for k, v in info.items() if k != "per"})
                sp = info.get("spots") or []
                if d_scale > 0.2 and len(sp) >= 3 and sp[0] >= 6 and float(np.mean(sp[1:])) < 0.7 * sp[0]:
                    # a rich pattern here and far fewer spots at the offsets: a thick crystal, whose reflections go
                    # out within a few mrad (rocking width ~ lambda / (thickness x angle)). Smaller offsets.
                    d_scale /= 2.0
                    sc.log("zone axis: offsets too large for this crystal", scale=round(d_scale, 3))
                    continue
                if self.ref_basis is None and not far_ok:        # the indexed fit sent us here: no blind search
                    self.status = "far"
                    break
                if self.ref_basis is None and not searched:      # no lattice yet: a particle far from its zone axis
                    searched = True
                    n_seen = len(D.find_spots(self.pattern().data, cb=self.cb)[0])
                    if n_seen >= 1 and self.far_search(rounds=1):
                        continue
                    self.status = "far"                          # better another particle than a long search
                    break
                if retried:
                    if best is not None:
                        sc.tilt_to(a=best[1], b=best[2])
                    break
                retried = True
                self.relocate()
                self.diffraction_mode()
                continue
            retried = False
            if not tau_tried and self.ref_basis is not None:
                tau_tried = True                             # once the crystal's lattice is known:
                self.centre_on_crystal()                     # the beam onto that crystal (the blob may hold two)
                if self.do_null_tau and not self.tau_nulled:
                    self.null_tau()                          # and the rotation centre
            mag = float(np.hypot(*c))
            # an estimate at the edge of the search range says "further that way", not where: two such steps are
            # followed, a third is not (one crystal was followed to 47 degrees); nor more than 20 degrees in all
            n_edge = n_edge + 1 if mag > 0.9 * c_max else 0
            if n_edge > 2 or math.degrees(math.hypot(p.a - p_start.a, p.b - p_start.b)) > 20.0:
                sc.log("zone axis: no axis within reach", it=it, mis_mrad=round(mag * 1e3, 1), edge_estimates=n_edge)
                sc.tilt_to(a=p_start.a if best is None else best[1], b=p_start.b if best is None else best[2])
                if best is None:
                    self.status = "far"
                break
            sc.log("zone axis", it=it, d_deg=d_deg, c_mrad=c * 1e3, mis_mrad=round(mag * 1e3, 2), score=round(score, 3),
                   alpha_deg=round(math.degrees(p.a), 3), beta_deg=round(math.degrees(p.b), 3),
                   **{k: v for k, v in info.items() if k != "per"})
            nine = not np.isscalar(d_deg)
            near = nine and mag < 4e-3                       # only estimates near the axis are averaged: two taken
            if near:                                         # at one place agree with each other however wrong
                zs.append(np.array([p.a, p.b]) + np.linalg.solve(A, -c))   # they are (a needle "ended" 9 mrad off)
            if near and mag >= done_mrad * 1e-3 and len(zs) >= 2:
                # near the axis the estimates of a thick crystal scatter by a mrad or two: each one names a stage
                # tilt for the zone axis, and their mean is better than any single one. Two agree within the
                # tolerance, or three are averaged, and that is the result.
                zm = np.mean(zs[-3:], 0)
                spread = float(np.max([np.hypot(*(A @ (z - zm))) for z in zs[-3:]]))
                sc.tilt_to(a=float(zm[0]), b=float(zm[1]))
                if len(zs) >= 3 or spread < done_mrad * 1e-3:
                    est = spread / math.sqrt(len(zs[-3:]))
                    best = (min(est, best[0]) if best is not None else est, float(zm[0]), float(zm[1]), np.zeros(2))
                    averaged = True
                    sc.log("zone axis: mean of the last estimates", n=len(zs[-3:]), spread_mrad=round(spread * 1e3, 2),
                           alpha_deg=round(math.degrees(zm[0]), 3), beta_deg=round(math.degrees(zm[1]), 3))
                    break
                last = mag
                continue
            if (best is not None and mag > 1.2 * best[0] and mag > 2e-3
                    and math.degrees(math.hypot(p.a - best[1], p.b - best[2])) < 0.05):
                # (consolidation) measured again at the best tilt itself and it reads differently: that best was an
                # outlier (a run went back to a 3.4 mrad "best" five times while every new look there read 9 mrad,
                # and ended 4.5 mrad off). The new measurement replaces it and is stepped on.
                sc.log("zone axis: the best tilt measured again; estimate replaced", old_mrad=round(best[0] * 1e3, 2),
                       new_mrad=round(mag * 1e3, 2))
                best = (mag, p.a, p.b, c)
                shrink = 1.0                                 # the halvings were the outlier's doing
            elif best is not None and mag > 1.2 * best[0] and mag > 2e-3:
                # the last step made it worse: back to the best tilt, smaller steps from there
                shrink *= 0.5
                sc.log("zone axis: step made it worse; back to the best tilt", shrink=shrink)
                sc.tilt_to(a=best[1], b=best[2])
                if not self.follow():
                    self.relocate()
                    self.diffraction_mode()
                c, mag = best[3], best[0]
                p = sc.pos
            elif best is None or mag < best[0]:
                best = (mag, p.a, p.b, c)
            if mag < done_mrad * 1e-3 and not np.isscalar(d_deg):
                break                                        # confirmed by the nine-pattern measurement
            dab = np.linalg.solve(A, -c)
            lim = (math.radians(8.0) if last is None else max(math.radians(1.0), 2 * last)) * shrink
            s = min(1.0, lim / max(np.hypot(*dab), 1e-12))
            self.tilt_by(float(dab[0] * s), float(dab[1] * s))
            last = mag
            if math.degrees(np.hypot(*dab) * s) > relocate_deg and not self.follow():
                self.relocate()
                self.diffraction_mode()
        if best is not None:
            p = sc.pos
            if not averaged and (abs(p.a - best[1]) > 1e-5 or abs(p.b - best[2]) > 1e-5):
                c, score, _ = self.measure_c((0.4 * d_scale, 0.8 * d_scale), c_max=0.02)
                if c is None or score < min_score or np.hypot(*c) > best[0]:
                    sc.tilt_to(a=best[1], b=best[2])
            sc.log("zone axis done", best_mis_mrad=round(best[0] * 1e3, 2), alpha_deg=round(math.degrees(sc.pos.a), 3),
                   beta_deg=round(math.degrees(sc.pos.b), 3))
        self.best_mis = None if best is None else float(best[0])
        return best is not None

    # ------------------------------------------------------------------ indexed fallback (Xiangchao's method)
    def index_view(self):
        """A pattern here, made ready for the indexed fit (index.pattern_view): measured from the lattice origin
        (the transmitted beam plus the beam tilt tau, from josh's lattice nodes, or the last tau seen)."""
        pat = self.pattern()
        tau = self.tau_last
        try:
            nd = D.pattern_nodes(pat, ref=None, o_guess=self.tau_last, cb=self.cb)
            if nd is not None and nd.n_spots >= 3:
                tau = nd.tau
        except Exception:
            pass
        p = self.sc.pos
        return X.pattern_view(pat.data, self.cb, pat.rad_per_px, tau=tau, tilt=(p.a, p.b))

    def index_converge(self, L, Rs, t_end, iters=4, done_mrad=1.0, max_cost=0.8):
        """Closed loop on the indexed fit alone, for an axis whose pattern is too sparse for josh's lattice lock
        (Au [113]: only 220- and 422-type spots): pattern, joint fit with the last two (one orientation, known
        tilts between them; Rs carried as a start), tilt to the nearest counted axis, again until the predicted
        move is below done_mrad. Returns the estimated misorientation (rad) at the end, or None."""
        sc = self.sc
        t0_nm = float(getattr(sc, "particle_size_nm", None) or 12.0)
        views, best = [], None
        for it in range(iters):
            if time.time() > t_end:
                break
            views.insert(0, self.index_view())
            r = X.fit_views(views[:3], [L], self.lam * 1e9, t0_nm, log=sc.log, carry=[(L, Rs)])
            if r is None or r["cost"] > max_cost:
                break
            Rs = r["Rs"]
            p = sc.pos
            tg = X.targets([(0.0, L, Rs)], (p.a, p.b), max_dev_rad=math.radians(6.0))
            if not tg:
                break
            a, b, zone, _, move = tg[0]
            mis = float(r["mis_mrad"]) * 1e-3
            if best is None or mis < best[0]:
                best = (mis, p.a, p.b)
            sc.log("index loop", it=it, zone=zone, mis_mrad=round(mis * 1e3, 2), move_deg=round(math.degrees(move), 3))
            if mis < done_mrad * 1e-3:
                break
            sc.tilt_to(a=a, b=b)
            if math.degrees(move) > 0.4:
                self.relocate()
                self.diffraction_mode()
        if best is not None and (abs(sc.pos.a - best[1]) > 1e-5 or abs(sc.pos.b - best[2]) > 1e-5) and best[0] < 1e-3:
            pass                                             # ended at the best place already measured
        return None if best is None else best[0]

    def _try_target(self, L, Rs, a, b, zone, t_end):
        """Tilt to a predicted axis; josh's loop there, the indexed loop when no lattice locks. (ok, poor)."""
        sc = self.sc
        sc.tilt_to(a=a, b=b)
        self.relocate()
        self.diffraction_mode()
        self.ref_basis, self.status = None, "none"
        ok2 = self.zone_axis(prior_zero=False, far_ok=False)
        poor2 = ok2 and ((self.best_mis is not None and self.best_mis > self.ok_mrad * 1e-3) or self.sparse_axis()
                         or self.composite_off_axis() or self.core_off_axis())
        if ok2 and not poor2:
            sc.log("index rescue: done", zone=zone, best_mis_mrad=round(self.best_mis * 1e3, 2))
            return True, False
        if self.ref_basis is None and L is not None and time.time() < t_end:
            # no lattice to lock (sparse axis): the indexed fit closes the loop itself
            sc.tilt_to(a=a, b=b)
            self.relocate()
            self.diffraction_mode()
            mis = self.index_converge(L, Rs, t_end)
            if mis is not None and mis <= self.ok_idx_mrad * 1e-3:
                self.best_mis, self.status = mis, "none"
                sc.log("index rescue: done by the indexed loop", zone=zone, mis_mrad=round(mis * 1e3, 2))
                return True, False
        return False, False

    def rescue(self, ok, poor, max_cost=0.8, rounds=2, step_deg=2.0, max_dev_deg=20.0):
        """Josh's loop failed (far: no lattice to lock, no axis within reach) or ended poor (several mrad off, or a
        high-index axis the score does not count). Xiangchao's indexed whole-pattern fit names the low-index zone
        axes from the phase of the specimen: two patterns 2 deg apart (one fit for both: it fixes how far the axis
        is, which one pattern of a small crystal hardly tells, and rejects the 180 deg mirror), tilt to the nearest
        counted axis it predicts, and josh's loop finishes there. Up to `rounds` times, each new pattern added to
        the joint fit. The result before the rescue is kept if the rescue does no better. Returns (ok, poor)."""
        if not self.lattices or self.status == "cluster":
            return ok, poor
        sc = self.sc
        why = "far" if not ok else ("sparse" if self.sparse_axis() else "poor")
        p0 = sc.pos
        before = dict(ok=ok, poor=poor, a=p0.a, b=p0.b, best_mis=self.best_mis, ref=self.ref_basis,
                      status=self.status)
        t0_nm = float(getattr(sc, "particle_size_nm", None) or 12.0)
        sc.log("index rescue", why=why, phases=[L.name for L in self.lattices])
        A = D.stage_to_c(np.eye(2)).T
        t_start = time.time()
        try:
            if not self.core_hyps and self.core is not None and why == "sparse":
                self.core_off_axis()                         # a high-index shell axis: its core axes, not its own
            hyps, self.core_hyps = self.core_hyps, None
            if hyps:
                # (consolidation) a shell axis: to the nearest core axis of the best core orientations
                for cost, L, Rs in hyps:
                    if time.time() - t_start > self.rescue_s:
                        break
                    tg = X.targets([(cost, L, Rs)], (sc.pos.a, sc.pos.b), max_dev_rad=math.radians(58.0),
                                   limits=X.WIDE_TILT_LIMIT)
                    if not tg:
                        sc.log("index rescue: no cube axis within the goniometer range")
                        continue
                    a, b, zone = tg[0][:3]
                    sc.log("index rescue: to the core axis", zone=zone, cost=round(cost, 3),
                           alpha_deg=round(math.degrees(a), 2), beta_deg=round(math.degrees(b), 2),
                           move_deg=round(math.degrees(tg[0][4]), 2))
                    if self._try_target(L, Rs, a, b, zone, t_start + self.rescue_s)[0]:
                        return True, False
                    sc.tilt_to(a=before["a"], b=before["b"])
                    self.relocate()
                    self.diffraction_mode()
                raise NanoBeamError("no core axis confirmed")
            if why == "far" and self.recentre is not None:      # (not on a needle: no image re-centring there)
                # (consolidation) the tilt survey instead of a fit from one sparse pattern
                if self.tilt_survey():
                    self.ref_basis, self.status = None, "none"
                    ok2 = self.zone_axis(prior_zero=False, far_ok=False)
                    poor2 = ok2 and ((self.best_mis is not None and self.best_mis > self.ok_mrad * 1e-3)
                                     or self.sparse_axis() or self.core_off_axis())
                    if ok2 and not poor2:
                        sc.log("index rescue: done by the tilt survey", best_mis_mrad=round(self.best_mis * 1e3, 2))
                        return True, False
                    if ok2:
                        return ok2, poor2                    # a lattice at least: the caller decides
                if not self.last_attempt:
                    raise NanoBeamError("no lattice within the tilt survey")
            if why == "poor" and not self.last_attempt:
                # (consolidation) a fit after a lock that ended off-axis worked 2 times in 18 (47-245 s each):
                # another particle is the better bet; on the last attempt the fit is still tried
                raise NanoBeamError("poor lock: another particle")
            z = self.indexed_zone() if why == "sparse" else None
            if z is not None:
                # at a high-index axis the locked lattice fixes the orientation exactly (up to the 180 deg turn
                # about the beam): the nearest counted axes of each distinct orientation, nearest first
                L = z[2]
                p = sc.pos
                Sn = X.stage_R((p.a, p.b))
                cands = {}
                for R in X.orientations_from_basis(L, self.ref_basis, self.lam * 1e9, zone=z[0]):
                    uvw, cs = X.zone_cs(L, R)
                    if not len(cs):
                        continue
                    k = int(np.argmin(np.hypot(cs[:, 0], cs[:, 1])))
                    key = int(round(math.atan2(cs[k][1], cs[k][0]) / math.radians(15.0))) % 24   # one per direction
                    if key not in cands:
                        cands[key] = (float(np.hypot(*cs[k])), Sn.T @ R)
                order = sorted(cands.values(), key=lambda v: v[0])[:3]
                sc.log("index rescue: orientations from the locked lattice", zone=z[0], phase=L.name,
                       candidates_mrad=[round(v[0], 1) for v in order])
                for dist, Rs in order:
                    if time.time() - t_start > self.rescue_s:
                        break
                    tg = X.targets([(0.0, L, Rs)], (sc.pos.a, sc.pos.b), max_dev_rad=math.radians(max_dev_deg))
                    if not tg:
                        continue
                    a, b, zone = tg[0][:3]
                    sc.log("index rescue: to the axis", zone=zone, alpha_deg=round(math.degrees(a), 2),
                           beta_deg=round(math.degrees(b), 2), move_deg=round(math.degrees(tg[0][4]), 2))
                    if self._try_target(L, Rs, a, b, zone, t_start + self.rescue_s)[0]:
                        return True, False
                    sc.tilt_to(a=before["a"], b=before["b"])          # back to the known axis for the next one
                    self.relocate()
                    self.diffraction_mode()
                raise NanoBeamError("no counted axis confirmed from the locked lattice")
            views = [self.index_view()]
            r = X.fit_views(views, self.lattices, self.lam * 1e9, t0_nm, log=sc.log)
            u = np.array([1.0, 0.0])
            if r is not None and r["cost"] < max_cost and np.hypot(*r["c"]) > 1.0:
                u = np.asarray(r["c"], float) / float(np.hypot(*r["c"]))
            dab = np.linalg.solve(A, -u * math.radians(step_deg))
            p = sc.pos
            sc.tilt_to(a=p.a + float(dab[0]), b=p.b + float(dab[1]))
            self.relocate()
            self.diffraction_mode()
            views.insert(0, self.index_view())
            for rnd in range(rounds):
                if time.time() - t_start > self.rescue_s:
                    sc.log("index rescue: time limit", secs=round(time.time() - t_start, 1))
                    break
                r = X.fit_views(views[:3], self.lattices, self.lam * 1e9, t0_nm, log=sc.log)
                if r is None or r["cost"] > max_cost:
                    sc.log("index rescue: no trustworthy fit", cost=None if r is None else round(r["cost"], 3))
                    break
                p = sc.pos
                tg = X.targets(r["hypotheses"][:1], (p.a, p.b), max_dev_rad=math.radians(max_dev_deg))
                if not tg:
                    sc.log("index rescue: no counted axis within reach")
                    break
                a, b, zone = tg[0][:3]
                sc.log("index rescue: to the predicted axis", round=rnd, zone=zone, alpha_deg=round(math.degrees(a), 2),
                       beta_deg=round(math.degrees(b), 2), move_deg=round(math.degrees(tg[0][4]), 2))
                if self._try_target(r["L"], r["hypotheses"][0][2], a, b, zone, t_start + self.rescue_s)[0]:
                    return True, False
                views.insert(0, self.index_view())
        except (NanoBeamError, AlignError) as e:
            if isinstance(e, ClusterError):
                raise
            sc.log("index rescue stopped", error=str(e))
        # no better: back to what josh's loop had
        if before["ok"]:
            sc.tilt_to(a=before["a"], b=before["b"])
            self.relocate()
            self.diffraction_mode()
            if not self.follow():
                pass
        self.best_mis, self.ref_basis = before["best_mis"], before["ref"]
        self.status = before["status"]
        sc.log("index rescue: no better; the earlier result is kept")
        return before["ok"], before["poor"]

    # ------------------------------------------------------------------ everything
    def run(self):
        """Stages 5-6 from a particle centred at the imaging magnification. Leaves the microscope in imaging with
        the saved spread beam. self.status: ok, cluster (more than one crystal under the beam: take another
        particle) or failed."""
        self.save()
        self.reset_particle()
        ok = False
        try:
            if self.nb is None:
                self.setup()
            self.relocate()
            if self.exposure is not None:
                self.diffraction_mode()
            self.reference_beam(setup=self.exposure is None)
            self.tau_nulled = False
            ok = self.zone_axis()
            # a tilt whose last good measurement is still several mrad off is not an aligned crystal (lost on the
            # way, or two crystals): the caller takes another particle while it has attempts left
            poor = ok and ((self.best_mis is not None and self.best_mis > self.ok_mrad * 1e-3) or self.sparse_axis()
                           or self.composite_off_axis() or self.core_off_axis())
            if not ok or poor:
                ok, poor = self.rescue(ok, poor)
            if ok and not (poor and not self.last_attempt):
                if self.do_null_tau and not self.tau_nulled:
                    self.null_tau()                          # the lattice is clear now
                # where the crystal is now: under the beam (its lattice shows). A small crystal: the beam is centred
                # on it by its Bragg signal. One much wider than the beam has a flat signal across it: the centre of
                # its blob in the image is the better one, taken only if the lattice shows there too (the image may
                # have found a neighbour).
                if self.sc.beta_pending_m() > 20e-9:
                    # (consolidation) non-eucentric beta: the stage catches up (and the particle is centred again)
                    # before the crystal's place is taken, or the final centring would be off by the catch-up
                    self.relocate()
                    self.diffraction_mode()
                self.follow()
                big = float(getattr(self.sc, "particle_size_nm", None) or 0.0) >= self.big_nm
                if big:
                    c_keep, d_keep = self.col.bs(), self.delta_bs.copy()
                    self.delta_bs = np.zeros(2)
                    self.relocate()
                    self.diffraction_mode()
                    if not self.on_crystal():
                        self.col.set_bs(c_keep)
                        self.delta_bs = d_keep
                        self.sc.log("blob centre is not on the crystal; the beam's place is kept")
                else:
                    self.centre_on_crystal()
                # the crystal is under the beam: its place from the view centre in specimen (x, y), for the final
                # centring
                d = self.col.bs() - self.nb["c"]
                self.sc.crystal_spec_m = (float(d[0]), float(d[1]))
                self.sc.log("crystal from the view centre", specimen_xy_nm=np.round(d * 1e9, 1))
            if ok:
                self.status = "poor" if poor else "ok"
            elif self.status != "far":
                self.status = "failed"
        except ClusterError as e:
            self.status = "cluster"
            self.sc.log("nano-beam: cluster", error=str(e))
        except (NanoBeamError, AlignError) as e:
            self.status = "failed"
            self.sc.log("nano-beam stopped", error=str(e))
        finally:
            self.restore_imaging()
        self.sc.log("nano-beam done", patterns=self.n_patterns, status=self.status)
        return ok
