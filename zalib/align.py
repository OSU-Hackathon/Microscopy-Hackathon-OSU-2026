"""Stage 1: column alignment at the start. Vendor AutoScript calls only (no twin.* ground truth).

Each alignment is a direct measurement with a solved correction, not a search. Nearly all of it uses the screen
current, which reads in milliseconds (a Flucam frame takes about a second on the twin):

gun tilt      The screen current falls off as a Gaussian in gun tilt, so ln I is a parabola along each axis: the
              current at the present tilt and at +-h along x and y gives the optimum in closed form (parabola vertex).
beam position The round viewing screen is a knife edge. Sweeping the beam across it with beam shift, the current is a
by current    plateau with two flanks; the midpoint between the two half-current points is the beam shift that puts
              the beam on the screen centre along that axis, and the 10-90 % width of a flank is the beam's extent
              along it (1.37 x the radius for a uniform disc).
C2 aperture   An off-centre aperture tilts the cone axis: the beam centre then moves linearly with intensity (it
              pivots about the crossover). The C2 lens adds its own, fixed walk, which is also there without an
              aperture. Where the aperture can be retracted, it is centred when the walk with it inserted equals the
              walk with it retracted. Where it cannot (this twin), the two are indistinguishable and the aperture is
              set for no walk at all: the beam then expands concentrically, the operator's criterion.
              The walk is measured as the centring beam shift at two intensities; the aperture position's 2x2
              response of that slope is measured with one step along each axis and the correction solved.
beam shift    The same two points give the centring beam shift at crossover.

The measurements also give numbers the later stages use: the crossover intensity, the beam's growth per unit of
intensity along x and y, the residual walk and the beam-shift scale.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import OpticsAlignmentParameter, Point, Variant
from scipy import ndimage as ndi

from .scope import Scope

EDGE_TO_RADIUS = 1 / 1.374          # 10-90 % knife-edge width of a uniform disc -> its radius


class AlignError(RuntimeError):
    pass


def lit_disc(a: np.ndarray, frac=0.3):
    """The lit area of a Flucam frame (all pixels above frac of the peak): dict(col, row, r (area radius), rmaj, rmin
    (second moments; = R for a uniform disc of radius R), peak, cut (reaches the edge of the round screen)), px;
    or None. Used for checks; the alignments themselves use the screen current."""
    n = a.shape[0]
    s = ndi.gaussian_filter(a.astype(np.float64), 1.5)
    pk = float(np.percentile(s, 99.9))
    if pk < 12:                                   # Flucam: no bias, read noise ~2 counts
        return None
    rr, cc = np.nonzero(s > frac * pk)
    if len(rr) < 12:
        return None
    ev = np.linalg.eigvalsh(np.cov(np.stack([rr, cc])) + np.eye(2) / 12)
    cut = bool(np.hypot(rr - (n - 1) / 2, cc - (n - 1) / 2).max() > 0.485 * n)
    return dict(col=float(cc.mean()), row=float(rr.mean()), r=math.sqrt(len(rr) / math.pi),
                rmaj=2 * math.sqrt(max(ev[1], 0)), rmin=2 * math.sqrt(max(ev[0], 0)), peak=pk, cut=cut)


class Column:
    """Column alignment with the screen current (and the Flucam for the screen size and for checks)."""

    def __init__(self, sc: Scope):
        self.sc, self.m = sc, sc.m
        self.defl = sc.m.optics.deflectors
        self.flu_exp = 0.05
        self.n_flu = 0
        self.n_cur = 0
        self.Rs = None                                # screen radius at the specimen (m) at the present magnification
        self.info: dict = {}                          # results for the later stages and the log

    # ------------------------------------------------------------------ measurements
    def screen_in(self):
        if "insert" not in str(self.m.detectors.screen.position).lower():
            self.m.detectors.screen.insert()

    def current(self, n=1) -> float:
        self.n_cur += n
        vals = []
        for _ in range(n):
            for k in range(3):                   # (consolidation) the twin's reading sometimes fails with a
                try:                             # ZeroDivisionError on its side: read again
                    vals.append(self.m.detectors.screen.measure_current())
                    break
                except Exception:                # noqa: BLE001
                    if k == 2:
                        raise
                    time.sleep(0.05)
        return float(np.mean(vals))

    def look(self, size=512, want=120.0):
        """(lit disc or None, px m, n) from a Flucam frame, the exposure following the beam."""
        m = self.m
        self.screen_in()
        for _ in range(3):
            img = m.acquisition.acquire_camera_image(CameraType.FLUCAM, size, self.flu_exp)
            self.n_flu += 1
            a = np.asarray(img.data, dtype=np.float64)
            pk = float(np.percentile(ndi.gaussian_filter(a, 1.5), 99.9))
            if pk < 0.4 * want and self.flu_exp < 1.0:
                self.flu_exp = float(min(1.0, self.flu_exp * min(16.0, 1.5 * want / max(pk, 1.0))))
                continue
            if pk > 20000 and self.flu_exp > 0.001:
                self.flu_exp = float(max(0.001, self.flu_exp * want * 4 / pk))
                continue
            break
        return lit_disc(a), float(img.metadata.binary_result.pixel_size.x), a.shape[0]

    def peak_fraction(self, size=512, want=2000.0):
        """(fraction of the whole beam that falls on the brightest Flucam pixel, px, n). With the screen current this
        gives the peak dose rate without assuming a beam shape."""
        m = self.m
        self.screen_in()
        for _ in range(4):
            img = m.acquisition.acquire_camera_image(CameraType.FLUCAM, size, self.flu_exp)
            self.n_flu += 1
            a = np.asarray(img.data, dtype=np.float64)
            s = ndi.gaussian_filter(a, 1.0)
            pk = float(s.max())
            if pk < 0.3 * want and self.flu_exp < 1.0:
                self.flu_exp = float(min(1.0, self.flu_exp * min(16.0, want / max(pk, 1.0))))
                continue
            if pk > 30000 and self.flu_exp > 0.001:
                self.flu_exp = float(max(0.001, self.flu_exp * want / pk))
                continue
            break
        tot = float(a[s > 0.03 * pk].sum())
        if pk < 30 or tot <= 0:
            raise AlignError("no beam on the Flucam")
        frac = pk / tot
        # On a crystal part of the beam is in reflections (they are in the total, and the disc is weaker): beside it
        # the same disc holds all the current. The fraction is at least one over the disc's area at half maximum.
        lab, _ = ndi.label(s > 0.5 * pk)
        r0, c0 = np.unravel_index(int(np.argmax(s)), s.shape)
        area = float((lab == lab[r0, c0]).sum())
        if area >= 4:
            frac = max(frac, 1.0 / area)
        return frac, float(img.metadata.binary_result.pixel_size.x), a.shape[0]

    def screen_radius(self) -> float:
        """Radius of the viewing screen at the specimen (m), from the pixel size of one Flucam frame."""
        self.screen_in()
        img = self.m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, 0.01)
        self.n_flu += 1
        self.Rs = 0.5 * float(img.metadata.binary_result.pixel_size.x) * np.asarray(img.data).shape[0]
        return self.Rs

    # ------------------------------------------------------------------ C2 aperture size
    def select_c2(self, um=70.0):
        """Choose the C2 aperture (SOP step 7). The smaller aperture passes less current: with the aligned gun the
        150 um aperture makes the central diffraction disc too bright for a wide pattern field on the BM-Ceta
        (1.1e5 e/px/s at 380 mm, above the damage rate; the disc does not grow with a smaller beam). Everything
        after this is measured with the aperture chosen here."""
        c2 = self.m.optics.aperture_mechanisms.C2
        try:
            aps = list(c2.apertures)

            def size_um(a):
                d = float(getattr(a, "diameter", 0) or 0)
                if d > 0:
                    return d * 1e6 if d < 0.5 else d
                return float("".join(ch for ch in str(a.name) if ch.isdigit() or ch == ".") or 0)

            ap = min(aps, key=lambda a: abs(size_um(a) - um))
            before = size_um(c2.aperture)
            if abs(size_um(ap) - before) > 1:
                c2.aperture = ap
            self.info["c2_aperture_um"] = size_um(ap)
            self.sc.log("C2 aperture selected", um=size_um(ap), before_um=before)
            return size_um(ap)
        except Exception as e:                               # noqa: BLE001
            raise AlignError("C2 aperture selection: %s" % str(e).strip().splitlines()[-1])

    # ------------------------------------------------------------------ gun tilt
    def gun_tilt(self, h=0.15, passes=2, tol=0.004, mag=7300):
        """Maximise the screen current with the gun tilt: parabola vertex of ln I along x and y (see module text)."""
        sc, defl = self.sc, self.defl
        t0 = time.time()
        self.m.optics.projector_mode = ProjectorMode.IMAGING
        sc.set_mag(mag)                                   # low magnification: a large part of the beam on the screen
        self.screen_in()
        g = np.array([defl.gun_tilt.x, defl.gun_tilt.y], float)

        def I(p):
            defl.gun_tilt = Point(float(p[0]), float(p[1]))
            return self.current(2)

        i_start = I(g)
        if i_start <= 0:
            raise AlignError("gun tilt: no screen current")
        i0 = i_start
        for _ in range(passes):
            L0 = math.log(i0)
            d = np.zeros(2)
            for ax in (0, 1):
                e = np.zeros(2)
                e[ax] = h
                ip, im = I(g + e), I(g - e)
                if ip <= 0 or im <= 0:
                    d[ax] = h if ip > im else -h
                    continue
                Lp, Lm = math.log(ip), math.log(im)
                curv = Lp + Lm - 2 * L0
                if curv > -1e-4:                          # no maximum bracketed: step towards the larger current
                    d[ax] = 2 * h if Lp > Lm else -2 * h
                else:
                    d[ax] = float(np.clip(-h * (Lp - Lm) / (2 * curv), -0.6, 0.6))
            g = np.clip(g + d, -1.0, 1.0)
            i0 = I(g)
            if np.hypot(*d) < tol:
                break
            h = max(0.05, h / 2)
        self.info["gun_tilt"] = dict(tilt=g.tolist(), current_nA=(i_start * 1e9, i0 * 1e9), gain=i0 / i_start)
        sc.log("gun tilt", tilt=np.round(g, 4), current_nA=(round(i_start * 1e9, 4), round(i0 * 1e9, 4)),
               gain=round(i0 / i_start, 3), secs=round(time.time() - t0, 2))
        return g

    # ------------------------------------------------------------------ beam position by screen current
    def bs(self) -> np.ndarray:
        b = self.defl.beam_shift
        return np.array([b.x, b.y], float)

    def set_bs(self, p):
        self.defl.beam_shift = Point(float(p[0]), float(p[1]))

    def _scan(self, base, axis, offs):
        """Screen current with the beam shift at base + offs along axis (0: x, 1: y)."""
        out = np.empty(len(offs))
        p = np.array(base, float)
        for i, o in enumerate(offs):
            q = p.copy()
            q[axis] += o
            self.set_bs(q)
            out[i] = self.m.detectors.screen.measure_current()
        self.n_cur += len(offs)
        return out

    def find_beam(self, span=2.5, n=11):
        """Coarse raster of the screen current around the present beam shift (+- span screen radii): the beam shift
        with the most current on the screen. For a beam that is off the screen altogether."""
        b0 = self.bs()
        g = np.linspace(-span * self.Rs, span * self.Rs, n)
        best = (0.0, b0)
        for y in g:
            row = self._scan(b0 + np.array([0.0, y]), 0, g)
            k = int(np.argmax(row))
            if row[k] > best[0]:
                best = (float(row[k]), b0 + np.array([g[k], y]))
        self.set_bs(best[1])
        if best[0] <= 0:
            raise AlignError("no beam on the screen within +-%.1f screen radii of beam shift" % span)
        return best[1]

    @staticmethod
    def _flank(xs, I):
        """50 % position and 10-90 % width of one monotone flank (normalised currents I at positions xs)."""
        if I[-1] < I[0]:
            xs, I = xs[::-1], I[::-1]
        f = np.maximum.accumulate(I)

        def cross(level):
            k = int(np.clip(np.searchsorted(f, level), 1, len(f) - 1))
            f0, f1 = f[k - 1], f[k]
            t = 0.5 if f1 <= f0 else (level - f0) / (f1 - f0)
            return xs[k - 1] + float(np.clip(t, 0, 1)) * (xs[k] - xs[k - 1])
        return cross(0.5), abs(cross(0.9) - cross(0.1))

    def _edges(self, base, axis, span=2.5, n_coarse=33, n_fine=21):
        """Sweep the beam along axis through the screen. Returns dict(c: centring value of the beam shift along axis,
        half: half the distance between the half-current points, w: mean 10-90 % flank width, plateau, flat: plateau
        samples, tabs: the two flanks as (beam shift along axis, normalised current))."""
        offs = np.linspace(-span * self.Rs, span * self.Rs, n_coarse)
        I = self._scan(base, axis, offs)
        pl = float(I.max())
        if pl <= 0:
            raise AlignError("edge scan: no current")
        on = np.nonzero(I > 0.5 * pl)[0]
        i1, i2 = int(on[0]), int(on[-1])
        if i1 == 0 or i2 == len(I) - 1:
            raise AlignError("edge scan: the beam does not leave the screen within the sweep")
        flat = int((I[i1:i2 + 1] > 0.97 * pl).sum())
        res, tabs = [], []
        for side in (0, 1):
            if side == 0:                                # rising flank: last dark sample before it .. first full one
                lo = max([i for i in range(0, i1) if I[i] < 0.03 * pl], default=0)
                hi = min([i for i in range(i1, i2 + 1) if I[i] > 0.97 * pl], default=i1)
            else:
                hi = min([i for i in range(i2 + 1, len(I)) if I[i] < 0.03 * pl], default=len(I) - 1)
                lo = max([i for i in range(i1, i2 + 1) if I[i] > 0.97 * pl], default=i2)
            xs = np.linspace(offs[lo], offs[hi], n_fine)
            f = self._scan(base, axis, xs) / pl
            res.append(self._flank(xs, f))
            tabs.append((base[axis] + xs, f))
        (e1, w1), (e2, w2) = res
        return dict(c=base[axis] + 0.5 * (e1 + e2), half=0.5 * (e2 - e1), w=0.5 * (w1 + w2), plateau=pl, flat=flat,
                    tabs=tabs, e=(base[axis] + e1, base[axis] + e2))

    def beam(self, passes=2):
        """The beam by screen current at the present intensity: dict(c: beam shift (2,) that centres it on the screen,
        w: 10-90 % edge widths along x and y (beam-shift m), half: half screen chord along x and y (beam-shift m),
        plateau, flat, track: a BeamTrack for cheap re-measurement of small changes). The beam shift is left at c."""
        b = self.bs()
        w, half, flat, pl = np.zeros(2), np.zeros(2), [0, 0], 0.0
        ax = [None, None]
        for it in range(passes):
            moved = 0.0
            for axis in (0, 1):
                r = self._edges(b, axis)
                moved = max(moved, abs(r["c"] - b[axis]))
                b[axis] = r["c"]
                w[axis], half[axis], flat[axis], pl, ax[axis] = r["w"], r["half"], r["flat"], r["plateau"], r
            if moved < 0.03 * self.Rs:                    # the chord midpoint hardly depends on the other axis
                break
        self.set_bs(b)
        return dict(c=b.copy(), w=w, half=half, plateau=pl, flat=min(flat), track=BeamTrack(self, b, ax, pl))

    # ------------------------------------------------------------------ C2 aperture and beam shift
    def c2_aperture(self, mag=7300, v_start=0.60, v_stop=0.42, dv=0.03, step_m=8e-6, tol_nm=100.0, max_iter=3,
                    size=0.8):
        """Centre the C2 aperture, then the beam at crossover with beam shift (see module text). tol_nm: residual
        walk of the beam per unit of intensity. size: the larger 10-90 % edge width of the two beams used (one above
        and one below crossover), as a fraction of the screen radius."""
        m, sc = self.m, self.sc
        t0 = time.time()
        n0, f0 = self.n_cur, self.n_flu
        c2 = m.optics.aperture_mechanisms.C2
        m.optics.projector_mode = ProjectorMode.IMAGING
        sc.set_mag(mag)
        self.screen_radius()

        def measure(v, passes=1):
            m.optics.intensity = float(v)
            try:
                return self.beam(passes)
            except AlignError:
                self.find_beam()
                return self.beam(2)

        # two beams that show a plateau (smaller than the screen) give the size against intensity along x and y
        v, pts = v_start, []
        while v > v_stop and len(pts) < 2:
            try:
                b = measure(v, passes=2 if not pts else 1)
                if b["flat"] >= 3:
                    pts.append((v, b))
            except AlignError:
                pass
            v -= dv
        if len(pts) < 2:
            raise AlignError("no beam smaller than the screen between intensity %.2f and %.2f" % (v_start, v_stop))
        (v1, b1), (v2, b2) = pts
        g = (b1["w"] - b2["w"]) / (v1 - v2)                  # edge-width growth per unit of intensity (x, y)
        if g.min() <= 0:
            raise AlignError("C2 aperture: the beam does not shrink towards lower intensity")
        v0xy = v1 - b1["w"] / g                              # the line foci along x and y (rough)
        half = float(np.mean(b1["half"]))
        # one beam above crossover and one below (the centre moves linearly straight through crossover, so this
        # doubles the baseline): each as large as allowed along its larger axis
        v_hi = float(np.min(v0xy + size * half / g))
        v_lo = float(np.max(v0xy - size * half / g))
        hi, lo = measure(v_hi), measure(v_lo)
        scale = self.Rs / float(np.mean(hi["half"]))         # specimen m per m of beam shift
        # the line foci and the growth along x and y, now from one beam on each side
        g = (hi["w"] + lo["w"]) / (v_hi - v_lo)
        v0xy = (lo["w"] * v_hi + hi["w"] * v_lo) / (hi["w"] + lo["w"])

        def walk():
            """Change of the centring beam shift per unit of intensity, tracked on the flanks."""
            m.optics.intensity = float(v_hi)
            ch = hi["track"].measure()
            m.optics.intensity = float(v_lo)
            cl = lo["track"].measure()
            return (ch - cl) / (v_hi - v_lo), ch, cl

        s_in = (hi["c"] - lo["c"]) / (v_hi - v_lo)
        c_lo = lo["c"]
        # the lens' own walk, where it can be measured: aperture out. On a column whose C2 aperture is not
        # retractable the two walks cannot be told apart, and the target is the operator's: no walk at all.
        p0 = c2.position
        s_out = np.zeros(2)
        retractable = False
        try:
            retractable = bool(c2.is_retractable)
        except Exception:
            pass
        if retractable:
            c2.retract()
            try:
                # the cone is wider without the aperture: the two intensities at half their distance from crossover
                va = float(np.mean(v0xy)) + 0.5 * (v_hi - float(np.mean(v0xy)))
                vb = float(np.mean(v0xy)) + 0.5 * (v_lo - float(np.mean(v0xy)))
                ba, bb = measure(va, 2), measure(vb, 2)
                s_out = (ba["c"] - bb["c"]) / (va - vb)
            finally:
                c2.insert()
        # response of the walk to the aperture position
        cols = []
        for dx, dy in ((step_m, 0.0), (0.0, step_m)):
            c2.position = Point(p0.x + dx, p0.y + dy)
            s1, _, _ = walk()
            cols.append((s1 - s_in) / step_m)
        c2.position = p0
        J = np.array(cols).T
        if abs(np.linalg.det(J)) < 1e-12 or np.linalg.cond(J) > 20:
            raise AlignError("C2 aperture: no clear response of the walk to the aperture position")
        err0 = s_in - s_out
        err = err0
        it = 0
        for it in range(max_iter):
            dp = -np.linalg.solve(J, err)
            dp = dp * min(1.0, 40e-6 / max(np.hypot(*dp), 1e-12))
            p = c2.position
            c2.position = Point(p.x + float(dp[0]), p.y + float(dp[1]))
            s_in, _, c_lo = walk()
            err = s_in - s_out
            if np.hypot(*err) * scale * 1e9 < tol_nm:
                break
        # the centring beam shift at crossover
        v0 = float(np.mean(v0xy))
        self.set_bs(c_lo + s_in * (v0 - v_lo))
        self._ref = dict(mag=sc.mag, Rs=self.Rs, v=v_hi, track=hi["track"], walk=s_in, v0=v0, v_lo=v_lo,
                         hi=hi, lo=lo, scale=scale, g=g)
        self.info["c2"] = dict(
            crossover=v0, crossover_xy=v0xy.tolist(), retractable=retractable,
            radius_nm_per_unit=(g * EDGE_TO_RADIUS * scale * 1e9).tolist(),
            walk_nm_per_unit=(float(np.hypot(*err0) * scale * 1e9), float(np.hypot(*err) * scale * 1e9)),
            lens_walk_nm_per_unit=(s_out * scale * 1e9).tolist(), beam_shift_scale=scale,
            position_um=(c2.position.x * 1e6, c2.position.y * 1e6), v_pair=(v_lo, v_hi))
        sc.log("C2 aperture", walk_nm_per_unit=(round(float(np.hypot(*err0) * scale * 1e9)),
                                                round(float(np.hypot(*err) * scale * 1e9))),
               target="aperture adds no walk" if retractable else "no walk", crossover_xy=np.round(v0xy, 4),
               radius_nm_per_unit=np.round(g * EDGE_TO_RADIUS * scale * 1e9), bs_scale=round(scale, 3),
               moved_um=((c2.position.x - p0.x) * 1e6, (c2.position.y - p0.y) * 1e6), iters=it + 1,
               secs=round(time.time() - t0, 1), current_readings=self.n_cur - n0, flucam_frames=self.n_flu - f0)
        return v0


    # ------------------------------------------------------------------ gun shift
    def gun_shift(self, spot_hi=9, h=0.1, tol_nm=3.0, max_iter=3):
        """SOP step 9: the beam must not move when the spot size changes. The centring beam shift is tracked at the
        present spot and at spot_hi; the gun shift's response of their difference is measured with one step along
        each axis and the correction solved. Then the beam is centred with beam shift."""
        ref = getattr(self, "_ref", None)
        if ref is None:
            raise AlignError("gun shift: needs the reference beam of the C2 aperture step")
        m, sc, defl = self.m, self.sc, self.defl
        t0, n0 = time.time(), self.n_cur
        spot_lo = int(m.optics.spot_size_index)
        if spot_lo == spot_hi:
            spot_lo = 3
        self.screen_in()
        m.optics.intensity = float(ref["v"])
        track = ref["track"]

        def at(sp):
            m.optics.spot_size_index = int(sp)
            return track.measure()

        def diff():
            cl = at(spot_lo)
            return at(spot_hi) - cl, cl

        d, c_lo = diff()
        d0 = d
        g0 = np.array([defl.gun_shift.x, defl.gun_shift.y], float)
        cols = []
        for e in ((h, 0.0), (0.0, h)):
            defl.gun_shift = Point(float(g0[0] + e[0]), float(g0[1] + e[1]))
            d1, _ = diff()
            cols.append((d1 - d) / h)
        defl.gun_shift = Point(float(g0[0]), float(g0[1]))
        J = np.array(cols).T
        if abs(np.linalg.det(J)) < 1e-18 or np.linalg.cond(J) > 20:
            m.optics.spot_size_index = spot_lo
            raise AlignError("gun shift: no clear response")
        g = g0.copy()
        it = 0
        for it in range(max_iter):
            g = np.clip(g - np.linalg.solve(J, d), -1.0, 1.0)
            defl.gun_shift = Point(float(g[0]), float(g[1]))
            d, c_lo = diff()
            if np.hypot(*d) * ref["scale"] * 1e9 < tol_nm:
                break
        m.optics.spot_size_index = spot_lo
        c_lo = track.measure()
        self.set_bs(c_lo + ref["walk"] * (ref["v0"] - ref["v"]))
        self.info["gun_shift"] = dict(shift=g.tolist(), spots=(spot_lo, spot_hi),
                                      move_nm=(float(np.hypot(*d0) * ref["scale"] * 1e9),
                                               float(np.hypot(*d) * ref["scale"] * 1e9)))
        sc.log("gun shift", shift=np.round(g, 4), spot_move_nm=(round(float(np.hypot(*d0) * ref["scale"] * 1e9), 1),
                                                                 round(float(np.hypot(*d) * ref["scale"] * 1e9), 1)),
               spots=(spot_lo, spot_hi), iters=it + 1, secs=round(time.time() - t0, 2),
               current_readings=self.n_cur - n0)
        return g

    # ------------------------------------------------------------------ condenser astigmatism
    DIRS = np.array([[1.0, 0.0], [0.0, 1.0], [math.sqrt(0.5), math.sqrt(0.5)], [math.sqrt(0.5), -math.sqrt(0.5)]])

    def _width(self, c, d, half, r_max, pl, n=25):
        """10-90 % width of the flank on the + side of direction d (unit vector), the beam centred at beam shift c;
        half: where the half-current point is expected; r_max: the largest beam radius expected (scan window)."""
        us = np.linspace(half - 1.3 * r_max, half + 1.3 * r_max, n)
        I = np.empty(n)
        for i, u in enumerate(us):
            self.set_bs(c + u * d)
            I[i] = self.m.detectors.screen.measure_current()
        self.n_cur += n
        return self._flank(us, I / pl)[1]

    def _astig(self, beams):
        """Astigmatism from the beam's edge widths along 0, 90, 45 and 135 degrees at one intensity below and one
        above crossover. The width along a direction is linear in intensity away from its focus, so the two widths
        give the focus along that direction; the foci differ between directions by the astigmatism:
        A = (v_0 - v_90, v_45 - v_135) = (line-focus separation) x (cos 2 theta, sin 2 theta), in intensity units.
        Returns (A, mean focus, widths (2 x 4))."""
        m = self.m
        W = []
        for v, b in beams:
            m.optics.intensity = float(v)
            c = b["c"]
            self.set_bs(c)
            pl = self.current()
            half = float(np.mean(b["half"]))
            r_max = 1.5 * float(b["w"].max()) * EDGE_TO_RADIUS
            W.append([self._width(c, d, half, r_max, pl) for d in self.DIRS])
            self.set_bs(c)
        (v_lo, _), (v_hi, _) = beams
        w_lo, w_hi = np.array(W[0]), np.array(W[1])
        f = (w_lo * v_hi + w_hi * v_lo) / (w_lo + w_hi)          # focus along each direction
        return np.array([f[0] - f[1], f[2] - f[3]]), float(f.mean()), np.array(W)

    def condenser_stig(self, h=0.15, tol=6e-5, fine_mag=46000, fine_size=0.5):
        """SOP step 10: condenser astigmatism, solved. The astigmatism vector (see _astig) is linear in the
        stigmator; its 2x2 response is measured with one step along each axis and the correction solved.
        Coarse pass with the wide beams of the C2 step (one correction), then a fine pass at fine_mag with two beams
        close to crossover (10-90 % edge width fine_size of the screen radius), where the foci are read about ten
        times finer. tol: residual line-focus separation in intensity units.
        Leaves the reference beam of the later steps at fine_mag, and the crossover and growth of the round beam."""
        ref = getattr(self, "_ref", None)
        if ref is None:
            raise AlignError("condenser stigmator: needs the reference beams of the C2 aperture step")
        m, sc = self.m, self.sc
        st = m.optics.stigmators
        t0, n0, f0 = time.time(), self.n_cur, self.n_flu
        self.screen_in()
        # coarse: the centring values now (the gun shift step may have moved the beam)
        beams = []
        for v, b in ((ref["v_lo"], ref["lo"]), (ref["v"], ref["hi"])):
            m.optics.intensity = float(v)
            beams.append((v, dict(b, c=b["track"].measure())))
        A, v0, W = self._astig(beams)
        A0 = A
        s0 = np.array([st.condenser_stigmator.x, st.condenser_stigmator.y], float)
        cols = []
        for e in ((h, 0.0), (0.0, h)):
            st.condenser_stigmator = Point(float(s0[0] + e[0]), float(s0[1] + e[1]))
            A1, _, _ = self._astig(beams)
            cols.append((A1 - A) / h)
        M = np.array(cols).T
        if abs(np.linalg.det(M)) < 1e-12 or np.linalg.cond(M) > 20:
            st.condenser_stigmator = Point(float(s0[0]), float(s0[1]))
            raise AlignError("condenser stigmator: no clear response")
        sg = s0 + np.array([0.0, h])                          # where the stigmator stands after the response steps

        def step(sg, A, M):
            """One solved stigmator move, then the astigmatism again and a secant (Broyden) update of the response
            from what the move did."""
            ds = -np.linalg.solve(M, A)
            target = np.clip(sg + ds, -1.0, 1.0)
            ds = target - sg
            st.condenser_stigmator = Point(float(target[0]), float(target[1]))
            return target, ds

        # coarse: from the last response step straight to the solved value, then once more
        A_now = A + M @ (sg - s0)
        for _ in range(2):
            sg, ds = step(sg, A_now, M)
            A_new, v0, W = self._astig(beams)
            if ds @ ds > 1e-10:
                M = M + np.outer(A_new - A_now - M @ ds, ds) / (ds @ ds)
            A_now = A_new
            if np.hypot(*A_now) < 1.5e-3:
                break
        g_w = float((W[0] + W[1]).mean() / (beams[1][0] - beams[0][0]))     # edge-width growth per unit (beam-shift m)
        # fine: two small beams either side of crossover at higher magnification, measured once
        m.optics.intensity = float(v0)
        self.set_bs(beams[1][1]["c"] + ref["walk"] * (v0 - beams[1][0]))
        sc.set_mag(fine_mag)
        Rs = self.screen_radius()
        dv = fine_size * (Rs / ref["scale"]) / g_w
        fine = []
        for v in (v0 - dv, v0 + dv):
            m.optics.intensity = float(v)
            try:
                fine.append((v, self.beam(2)))
            except AlignError:
                self.find_beam()
                fine.append((v, self.beam(2)))
        A, v0, W = self._astig(fine)
        A_c = A
        it = 0
        for it in range(4):
            if np.hypot(*A) < tol:
                break
            sg, ds = step(sg, A, M)
            A_new, v0, W = self._astig(fine)
            if ds @ ds > 1e-12:
                M = M + np.outer(A_new - A - M @ ds, ds) / (ds @ ds)
            A = A_new
        # the beam is round: reference beam for the later steps, crossover and growth
        v_lo, v_hi = fine[0][0], fine[1][0]
        hi, lo = fine[1][1], fine[0][1]
        scale = Rs / float(np.mean(hi["half"]))
        g_w = float((W[0] + W[1]).mean() / (v_hi - v_lo))
        walk = (hi["c"] - lo["c"]) / (v_hi - v_lo)
        ref.update(mag=sc.mag, Rs=Rs, v=v_hi, v_lo=v_lo, track=hi["track"], hi=hi, lo=lo, v0=v0, scale=scale,
                   g=np.array([g_w, g_w]), walk=walk)
        c0 = hi["c"] + walk * (v0 - v_hi)
        ref["c0"] = c0
        self.set_bs(c0)
        k_nm = float(g_w * EDGE_TO_RADIUS * scale * 1e9)
        self.info["c2_stig"] = dict(stig=sg.tolist(), crossover=v0, radius_nm_per_unit=k_nm,
                                    focus_separation=(float(np.hypot(*A0)), float(np.hypot(*A_c)), float(np.hypot(*A))),
                                    residual_walk_nm_per_unit=float(np.hypot(*walk) * scale * 1e9))
        sc.log("condenser stigmator", stig=np.round(sg, 4),
               focus_separation=(round(float(np.hypot(*A0)), 5), round(float(np.hypot(*A_c)), 5), round(float(np.hypot(*A)), 5)),
               crossover=round(v0, 5), radius_nm_per_unit=round(k_nm), fine_steps=it,
               secs=round(time.time() - t0, 1), current_readings=self.n_cur - n0, flucam_frames=self.n_flu - f0)
        return sg

    # ------------------------------------------------------------------ whole stage
    # ------------------------------------------------------------------ objective aperture (SOP 16)
    def objective_aperture(self, name="10", reach=150e-6, tol=0.5e-6):
        """Centre the objective aperture on the beam, by screen current: with a spread beam the current is that of
        the whole beam while the transmitted beam passes the aperture and a few percent of it (diffuse scattering)
        when the aperture blocks it. From a position where it passes, the two edges along x and along y are found by
        bisection and the aperture set midway, twice. The smallest aperture is used: it keeps every reflection out
        of the image (the strongest contrast of crystals). It is left retracted; Scope.objective(True) inserts it at
        the place found. Returns the position (m) or raises AlignError."""
        m, sc = self.m, self.sc
        t0 = time.time()
        n0 = self.n_cur
        mech = m.optics.aperture_mechanisms.objective
        try:
            mech.retract()
        except Exception:
            pass
        self.screen_in()
        I0 = self.current(3)
        if I0 <= 0:
            raise AlignError("objective aperture: no beam current on the screen")
        mech.insert()
        try:
            ap = next((a for a in mech.apertures if a.name == name), None) or min(mech.apertures, key=lambda a: a.diameter)
            mech.aperture = ap

            def passes(q):
                mech.position = Point(float(q[0]), float(q[1]))
                return self.current(1) > 0.5 * I0

            def edge(q_in, axis, sign):
                lo, hi, d = 0.0, None, 4e-6
                while d <= reach:
                    q = np.array(q_in, float)
                    q[axis] += sign * d
                    if not passes(q):
                        hi = d
                        break
                    lo, d = d, d * 1.6
                if hi is None:
                    raise AlignError("objective aperture: no edge within reach")
                while hi - lo > tol:
                    mid = 0.5 * (lo + hi)
                    q = np.array(q_in, float)
                    q[axis] += sign * mid
                    lo, hi = (mid, hi) if passes(q) else (lo, mid)
                return q_in[axis] + sign * 0.5 * (lo + hi)

            p = mech.position
            q = np.array([p.x, p.y])
            if not passes(q):                                # look around for a place where the beam passes
                ring = [q + r * np.array([math.cos(th), math.sin(th)])
                        for r in np.arange(6e-6, reach, 6e-6) for th in np.arange(0, 2 * math.pi, math.pi / 6)]
                q = next((x for x in ring if passes(x)), None)
                if q is None:
                    raise AlignError("objective aperture: the beam passes nowhere within reach")
            width = 0.0
            for _ in range(2):
                for axis in (0, 1):
                    e1, e2 = edge(q, axis, -1), edge(q, axis, +1)
                    q[axis] = 0.5 * (e1 + e2)
                    width = e2 - e1
            mech.position = Point(float(q[0]), float(q[1]))
        finally:
            mech.retract()
        sc.obj = {"name": ap.name, "pos": (float(q[0]), float(q[1])), "in": False}
        self.info["objective_aperture"] = {"name": ap.name, "pos_um": [round(float(v) * 1e6, 2) for v in q],
                                           "width_um": round(width * 1e6, 1)}
        sc.log("objective aperture", name=ap.name, pos_um=q * 1e6, width_um=round(width * 1e6, 1),
               secs=round(time.time() - t0, 2), current_readings=self.n_cur - n0)
        return q

    def _spread(self, intensity):
        """Back to what the imaging stages expect: screen up, beam spread."""
        try:
            self.m.detectors.screen.retract()
        except Exception:
            pass
        self.m.optics.intensity = float(intensity)

    def run(self):
        """Gun tilt, then C2 aperture and beam shift. Leaves imaging mode with the screen up and the beam spread as
        it was. A step that cannot be done is logged and skipped."""
        m, sc = self.m, self.sc
        v_spread = max(float(m.optics.intensity), 0.7)
        t0 = time.time()
        ok = True
        for name, step in (("C2 aperture size", self.select_c2), ("gun tilt", self.gun_tilt),
                           ("C2 aperture", self.c2_aperture), ("gun shift", self.gun_shift),
                           ("condenser stigmator", self.condenser_stig)):
            try:
                step()
            except AlignError as e:
                ok = False
                sc.log("alignment step skipped", step=name, error=str(e))
        self._spread(v_spread)
        try:                                                 # with the beam spread again (SOP 16)
            self.objective_aperture()
        except (AlignError, Exception) as e:                 # noqa: BLE001
            import traceback
            tb = traceback.extract_tb(e.__traceback__)
            sc.log("alignment step skipped", step="objective aperture", error="%s: %s" % (type(e).__name__, e),
                   where=["%s:%d" % (Path(f.filename).name, f.lineno) for f in tb[-3:]])
        self._spread(v_spread)
        sc.log("column aligned", ok=ok, secs=round(time.time() - t0, 1), current_readings=self.n_cur,
               flucam_frames=self.n_flu)
        return ok

    # ------------------------------------------------------------------ after the eucentric height
    def refresh(self, tries=2):
        """The round beam again at the reference magnification, after the eucentric height is set: off the eucentric
        height the beam lands elsewhere and the crossover is seen at another intensity. Two beams either side of
        crossover give the centring beam shift, the crossover and the growth; the beam is left centred at crossover
        and the reference beam renewed."""
        ref = getattr(self, "_ref", None)
        if ref is None:
            raise AlignError("refresh: no reference beam")
        m, sc = self.m, self.sc
        t0 = time.time()
        m.optics.projector_mode = ProjectorMode.IMAGING
        sc.set_mag(ref["mag"])
        self.Rs = ref["Rs"]
        self.screen_in()
        c_before = self.bs()
        v0, dv = ref["v0"], ref["v"] - ref["v0"]
        for _ in range(tries):
            beams = []
            for v in (v0 - dv, v0 + dv):
                m.optics.intensity = float(v)
                try:
                    beams.append((v, self.beam(2)))
                except AlignError:
                    self.find_beam()
                    beams.append((v, self.beam(2)))
            (v_lo, lo), (v_hi, hi) = beams
            f = (lo["w"] * v_hi + hi["w"] * v_lo) / (lo["w"] + hi["w"])
            v0_new = float(f.mean())
            moved = abs(v0_new - v0)
            v0 = v0_new
            if moved < 0.25 * dv:
                break
        scale = self.Rs / float(np.mean(hi["half"]))
        g_w = float((lo["w"] + hi["w"]).mean() / (v_hi - v_lo))
        c0 = 0.5 * (hi["c"] + lo["c"])                       # the two beams are symmetric about crossover
        ref.update(v=v_hi, v_lo=v_lo, track=hi["track"], hi=hi, lo=lo, v0=v0, scale=scale, g=np.array([g_w, g_w]),
                   walk=np.zeros(2), c0=c0)
        self.set_bs(c0)
        k_nm = float(g_w * EDGE_TO_RADIUS * scale * 1e9)
        self.info["beam"] = dict(crossover=v0, radius_nm_per_unit=k_nm, beam_shift_scale=scale)
        sc.log("beam refreshed", crossover=round(v0, 5), radius_nm_per_unit=round(k_nm),
               moved_nm=round(float(np.hypot(*(c0 - c_before)) * scale * 1e9)), secs=round(time.time() - t0, 1))
        return v0

    def _pivot(self, axis):
        """(get, set) of one beam-tilt pivot point (2-vector) through the vendor's alignment parameters."""
        al = self.m.optics.alignments
        listed = [(p.element, p.parameter) for p in al.get_available_parameters()]
        want = "xy"[axis]
        el = [e for e in sorted({e for e, _ in listed}) if "pivot" in e.lower() and e.lower().endswith(want)]
        if not el:
            raise AlignError("pivot points: the server lists no pivot-point parameter for %s" % want)
        names = {p.lower(): p for e, p in listed if e == el[0]}
        px, py = OpticsAlignmentParameter(el[0], names["x"]), OpticsAlignmentParameter(el[0], names["y"])

        def get():
            return np.array([al.read_parameter(px).value_double, al.read_parameter(py).value_double], float)

        def set_(p):
            al.write_parameter(px, Variant(value_double=float(p[0])))
            al.write_parameter(py, Variant(value_double=float(p[1])))
        return get, set_

    def pivot_points(self, w=0.5e-3, w_fine=2.5e-3, hp=0.3, tol_nm=1.0):
        """SOP step 13: beam-tilt pivot points. With the pivot point off, a beam tilt also shifts the beam. The beam
        is tracked at +w and -w of beam tilt along one axis; the pivot point's 2x2 response of that movement is
        measured with one step along each of its components and the correction solved, first with a small wobble
        (the beam stays on its flanks), then with a larger one. Needs the eucentric focus (off focus a tilt moves the
        beam's image as well). tol_nm: residual beam movement per mrad."""
        ref = getattr(self, "_ref", None)
        if ref is None:
            raise AlignError("pivot points: no reference beam")
        m, sc, defl = self.m, self.sc, self.defl
        t0, n0 = time.time(), self.n_cur
        self.screen_in()
        m.optics.intensity = float(ref["v"])
        track = ref["track"]
        track.measure()
        bt0 = np.array([defl.beam_tilt.x, defl.beam_tilt.y], float)
        nm = ref["scale"] * 1e9

        def move(axis, w):
            """Half the beam's movement between +w and -w of beam tilt along axis (beam-shift m)."""
            e = np.zeros(2)
            e[axis] = w
            defl.beam_tilt = Point(*(bt0 + e))
            cp = track.measure()
            defl.beam_tilt = Point(*(bt0 - e))
            cm = track.measure()
            defl.beam_tilt = Point(*bt0)
            return (cp - cm) / 2

        out = {}
        for axis in (0, 1):
            get, set_ = self._pivot(axis)
            p0 = get()
            d = move(axis, w)
            d_start = float(np.hypot(*d) / (w * 1e3) * nm)
            cols = []
            for e in ((hp, 0.0), (0.0, hp)):
                set_(p0 + np.array(e))
                cols.append((move(axis, w) - d) / hp)
            K = np.array(cols).T                             # movement at wobble w per pivot unit
            if abs(np.linalg.det(K)) < 1e-30 or np.linalg.cond(K) > 20:
                set_(p0)
                raise AlignError("pivot points: no clear response (%s)" % "xy"[axis])
            p = p0 - np.linalg.solve(K, d)
            set_(p)
            for _ in range(2):                               # larger wobble: finer
                d = move(axis, w_fine)
                if np.hypot(*d) / (w_fine * 1e3) * nm < tol_nm:
                    break
                p = p - np.linalg.solve(K * (w_fine / w), d)
                set_(p)
            out["xy"[axis]] = (d_start, float(np.hypot(*d) / (w_fine * 1e3) * nm))
        c = track.measure()
        self.set_bs(c + ref["walk"] * (ref["v0"] - ref["v"]))
        self.info["pivot_points"] = dict(move_nm_per_mrad=out)
        sc.log("pivot points", move_nm_per_mrad_x=np.round(out["x"], 2), move_nm_per_mrad_y=np.round(out["y"], 2),
               secs=round(time.time() - t0, 2), current_readings=self.n_cur - n0)
        return out

    def after_height(self):
        """Steps that need the eucentric focus: the beam again (centre, crossover), then the pivot points (SOP 13).
        The rotation centre (SOP 14) is set in the nano-beam stage, where a diffraction pattern reads the beam tilt
        to ~0.02 mrad (the vendor's RunRotationCenterAlignment made it worse on the twin: 2.2 -> 5.3 mrad).
        Leaves imaging mode with the screen up and the beam spread as it was."""
        m, sc = self.m, self.sc
        v_spread = max(float(m.optics.intensity), 0.7)
        mag0 = sc.mag
        t0 = time.time()
        ok = True
        for name, step in (("beam refresh", self.refresh), ("pivot points", self.pivot_points)):
            try:
                step()
            except AlignError as e:
                ok = False
                sc.log("alignment step skipped", step=name, error=str(e))
        self._spread(v_spread)
        sc.set_mag(mag0)
        sc.log("column aligned (after height)", ok=ok, secs=round(time.time() - t0, 1))
        return ok

    # ------------------------------------------------------------------ nano-beam
    def nano_beam(self, spot=9, radius_nm=20.0, mag=None, tol=0.1):
        """A round beam of radius_nm at the working magnification, centred on the screen, by screen current: the
        crossover and the growth per unit of intensity are known from the alignment, so the intensity is set directly
        and trimmed from the measured size.
        Returns dict(v, r_nm, c (centring beam shift: the beam on the screen centre = the view centre), scale, track).
        Beam shift moves the beam along the specimen's x and y, metre for metre (checked against the twin's truth), so a
        particle is aimed at with its specimen offset (stages.picture_to_specimen). The cameras cannot give this on
        the twin: it draws the beam in screen coordinates on both, while the specimen picture is turned by the
        projector ((col, row) = (y, x) on the BM-Ceta at 330 kx)."""
        ref = getattr(self, "_ref", None)
        if ref is None:
            raise AlignError("nano-beam: the column alignment has not run")
        m, sc = self.m, self.sc
        t0, n0, f0 = time.time(), self.n_cur, self.n_flu
        m.optics.projector_mode = ProjectorMode.IMAGING
        if mag is not None:
            sc.set_mag(mag)
        m.optics.spot_size_index = int(spot)
        k = float(ref["g"].mean()) * EDGE_TO_RADIUS * ref["scale"]           # radius m per unit of intensity
        target = radius_nm * 1e-9
        v = ref["v0"] + target / k
        self.set_bs(ref.get("c0", self.bs()))
        Rs = self.screen_radius()
        b, r = None, 0.0
        for _ in range(4):
            m.optics.intensity = float(v)
            try:
                b = self.beam(2)
            except AlignError:
                try:
                    self.find_beam()
                    b = self.beam(2)
                except AlignError:
                    # not within reach at this magnification: centre it at the reference magnification first
                    work_mag = sc.mag
                    self.refresh()
                    sc.set_mag(work_mag)
                    m.optics.spot_size_index = int(spot)
                    m.optics.intensity = float(v)
                    self.set_bs(ref["c0"])
                    Rs = self.screen_radius()
                    b = self.beam(2)
            scale = Rs / float(np.mean(b["half"]))
            r = float(b["w"].mean()) * EDGE_TO_RADIUS * scale
            if abs(r - target) < tol * target:
                break
            v = v + (target - r) / k                         # the size is linear in intensity with slope k
        c = b["c"]
        self.set_bs(c)
        out = dict(v=float(v), r_nm=r * 1e9, c=c.copy(), scale=scale, track=b["track"], Rs=Rs, spot=int(spot),
                   mag=sc.mag, w_nm=(b["w"] * EDGE_TO_RADIUS * scale * 1e9).tolist())
        self.info["nano_beam"] = dict(intensity=float(v), radius_nm=r * 1e9, radius_xy_nm=out["w_nm"])
        sc.log("nano-beam", intensity=round(float(v), 5), radius_nm=round(r * 1e9, 1), radius_xy_nm=np.round(out["w_nm"], 1),
               secs=round(time.time() - t0, 1), current_readings=self.n_cur - n0, flucam_frames=self.n_flu - f0)
        return out


class BeamTrack:
    """Cheap re-measurement of the centring beam shift after a small change (same intensity, same beam size).

    The full sweep recorded each flank as current against beam shift. Sitting at the four half-current points, the
    current read there is looked up on the recorded flank: that gives how far each edge has moved, and the mean of
    the two edges of an axis is the change of the centring value (a change of the total current moves the two
    edges opposite ways and cancels). About ten readings instead of a few hundred."""

    def __init__(self, col: Column, c, axes, plateau):
        self.col = col
        self.c = np.array(c, float)
        self.pl = plateau
        self.flanks = []                                     # per axis: two (offset from centre, current) tables
        for axis in (0, 1):
            tabs = []
            for xs, f in axes[axis]["tabs"]:
                u = np.asarray(xs) - axes[axis]["c"]          # offsets from the centring value of that axis
                order = np.argsort(f, kind="stable")
                fm = np.maximum.accumulate(np.asarray(f)[order])
                keep = np.concatenate([[True], np.diff(fm) > 1e-6])
                tabs.append((fm[keep], u[order][keep]))
            self.flanks.append(tabs)

    def measure(self, reps=2, lo=0.12, hi=0.88) -> np.ndarray:
        """The centring beam shift now. Falls back to a full sweep when an edge has moved out of its flank."""
        col = self.col
        c = self.c.copy()
        for _ in range(reps):
            col.set_bs(c)
            pl = col.current()
            new = c.copy()
            for axis in (0, 1):
                est = []
                for fm, u in self.flanks[axis]:
                    e = float(np.interp(0.5, fm, u))          # where this flank's half-current point was
                    p = c.copy()
                    p[axis] += e
                    col.set_bs(p)
                    I = col.current() / pl
                    if not lo < I < hi:
                        col.set_bs(c)
                        b = col.beam(2)                       # too far: measure in full and re-arm
                        self.c, self.pl, self.flanks = b["c"].copy(), b["plateau"], b["track"].flanks
                        return b["c"].copy()
                    est.append(c[axis] + e - float(np.interp(I, fm, u)))
                new[axis] = float(np.mean(est))
            c = new
        self.c = c
        col.set_bs(c)
        return c.copy()
