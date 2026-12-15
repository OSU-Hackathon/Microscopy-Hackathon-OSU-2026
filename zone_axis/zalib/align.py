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

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import Point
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
        return float(np.mean([self.m.detectors.screen.measure_current() for _ in range(n)]))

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

    def screen_radius(self) -> float:
        """Radius of the viewing screen at the specimen (m), from the pixel size of one Flucam frame."""
        self.screen_in()
        img = self.m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, 0.01)
        self.n_flu += 1
        self.Rs = 0.5 * float(img.metadata.binary_result.pixel_size.x) * np.asarray(img.data).shape[0]
        return self.Rs

    # ------------------------------------------------------------------ gun tilt
    def gun_tilt(self, h=0.15, passes=2, tol=0.004):
        """Maximise the screen current with the gun tilt: parabola vertex of ln I along x and y (see module text)."""
        sc, defl = self.sc, self.defl
        t0 = time.time()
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
        self._ref = dict(mag=sc.mag, Rs=self.Rs, v=v_hi, track=hi["track"], walk=s_in, v0=v0)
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


    # ------------------------------------------------------------------ whole stage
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
        for name, step in (("gun tilt", self.gun_tilt), ("C2 aperture", self.c2_aperture)):
            try:
                step()
            except AlignError as e:
                ok = False
                sc.log("alignment step skipped", step=name, error=str(e))
        self._spread(v_spread)
        sc.log("column aligned", ok=ok, secs=round(time.time() - t0, 1), current_readings=self.n_cur,
               flucam_frames=self.n_flu)
        return ok

    def recentre(self):
        """Beam shift again, after the eucentric height is set: off the eucentric height the beam lands elsewhere,
        so the centring found before no longer holds. One tracked look at the reference beam."""
        ref = getattr(self, "_ref", None)
        if ref is None:
            return False
        m, sc = self.m, self.sc
        v_spread = max(float(m.optics.intensity), 0.7)
        t0 = time.time()
        m.optics.projector_mode = ProjectorMode.IMAGING
        sc.set_mag(ref["mag"])
        self.Rs = ref["Rs"]
        self.screen_in()
        m.optics.intensity = float(ref["v"])
        c_before = self.bs()
        try:
            c = ref["track"].measure()
            self.set_bs(c + ref["walk"] * (ref["v0"] - ref["v"]))
            moved = float(np.hypot(*(self.bs() - c_before)))
            sc.log("beam re-centred", moved_nm=round(moved * 1e9), secs=round(time.time() - t0, 1))
            ok = True
        except AlignError as e:
            self.set_bs(c_before)
            sc.log("beam re-centring skipped", error=str(e))
            ok = False
        self._spread(v_spread)
        return ok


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
