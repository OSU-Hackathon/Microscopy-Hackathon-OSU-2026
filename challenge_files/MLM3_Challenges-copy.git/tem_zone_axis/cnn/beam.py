"""Condensed-beam alignment from Flucam frames only (safe for any beam): centring with beam shift, condenser
stigmation from the beam's ellipticity, crossover search, and placing the probe on a pixel of the image."""
from __future__ import annotations

import math

import numpy as np
from autoscript_tem_microscope_client.structures import Point


def blob(d):
    """Centroid (row, col), area (px) and ellipticity of the bright beam on a Flucam frame, or None."""
    d = np.asarray(d, float)
    b = d - np.median(d)
    if b.max() <= 0:
        return None
    from scipy.ndimage import gaussian_filter, label
    s = gaussian_filter(b, 1.0)
    mk = s > 0.5 * s.max()
    lab, n = label(mk)
    if n == 0:
        return None
    k = lab[np.unravel_index(np.argmax(s), s.shape)]
    mk = lab == k
    # detection test: the blob's excess over the background must exceed 8 sigma of the summed noise
    from scipy.ndimage import binary_dilation
    bg = d[~binary_dilation(mk, iterations=5)]
    if bg.size < 100:
        bg = d.ravel()
    bgm, bgs = float(bg.mean()), float(bg.std()) + 1e-3
    excess = float((d[mk] - bgm).sum())
    if excess < 8 * bgs * math.sqrt(mk.sum()) or d[mk].mean() < bgm + 2 * bgs:
        return None
    ii, jj = np.nonzero(mk)
    w = np.clip(b[mk], 0, None) + 1e-9
    ci, cj = np.average(ii, weights=w), np.average(jj, weights=w)
    cov = np.cov(np.vstack([ii, jj]), aweights=w) if len(ii) > 3 else np.eye(2)
    ev = np.linalg.eigvalsh(cov)
    ell = float((ev[1] - ev[0]) / max(ev[1] + ev[0], 1e-9))
    edge = ii.min() == 0 or jj.min() == 0 or ii.max() == d.shape[0] - 1 or jj.max() == d.shape[1] - 1
    return {"c": np.array([ci, cj]), "area": float(mk.sum()), "ell": ell, "edge": bool(edge),
            "r": math.sqrt(mk.sum() / math.pi), "peak": float(s.max())}


class BeamAligner:
    def __init__(self, scope, log=print):
        self.S = scope
        self.m = scope.m
        self.log = log
        self.J = {}                     # mag -> 2x2 (flucam px per beam-shift unit)

    def look(self, n=512, tries=2):
        for _ in range(tries):
            img, cur = self.S.flucam(n, 0.02)
            r = blob(img.data)
            if r is not None:
                break
        return r, img

    def calibrate_shift(self, mag, step):
        S = self.S
        b0 = S.beam_shift
        r0, _ = self.look()
        if r0 is None:
            raise RuntimeError("beam not visible for calibration at %d x" % mag)
        cols = []
        for k in range(2):
            st = step
            for _ in range(5):
                d = np.zeros(2); d[k] = st
                S.beam_shift = b0 + d
                r1, _ = self.look()
                if r1 is not None and not r1["edge"]:
                    break
                st /= 2
            S.beam_shift = b0
            if r1 is None:
                raise RuntimeError("beam lost while calibrating beam shift at %d x" % mag)
            cols.append((r1["c"] - r0["c"]) / st)
        J = np.column_stack(cols)
        self.J[mag] = J
        return J

    def centre(self, target=None, iters=3, tol_px=3.0):
        """Move the beam's centroid to target (row, col; default the frame centre) with beam shift."""
        S = self.S
        mag = self.m.optics.magnification.value.nominal
        r, img = self.look()
        if r is None:
            raise RuntimeError("beam not visible at %d x" % mag)
        n = img.data.shape[0]
        target = np.array([(n - 1) / 2, (n - 1) / 2]) if target is None else np.asarray(target, float)
        if mag not in self.J:
            if self.J:                                   # the response scales with magnification
                m0 = min(self.J, key=lambda k: abs(math.log(k / mag)))
                self.J[mag] = self.J[m0] * (mag / m0)
            else:
                px = img.metadata.binary_result.pixel_size.x
                self.calibrate_shift(mag, 50 * px)
        J = self.J[mag]
        prev = None
        for _ in range(iters):
            r, _ = self.look()
            if r is None:                                # lost: undo the last step and stop
                if prev is not None:
                    S.beam_shift = prev
                r, _ = self.look()
                break
            err = target - r["c"]
            if np.hypot(*err) < tol_px:
                break
            prev = S.beam_shift
            S.beam_shift = prev + np.linalg.solve(J, err)
        return r

    def stigmate(self, evals=40, step=0.5, at=None):
        """Minimise the ellipticity of the beam with the condenser stigmator: pattern search whose step grows while
        it keeps improving in one direction and shrinks when nothing improves."""
        stig = self.m.optics.stigmators

        def get():
            p = stig.condenser_stigmator
            return np.array([p.x, p.y])

        def put(v):
            stig.condenser_stigmator = Point(float(v[0]), float(v[1]))

        def f():
            if at is not None:
                self.m.optics.intensity = float(at)
            r, _ = self.look()
            return 1.0 if r is None or r["edge"] else r["ell"]
        x = get(); fx = f(); n = 0
        dirs = [np.array([1.0, 0]), np.array([-1.0, 0]), np.array([0, 1.0]), np.array([0, -1.0])]
        while step > 0.01 and n < evals and fx > 0.02:
            improved = False
            for d in dirs:
                put(x + step * d); fy = f(); n += 1
                if fy < fx:
                    x, fx, improved = x + step * d, fy, True
                    while n < evals:                       # keep going while it helps, doubling the step
                        put(x + 2 * step * d); fz = f(); n += 1
                        if fz < fx:
                            x, fx, step = x + 2 * step * d, fz, step * 2
                        else:
                            break
                    break
            if not improved:
                step /= 2
        put(x)
        return fx

    def crossover(self, lo, hi, n=11, rounds=3):
        """Intensity with the smallest beam area between lo and hi (coarse then fine)."""
        m = self.m
        best = None
        v_in = float(m.optics.intensity)
        for _ in range(rounds):
            vs = np.linspace(lo, hi, n)
            rows = []
            for v in vs:
                m.optics.intensity = float(v)
                r, _ = self.look()
                # at crossover the beam is brightest: maximise the (smoothed) peak, robust against noise specks
                rows.append((-r["peak"] if r is not None and not r["edge"] else 1e12, v))
            a, b_ = min(rows)
            if a >= 1e12:                                # beam never seen: keep what we had
                break
            best = b_
            w = (hi - lo) / (n - 1)
            lo, hi = best - w, best + w
        best = v_in if best is None else best
        m.optics.intensity = float(best)
        return best

    def find(self, lo=0.35, hi=0.75, step=0.02):
        """Coarse intensity scan: the intensity where the beam is smallest and still seen (near crossover). A beam
        only partly on the screen is steered in with beam shift first."""
        for attempt in range(3):
            rows, edges = [], []
            for v in np.arange(lo, hi + 1e-9, step):
                self.m.optics.intensity = float(v)
                r, _ = self.look(tries=1)
                if r is not None:
                    (edges if r["edge"] else rows).append((r["area"], float(v), r))
            if rows:
                v = max(rows, key=lambda t: t[2]["peak"])[1]
                self.m.optics.intensity = v
                return v
            if not edges:
                break
            # steer: put the brightest partial beam towards the centre (beam shift ~ +/- a tenth of the field)
            _, v, r = max(edges, key=lambda t: t[2]["peak"])
            self.m.optics.intensity = v
            self.centre(iters=2, tol_px=20)
        raise RuntimeError("condensed beam not found on the screen")

    def condense(self, spot=9):
        """Small round probe at crossover, centred on the optical axis at high magnification. Returns intensity."""
        S, m = self.S, self.m
        S.imaging()
        # the beam seen in imaging is the beam at the specimen only in focus: a defocused objective moves the apparent
        # crossover by alpha * defocus (the specimen must also be at the eucentric height: defocus = z error)
        S.defocus = 0.0
        m.optics.spot_size_index = spot
        S.set_mag(8300)
        v = self.find()
        self.centre()
        e = self.stigmate(at=v - 0.05, step=0.5, evals=30)    # far from crossover: no false minimum
        m.optics.intensity = v
        v = self.crossover(v - 0.03, v + 0.03, n=7, rounds=2)
        self.centre()
        e = self.stigmate(at=v - 0.015, step=0.1, evals=25)   # near crossover: fine
        self.log("condenser stigmation: ellipticity %.3f" % e)
        m.optics.intensity = v
        v = self.crossover(v - 0.02, v + 0.02, n=9)
        self.centre()
        for mag in (21500, 46000):
            S.set_mag(mag)
            r, _ = self.look()
            if r is None:
                raise RuntimeError("probe lost going to %d x" % mag)
            self.centre()
            v = self.crossover(v - 0.003, v + 0.003, n=5, rounds=1)
            self.centre(tol_px=1.5)
        r, img = self.look()
        # verification: a stigmated crossover is ~2 px at 46 kx; if not, search wider and finer by peak brightness
        for _ in range(2):
            if r is not None and r["r"] <= 3.0:
                break
            v = self.crossover(v - 0.012, v + 0.012, n=13, rounds=2)
            self.centre(tol_px=1.0)
            r, img = self.look()
        if r is None:
            raise RuntimeError("probe lost at the end of condense")
        px = img.metadata.binary_result.pixel_size.x
        self.probe_r_nm = r["r"] * px * 1e9
        self.log("probe: intensity %.4f, radius %.1f nm at %d x" % (v, self.probe_r_nm, m.optics.magnification.value.nominal))
        return v
