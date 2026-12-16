"""Challenge 3.11 (MLM3, tem_zone_axis): autonomous nanoparticle search, eucentric height and zone-axis alignment.

    run(microscope, sample, out_dir) -> {"images": [...], ...}

Only AutoScript calls and the images they return, plus EDMORE's AutoAligner helpers (beam measurement on the Flucam
and the condenser crossover calibration), which the challenge allows. No ground truth is read.

1. Condenser: crossover intensity I0 and beam radius per unit intensity k from the AutoAligner's beam-size
   calibration (Flucam). The imaging beam is then sized to each field (radius ~0.75 field: enough dose to see small
   particles, far below the camera limits), and the focused spot (intensity I0, the nano-beam) is put on the optical
   axis with beam shift at 11 kx -> 46 kx -> 120 kx (Flucam, response matrix measured on the fly). Diffraction always
   uses the same intensity, so the spot stays where it was centred even if the C2 aperture is off axis.
2. Search (46 kx): compact objects found with a scale-space blob detector (strong, isolated, near the centre), else
   specimen texture; spiral search over the grid. Centring with a stage move calibrated per magnification from two
   test moves (image cross-correlation), final approach always in +x/+y (backlash).
3. Eucentric height: the particle walks sideways by z sin(d alpha) when alpha changes. The walk is measured by
   cross-correlation and z is found by secant iteration in stage Z (scale and direction from the data). Coarse at
   46 kx (1 deg), fine at the centring magnification (2 deg). A height error is a defocus error, so this also
   focuses the specimen (objective at eucentric focus).
4. Zone axis: nano-beam diffraction on the centred particle, dose checked on the Flucam and the screen current
   before the BM-Ceta sees the pattern. The intensity-weighted centroid of the Bragg spots points to the Laue-circle
   centre; alpha / beta are stepped (Newton with a measured response matrix, at most 1 deg per step, the particle
   re-centred in between) until the centroid vanishes.
5. HRTEM at 660 kx: particle centred, objective defocus at Scherzer (-1.2 sqrt(Cs lambda), image metadata), images saved (.npy + .png).
   The run ends in TEM imaging with a spread beam and the screen up.

Camera safety: condensed beams are only looked at on the Flucam. The BM-Ceta sees imaging frames with a beam at least
as wide as the field (dose rate estimated from the screen current), or diffraction patterns whose peak dose rate was
estimated from the screen current and the central-disc size on the Flucam (below 40 % of the full well per frame).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, Point, StagePosition

SCHERZER_M = -60e-9            # about Scherzer focus at 300 kV (as in the challenge's example)
FULL_WELL_E = 2500.0           # e per native pixel and frame (challenge)
DAMAGE = 1e5                   # e per native pixel and second (challenge)
SPREAD_INTENSITY = 0.75        # wide beam (search at low magnification, end of run)
SEARCH_MAG, CENTRE_MAG, HR_MAG, LOW_MAG = 46_000, 120_000, 660_000, 7_300
VIEW_DEFOCUS = {SEARCH_MAG: -20e-6, CENTRE_MAG: -10e-6, 245_000: -4e-6, 660_000: -1e-6}   # Fresnel contrast: small cubes and
# thin carbon are invisible under shot noise near focus
MAX_TILT_STEP_DEG = 1.0
IMAGING_SPOT, NBD_SPOT = 3, 9   # spot 9: small source (small nano-beam) and little current (camera-safe patterns)
LOG = print


def wavelength_m(volts):
    """Relativistic electron wavelength."""
    h, me, e, c = 6.62607015e-34, 9.1093837e-31, 1.602176634e-19, 2.99792458e8
    return h / math.sqrt(2 * me * e * volts * (1 + e * volts / (2 * me * c * c)))


def diff_mrad_per_px(img):
    """Diffraction pixel calibration in mrad. A real camera (and the twin) reports reciprocal space in 1/m
    (angle / wavelength); older twins reported radians. Values > 1 can only be 1/m."""
    px = float(img.metadata.binary_result.pixel_size.x)
    if px > 1.0:
        try:
            volts = float(img.metadata.optics.acceleration_voltage)
        except Exception:
            volts = 300e3
        return px * wavelength_m(volts) * 1e3
    return px * 1e3


def scherzer_m(img):
    """Scherzer defocus -1.2 sqrt(Cs lambda) from the image's optics metadata (fallback: -60 nm)."""
    try:
        o = img.metadata.optics
        cs, volts = float(o.spherical_aberration), float(o.acceleration_voltage)
        if cs > 0 and volts > 0:
            return -1.2 * math.sqrt(cs * wavelength_m(volts))
    except Exception:
        pass
    return SCHERZER_M


def xcorr(a, b, sig=1.5):
    """Shift (rows, cols) of a relative to b, sub-pixel, and the correlation peak's significance."""
    a = ndi.gaussian_filter(a, sig)
    b = ndi.gaussian_filter(b, sig)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    X = A * np.conj(B)
    c = np.abs(np.fft.ifft2(X / (np.abs(X) ** 0.5 + 1e-12)))
    i = np.unravel_index(int(np.argmax(c)), c.shape)
    out = []
    for ax in (0, 1):
        n = c.shape[ax]
        im, ip = list(i), list(i)
        im[ax], ip[ax] = (i[ax] - 1) % n, (i[ax] + 1) % n
        y0, ym, yp = c[i], c[tuple(im)], c[tuple(ip)]
        den = ym - 2 * y0 + yp
        off = 0.5 * (ym - yp) / den if den != 0 else 0.0
        out.append(((i[ax] + n // 2) % n - n // 2) + float(np.clip(off, -0.5, 0.5)))
    return np.array(out), float((c.max() - c.mean()) / (c.std() + 1e-12))


def local_shift(a, b, rc, s, half=48):
    """Shift of a relative to b in a window around rc (row, col) of b, starting from the whole-frame shift s: follows
    one object and ignores features at other heights (parallax under tilt). (shift, significance) or (s, 0)."""
    n = b.shape[0]
    r, c = int(round(rc[0])), int(round(rc[1]))
    sr, sc = int(round(s[0])), int(round(s[1]))
    if min(r, c, r + sr, c + sc) < half or max(r, c, r + sr, c + sc) > n - half:
        return np.asarray(s, float), 0.0
    wb = b[r - half:r + half, c - half:c + half]
    wa = a[r + sr - half:r + sr + half, c + sc - half:c + sc + half]
    d, q = xcorr(wa, wb)
    return np.array([sr, sc], float) + d, q


def find_particles(a, px_m, d_min=3e-9, d_max=60e-9, z_min=6.0, max_peaks=300):
    """Compact objects (either contrast sign), best first: [(row, col, score, diameter_m)]."""
    n = a.shape[0]
    lit = ndi.binary_erosion(ndi.gaussian_filter(a, 4) > 0.4 * np.percentile(a, 90), iterations=12)
    b = ndi.gaussian_filter(a, 1.0)
    bg = ndi.uniform_filter(ndi.median_filter(b[::4, ::4], size=int(np.clip(0.75 * d_max / px_m, 5, n // 12)) | 1), 3)
    bg = ndi.zoom(bg, n / bg.shape[0], order=1)[:n, :n]
    noise = 1.4826 * np.median(np.abs(b - bg)) + 1e-9
    z = (b - bg) / noise
    cand = []
    sizes = np.unique(np.clip(np.geomspace(d_min, d_max / 2, 4) / px_m / 2.5, 1.0, 30.0).round(1))
    for sign in (-1, 1):
        for s_px in sizes:
            L = -s_px ** 2 * ndi.gaussian_laplace(sign * z, s_px)
            pk = (L == ndi.maximum_filter(L, size=int(3 * s_px) | 1)) & (L > z_min)
            r, c = np.nonzero(pk)
            if len(r) > max_peaks:
                top = np.argsort(L[r, c])[-max_peaks:]
                r, c = r[top], c[top]
            for ri, ci in zip(r, c):
                if min(ri, ci, n - 1 - ri, n - 1 - ci) >= 3 * s_px + 4 and lit[ri, ci]:
                    cand.append((int(ri), int(ci), float(L[ri, ci]), 2.5 * s_px * px_m))
    cand.sort(key=lambda o: -o[2])
    cand = cand[:max_peaks]
    keep = []
    for o in cand:
        if all(math.hypot(o[0] - k[0], o[1] - k[1]) > max(3.0, 0.6 * o[3] / px_m) for k in keep):
            keep.append(o)
    out = []
    for o in keep:
        r0 = max(2.5 * o[3] / px_m, 8.0)
        crowd = sum(k[2] for k in keep if k is not o and math.hypot(o[0] - k[0], o[1] - k[1]) < r0)
        centre = 1.0 - 0.5 * math.hypot(o[0] - n / 2, o[1] - n / 2) / (n / 2)
        out.append((o[0], o[1], o[2] / (1.0 + crowd / max(o[2], 1e-9)) * centre, o[3]))
    out.sort(key=lambda o: -o[2])
    return out


class ZoneAxisRun:
    def __init__(self, m, sample, out_dir, log=LOG):
        from tem_twin3.autoalign import AutoAligner
        self.m = m
        self.sample = sample
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.st = m.specimen.stage
        self.defl = m.optics.deflectors
        self.t0 = time.time()
        self.scherzer = SCHERZER_M
        self.al = AutoAligner(m, log=lambda s: None)
        self.cal = None                         # crossover: {"i0", "k" (m radius per unit), "side"}
        self.spot_J_mag = LOW_MAG
        bs = m.optics.deflectors.beam_shift
        self.bs_img = Point(float(bs.x), float(bs.y))  # imaging beam shift (wide beam), as found at the start
        self.part_off = None                            # particle offset (field half-widths) after recentre
        self.bs_nbd = None                              # nano-beam: centred with spot NBD_SPOT at crossover
        self.spot_J = None                      # spot centre (field half-widths) per m beam shift, 11 kx
        self.stage_J = {}                       # mag -> image px (row, col) per metre of stage (x, y)
        self.mag_now = None
        self.images = []
        self.report = {"sample": sample, "steps": []}

    def note(self, what, **kw):
        kw["t"] = round(time.time() - self.t0, 1)
        self.report["steps"].append(dict(what=what, **kw))
        self.log("  [%5.0fs] %s %s" % (kw["t"], what, json.dumps({k: v for k, v in kw.items() if k != "t"}, default=str)))

    # ================================================================== optics, cameras, stage
    def set_mag(self, nominal):
        mags = list(self.m.optics.magnification.available_values)
        v = min(mags, key=lambda v: abs(math.log(v.nominal / nominal)))
        self.m.optics.magnification.value = v
        self.mag_now = nominal

    def field_m(self, nominal):
        return {7_300: 8.35e-6, 11_000: 5.54e-6, 20_000: 3.0e-6, 46_000: 1.29e-6, 120_000: 0.495e-6, 245_000: 0.242e-6,
                660_000: 0.0901e-6}.get(nominal, 1.29e-6 * 46_000 / nominal)

    def beam_for_field(self, nominal):
        """Intensity for a parallel beam of radius ~1.5 x the field (crossover calibration; the condenser may be
        astigmatic, so the beam is made well wider than the field)."""
        return SPREAD_INTENSITY      # the beam centre walks with intensity (C2 misalignment): a condensed imaging
        # beam can miss the field, so imaging always uses the wide beam (also the gentlest on the camera)
        r = max(1.5 * self.field_m(nominal), 0.6e-6)
        return float(np.clip(self.cal["i0"] + self.cal["side"] * r / self.cal["k"], 0.0, 1.0))

    def imaging(self, nominal=None, defocus=None):
        """Imaging mode, screen up, beam sized for the field (never a condensed beam on the BM-Ceta)."""
        m = self.m
        m.optics.intensity = SPREAD_INTENSITY
        m.optics.projector_mode = ProjectorMode.IMAGING
        m.optics.spot_size_index = IMAGING_SPOT
        m.optics.deflectors.beam_shift = self.bs_img
        if nominal:
            self.set_mag(nominal)
        m.optics.intensity = self.beam_for_field(self.mag_now or SEARCH_MAG)
        if defocus is not None:
            m.optics.focusing.tem.defocus = float(defocus)
        self.screen(False)

    def screen(self, inserted):
        s = self.m.detectors.screen
        if (str(s.position) == "Inserted") != inserted:
            s.insert() if inserted else s.retract()

    def ceta(self, n=512, t=0.5):
        self.screen(False)
        img = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
        self.scherzer = scherzer_m(img)
        return img.data.astype(np.float64), float(img.metadata.binary_result.pixel_size.x)

    def pos(self):
        return self.st.position

    def tilts(self):
        p = self.pos()
        return math.degrees(p.a), math.degrees(p.b)

    def move_xy(self, dx, dy, backlash=40e-9):
        p = self.pos()
        tx, ty = p.x + dx, p.y + dy
        if dx < 0 or dy < 0:
            self.st.absolute_move(StagePosition(x=tx - (backlash if dx < 0 else 0.0), y=ty - (backlash if dy < 0 else 0.0)))
        self.st.absolute_move(StagePosition(x=tx, y=ty))

    def move_z(self, dz):
        self.st.absolute_move(StagePosition(z=self.pos().z + dz))

    def tilt_to(self, a_deg, b_deg, backlash_deg=0.15):
        a0, b0 = self.tilts()
        if a_deg < a0 - 1e-4 or b_deg < b0 - 1e-4:
            self.st.absolute_move(StagePosition(a=math.radians(a_deg - (backlash_deg if a_deg < a0 else 0.0)),
                                                b=math.radians(b_deg - (backlash_deg if b_deg < b0 else 0.0))))
        self.st.absolute_move(StagePosition(a=math.radians(a_deg), b=math.radians(b_deg)))

    # ================================================================== 1. condenser
    def flu_beam(self, intensity=None, n=512, exposure=0.05):
        """Beam on the Flucam: centre (field half-widths, x right, y up), radius (m, from the lit area), astigmatism
        vector q = (cxx - cyy, 2 cxy) / (cxx + cyy) of the lit area, and whether it touches the frame edge."""
        if intensity is not None:
            self.m.optics.intensity = float(intensity)
        al = self.al
        img = al.acquire(al.cam_for("spot"), n, exposure)
        a = img.data.astype(np.float64)
        n = a.shape[1]
        a = a - np.median(a)
        peak = np.percentile(a, 99.9)
        noise = 1.4826 * np.median(np.abs(a)) + 1.0
        if not peak > 8 * noise:                             # no beam in the field (only noise / specimen)
            return None
        ys, xs = np.nonzero(a > 0.25 * peak)
        if len(xs) < 6:
            return None
        px = float(img.metadata.binary_result.pixel_size.x)
        u, v = xs - xs.mean(), ys - ys.mean()
        cxx, cyy, cxy = (u * u).mean(), (v * v).mean(), (u * v).mean()
        lit = a > 0.25 * peak                                # clipped: a real share of the frame border is lit
        edge = np.concatenate([lit[0], lit[-1], lit[:, 0], lit[:, -1]]).mean() > 0.02
        return {"c": np.array([(xs.mean() + 0.5) / (n / 2) - 1, 1 - (ys.mean() + 0.5) / (n / 2)]),
                "r": math.sqrt(len(xs) / math.pi) * px, "q": np.array([cxx - cyy, 2 * cxy]) / (cxx + cyy),
                "edge": bool(edge)}

    def condenser(self):
        """Crossover calibration and condenser stigmation with spot NBD_SPOT on the Flucam at the lowest HM
        magnification (7.3 kx, ~12 frames). Far from crossover the lit area's second moments give an astigmatism
        vector that is monotonic in the condenser stigmator (Newton from a measured response); near crossover an
        astigmatic beam collapses to line foci, so the crossover is fitted only after stigmation."""
        m = self.m
        m.optics.projector_mode = ProjectorMode.IMAGING
        m.optics.intensity = SPREAD_INTENSITY
        m.optics.spot_size_index = NBD_SPOT
        self.set_mag(LOW_MAG)
        self.screen(True)
        try:
            # the crossover is near I = 0.49 for spot 9; 0.54 .. 0.58 keeps the beam (radius ~1-2 um) inside the
            # 8 um field while far enough from crossover for the astigmatism to show as an ellipse
            self.centre_spot(LOW_MAG, intensity=0.56, quick=True)   # coarse: keep the wide beam off the edges
            self._c2stig(0.58, 0.54)
            self._crossover_v((0.44, 0.48, 0.52)) or self._crossover((0.58, 0.54, 0.56, 0.60))
            if self.cal:
                self.spot_J = self.centre_spot(LOW_MAG)        # response measured with the focused spot
        except Exception as ex:
            self.note("condenser failed", error=repr(ex))
        finally:
            m.optics.intensity = SPREAD_INTENSITY
            m.optics.spot_size_index = IMAGING_SPOT
            m.optics.deflectors.beam_shift = self.bs_img
            self.screen(False)

    def _crossover_v(self, intensities):
        """Crossover from beams on both sides of it: r = k |I - i0| is a V, so the outer pair gives
        i0 = (I1 r2 + I2 r1) / (r1 + r2) independent of k. True if the middle beam is the smallest."""
        bs = [(I, self.flu_beam(I)) for I in intensities]
        if any(b is None or b["edge"] for _, b in bs):
            return False
        (i1, b1), (im, bm), (i2, b2) = bs
        r1, rm, r2 = b1["r"], bm["r"], b2["r"]
        if not (rm < r1 and rm < r2):
            return False
        i0 = (i1 * r2 + i2 * r1) / (r1 + r2)
        self.cal = {"i0": float(i0), "k": float((r1 + r2) / (i2 - i1)), "side": 1.0 if SPREAD_INTENSITY > i0 else -1.0}
        self.note("crossover (V)", cal=self.cal, r_um=[round(r * 1e6, 3) for r in (r1, rm, r2)])
        return True

    def _crossover(self, intensities):
        """Two un-clipped beams (radius 0.4 .. 3 um) on the same side: r = k |I - i0|."""
        pts = []
        for I in intensities:
            b = self.flu_beam(I)
            if b is None or b["edge"] or not 0.4e-6 < b["r"] < 3e-6:
                continue
            if pts and abs(I - pts[0][0]) < 0.02:
                continue
            pts.append((float(I), b["r"]))
            if len(pts) == 2:
                break
        if len(pts) < 2:
            self.note("crossover: no usable beam", pts=pts)
            self.cal = None
            return
        (i1, r1), (i2, r2) = pts
        k = (r1 - r2) / (i1 - i2)
        if abs(k) < 1e-7:
            self.cal = None
            return
        i0 = i1 - r1 / k
        self.cal = {"i0": float(i0), "k": float(abs(k)), "side": 1.0 if k > 0 else -1.0}
        self.note("crossover", cal=self.cal, pts=pts)

    def _at_radius(self, r):
        return float(np.clip(self.cal["i0"] + self.cal["side"] * r / self.cal["k"], 0.0, 1.0))

    def _c2stig(self, i_big, i_small, step=0.1):
        stig = self.m.optics.stigmators
        get = lambda: np.array([stig.condenser_stigmator.x, stig.condenser_stigmator.y])
        put = lambda p: setattr(stig, "condenser_stigmator", Point(float(p[0]), float(p[1])))
        s0 = get()
        b0 = self.flu_beam(i_big)
        if b0 is None:
            return
        q0 = b0["q"]
        if np.hypot(*q0) < 0.03:
            self.note("condenser astigmatism ok", q=q0.round(3).tolist())
            return
        cols = []
        for d in ((step, 0.0), (0.0, step)):
            put(s0 + np.array(d))
            b = self.flu_beam()
            cols.append((b["q"] - q0) / step if b is not None else np.zeros(2))
        J = np.array(cols).T
        if abs(np.linalg.det(J)) < 1e-4:
            put(s0)
            self.note("condenser astigmatism: no response", J=J.round(3).tolist())
            return
        s, q, rs = s0, q0, b0["r"]
        for I in (i_big, i_big, i_small, i_small):
            b = self.flu_beam(I)                              # q ~ dz / zc: the gain grows as the beam shrinks
            if b is None:
                break
            q = b["q"]
            if np.hypot(*q) < 0.02:
                if I == i_small:
                    break
                continue
            ds = np.clip(np.linalg.solve(J * (rs / b["r"]), q), -0.5, 0.5)
            s = s - ds
            put(s)
        self.note("condenser astigmatism", q0=q0.round(3).tolist(), q=q.round(3).tolist(),
                  stig=[round(float(x), 4) for x in s])

    NBD_RADIUS_M = 20e-9         # nominal (Flucam scale); the real disc is ~1.5-2x larger: ~30-40 nm

    def nbd_intensity(self):
        if not self.cal:
            return None
        return float(self.cal["i0"] + self.cal["side"] * self.NBD_RADIUS_M / self.cal["k"])

    def fine_crossover(self, mag=CENTRE_MAG, d=0.004):
        """The crossover to ~1e-4 in intensity at high magnification (Flucam pixels ~1 nm): the spot radius is a V,
        r = k |I - i0|, so one point on each side gives i0 = (I1 r2 + I2 r1) / (r1 + r2). Iterated once."""
        if not self.cal:
            return
        m = self.m
        self.set_mag(mag)
        self.screen(True)
        m.optics.projector_mode = ProjectorMode.IMAGING
        m.optics.spot_size_index = NBD_SPOT
        i0 = self.cal["i0"]
        self.spot_chain()                                    # the spot inside the field at this magnification
        if self.spot_J is not None and self.spot_J_mag == mag:   # then the wider test beam centred too
            self.centre_spot(mag, self.spot_J, intensity=i0 + self.cal["side"] * d)
        dd, fits, tries = d, 0, 0
        while fits < 2 and tries < 6:
            tries += 1
            b1, b2 = self.flu_beam(i0 - dd), self.flu_beam(i0 + dd)
            if b1 is None or b2 is None or b1["edge"] or b2["edge"]:
                dd *= 0.5                                    # a beam clipped by the frame: come closer
                continue
            r1, r2 = b1["r"], b2["r"]
            if fits == 0 and abs(r1 - r2) < 0.2 * (r1 + r2) and (r1 + r2) < 2 * self.cal["k"] * dd * 0.5:
                self.note("fine crossover: not a V", r_nm=[round(r1 * 1e9, 1), round(r2 * 1e9, 1)])
                break                                        # both radii tiny and equal: not the beam
            i0 = ((i0 - dd) * r2 + (i0 + dd) * r1) / (r1 + r2)
            self.cal["i0"], self.cal["k"] = float(i0), float((r1 + r2) / (2 * dd))
            self.note("fine crossover", i0=round(i0, 5), k=self.cal["k"], d=dd, r_nm=[round(r1 * 1e9, 1), round(r2 * 1e9, 1)])
            fits += 1
            dd /= 3
        if not fits:
            self.note("fine crossover: beam not measurable", i0=i0)

    def centre_spot(self, mag, J=None, intensity=None, quick=False, _retry=True, target=None):
        """Focused spot (intensity I0) onto the centre of the Flucam field with beam shift. J: response of the
        centre (field half-widths) to beam shift (m); measured if not given. Returns the J used (at this mag)."""
        m = self.m
        self.set_mag(mag)
        self.screen(True)
        m.optics.spot_size_index = NBD_SPOT                 # the beam position depends on the spot size
        if self.bs_nbd is not None:
            self.defl.beam_shift = self.bs_nbd
        m.optics.intensity = float(self.nbd_intensity() if intensity is None else intensity)
        get = lambda: np.array([self.defl.beam_shift.x, self.defl.beam_shift.y])
        put = lambda p: setattr(self.defl, "beam_shift", Point(float(p[0]), float(p[1])))
        b = self.flu_beam()
        if b is None:
            self.note("spot not in the field", mag=mag)
            return None
        if J is None:
            h = 0.1 * self.field_m(mag)
            p0, c0, cols = get(), b["c"], []
            for d in ((h, 0.0), (0.0, h)):
                put(p0 + np.array(d))
                bb = self.flu_beam()
                cols.append((bb["c"] - c0) / h if bb is not None else np.zeros(2))
            put(p0)
            J = np.array(cols).T
            if abs(np.linalg.det(J)) * self.field_m(mag) ** 2 < 0.1:
                self.note("spot centring: no response", mag=mag)
                return None
        tgt = np.zeros(2) if target is None else np.asarray(target, float)
        c = b["c"] - tgt
        for _ in range(3):
            if float(np.hypot(*c)) < 0.02:
                break
            put(get() - np.linalg.solve(J, c))
            b = self.flu_beam()
            if b is None:
                break
            c = b["c"] - tgt
        off = float(np.hypot(*c))
        if off > 0.05 and _retry and not quick:              # response from another beam: measure it here, once
            return self.centre_spot(mag, None, intensity, _retry=False, target=target)
        self.note("nano-beam centred", mag=mag, offset=round(off, 3))
        bs = self.defl.beam_shift
        self.bs_nbd = Point(float(bs.x), float(bs.y))
        return J

    # ================================================================== stage calibration and centring
    def stage_jacobian(self, mag):
        if mag in self.stage_J:
            return self.stage_J[mag]
        lower = [k for k in self.stage_J if k < mag]
        if mag > 300_000 and lower:                          # atomic frames are slow: scale a calibration below
            k = max(lower)
            self.stage_J[mag] = self.stage_J[k] * (mag / k)
            return self.stage_J[mag]
        a0, px = self.ceta(512, 0.5)
        step = 0.1 * 512 * px
        cols = []
        for d in ((step, 0.0), (0.0, step)):
            self.move_xy(*d)
            a1, _ = self.ceta(512, 0.5)
            s, q = xcorr(a1, a0)
            cols.append(s / step)
            self.move_xy(-d[0], -d[1])
        J = np.column_stack(cols)
        det = abs(np.linalg.det(J)) * px * px
        if not np.isfinite(J).all() or not 0.3 < det < 3.0:
            J = np.array([[-0.86, 0.0], [0.0, -0.86]]) / px          # typical twin response (rows <- x, cols <- y)
        self.stage_J[mag] = J
        self.note("stage calibration", mag=mag, px_per_um=np.round(J * 1e-6, 1).tolist())
        return J

    def centre_pixel(self, r, c, n, mag):
        J = self.stage_jacobian(mag)
        dxy = np.linalg.solve(J, -np.array([r - n / 2, c - n / 2]))
        self.move_xy(float(dxy[0]), float(dxy[1]))

    # ================================================================== 2. search
    def search(self, tries=14, want_particle=True):
        self.imaging(SEARCH_MAG, VIEW_DEFOCUS[SEARCH_MAG])
        p0 = self.pos()
        fov = self.field_m(SEARCH_MAG)
        for k in range(tries):
            if k:
                rad = fov * (0.7 + 0.3 * k)
                p = self.pos()
                self.move_xy(p0.x + rad * math.cos(2.4 * k) - p.x, p0.y + rad * math.sin(2.4 * k) - p.y)
            a, px = self.ceta(512, 0.5)
            parts = find_particles(a, px) if want_particle else []
            if parts:
                r, c, sc, d = parts[0]
                self.centre_pixel(r, c, 512, SEARCH_MAG)
                self.note("search: particle", try_=k, score=round(sc, 1), size_nm=round(d * 1e9, 1))
                return True
            b = ndi.gaussian_filter(a, 3)
            T = ndi.gaussian_filter((b - ndi.uniform_filter(b, 41)) ** 2, 6)
            if T.max() > 8 * np.median(T) + 1e-9:
                r, c = np.unravel_index(int(np.argmax(T)), T.shape)
                self.centre_pixel(r, c, 512, SEARCH_MAG)
                if not want_particle:
                    self.note("search: texture", try_=k)
                    return True
        p = self.pos()                                       # nothing: back to where the search started
        self.move_xy(p0.x - p.x, p0.y - p.y)
        self.note("search: nothing found")
        return False

    def ensure_particle(self):
        """A particle centred at CENTRE_MAG; search again at SEARCH_MAG if none is in view."""
        if self.recentre(CENTRE_MAG) is not None:
            return True
        self.note("no particle in view: searching again")
        if self.search(want_particle=True):
            return self.recentre(CENTRE_MAG) is not None
        return False

    def recentre(self, mag, n=512, t=0.5, tol=0.03, passes=3):
        """Centre the particle nearest the centre of the field (beam sized for the field, viewing defocus); repeat
        with a fresh frame until it is within tol of the field (stage steps are only approximately calibrated).
        Returns the remaining offset (m) or None."""
        self.imaging(mag, VIEW_DEFOCUS.get(mag, -0.2e-6))
        off = None
        for k in range(passes):
            a, px = self.ceta(n, t)
            parts = find_particles(a, px)
            if not parts:
                return off
            pick = (lambda o: math.hypot(o[0] - n / 2, o[1] - n / 2) + 2.0 * n / max(o[2], 1.0)) if k == 0 else \
                (lambda o: math.hypot(o[0] - n / 2, o[1] - n / 2))        # then: the same (now central) particle
            r, c, sc, d = min(parts[:10], key=pick)
            off = float(math.hypot(r - n / 2, c - n / 2) * px)
            self.part_off = np.array([(c - n / 2) / (n / 2), (n / 2 - r) / (n / 2)])   # field half-widths
            if off < tol * n * px:
                break
            self.centre_pixel(r, c, n, mag)
            self.part_off = None                              # moved: position no longer measured
        return off

    # ================================================================== 3. eucentric height (tilt walk)
    def walk(self, mag, delta_deg):
        """Image walk (m, 2-vector) for alpha -> alpha + delta, and the correlation significance."""
        a0, b0 = self.tilts()
        t0 = time.time()
        im0, px = self.ceta(512, 0.5)
        self.tilt_to(a0 + delta_deg, b0)
        t1 = time.time()
        im1, _ = self.ceta(512, 0.5)
        self.tilt_to(a0, b0)
        t2 = time.time()
        im2, _ = self.ceta(512, 0.5)                         # back at a0: specimen drift in the meantime
        s, q = xcorr(im1, im0)
        d, qd = xcorr(im2, im0)
        parts = find_particles(im0, px)                      # follow the central particle, not the whole field
        if parts:
            r0, c0, _, _ = min(parts[:10], key=lambda o: math.hypot(o[0] - 256, o[1] - 256))
            s1, q1 = local_shift(im1, im0, (r0, c0), s)
            d1, qd1 = local_shift(im2, im0, (r0, c0), d)
            if q1 >= 5:
                s, q = s1, q1
            if qd1 >= 5:
                d, qd = d1, qd1
        if qd >= 5:
            s = s - d * (t1 - t0) / max(t2 - t0, 1e-3)
        return s * px, q

    def eucentric(self):
        """Height from the image walk under a small alpha tilt about zero tilt (where z moves do not shift the
        field). The walk is linear in z: a least-squares line through the (z, walk) points gives the eucentric z.
        The tilt is chosen so that the walk stays within ~0.3 of the field."""
        plan = [(SEARCH_MAG, 1.0, 150e-9), (CENTRE_MAG, 2.0, 20e-9)]
        est = None
        for mag, max_delta, tol in plan:
            self.imaging(mag, VIEW_DEFOCUS[mag])
            pts = []                                         # (z, walk per sin(delta))
            for it in range(6):
                delta = max_delta if est is None and mag != SEARCH_MAG else (
                    0.5 if est is None else float(np.clip(math.degrees(math.asin(min(1.0, 0.3 * self.field_m(mag) / max(est, 1e-9)))), 0.25, max_delta)))
                w, q = self.walk(mag, delta)
                z = self.pos().z
                if q < 5:
                    self.note("eucentric: lost the specimen", mag=mag, q=round(q, 1))
                    self.search(want_particle=(mag != SEARCH_MAG))
                    self.imaging(mag, VIEW_DEFOCUS[mag])
                    continue
                v = w / math.sin(math.radians(delta))        # = height error along the walk direction
                pts.append((z, v))
                est = float(np.hypot(*v))
                self.note("eucentric walk", mag=mag, z_um=round(z * 1e6, 3), delta_deg=round(delta, 2),
                          walk_nm=np.round(w * 1e9, 1).tolist(), height_err_nm=round(est * 1e9, 1))
                floor = 1.5 * self.field_m(mag) / 512 / math.sin(math.radians(delta))   # ~1.5 px of walk: noise
                if est < max(tol, floor):
                    break
                if len(pts) < 2:
                    dz = -min(0.3 * est, 5e-6) if mag == SEARCH_MAG else -min(est, 0.3e-6)   # probe: sign unknown
                else:
                    # the walk lies along one image direction (sign = side of the eucentric height): project on it,
                    # drop readings more than 15 deg off it (a wrong correlation), fit s(z) = k (z - ze) through the rest
                    u = max((p[1] for p in pts), key=lambda v: float(np.hypot(*v)))
                    u = u / float(np.hypot(*u))
                    good = [(z_, float(v @ u)) for z_, v in pts
                            if np.hypot(*v) < 0.05 * float(np.hypot(*pts[0][1])) or abs(float(v @ u)) > 0.966 * float(np.hypot(*v))]
                    if len(good) < 2:
                        dz = -0.5 * est
                    else:
                        zs = np.array([g[0] for g in good])
                        ss = np.array([g[1] for g in good])
                        k, c = np.polyfit(zs, ss, 1)
                        if abs(k) < 0.3:                     # |ds/dz| should be ~1
                            dz = -0.5 * est
                        else:
                            dz = float(np.clip(-c / k - z, -40e-6, 40e-6))
                self.move_z(dz)
            if mag == SEARCH_MAG:
                self.search(want_particle=True)
                self.recentre(CENTRE_MAG)

    # ================================================================== 4. zone axis (nano-beam diffraction)
    def nbd_pattern(self):
        m = self.m
        if not self.cal:
            return None
        try:
            self.screen(True)
            m.optics.spot_size_index = NBD_SPOT
            if self.bs_nbd is not None:
                m.optics.deflectors.beam_shift = self.bs_nbd
            m.optics.intensity = self.nbd_intensity()
            m.optics.projector_mode = ProjectorMode.DIFFRACTION
            # Peak dose rate measured on the BM-Ceta itself at the longest camera length (rate ~ 1/CL^2, so there
            # it is ~50x below the damage limit; the Flucam blurs a focused probe's central disc and under-reads it)
            current = float(m.detectors.screen.measure_current())
            cls_all = sorted(m.optics.camera_length.available_values, key=lambda v: v.nominal)
            m.optics.camera_length.value = cls_all[-1]
            cl_long = cls_all[-1].nominal
            self.screen(False)
            test = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.05)
            d = test.data.astype(np.float64)
            b = d - np.median(d)
            tot = float(b[b > 0].sum())
            if not tot > 0:
                self.note("nbd: no beam on the camera")
                return None
            native_per_px = (4096 / d.shape[0]) ** 2
            rate_long = current / 1.602e-19 * float(b.max()) / tot / native_per_px
            field_long = diff_mrad_per_px(test) * d.shape[0]
            ok = [v for v in cls_all if rate_long * (cl_long / v.nominal) ** 2 < 0.3 * DAMAGE
                  and field_long * cl_long / v.nominal >= 30.0]
            if not ok:
                self.note("nbd: no safe camera length", rate_long=rate_long, field_long=field_long)
                return None
            v = min(ok, key=lambda v: v.nominal)                 # the widest angular range that is safe
            m.optics.camera_length.value = v
            cl = v.nominal
            rate = rate_long * (cl_long / cl) ** 2
            field0, cl0 = field_long, cl_long
            if not np.isfinite(rate) or rate <= 0:
                self.note("nbd: dose unknown, skipped", rate=rate)
                return None
            frames = 18                                      # the disc's peak can exceed its mean: 20 % of the well
            exposure = float(np.clip(0.3 * FULL_WELL_E * frames / rate, 0.01, 2.0))
            if exposure / frames * rate > 0.6 * FULL_WELL_E:     # the shortest exposure would still fill the well
                self.note("nbd: too bright", rate=rate)
                return None
            self.note("nbd", cl_mm=round(cl * 1e3), mrad_across=round(field0 * cl0 / cl, 1), rate=round(rate), exposure=round(exposure, 3))
            self.screen(False)
            img = m.acquisition.acquire_camera_image_advanced(CameraAcquisitionSettings(
                camera_detector=CameraType.BM_CETA, size=1024, exposure_time=exposure, frame_combining=frames))
            return img.data.astype(np.float64), diff_mrad_per_px(img)
        finally:
            self.screen(True)
            m.optics.intensity = SPREAD_INTENSITY
            m.optics.projector_mode = ProjectorMode.IMAGING
            m.optics.spot_size_index = IMAGING_SPOT
            self.screen(False)

    @staticmethod
    def laue_centroid(pat, mrad_px, g_min=4.0, g_max=32.0):
        sm = ndi.gaussian_filter(pat, 1.2)
        c0 = np.array(np.unravel_index(int(np.argmax(ndi.gaussian_filter(pat, 4))), pat.shape), float)
        yy, xx = np.indices(pat.shape)
        rr = np.hypot(yy - c0[0], xx - c0[1]) * mrad_px
        bg = ndi.median_filter(sm[::2, ::2], size=int(max(5, 1.5 / mrad_px)) | 1)
        bg = ndi.zoom(bg, pat.shape[0] / bg.shape[0], order=1)[:pat.shape[0], :pat.shape[1]]
        res = sm - bg
        ring = (rr > g_min) & (rr < g_max)
        noise = 1.4826 * np.median(np.abs(res[ring])) + 1e-9
        pk = (res == ndi.maximum_filter(res, size=int(max(5, 1.0 / mrad_px)) | 1)) & ring & (res > 8 * noise)
        ii, jj = np.nonzero(pk)
        if len(ii) < 2:
            return None, 0.0, len(ii)
        w = res[ii, jj]
        g = np.column_stack([ii - c0[0], jj - c0[1]]) * mrad_px
        return (w[:, None] * g).sum(axis=0) / w.sum(), float(w.sum() / noise), len(ii)

    def spot_chain(self, target=None, mags=(SEARCH_MAG, CENTRE_MAG)):
        """Nano-beam spot onto the target at CENTRE_MAG, stepping up in magnification so that the spot is inside
        the field at each step (the response J is scaled from the previous magnification); from LOW_MAG if the spot
        is not found."""
        for start in (mags, (LOW_MAG,) + tuple(mags)):
            ok = True
            for mg in start:
                J = None if self.spot_J is None else self.spot_J * self.field_m(self.spot_J_mag) / self.field_m(mg)
                J2 = self.centre_spot(mg, J, target=target if mg == mags[-1] else None)
                if J2 is None:
                    ok = False
                    break
                self.spot_J, self.spot_J_mag = J2, mg
            if ok:
                return True
        return False

    def orientation(self):
        self.recentre(CENTRE_MAG, tol=0.03, passes=4)
        target = self.part_off
        self.spot_chain(target)
        self.screen(False)
        r = self.nbd_pattern()
        if r is None:
            return None, 0.0, 0
        pat, mrad_px = r
        self.last_pattern = (pat, mrad_px)
        return self.laue_centroid(pat, mrad_px)

    def walk_tilt(self, a, b, step=0.6):
        a0, b0 = self.tilts()
        n = max(1, int(math.ceil(max(abs(a - a0), abs(b - b0)) / step)))
        for k in range(1, n + 1):
            self.tilt_to(a0 + (a - a0) * k / n, b0 + (b - b0) * k / n)
            if k < n:
                self.recentre(CENTRE_MAG)

    def zone_axis(self, max_iter=10):
        """MgO-like flat-lying crystals: start at zero tilt, then Newton/Broyden on the Laue-circle centroid."""
        self.walk_tilt(0.0, 0.0)
        if not self.ensure_particle():
            return None
        self.fine_crossover(CENTRE_MAG)
        J, best, prev = None, None, None
        for it in range(max_iter):
            cen, strength, n = self.orientation()
            a, b = self.tilts()
            if cen is None or strength < 500:                # noise only: the beam is not on a crystal
                self.note("zone: no usable spots", alpha=round(a, 3), beta=round(b, 3), spots=n, strength=round(strength))
                break
            err = float(np.hypot(*cen))
            self.note("zone", it=it, alpha=round(a, 3), beta=round(b, 3), centroid_mrad=np.round(cen, 2).tolist(),
                      spots=n, strength=round(strength))
            if best is None or err < best[0]:
                best = (err, a, b)
            if err < 0.3:
                break
            if prev is not None:                              # response probes, then Broyden updates
                (pa, pb, pc), d = prev, np.array([a - prev[0], b - prev[1]])
                if J is None and len(probe) < 2:
                    probe.append((cen - pc) / max(np.hypot(*d), 1e-6))
                    if len(probe) == 2:
                        J = np.column_stack(probe)
                        if abs(np.linalg.det(J)) < 0.5:
                            self.note("zone: response not usable", J=np.round(J, 2).tolist())
                            break
                        self.note("zone: response", J_mrad_per_deg=np.round(J, 2).tolist())
                elif J is not None and np.hypot(*d) > 1e-3:
                    J = J + np.outer((cen - pc) - J @ d, d) / float(d @ d)
            else:
                probe = []
            prev = (a, b, cen)
            if J is None:                                     # forward probes: +alpha, then +beta
                step = np.array([0.5, 0.0]) if not probe else np.array([0.0, 0.5])
            else:
                step = -np.linalg.solve(J, cen)
                nrm = float(np.hypot(*step))
                if nrm > MAX_TILT_STEP_DEG:
                    step *= MAX_TILT_STEP_DEG / nrm
            self.walk_tilt(a + step[0], b + step[1])
        if best is not None:
            self.walk_tilt(best[1], best[2])
        return best

    # ================================================================== 5. HRTEM
    def hrtem(self):
        """Centre the particle tightly at 245 kx (fast frames), then at 660 kx one check frame (atoms: slow) and at
        most one correction before the Scherzer-focus image."""
        self.ensure_particle()
        self.recentre(245_000, tol=0.02, passes=4)
        self.imaging(HR_MAG, VIEW_DEFOCUS[HR_MAG])
        for k in range(2):
            a, px = self.ceta(512, 1.0)
            parts = find_particles(a, px, d_min=2e-9, d_max=40e-9)
            if not parts:
                break
            r, c, _, _ = min(parts[:6], key=lambda o: math.hypot(o[0] - 256, o[1] - 256))
            off = math.hypot(r - 256, c - 256) / 512
            self.note("hrtem centring", pass_=k, offset_field=round(off, 3))
            if off < 0.12:
                break
            self.centre_pixel(r, c, 512, HR_MAG)
        self.m.optics.focusing.tem.defocus = self.scherzer
        a, px = self.ceta(512, 1.0)
        self.save(a, px, "hrtem")
        self.note("hrtem", px_nm=round(px * 1e9, 4), defocus_nm=round(self.scherzer * 1e9, 1))

    def save(self, a, px, tag):
        al, be = self.tilts()
        stem = "%s_%s_a%.2f_b%.2f_%d" % (self.sample, tag, al, be, int(time.time()))
        p = self.out / (stem + ".npy")
        np.save(p, a)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            lo, hi = np.percentile(a, [1, 99])
            plt.imsave(self.out / (stem + ".png"), a, cmap="gray", vmin=lo, vmax=hi)
        except Exception:
            pass
        self.images.append(str(p))

    def run(self):
        self.imaging(SEARCH_MAG, 0.0)
        self.condenser()
        self.tilt_to(0.0, 0.0)                               # z moves then do not shift the field
        self.search()
        self.eucentric()
        try:
            self.report["zone"] = self.zone_axis()
        except Exception as ex:
            self.note("zone axis failed", error=repr(ex))
        self.hrtem()


def run(microscope, sample: str, out_dir: str) -> dict:
    r = ZoneAxisRun(microscope, sample, out_dir)
    try:
        r.run()
    except Exception as ex:
        r.note("run failed", error=repr(ex))
    finally:
        try:                                                 # always end in TEM imaging, beam spread, screen up
            r.m.optics.intensity = SPREAD_INTENSITY
            r.m.optics.projector_mode = ProjectorMode.IMAGING
            r.screen(False)
            if not r.images:
                r.set_mag(HR_MAG)
                r.m.optics.intensity = r.beam_for_field(HR_MAG)
                r.m.optics.focusing.tem.defocus = r.scherzer
                a, px = r.ceta(512, 1.0)
                r.save(a, px, "hrtem")
            r.m.optics.intensity = r.beam_for_field(r.mag_now or HR_MAG)
        except Exception as ex:
            r.note("final imaging failed", error=repr(ex))
    a, b = r.tilts()
    return {"images": r.images, "alpha_deg": a, "beta_deg": b, "seconds": round(time.time() - r.t0, 1),
            "report": r.report}
