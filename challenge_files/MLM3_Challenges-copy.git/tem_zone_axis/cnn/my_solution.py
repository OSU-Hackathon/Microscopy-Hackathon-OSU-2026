"""Challenge 3.11 solution: classical closed-loop control for particle search, eucentric height, beam and focus; a
CNN (ZoneNet, model.py) reads the nano-beam diffraction pattern and predicts the tilt to the nearest zone axis.

run(microscope, sample, out_dir) uses only AutoScript calls (no twin truth).

Pipeline
  1. search    46 kx, spread beam, strongly defocused (cubes are invisible in focus): detect particles
  2. height    eucentric height from the particle walk under a stage tilt (tilt-walk, Newton on stage z)
  3. tau       image shift with defocus -> the beam tilt off the rotation centre, used to map particle positions in
               defocused images to their true (in-focus) positions
  4. probe     stigmated crossover probe (~4 nm) centred with beam shift (beam.py, Flucam only)
  5. zone axis loop: probe on the particle -> safe nano-beam pattern (dose predicted on the Flucam) -> ZoneNet ->
               new stage tilts (geometry.py), capped steps, always approached from the same side (backlash)
  6. final     particle centred, 660 kx at Scherzer defocus, HRTEM image saved; ends in TEM imaging
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
import torch

import geometry as G
from beam import BeamAligner
from model import ZoneNet, bin_and_centre, decode, preprocess
from scope import Scope, UnsafeBeam
from vision import detect_particles, isolation, xcorr_shift

SEARCH_MAG = 46000
SEARCH_DF = -30e-6
EU_DF = -50e-6
FINAL_MAG = 660000
# stage move -> specimen displacement (measured: +50 nm x -> (41, 0) nm, +50 nm y -> (-6, 37) nm; ~8 nm repeatability)
MS = np.array([[0.82, -0.11], [0.0, 0.74]])
SEARCH_DF2 = -15e-6
SEARCH_EXP = 0.5
CL = 0.46
SCHERZER = -60.7e-9            # 300 kV, Cs 1.3 mm: -1.2 sqrt(Cs lambda)
MAX_STEP_MRAD = 35.0
ZONE_TOL_MRAD = 1.5
MAX_ITERS = 10

_MODEL = None
FIELD_MRAD = 43.48


def S_SAFE():
    from scope import SAFE_RATE
    return SAFE_RATE


def rescale_pattern(frame, mrad_px, n=1024):
    """A frame with mrad_px per pixel -> n x n frame over FIELD_MRAD (zoom about the centre, zero padding)."""
    from scipy.ndimage import zoom
    f = np.asarray(frame, float)
    have = mrad_px * f.shape[0]
    if abs(have - FIELD_MRAD) / FIELD_MRAD < 0.02:
        return f
    k = have / FIELD_MRAD * n / f.shape[0]               # new size of the frame in pixels of the target grid
    z = zoom(f, k, order=1) / (k * k)
    out = np.full((n, n), float(np.median(f)))
    s = z.shape[0]
    if s <= n:
        o = (n - s) // 2
        out[o:o + s, o:o + s] = z
    else:
        o = (s - n) // 2
        out = z[o:o + n, o:o + n]
    return out


def load_model():
    global _MODEL
    if _MODEL is None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(HERE / "models" / "zone_cnn.pt", map_location=dev, weights_only=False)
        net = ZoneNet().to(dev)
        net.load_state_dict(ck["state"])
        net.eval()
        _MODEL = (net, dev)
    return _MODEL


def predict_tilt(pattern1024, hint=None):
    net, dev = load_model()
    b, centre = bin_and_centre(pattern1024, hint=hint)
    x = preprocess(b[None])[None] if False else preprocess(b)[None, None]
    with torch.no_grad():
        xs = torch.tensor(x, dtype=torch.float32, device=dev)
        # test-time augmentation over the 8 symmetries of the square
        from train import d4
        preds = []
        for k in range(4):
            for flip in (False, True):
                xx, _ = d4(xs, torch.zeros(1, 2, device=dev), k, flip)
                s = net(xx)
                t = decode(s.cpu())
                # undo: apply the inverse transform to the predicted tilt
                tt = t.clone()
                for _ in range(k):                         # inverse of a CCW rotation: (tx, ty) -> (ty, -tx)
                    tt = torch.stack([tt[:, 1], -tt[:, 0]], 1)
                if flip:
                    tt = torch.stack([-tt[:, 0], tt[:, 1]], 1)
                preds.append(tt[0].numpy())
    P = np.array(preds)
    return np.median(P, 0), float(np.median(np.linalg.norm(P - np.median(P, 0), axis=1))), centre


# Image <-> probe registration. Specimen features in a camera image sit at R(354 deg) (row, col) * px about the frame
# centre, while the condensed probe seen on the Flucam/Ceta sits at (col, -row) * px. Measured once on the twin
# (fit over 8+ particles, 5-9 nm residual; probe landing verified to ~1 nm) - a fixed instrument constant like the
# pixel size. beam_pixel(p) is the Flucam pixel the probe must be steered to so that it hits what image pixel p shows.
_IMG_ROT = math.radians(354.0)
_R_IMG = np.array([[math.cos(_IMG_ROT), -math.sin(_IMG_ROT)], [math.sin(_IMG_ROT), math.cos(_IMG_ROT)]])
_A_BEAM_INV = np.array([[0.0, -1.0], [1.0, 0.0]])          # inverse of (row, col) -> (col, -row)
K_BEAM = _A_BEAM_INV @ _R_IMG


def beam_pixel(p, n=512):
    c = (n - 1) / 2.0
    return c + K_BEAM @ (np.asarray(p, float) - c)


class Solver:
    def __init__(self, m, sample, out_dir, log=print):
        self.m = m
        self.S = Scope(m, log=log)
        self.sample = sample
        self.out = Path(out_dir)
        self.log = log
        self.t0 = time.time()
        self.tau_px = np.zeros(2)          # image shift (px at the search mag) per metre of defocus
        self.target = None                 # particle position (px, in-focus equivalent) at the search mag
        self.report = {"steps": []}

    def note(self, what, **kw):
        kw = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
        self.report["steps"].append(dict(t=round(time.time() - self.t0, 1), step=what, **kw))
        self.log("[%5.1fs] %s %s" % (time.time() - self.t0, what, json.dumps(kw, default=float)))

    # ------------------------------------------------------------------ search images
    def search_image(self, df=SEARCH_DF, exposure=SEARCH_EXP):
        S = self.S
        S.imaging()
        S.spread_beam()
        S.set_mag(SEARCH_MAG)
        S.defocus = df
        img, px = S.image(512, exposure)
        return img, px

    def to_focus(self, p, df):
        """Position seen in an image at defocus df -> in-focus position (the image walks df * tau)."""
        return np.asarray(p, float) - df * self.tau_px

    # ------------------------------------------------------------------ steps
    def find_particle(self):
        img, px = self.search_image()
        parts = detect_particles(img, px)
        n = img.shape[0]
        cands = []
        for k, p in enumerate(parts[:40]):
            size_nm = p["size_px"] * px * 1e9
            if not (6 <= size_nm <= 45):
                continue
            iso = isolation(parts, k) * px * 1e9
            r = math.hypot(p["row"] - n / 2, p["col"] - n / 2)
            if r > 0.42 * n:
                continue
            score = p["score"] * min(1.0, iso / 30.0) ** 0.5 * (1 - 0.5 * r / (0.5 * n))
            cands.append((score, p, iso))
        if not cands:
            raise RuntimeError("no particle found")
        cands.sort(key=lambda c: -c[0])
        sc, p, iso = cands[0]
        self.particle_img = img
        self.note("particle", row=p["row"], col=p["col"], size_nm=p["size_px"] * px * 1e9, isolation_nm=iso, n_found=len(parts))
        return np.array([p["row"], p["col"]], float), img

    def track(self, ref_img, ref_pos, df=SEARCH_DF):
        """Where the particle is now: cross-correlate with the reference image (global shift), then the nearest
        detection to the shifted position."""
        img, px = self.search_image(df)
        s, peak = xcorr_shift(img, ref_img)
        guess = np.asarray(ref_pos) + s
        parts = detect_particles(img, px)
        if parts:
            d = [math.hypot(q["row"] - guess[0], q["col"] - guess[1]) for q in parts]
            k = int(np.argmin(d))
            if d[k] < 6:
                guess = np.array([parts[k]["row"], parts[k]["col"]], float)
        return guess, img

    def measure_tau(self):
        a, px = self.search_image(SEARCH_DF)
        b, _ = self.search_image(SEARCH_DF2)
        s, peak = xcorr_shift(a, b)                    # moves b (df2) onto a (df1): pos_a - pos_b
        self.tau_px = s / (SEARCH_DF - SEARCH_DF2)
        self.note("tau", shift_px=s, px_per_um=self.tau_px * 1e-6, mrad_equiv=np.linalg.norm(self.tau_px) * px * 1e3,
                  peak=peak)
        self.S.defocus = SEARCH_DF

    def eucentric(self, schedule=(0.3, 1.0, 2.5, 4.0), tol_px=0.3):
        """Tilt-walk: the image walks w = z sin(delta) g between alpha0 and alpha0 + delta, g (px per metre, a
        2-vector: direction and sign) learnt from one deliberate z step. Small tilts first (a 30-70 um height error
        walks the particle out of the field at 2 deg), larger tilts as the error shrinks."""
        S = self.S
        p0 = S.pos
        a0, b0 = p0.a, p0.b

        def walk(dl):
            S.tilt(a0, b0)
            i0, px = self.search_image(EU_DF)
            S.tilt(a0 + dl, b0)
            i1, _ = self.search_image(EU_DF)
            S.tilt(a0, b0)
            s, peak = xcorr_shift(i1, i0)
            return s, peak, px
        # |g| is geometry: a height error z walks the image by z sin(delta) / pixel. Only the direction is learnt,
        # from a large deliberate z step (a small one drowns in cross-correlation noise).
        dl = math.radians(schedule[0])
        w1, pk, px = walk(dl)
        step = 20e-6
        z = S.pos.z
        S.move_z(z + step)
        w2, pk2, _ = walk(dl)
        dw = w2 - w1
        expect = step * math.sin(dl) / px
        if np.linalg.norm(dw) < 0.3 * expect:
            self.note("height", error="no walk response", w1=w1, w2=w2, expect_px=expect)
            S.move_z(z)
            return
        ratio = np.linalg.norm(dw) / expect
        if 0.5 < ratio < 2.0:                                # trust the measured gain when it is plausible
            g = dw / (step * math.sin(dl))
        else:
            g = dw / np.linalg.norm(dw) / px                 # px per metre of z per unit sin(delta)
        gn = float(g @ g)
        zerr = float(w2 @ g) / (gn * math.sin(dl))
        self.note("height", delta_deg=schedule[0], walk_px=w2, dw_px=dw, expect_px=expect, z_err_um=zerr * 1e6)
        S.move_z(S.pos.z - zerr)
        for d_deg in schedule[1:-1]:
            dl = math.radians(d_deg)
            w, pk, _ = walk(dl)
            zerr = float(w @ g) / (gn * math.sin(dl))
            self.note("height", delta_deg=d_deg, walk_px=w, z_err_um=zerr * 1e6, peak=pk)
            S.move_z(S.pos.z - zerr)
        # final tilt: secant on the projected walk (the real walk-per-height differs from geometry by up to ~40%)
        dl = math.radians(schedule[-1])
        gh = g / math.sqrt(gn)
        prev = None
        for k in range(6):
            w, pk, _ = walk(dl)
            sproj, z = float(w @ gh), S.pos.z
            dz = -sproj / (math.sqrt(gn) * math.sin(dl))        # proportional step
            if prev is not None and abs(sproj - prev[0]) > 0.3 and abs(z - prev[1]) > 1e-9:
                slope = (sproj - prev[0]) / (z - prev[1])
                dz_sec = -sproj / slope
                if dz_sec * dz > 0 and abs(dz_sec) < 3 * abs(dz) + 50e-9:
                    dz = dz_sec
            self.note("height", delta_deg=schedule[-1], walk_px=w, proj_px=sproj, dz_um=dz * 1e6, peak=pk)
            if abs(sproj) < tol_px:
                break
            prev = (sproj, z)
            S.move_z(z + dz)
        self.g_walk = g

    def place_probe(self, target_px):
        """Probe (stigmated crossover) onto the target pixel of the search magnification, in focus."""
        S, m = self.S, self.m
        S.imaging()
        S.set_mag(SEARCH_MAG)
        S.defocus = 0.0
        m.optics.spot_size_index = 9
        m.optics.intensity = float(self.v_cross)
        r = self.B.centre(target=beam_pixel(target_px), iters=4, tol_px=0.7)
        return r

    def bragg_scan(self, half=12e-9, step=4e-9, n=256, t=0.02):
        """In diffraction, at the camera length set: step the probe over a small grid around where it is (beam shift
        moves it 1:1 on the specimen) and measure the Bragg signal (counts outside the central disc / total) on the
        Flucam. Over a crystal it is a plateau (~0.56 vs ~0.44 off it), so the probe goes to the plateau's centroid -
        the particle-localisation error of the defocused search image is ~5-10 nm."""
        S, m = self.S, self.m
        bs0 = np.array(S.beam_shift, float)
        offs = np.arange(-half, half + 1e-12, step)
        sc = m.detectors.screen
        sc.insert()
        pts, vals = [], []
        try:
            for dy in offs:
                for dx in offs:
                    S.beam_shift = tuple(bs0 + [dx, dy])
                    d = m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, t).data.astype(float)
                    d = np.clip(d - np.median(d), 0, None)
                    tot = d.sum()
                    if tot <= 0:
                        continue
                    N = d.shape[0]
                    yy, xx = np.mgrid[0:N, 0:d.shape[1]]
                    sm = ndi.gaussian_filter(d, 1.5)
                    r0, c0 = np.unravel_index(np.argmax(sm), sm.shape)
                    out = (yy - r0) ** 2 + (xx - c0) ** 2 > (0.06 * N) ** 2     # ~2.6 mrad at CL 460 mm
                    pts.append((dx, dy)); vals.append(float(d[out].sum() / tot))
        finally:
            sc.retract()
        pts, vals = np.array(pts), np.array(vals)
        off = np.zeros(2)
        self.scan_found = False
        if len(vals):
            bg, top = float(np.percentile(vals, 25)), float(vals.max())
            if top - bg > 0.03:
                self.scan_found = True
                w = np.clip(vals - 0.5 * (bg + top), 0, None)
                off = (pts * w[:, None]).sum(0) / w.sum()
            self.note("bragg_scan", offset_nm=off * 1e9, bg=bg, top=top, n_on=int((vals > 0.5 * (bg + top)).sum()))
        S.beam_shift = tuple(bs0 + off)
        self.last_bs = bs0 + off
        return off

    def nbd(self, target_px):
        """Safe nano-beam pattern on the target: camera length 460 mm (the CNN's 43.5 mrad field) unless the predicted
        dose rate is too high, then longer (the pattern is rescaled to the 43.5 mrad grid by predict_tilt)."""
        S, m = self.S, self.m
        self.place_probe(target_px)
        S.diffraction()
        try:
            S.set_cl(0.46)
            if np.linalg.norm(self.bragg_scan()) > 6e-9:
                self.bragg_scan()
            if self.scan_found:
                self.bs_particle = np.array(S.beam_shift, float)
            for cl in (0.46, 0.59, 0.73, 0.93):
                S.set_cl(cl)
                rate, _, _ = S.predict_rate()
                if rate < S_SAFE():
                    break
            else:
                raise UnsafeBeam("beam too intense for the BM-Ceta at every camera length")
            pat = S.ceta(1024, 1.0, frames=18)
            mrad_px = pat.metadata.binary_result.pixel_size.x * 1.9687e-12 * 1e3
        finally:
            S.imaging()
            S.spread_beam()
        self.last_nbd = {"cl_mm": cl * 1e3, "rate": rate, "mrad_per_px": mrad_px}
        return rescale_pattern(pat.data.astype(np.float64), mrad_px)

    def zone_axis(self):
        S = self.S
        ref_img = self.particle_img
        ref_pos = self.particle_pos_df                  # position in the search image (at SEARCH_DF)
        history = []
        for it in range(MAX_ITERS):
            target = self.to_focus(ref_pos, SEARCH_DF)
            pat = self.nbd(target)
            t, spread, c = predict_tilt(pat, hint=getattr(self, "beam_hint", None))
            if it == 0:
                self.beam_hint = c                     # the direct beam does not move on the camera
            p = S.pos
            a, b = math.degrees(p.a), math.degrees(p.b)
            history.append((a, b, t.tolist()))
            self.note("zone", it=it, alpha=a, beta=b, t_mrad=t, tta_spread=spread, beam_centre=c)
            if np.linalg.norm(t) < ZONE_TOL_MRAD:
                break
            tt = t if np.linalg.norm(t) <= MAX_STEP_MRAD else t * MAX_STEP_MRAD / np.linalg.norm(t)
            a2, b2 = G.new_tilts_from_beam_tilt(a, b, tt)
            a2 = float(np.clip(a2, -60, 60)); b2 = float(np.clip(b2, -28, 28))
            S.tilt(math.radians(a2), math.radians(b2))
            ref_pos, ref_img = self.track(ref_img, ref_pos)
        self.particle_pos_df, self.particle_img = ref_pos, ref_img
        return history

    def centre_particle(self, tol=4e-9):
        """Closed loop on the stage. The particle's specimen offset from the image centre is the beam-shift difference
        between the probe on the particle (Bragg-scan centroid, ~1 nm) and the probe on the image centre (beam shift
        moves the probe 1:1 on the specimen). Stage moves are only good to ~8 nm (scale ~0.8, small rotation, MS
        below), so re-locate the particle with a Bragg scan after each move."""
        S, m = self.S, self.m
        if getattr(self, "bs_particle", None) is None:
            self.note("centre", error="particle never located by the probe")
            return
        d = self.bs_particle - self.bs_c
        for it in range(4):
            self.note("centre", it=it, offset_nm=d * 1e9)
            if np.linalg.norm(d) < tol:
                break
            mv = np.linalg.solve(MS, d)
            p = S.pos
            S.move_xy(p.x + mv[0], p.y + mv[1])
            S.imaging()
            S.set_mag(SEARCH_MAG)
            S.defocus = 0.0
            m.optics.spot_size_index = 9
            m.optics.intensity = float(self.v_cross)
            S.beam_shift = tuple(self.bs_c + d - MS @ mv)
            S.diffraction()
            try:
                S.set_cl(0.46)
                for half in (16e-9, 32e-9):
                    off = self.bragg_scan(half=half, step=4e-9)
                    if self.scan_found:
                        break
                if self.scan_found and np.linalg.norm(off) > 6e-9:
                    self.bragg_scan()
            finally:
                S.imaging()
                S.spread_beam()
            if not self.scan_found:
                self.note("centre", error="lost the particle")
                break
            d = self.last_bs - self.bs_c

    def hr_beam(self, min_mean=30.0):
        """Spot 3, intensity just above where the beam leaves the 660 kx field (the dose is >1000x below the damage
        limit): enough counts for an HRTEM frame and for focusing."""
        S, m = self.S, self.m
        S.imaging()
        S.set_mag(FINAL_MAG)
        m.optics.spot_size_index = 3
        for v in (0.50, 0.52, 0.55, 0.60, 0.75):
            m.optics.intensity = v
            d, _ = S.image(512, 0.1)
            if float(np.mean(d)) > min_mean * 0.5:
                break
        self.note("hr_beam", intensity=v, mean=float(np.mean(d)))
        return v

    def _contrast(self, df, exposure=0.2):
        self.S.defocus = df
        d, _ = self.S.image(512, exposure)
        d = ndi.gaussian_filter(d.astype(float), 1.0)
        h = d - ndi.gaussian_filter(d, 10)
        return float(h.std() / max(d.mean(), 1e-9))

    def autofocus(self, span=4e-6, coarse=250e-9, fine=50e-9):
        """Minimum-contrast focus at the final magnification (the weak-phase contrast vanishes at Gaussian focus):
        coarse sweep, fine sweep, parabola through the lowest points. Returns the nominal defocus of Gaussian focus,
        i.e. minus the residual height error."""
        dfs = np.arange(-span, span + 1e-12, coarse)
        c = np.array([self._contrast(f) for f in dfs])
        d0 = float(dfs[np.argmin(c)])
        dfs = np.arange(d0 - 6 * fine, d0 + 6 * fine + 1e-12, fine)
        c = np.array([self._contrast(f) for f in dfs])
        k = int(np.argmin(c))
        lo, hi = max(0, k - 3), min(len(dfs), k + 4)
        x, y = dfs[lo:hi], c[lo:hi]
        best = float(dfs[k])
        if len(x) >= 3:
            A = np.polyfit((x - best) * 1e6, y, 2)
            if A[0] > 0:
                v = best - A[1] / (2 * A[0]) * 1e-6
                if abs(v - best) <= 2 * fine:
                    best = v
        self.note("autofocus", gaussian_focus_nominal_nm=best * 1e9, c_min=float(c.min()))
        return best

    def final_image(self):
        S = self.S
        try:
            self.hr_beam()
            f0 = self.autofocus()
        except Exception as ex:
            self.note("autofocus", error=repr(ex))
            S.imaging(); S.spread_beam(); S.set_mag(FINAL_MAG)
            f0 = 0.0
        S.defocus = f0 + SCHERZER
        img = S.ceta(1024, 0.5, check=False)
        a = img.data.astype(np.float32)
        p = S.pos
        path = self.out / ("%s_hrtem_a%.2f_b%.2f.npy" % (self.sample, math.degrees(p.a), math.degrees(p.b)))
        np.save(path, a)
        self.note("hrtem", path=str(path), px_nm=img.metadata.binary_result.pixel_size.x * 1e9, defocus_nominal_nm=(f0 + SCHERZER) * 1e9)
        return [str(path)]

    # ------------------------------------------------------------------ the run
    def run(self):
        S, m = self.S, self.m
        self.out.mkdir(parents=True, exist_ok=True)
        S.imaging()
        m.detectors.screen.retract()
        S.spread_beam()
        self.eucentric()
        self.measure_tau()
        pos, img = self.find_particle()
        self.particle_pos_df, self.particle_img = pos, img
        self.B = BeamAligner(S, log=lambda *a: None)
        self.v_cross = self.B.condense()
        self.note("probe", intensity=self.v_cross, r_nm=self.B.probe_r_nm)
        self.place_probe(np.array([255.5, 255.5]))
        self.bs_c = np.array(S.beam_shift, float)      # beam shift that puts the probe on the image centre
        S.spread_beam()
        self.particle_pos_df, self.particle_img = self.track(self.particle_img, self.particle_pos_df)
        hist = self.zone_axis()
        self.centre_particle()
        images = self.final_image()
        self.report["images"] = images
        self.report["seconds"] = time.time() - self.t0
        return self.report


def run(microscope, sample, out_dir):
    images = []
    sol = Solver(microscope, sample, out_dir)
    try:
        rep = sol.run()
        return rep
    except Exception as ex:                      # never crash the harness: save whatever image we can
        import traceback
        traceback.print_exc()
        try:
            images = sol.final_image()
        except Exception:
            pass
        return {"images": images, "error": repr(ex), "steps": sol.report["steps"]}
