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
import torch

import geometry as G
from beam import BeamAligner
from model import ZoneNet, bin_and_centre, decode, preprocess
from scope import Scope, UnsafeBeam
from vision import detect_particles, isolation, xcorr_shift

SEARCH_MAG = 46000
SEARCH_DF = -30e-6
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


def predict_tilt(pattern1024):
    net, dev = load_model()
    b, centre = bin_and_centre(pattern1024)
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
            score = p["score"] * min(1.0, iso / 50.0) * (1 - 0.5 * r / (0.5 * n))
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
            i0, px = self.search_image()
            S.tilt(a0 + dl, b0)
            i1, _ = self.search_image()
            S.tilt(a0, b0)
            s, peak = xcorr_shift(i1, i0)
            return s, peak
        dl = math.radians(schedule[0])
        w1, pk = walk(dl)
        step = 5e-6
        z = S.pos.z
        S.move_z(z + step)
        w2, pk2 = walk(dl)
        g = (w2 - w1) / (step * math.sin(dl))
        gn = float(g @ g)
        if gn <= 0 or np.linalg.norm(w2 - w1) < 1.0:
            self.note("height", error="no walk response", w1=w1, w2=w2)
            S.move_z(z)
            return
        zerr = float(w2 @ g) / (gn * math.sin(dl))
        self.note("height", delta_deg=schedule[0], walk_px=w2, g_px_per_um=g * 1e-6, z_err_um=zerr * 1e6)
        S.move_z(S.pos.z - zerr)
        for d_deg in schedule[1:] + (schedule[-1],):
            dl = math.radians(d_deg)
            w, pk = walk(dl)
            zerr = float(w @ g) / (gn * math.sin(dl))
            self.note("height", delta_deg=d_deg, walk_px=w, z_err_um=zerr * 1e6, peak=pk)
            if np.linalg.norm(w) < tol_px and d_deg >= schedule[-1]:
                break
            S.move_z(S.pos.z - zerr)
        self.g_walk = g

    def place_probe(self, target_px):
        """Probe (stigmated crossover) onto the target pixel of the search magnification, in focus."""
        S, m = self.S, self.m
        S.imaging()
        S.set_mag(SEARCH_MAG)
        S.defocus = 0.0
        m.optics.spot_size_index = 9
        m.optics.intensity = float(self.v_cross)
        r = self.B.centre(target=target_px, iters=4, tol_px=0.7)
        return r

    def nbd(self, target_px):
        """Safe nano-beam pattern on the target: camera length 460 mm (the CNN's 43.5 mrad field) unless the predicted
        dose rate is too high, then longer (the pattern is rescaled to the 43.5 mrad grid by predict_tilt)."""
        S, m = self.S, self.m
        self.place_probe(target_px)
        S.diffraction()
        try:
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
            t, spread, c = predict_tilt(pat)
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

    def centre_particle(self):
        """Stage move that puts the particle at the image centre (search mag), then at 190 kx."""
        S = self.S
        img, px = self.search_image()
        pos, img = self.track(self.particle_img, self.particle_pos_df)
        n = img.shape[0]
        target = self.to_focus(pos, SEARCH_DF)
        # stage -> image calibration (2 small moves)
        if not hasattr(self, "M"):
            base, _ = self.search_image()
            cols = []
            for d in ((60e-9, 0.0), (0.0, 60e-9)):
                S.move_rel_xy(*d)
                im, _ = self.search_image()
                s, _ = xcorr_shift(im, base)
                cols.append(s / 60e-9)
                S.move_rel_xy(-d[0], -d[1])
            self.M = np.column_stack(cols)                # px per metre of stage
            self.note("stage calibration", M_px_per_um=self.M * 1e-6)
        for _ in range(3):
            err = np.array([(n - 1) / 2, (n - 1) / 2]) - target
            if np.linalg.norm(err) < 1.0:
                break
            dxy = np.linalg.solve(self.M, err)
            S.move_rel_xy(*dxy)
            pos, img = self.track(img, pos + err)
            target = self.to_focus(pos, SEARCH_DF)
            self.particle_img, self.particle_pos_df = img, pos
        self.note("centred", offset_px=target - (n - 1) / 2)

    def final_image(self):
        S = self.S
        S.imaging()
        S.spread_beam()
        S.set_mag(660000)
        S.defocus = SCHERZER
        img = S.ceta(1024, 0.5, check=False)
        a = img.data.astype(np.float32)
        p = S.pos
        path = self.out / ("%s_hrtem_a%.2f_b%.2f.npy" % (self.sample, math.degrees(p.a), math.degrees(p.b)))
        np.save(path, a)
        self.note("hrtem", path=str(path), px_nm=img.metadata.binary_result.pixel_size.x * 1e9)
        return [str(path)]

    # ------------------------------------------------------------------ the run
    def run(self):
        S, m = self.S, self.m
        self.out.mkdir(parents=True, exist_ok=True)
        S.imaging()
        m.detectors.screen.retract()
        S.spread_beam()
        self.measure_tau()
        pos, img = self.find_particle()
        self.particle_pos_df, self.particle_img = pos, img
        self.eucentric()
        self.particle_pos_df, self.particle_img = self.track(self.particle_img, self.particle_pos_df)
        self.measure_tau()
        self.B = BeamAligner(S, log=lambda *a: None)
        self.v_cross = self.B.condense()
        self.note("probe", intensity=self.v_cross, r_nm=self.B.probe_r_nm)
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
