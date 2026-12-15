"""
GeminiSEM 500 harness for the MLM3 SEM challenges: free control of the probe-forming lenses, SmartSEM-like operator
controls, and images formed from the calibrated probe on procedural specimens.

    from mlm3.sem import GeminiSEM
    sem = GeminiSEM(task="S1", seed=3)
    sem.set_eht(15); sem.set_aperture(1); sem.set_condenser(14.0)
    sem.set_wd(5.0)                                 # objective focus at 5 mm (SmartSEM AP_WD)
    sem.set_scan(store=0, mag=200_000, scan_rate=4)
    shot = sem.acquire()                            # shot["image"], shot["pixel_size_nm"], shot["dose_e_per_nm2"]

Everything a microscope operator or a script on SmartSEM can set is here, plus the free lens control the challenge
adds (condenser and objective excitation). The instrument clock advances with every action (frame time from the
calibrated dwell times and line overheads, stage moves, high-tension changes), and so does the electron dose on the
specimen; both enter the score.

Hidden per seed: the specimen position, a focus offset of the WD read-back (the objective is never exactly where
SmartSEM says), residual astigmatism (as measured on the real instrument at start), drift, and on S2 the gains and
offsets of the four segments of the annular backscatter detector.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

from .column import CAL, GeminiColumn, probe_diameters, probe_kernel
from .specimen import Specimen

E = 1.602176634e-19
# SmartSEM calibration (EDMORE vendor/sem-twin/instruments/geminisem_500_calibration.yaml)
SEMCAL = dict(
    reference_width_mm=1003.4,
    store_resolutions=[(1024, 768), (512, 384), (2048, 1536), (3072, 2304), (4096, 3072)],
    scan_rate_dwell_s=[6.17202e-08, 1.12484e-07, 2.15573e-07, 4.15472e-07, 8.15123e-07, 1.61247e-06, 3.21145e-06,
                       6.40912e-06, 1.28091e-05, 2.56088e-05, 5.12088e-05, 0.000102409, 0.000204809, 0.000409609,
                       0.000819209, 0.00163841],
    scan_line_overhead_s=[0.000170665, 8.86419e-05, 0.000105054, 0.000141633, 0.000168831, 0.000234744, 0.000257913,
                          0.000306608, 0.000306607, 0.000312373, 0.000312376, 0.000312383, 0.000312405, 0.000312429,
                          0.000312451, 0.000312734],
    mag_range=(1137.0, 17552700.0),
    detected_per_incident={"InLens": 0.00264003, "SE2": 0.0018, "aBSD": 0.06},   # InLens measured; SE2, aBSD estimates
    dwd_dz=-1.09941, z_top_mm=47.3248, stage_xy_mm=(0.0, 130.0), stage_z_mm=(0.0, 41.9175),
    stage_speed_mm_s=7.9308, stage_move_fixed_s=0.970022, kv_change_s=3.736,
    stage_t_deg=(-4.0, 70.0), stage_speed_deg_s=6.0,              # GeminiSEM 500 stage tilt range and speed
    # scan geometry (calibration response.scan): the image is turned against the stage axes by -(sign x scan rotation
    # + offset); a stage rotation R turns the specimen by stage_r_sign x R (as on the twin)
    scan_rotation_sign=-1.0, stage_r_sign=-1.0, scan_offset_deg=170.716,
    stig_um_per_pct=[[-0.541286, -0.762602], [0.787477, -0.490807]], stig_residual_um=[0.327712, 0.85056],
    drift_random_nm_s=8.23478, drift_steady_nm_s=[-0.192449, -0.225809],
)
BSD_SEGMENTS = ("A", "B", "C", "D")
BSD_AZIMUTH_DEG = (45.0, 135.0, 225.0, 315.0)
BSD_TOPO = 0.6                                    # topographic weight of a segment (surface normal towards it)
MAX_FINE = 2048                                   # largest render grid per side


class GeminiSEM:
    """The microscope. ``task``: "S1" (gold on carbon) or "S2" (3-D surface: tin balls by default). ``specimen``: one
    of specimen.KINDS: the SEM twin's stubs "gold_on_carbon", "tin_balls", "paper", "calibration_grid" (the same
    samples as EDMORE's SEM twin for the same seed), or the harness's older "tin_balls_3d"."""

    def __init__(self, task="S1", seed=1, drift=True, column: Optional[GeminiColumn] = None, specimen=None):
        self.task, self.seed = task, int(seed)
        self.col = column or GeminiColumn()
        self.specimen = Specimen(specimen or ("gold_on_carbon" if task == "S1" else "tin_balls"), seed)
        r = np.random.default_rng(1000 + self.seed)
        self._focus_offset_mm = float(r.normal(0, 0.004))          # WD read-back error
        self._astig_um = np.array(SEMCAL["stig_residual_um"]) * r.uniform(0.5, 1.5, 2) * r.choice([-1, 1], 2)
        self._bsd_gain = r.uniform(0.75, 1.25, 4)
        self._bsd_offset = r.uniform(0.0, 0.02, 4)
        self._drift_on = drift
        self._drift_v = np.array(SEMCAL["drift_steady_nm_s"]) + r.normal(0, 0.3, 2)
        self.roi_um = None                                         # S3: region of interest (specimen um), from the task
        if str(task).startswith("S3-"):
            from .score import S3_TASKS
            T = S3_TASKS[task]
            self.specimen = Specimen(specimen or T["specimen"], seed)
        from .specimen import TWIN_STUBS
        if self.specimen.kind in TWIN_STUBS:                    # the twin's holder: the stub centre is the origin
            self._specimen_origin = tuple(float(v) for v in TWIN_STUBS[self.specimen.kind])
        else:
            self._specimen_origin = (65.0 + r.uniform(-1, 1), 65.0 + r.uniform(-1, 1))   # stage mm of specimen (0, 0)
        if str(task).startswith("S3-"):
            a = r.uniform(0, 2 * np.pi); d = 1000.0 * math.sqrt(r.uniform(0.04, 1.0))     # 0.2-1 mm from the centre
            self.roi_um = (d * math.cos(a), d * math.sin(a))
        # state
        self.eht_kv, self.aperture, self.high_current = 15.0, CAL["reference_aperture"], False
        self.cond = float(self.col.col.cond_ref)                 # the reference condenser of the calibration
        self.obj = 1.0                                               # objective excitation (1: focus at WD 5 mm)
        self.stig = np.zeros(2)
        o = (self._specimen_origin[0] + (self.roi_um[0] * 1e-3 if self.roi_um else 0.0),
             self._specimen_origin[1] + (self.roi_um[1] * 1e-3 if self.roi_um else 0.0))
        self.stage = dict(x_mm=o[0], y_mm=o[1],
                          z_mm=SEMCAL["z_top_mm"] - 5.0 / -SEMCAL["dwd_dz"], t_deg=0.0, r_deg=0.0)
        self.store, self.mag, self.scan_rate, self.line_avg = 0, 20000.0, 5, 1
        self.detector = "InLens"
        self.absd_segment = "A+B+C+D"                               # for the SmartSEM front end (mlm3.sem.api)
        self.scanrot_deg, self.scanrot_on = 0.0, False              # SmartSEM AP_SCANROTATION, DP_SCAN_ROT
        self.clock_s, self.dose_e = 0.0, 0.0
        self.log = []
        self._last = None

    # ------------------------------------------------------------------ state helpers
    def _probe(self):
        return self.col.probe(self.eht_kv, self.cond, self.aperture, self.high_current, self.wd_focus_mm())

    def wd_focus_mm(self):
        """Working distance the probe is focused at (true)."""
        p = self.col.probe(self.eht_kv, self.cond, self.aperture, self.high_current, 5.0)
        return 5.0 + (self.obj - 1.0) * p["dz_dexc"] * 1e3 + self._focus_offset_mm

    def scan_phi(self):
        """Angle (rad) of the image axes against the stage axes, as on the twin (calibrated offset + scan rotation)."""
        rot = SEMCAL["scan_rotation_sign"] * (self.scanrot_deg if self.scanrot_on else 0.0)
        return -math.radians(rot + SEMCAL["scan_offset_deg"])

    def stage_wd_mm(self):
        """Working distance of the stage plane (height 0 of the specimen)."""
        return -SEMCAL["dwd_dz"] * (SEMCAL["z_top_mm"] - self.stage["z_mm"])

    def _tick(self, s, what):
        self.clock_s += s
        self.log.append((round(self.clock_s, 3), what))

    # ------------------------------------------------------------------ operator / SmartSEM-like controls
    def set_eht(self, kv: float):
        """Acceleration voltage (kV, 0.02-30). Takes 3.7 s (measured)."""
        kv = float(np.clip(kv, *CAL["eht_kv"]))
        if kv != self.eht_kv:
            wd = self.wd_focus_mm()                     # SmartSEM rescales the lenses with the high tension: the
            self.eht_kv = kv                            # focus (WD) stays where it was
            p = self.col.probe(self.eht_kv, self.cond, self.aperture, self.high_current, 5.0)
            self.obj = 1.0 + (wd - self._focus_offset_mm - 5.0) / (p["dz_dexc"] * 1e3)
            self._tick(SEMCAL["kv_change_s"], "eht %.3g kV" % kv)
        return self.eht_kv

    def set_aperture(self, index: int):
        """Aperture strip position (SmartSEM DP_APERTURE): sizes CAL['apertures_um'] = 20, 7, 10, 15, 30, 60, 120 um."""
        self.aperture = int(np.clip(index, 0, len(CAL["apertures_um"]) - 1))
        self._tick(1.0, "aperture %d" % self.aperture)
        return CAL["apertures_um"][self.aperture]

    def set_high_current(self, on: bool):
        """High-current mode (SmartSEM DP_HIGH_CURRENT): probe current x 4, larger source image."""
        self.high_current = bool(on)
        self._tick(0.5, "high current %s" % on)
        return self.high_current

    def set_wd(self, wd_mm: float):
        """Focus the objective on a working distance (SmartSEM AP_WD, mm). The read-back has a small hidden offset."""
        p = self.col.probe(self.eht_kv, self.cond, self.aperture, self.high_current, 5.0)
        self.obj = 1.0 + (float(wd_mm) - 5.0) / (p["dz_dexc"] * 1e3)
        self._tick(0.05, "wd %.4f mm" % wd_mm)
        return self.get_wd()

    def get_wd(self):
        """Working distance as SmartSEM reports it (without the hidden offset)."""
        return self.wd_focus_mm() - self._focus_offset_mm

    def set_stigmator(self, x_pct: float, y_pct: float):
        """Stigmator (SmartSEM AP_STIG_X / _Y, %, -100..100)."""
        self.stig = np.clip([x_pct, y_pct], -100, 100).astype(float)
        self._tick(0.05, "stig %.2f %.2f" % tuple(self.stig))
        return list(self.stig)

    def move_stage(self, x_mm=None, y_mm=None, z_mm=None, t_deg=None, r_deg=None):
        """Stage position (mm) and, on the 3-D challenge, tilt (deg, -4 ... 70, about the stage x axis) and rotation
        (deg, about the stub normal). Tilt and rotation pivot about the centre of the stub surface (the specimen
        origin): away from it the field moves and its WD changes when the stage tilts or rotates. Time: 0.97 s +
        distance / 7.93 mm/s (measured) + angle / 6 deg/s. WD of the stage plane follows z."""
        new = dict(self.stage)
        if x_mm is not None: new["x_mm"] = float(np.clip(x_mm, *SEMCAL["stage_xy_mm"]))
        if y_mm is not None: new["y_mm"] = float(np.clip(y_mm, *SEMCAL["stage_xy_mm"]))
        if z_mm is not None: new["z_mm"] = float(np.clip(z_mm, *SEMCAL["stage_z_mm"]))
        if t_deg is not None: new["t_deg"] = float(np.clip(t_deg, *SEMCAL["stage_t_deg"]))
        if r_deg is not None: new["r_deg"] = float(r_deg) % 360.0
        d = max(abs(new[k] - self.stage.get(k, 0.0)) for k in ("x_mm", "y_mm", "z_mm"))
        da = max(abs(new["t_deg"] - self.stage["t_deg"]),
                 abs(((new["r_deg"] - self.stage["r_deg"] + 180.0) % 360.0) - 180.0))
        self.stage = new
        self._tick(SEMCAL["stage_move_fixed_s"] + d / SEMCAL["stage_speed_mm_s"] + da / SEMCAL["stage_speed_deg_s"],
                   "stage %s" % new)
        return dict(self.stage)

    def set_scan(self, store: int = None, mag: float = None, scan_rate: int = None, line_avg: int = None):
        """Image store (0: 1024x768, 1: 512x384, 2: 2048x1536, 3: 3072x2304, 4: 4096x3072), magnification
        (field width = 1003.4 mm / mag across the store width), scan rate 0-15 (pixel dwell 62 ns ... 1.64 ms,
        doubling per step), line averaging."""
        if store is not None: self.store = int(np.clip(store, 0, len(SEMCAL["store_resolutions"]) - 1))
        if mag is not None: self.mag = float(np.clip(mag, *SEMCAL["mag_range"]))
        if scan_rate is not None: self.scan_rate = int(np.clip(scan_rate, 0, 15))
        if line_avg is not None: self.line_avg = int(np.clip(line_avg, 1, 64))
        return self.scan_info()

    def set_detector(self, name: str):
        """InLens (secondary electrons, material and edge contrast), SE2 (Everhart-Thornley, topography) or aBSD
        (annular 4-segment backscatter detector: acquire returns one image per segment A-D)."""
        if name not in ("InLens", "SE2", "aBSD"):
            raise ValueError("detector: InLens, SE2 or aBSD")
        self.detector = name
        self._tick(0.5, "detector %s" % name)
        return name

    # ------------------------------------------------------------------ free lens control (the challenge's extra)
    def set_condenser(self, excitation: float):
        """Condenser excitation (the SEM twin's AP_TWIN_CONDENSER; 1.0 = 20 mT at 30 kV, 0.3-30). Sets probe current,
        convergence and source demagnification together. On the operating branch (about 5-14, see
        self.col.branch(kv)) a stronger condenser gives a smaller current and a smaller probe."""
        self.cond = float(np.clip(excitation, *CAL["condenser_range"]))
        self._tick(0.2, "condenser %.3f" % self.cond)
        return self.cond

    def set_objective(self, excitation: float):
        """Objective excitation (relative; 1 = focus at WD 5 mm for this beam). About -11 mm of focus per unit."""
        self.obj = float(excitation)
        self._tick(0.05, "objective %.6f" % self.obj)
        return self.obj

    # ------------------------------------------------------------------ read-backs
    def probe_current(self):
        """Probe current (A), as a Faraday cup would measure it."""
        return self._probe()["current_A"]

    def scan_info(self):
        w, h = SEMCAL["store_resolutions"][self.store]
        fw_m = SEMCAL["reference_width_mm"] * 1e-3 / self.mag
        dwell = SEMCAL["scan_rate_dwell_s"][self.scan_rate]
        frame = h * self.line_avg * (w * dwell + SEMCAL["scan_line_overhead_s"][self.scan_rate])
        return dict(width=w, height=h, field_width_um=fw_m * 1e6, pixel_size_nm=fw_m / w * 1e9, dwell_s=dwell,
                    line_avg=self.line_avg, frame_time_s=frame, mag=self.mag)

    def state(self):
        return dict(task=self.task, seed=self.seed, eht_kv=self.eht_kv, aperture=self.aperture,
                    aperture_um=CAL["apertures_um"][self.aperture], high_current=self.high_current,
                    condenser=self.cond, objective=self.obj, wd_mm=self.get_wd(), stigmator=list(self.stig),
                    stage=dict(self.stage), detector=self.detector, scan=self.scan_info(), clock_s=self.clock_s,
                    dose_e=self.dose_e)

    # ------------------------------------------------------------------ image formation
    def _astig_m(self):
        M = np.array(SEMCAL["stig_um_per_pct"])
        a = self._astig_um + M @ self.stig                     # line-focus separation (um), x / y components
        return (a[0] * 0.5e-6, a[1] * 0.5e-6)                  # A1 = half the separation

    def acquire(self, seed=None):
        """Scan one frame with the present settings. Returns the image (counts of detected electrons; for aBSD a
        dict of four segment images), pixel size, dwell, frame time, probe current and dose."""
        p = self._probe()
        si = self.scan_info()
        W, H = si["width"], si["height"]
        px_um = si["pixel_size_nm"] * 1e-3
        astig = self._astig_m()
        d0 = probe_diameters(p, 0.0, astig)["d50_m"] * 1e6         # um
        # render grid: fine enough for the probe, never coarser than a pixel
        f = min(px_um, max(d0 / 2.5, px_um / 6))
        s = max(1, int(round(px_um / f)))
        from .specimen import STUBS_3D
        if self.specimen.kind in STUBS_3D or self.stage["t_deg"] or self.stage["r_deg"] or self.detector == "aBSD":
            s = min(s, 2)                                   # beam cast through a 3-D scene: at most 2 x 2 rays per pixel
        while max(W, H) * s > MAX_FINE and s > 1:
            s -= 1
        f = px_um / s
        # drift during the frame (nm): random walk + steady part, per line
        rng = np.random.default_rng(seed if seed is not None else 7919 * self.seed + len(self.log))
        t_line = si["frame_time_s"] / H
        if self._drift_on:
            steps = rng.normal(0, SEMCAL["drift_random_nm_s"] * math.sqrt(t_line), (H, 2)) + self._drift_v * t_line
            drift_um = np.cumsum(steps, 0) * 1e-3
        else:
            drift_um = np.zeros((H, 2))
        # specimen coordinates of the field centre (um)
        xc = (self.stage["x_mm"] - self._specimen_origin[0]) * 1e3
        yc = (self.stage["y_mm"] - self._specimen_origin[1]) * 1e3
        margin_um = 2 * d0 + float(np.abs(drift_um).max(initial=0)) + 4 * px_um
        mpx = int(math.ceil(margin_um / f))
        nxf, nyf = W * s + 2 * mpx, H * s + 2 * mpx
        self.specimen.kv = self.eht_kv
        self.specimen.detail_nm = px_um * 1e3
        maps = self.specimen.render(xc, yc, f, nxf, nyf, self.stage["t_deg"], SEMCAL["stage_r_sign"] * self.stage["r_deg"],
                                    scan_phi=self.scan_phi(), force3d=self.detector == "aBSD")
        # defocus of every grid point (m): focus WD minus surface WD
        wd_surf_mm = self.stage_wd_mm() - maps["h"] * 1e-3
        dfoc = (self.wd_focus_mm() - wd_surf_mm) * 1e-3
        # sample positions of the pixel centres on the render grid (with drift)
        jj, ii = np.meshgrid(np.arange(W), np.arange(H))
        cols = mpx + (jj + 0.5) * s - 0.5 + drift_um[ii, 0] / f
        rows = mpx + (ii + 0.5) * s - 0.5 - drift_um[ii, 1] / f
        dpix = map_coordinates(dfoc, [rows, cols], order=1, mode="nearest")
        # defocus bins: width set by the depth of field of the in-focus probe
        dof = max(d0 * 1e-6 / (2 * p["alpha"]), 5e-9)
        lo, hi = float(dpix.min()), float(dpix.max())
        nb = int(min(16, max(1, math.ceil((hi - lo) / dof))))
        edges = np.linspace(lo, hi + 1e-12, nb + 1)
        which = np.clip(np.searchsorted(edges, dpix, side="right") - 1, 0, nb - 1)
        if self.detector == "aBSD" and "bsd" in maps:            # 3-D scene: segments with shading and shadows
            names = ["bsd%d" % k for k in range(4)]
            src = {n: maps["bsd"][k] for k, n in enumerate(names)}
        elif self.detector == "aBSD":
            names = ["eta", "enx", "eny"]
            src = {"eta": maps["eta"], "enx": maps["eta"] * maps["nx"], "eny": maps["eta"] * maps["ny"]}
        else:
            names = ["se"]
            if self.detector == "InLens":
                src = {"se": maps["se"]}
            else:
                src = {"se": maps["se2"] if "se2" in maps else maps["se"] * (1 + 0.6 * maps["nx"])}
        out = {k: np.zeros((H, W)) for k in names}
        for b in range(nb):
            sel = which == b
            if not sel.any():
                continue
            K = probe_kernel(p, 0.5 * (edges[b] + edges[b + 1]), f * 1e-6, astig)
            if K.shape[0] > min(nxf, nyf):
                c = K.shape[0] // 2; h = min(nxf, nyf) // 2 - 1
                K = K[c - h:c + h + 1, c - h:c + h + 1]; K /= K.sum()
            for k in names:
                conv = fftconvolve(src[k], K, mode="same") if K.shape[0] > 1 else src[k]
                out[k][sel] = map_coordinates(conv, [rows[sel], cols[sel]], order=1, mode="nearest")
        # electrons
        n_inc = p["current_A"] * si["dwell_s"] * self.line_avg / E
        eff = SEMCAL["detected_per_incident"][self.detector]
        if self.detector == "aBSD":
            img, clean = {}, {}
            for k, (seg, az) in enumerate(zip(BSD_SEGMENTS, BSD_AZIMUTH_DEG)):
                a = math.radians(az)
                if "bsd0" in out:
                    sig = out["bsd%d" % k]
                else:
                    sig = out["eta"] + BSD_TOPO * (math.cos(a) * out["enx"] + math.sin(a) * out["eny"])
                mean = n_inc * eff * (self._bsd_gain[k] * np.clip(sig, 0, None) + self._bsd_offset[k])
                clean[seg] = mean
                img[seg] = rng.poisson(mean).astype(np.float32)
        else:
            clean = n_inc * eff * np.clip(out[names[0]], 0, None)
            img = rng.poisson(clean).astype(np.float32)
        self.dose_e += p["current_A"] * si["frame_time_s"] / E
        self._tick(si["frame_time_s"], "acquire %s %dx%d" % (self.detector, W, H))
        d_px = probe_diameters(p, float(np.median(dpix)), astig)["d50_m"] * 1e9
        extra = {}
        if "world_um" in maps:                                   # 3-D scene: specimen point seen by every pixel
            extra["world_um"] = np.stack([map_coordinates(maps["world_um"][..., k], [rows, cols], order=1, mode="nearest")
                                          for k in range(3)], -1)
            extra["normal"] = np.stack([map_coordinates(maps[k], [rows, cols], order=1, mode="nearest") for k in ("nx", "ny", "nz")], -1)
        self._last = dict(extra, clean=clean, height_um=map_coordinates(maps["h"], [rows, cols], order=1, mode="nearest"),
                          defocus_m=dpix, material=maps["material"][np.clip(np.round(rows).astype(int), 0, nyf - 1),
                                                                    np.clip(np.round(cols).astype(int), 0, nxf - 1)],
                          probe_d50_nm_in_focus=d0 * 1e3, probe_d50_nm_median=d_px, probe=p, scan=si, astig_m=astig)
        fov_nm2 = (si["field_width_um"] * 1e3) * (si["field_width_um"] * 1e3 * H / W)
        display = self._display(img, n_inc * eff) if self.detector != "aBSD" else None
        return dict(image=img, display=display, pixel_size_nm=si["pixel_size_nm"], dwell_s=si["dwell_s"], line_avg=self.line_avg,
                    frame_time_s=si["frame_time_s"], probe_current_A=p["current_A"], detector=self.detector,
                    dose_e_per_nm2=p["current_A"] * si["frame_time_s"] / E / fov_nm2, clock_s=self.clock_s,
                    wd_mm=self.get_wd(), eht_kv=self.eht_kv)

    def _display(self, counts, per_unit_yield):
        """The image as SmartSEM (and the SEM twin) would show it at brightness = contrast = 50 %: the yield scaled so
        that the reference material reads dark grey (the twin's imaging._to8). ``image`` stays the electron counts."""
        from .. import edmore
        edmore.setup()
        from sem_twin import imaging as timg
        y = np.asarray(counts, float) / max(per_unit_yield, 1e-12)
        g = y * (0.3 / timg.reference_level(self.detector if self.detector in ("InLens", "SE2") else "InLens", self.eht_kv))
        return (np.clip(0.5 + (g - 0.4) * 1.2, 0, 1) * 255 + 0.5).astype(np.uint8)

    # ------------------------------------------------------------------ practice seeds only
    def truth(self, allow=False):
        """Hidden values and the noise-free version of the last image (practice seeds < 1000)."""
        if self.seed >= 1000 and not allow:
            raise PermissionError("truth is only available for practice seeds (< 1000)")
        out = dict(focus_offset_mm=self._focus_offset_mm, astig_um=list(self._astig_um),
                   bsd_gain=list(self._bsd_gain), bsd_offset=list(self._bsd_offset))
        if self._last is not None:
            out.update(last=self._last)
        return out
