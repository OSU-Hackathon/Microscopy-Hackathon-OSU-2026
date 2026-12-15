"""
One command set for the GeminiSEM challenges: ZEISS's SmartSEM Remote API, on EDMORE's SEM twin (option A, the
default) or on the challenge harness (option B, the backup). The same script runs unchanged on both, and on the
real GeminiSEM 500 (win32com ``Dispatch("CZ.EMApiCtrl.1")``) except for the twin-only ``Twin*`` calls.

    from mlm3.sem import Session
    s = Session("S1-a", seed=3)                    # option A: the SEM twin in EDMORE (SmartSEM API on port 8300)
    s = Session("S1-a", seed=3, backend="harness") # option B: the in-process harness, same calls
    twin = s.twin
    twin.Set("AP_MAG", 200000.0); twin.Execute("CMD_SCANRATE5")
    img = grab(twin)                               # Grab to a file and read it back (numpy uint8)
    s.clock_s                                      # instrument time since the task started (enters the scores)

The harness answers the SmartSEM names the challenges need (``SEM_PARAMETERS`` below) with the values the twin and
the real instrument give (SI units, state texts such as "Idle"), plus the twin-only calls ``TwinTruth``,
``TwinLastTruth``, ``TwinProbe``, ``TwinColumn``, ``TwinSet`` and ``TwinRandomize``.
"""
from __future__ import annotations

import base64
import io
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from .column import CAL, probe_diameters
from .microscope import GeminiSEM, SEMCAL

OK = 0
E_GET_TRANSLATE = 1000
E_SET_TRANSLATE = 1004
E_SET_BAD_VALUE = 1009
E_SET_READ_ONLY = 1010
E_EXEC_TRANSLATE = 1011
E_EXEC_CMD_FAIL = 1012
E_GRAB_FAIL = 1016

STORES = ["%d * %d" % wh for wh in SEMCAL["store_resolutions"]]
DETECTORS = ("InLens", "SE2", "aBSD")            # the harness's; the twin also has ESB, AsB, STEM
ABSD_SEGMENTS = ("A", "B", "C", "D", "A+B+C+D")
SEM_PARAMETERS = """AP_MANUALKV AP_ACTUALKV AP_MAG AP_WD AP_IPROBE AP_TWIN_CONDENSER AP_TWIN_ALPHA AP_TWIN_CS AP_TWIN_CC
AP_TWIN_SOURCE_IMAGE AP_APERTURESIZE AP_PROBE_SIZE AP_STIG_X AP_STIG_Y AP_SCANROTATION AP_PIXEL_SIZE AP_WIDTH
AP_FRAME_TIME AP_PIXEL_DWELL AP_STAGE_AT_X AP_STAGE_AT_Y AP_STAGE_AT_Z AP_STAGE_AT_T AP_STAGE_AT_R AP_STAGE_AT_M
DP_APERTURE DP_HIGH_CURRENT DP_IMAGE_STORE DP_SCANRATE DP_SCAN_ROT DP_DETECTOR_TYPE DP_ABSD_SEGMENT DP_RUNUPSTATE
DP_VACUUM DP_STAGE_IS DP_AUTO_FN_STATUS DP_COLUMN_CHAMBER_VALVE DP_FROZEN""".split()

# stub centres on the twin's holder (stage x, y in mm); the 3-D specimens are on the second row
STUBS = {"calibration_grid": (45.0, 65.0), "tin_balls": (65.0, 65.0), "gold_on_carbon": (85.0, 65.0),
         "paper": (105.0, 65.0), "spheres": (45.0, 45.0), "cubes": (65.0, 45.0), "fracture": (85.0, 45.0),
         "pollen": (105.0, 45.0)}
Z_TOP_MM = 47.3248          # stage Z at which the stub surface is at WD 0 (EDMORE calibration)


def _to8(y):
    return (np.clip(0.5 + (np.asarray(y, float) - 0.4) * 1.2, 0, 1) * 255 + 0.5).astype(np.uint8)


class HarnessEmApi:
    """Option B: the SmartSEM Remote API on the challenge harness (``mlm3.sem.GeminiSEM``)."""

    def __init__(self, sem: GeminiSEM):
        self.sem = sem
        self._frozen = None                       # (uint8 image, truth) of a frozen frame
        self._last = None                         # truth of the last grabbed frame
        self.log = []

    # ------------------------------------------------------------------ remoting
    def InitialiseRemoting(self):
        return OK

    def ClosingControl(self):
        return OK

    # ------------------------------------------------------------------ parameters
    def Get(self, name, _value=0):
        try:
            return OK, self._get(str(name).upper())
        except KeyError:
            return E_GET_TRANSLATE, None

    def GetValue(self, name):
        return self.Get(name)[1]

    def GetState(self, name):
        code, v = self.Get(name)
        return code, str(v)

    def _get(self, n):
        s = self.sem
        p = s._probe()
        si = s.scan_info()
        st = s.stage
        ap = {
            "AP_MANUALKV": lambda: s.eht_kv * 1e3, "AP_ACTUALKV": lambda: s.eht_kv * 1e3,
            "AP_MAG": lambda: s.mag, "AP_WD": lambda: s.get_wd() * 1e-3,
            "AP_IPROBE": lambda: p["current_A"], "AP_TWIN_CONDENSER": lambda: s.cond,
            "AP_TWIN_ALPHA": lambda: p["alpha"], "AP_TWIN_CS": lambda: p["Cs"], "AP_TWIN_CC": lambda: p["Cc"],
            "AP_TWIN_SOURCE_IMAGE": lambda: p["d_source_m"],
            "AP_APERTURESIZE": lambda: CAL["apertures_um"][s.aperture] * 1e-6,
            "AP_PROBE_SIZE": lambda: probe_diameters(p)["d50_m"],
            "AP_STIG_X": lambda: s.stig[0], "AP_STIG_Y": lambda: s.stig[1],
            "AP_SCANROTATION": lambda: s.scanrot_deg,
            "AP_PIXEL_SIZE": lambda: si["pixel_size_nm"] * 1e-9, "AP_WIDTH": lambda: si["field_width_um"] * 1e-6,
            "AP_FRAME_TIME": lambda: si["frame_time_s"] * 1e3,          # ms, as SmartSEM answers
            "AP_PIXEL_DWELL": lambda: si["dwell_s"],
            "AP_STAGE_AT_X": lambda: st["x_mm"] * 1e-3, "AP_STAGE_AT_Y": lambda: st["y_mm"] * 1e-3,
            "AP_STAGE_AT_Z": lambda: st["z_mm"] * 1e-3, "AP_STAGE_AT_T": lambda: st["t_deg"],
            "AP_STAGE_AT_R": lambda: st["r_deg"], "AP_STAGE_AT_M": lambda: 0.0,
        }
        if n in ap:
            return float(ap[n]())
        dp = {
            "DP_APERTURE": lambda: str(s.aperture), "DP_HIGH_CURRENT": lambda: "On" if s.high_current else "Off",
            "DP_IMAGE_STORE": lambda: STORES[s.store], "DP_SCANRATE": lambda: str(s.scan_rate),
            "DP_SCAN_ROT": lambda: "On" if s.scanrot_on else "Off", "DP_DETECTOR_TYPE": lambda: s.detector,
            "DP_ABSD_SEGMENT": lambda: s.absd_segment, "DP_RUNUPSTATE": lambda: "Beam On",
            "DP_VACUUM": lambda: "Vac OK", "DP_STAGE_IS": lambda: "Idle", "DP_AUTO_FN_STATUS": lambda: "Idle",
            "DP_COLUMN_CHAMBER_VALVE": lambda: "Open", "DP_FROZEN": lambda: "Frozen" if self._frozen else "Live",
        }
        return dp[n]()

    def Set(self, name, value):
        n = str(name).upper()
        s = self.sem
        try:
            if n == "AP_MANUALKV":
                s.set_eht(float(value) / 1e3)
            elif n == "AP_MAG":
                s.set_scan(mag=float(value))
            elif n == "AP_WD":
                s.set_wd(float(value) * 1e3)
            elif n == "AP_IPROBE":                    # the condenser on its branch that gives this current
                s.set_condenser(s.col.condenser_for_current(s.eht_kv, s.aperture, s.high_current, float(value)))
            elif n == "AP_TWIN_CONDENSER":
                s.set_condenser(float(value))
            elif n in ("AP_STIG_X", "AP_STIG_Y"):
                x, y = s.stig
                s.set_stigmator(float(value) if n.endswith("X") else x, float(value) if n.endswith("Y") else y)
            elif n == "AP_SCANROTATION":
                s.scanrot_deg = float(value)
            elif n == "DP_APERTURE":
                s.set_aperture(int(float(value)))
            elif n == "DP_HIGH_CURRENT":
                s.set_high_current(str(value).lower() in ("1", "on", "true"))
            elif n == "DP_IMAGE_STORE":
                v = str(value).replace("x", "*").replace(" ", "")
                idx = [x.replace(" ", "") for x in STORES].index(v) if "*" in v else int(float(value))
                s.set_scan(store=idx)
            elif n == "DP_SCAN_ROT":
                s.scanrot_on = str(value).lower() in ("1", "on", "true")
            elif n == "DP_DETECTOR_TYPE":
                if str(value) not in DETECTORS:
                    return E_SET_BAD_VALUE
                s.set_detector(str(value))
            elif n == "DP_ABSD_SEGMENT":
                v = str(value).upper().replace(" ", "")
                if v not in ABSD_SEGMENTS:
                    return E_SET_BAD_VALUE
                s.absd_segment = v
            elif n == "DP_COLUMN_CHAMBER_VALVE":
                pass                                  # the harness's valve is always open
            elif n in SEM_PARAMETERS:
                return E_SET_READ_ONLY
            else:
                return E_SET_TRANSLATE
        except (ValueError, IndexError):
            return E_SET_BAD_VALUE
        self.log.append(("Set", n, value))
        return OK

    def SetValue(self, name, value):
        return self.Set(name, value)

    def SetState(self, name, value):
        return self.Set(name, value)

    # ------------------------------------------------------------------ commands
    def Execute(self, cmd):
        c = str(cmd).strip().upper()
        s = self.sem
        if c.startswith("CMD_SCANRATE") and c[12:].isdigit():
            s.set_scan(scan_rate=int(c[12:]))
        elif c in ("CMD_BEAM_ON", "CMD_MODE_NORMAL"):
            pass
        elif c == "CMD_FREEZE_ALL":
            self._frozen = self._frame()
        elif c == "CMD_UNFREEZE_ALL":
            self._frozen = None
        elif c.startswith("CMD_AUTO") or c == "CMD_FOCUS_STIG":
            return E_EXEC_CMD_FAIL                    # no auto functions on the harness: focus from images
        else:
            return E_EXEC_TRANSLATE
        self.log.append(("Execute", c))
        return OK

    def GetStagePosition(self):
        st = self.sem.stage
        return OK, st["x_mm"] * 1e-3, st["y_mm"] * 1e-3, st["z_mm"] * 1e-3, st["t_deg"], st["r_deg"], 0.0

    def MoveStage(self, x, y, z, t, r, m=0.0):
        self.sem.move_stage(x_mm=float(x) * 1e3, y_mm=float(y) * 1e3, z_mm=float(z) * 1e3, t_deg=float(t), r_deg=float(r))
        return OK

    # ------------------------------------------------------------------ images
    def _frame(self):
        """Scan a frame: (uint8 image as SmartSEM shows it at brightness = contrast = 50 %, truth)."""
        s = self.sem
        shot = s.acquire()
        L = s.truth(allow=True)["last"]
        p = L["probe"]
        if s.detector == "aBSD":
            use = [k for k, n in enumerate("ABCD") if n in s.absd_segment] or [0, 1, 2, 3]
            counts = sum(np.asarray(shot["image"][n], float) for n in np.array(list("ABCD"))[use]) / len(use)
            clean = sum(np.asarray(L["clean"][n], float) for n in np.array(list("ABCD"))[use]) / len(use)
            allc = sum(np.asarray(L["clean"][n], float) for n in "ABCD") / 4.0
            ref = max(float(np.percentile(allc, 50)), 1e-9) / 0.3         # one grey scale for every segment choice
            img8 = _to8(counts / ref)
        else:
            img8, clean = shot["display"], L["clean"]
        wd_focus_true_m = s.wd_focus_mm() * 1e-3
        t = dict(pixel_size_m=shot["pixel_size_nm"] * 1e-9, field_width_m=shot["pixel_size_nm"] * 1e-9 * img8.shape[1],
                 beam=True, detector=s.detector, eht_kv=s.eht_kv, probe_d50_m=L["probe_d50_nm_median"] * 1e-9,
                 probe_current_A=shot["probe_current_A"], dose_e_per_nm2=shot["dose_e_per_nm2"],
                 wd_reported_m=s.get_wd() * 1e-3, wd_offset_m=s._focus_offset_mm * 1e-3,
                 stage={"x": s.stage["x_mm"] * 1e-3, "y": s.stage["y_mm"] * 1e-3, "z": s.stage["z_mm"] * 1e-3,
                        "t": s.stage["t_deg"], "r": s.stage["r_deg"], "m": 0.0},           # as the twin: m, deg
                 specimen_seed=s.seed, stub=s.specimen.kind, materials=["substrate", "particle", "Au"])
        t["_material"] = np.asarray(L["material"])
        t["_height_nm"] = np.asarray(L["height_um"], np.float32) * 1e3
        t["_wd_true_m"] = (wd_focus_true_m - np.asarray(L["defocus_m"], float)).astype(np.float32)
        t["_clean"] = np.asarray(clean, np.float32)
        if "world_um" in L:
            from .specimen import TWIN_STUBS
            cx, cy = TWIN_STUBS.get(s.specimen.kind, (0.0, 0.0))
            t["_world_nm"] = ((np.asarray(L["world_um"]) + np.array([cx * 1e3, cy * 1e3, 0.0])) * 1e3).astype(np.float32)
            t["_normal"] = np.asarray(L["normal"], np.float32)
        return img8, t

    def Grab(self, x, y, width, height, reduction, filename):
        """Save the frame (the frozen one, else a new scan) as the twin does: x, y, width, height in 1024 x 768
        display coordinates, scaled to the store; reduction n > 0 saves at 1 / 2**n size."""
        from PIL import Image
        try:
            img, truth = self._frozen if self._frozen is not None else self._frame()
            self._last = truth
            H, W = img.shape
            sx, sy = W / 1024.0, H / 768.0
            x0, y0 = int(round(x * sx)), int(round(y * sy))
            x1 = W if not width else min(W, int(round((x + width) * sx)))
            y1 = H if not height else min(H, int(round((y + height) * sy)))
            im = Image.fromarray(img[y0:y1, x0:x1])
            if reduction and int(reduction) > 0:
                f = 2 ** int(reduction)
                im = im.resize((max(1, im.width // f), max(1, im.height // f)), Image.BOX)
            os.makedirs(os.path.dirname(os.path.abspath(str(filename))), exist_ok=True)
            im.save(str(filename))
            return OK
        except Exception:
            return E_GRAB_FAIL

    # ------------------------------------------------------------------ twin-only calls
    def TwinTruth(self):
        s = self.sem
        t = s.truth(allow=True)
        out = dict(focus_offset_m=t["focus_offset_mm"] * 1e-3, astig_um=list(t["astig_um"]),
                   bsd_gain=list(t["bsd_gain"]), bsd_offset=list(t["bsd_offset"]), specimen_seed=s.seed,
                   stub=s.specimen.kind, true_wd_m=s.wd_focus_mm() * 1e-3)
        if self._last:
            out.update({k: v for k, v in self._last.items() if not k.startswith("_")})
        return out

    def TwinLastTruth(self, fields=None):
        t = self._last or {}
        out = {k: v for k, v in t.items() if not k.startswith("_")}
        arrs = {k[1:]: v for k, v in t.items() if k.startswith("_")}
        if fields:
            arrs = {k: v for k, v in arrs.items() if k in fields}
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrs)
        out["npz_b64"] = base64.b64encode(buf.getvalue()).decode()
        out["arrays"] = sorted(arrs)
        return out

    def TwinProbe(self, defocus_m=(0.0,)):
        s = self.sem
        p, astig = s._probe(), s._astig_m()
        return {"defocus_m": [float(d) for d in defocus_m],
                "d50_m": [probe_diameters(p, float(d), astig)["d50_m"] for d in defocus_m]}

    def TwinColumn(self, settings=None):
        s = self.sem
        q = dict(settings or {})
        kv = float(q.get("kv", s.eht_kv))
        ap = int(q.get("aperture", s.aperture))
        hc = bool(q.get("high_current", s.high_current))
        wd = float(q.get("wd_mm", s.wd_focus_mm()))
        cond = float(q["condenser"]) if "condenser" in q else (
            s.col.condenser_for_current(kv, ap, hc, float(q["current_A"])) if "current_A" in q else s.cond)
        p = s.col.probe(kv, cond, ap, hc, wd)
        d = probe_diameters(p, float(q.get("defocus_nm", 0.0)) * 1e-9, [a * 1e-9 for a in q.get("astig_nm", (0, 0))])
        lo, hi = s.col.branch(kv)
        i_lo, i_hi = s.col.col.current_range(ap, hc, kv * 1e3)          # as the twin: the calibrated range
        return {"model": "emtwin", "kv": kv, "aperture": ap, "aperture_um": CAL["apertures_um"][ap], "high_current": hc,
                "wd_mm": wd, "condenser": cond, "condenser_branch": [lo, hi], "current_range_A": [i_lo, i_hi],
                "alpha_mrad": p["alpha"] * 1e3,
                "source_image_nm": p["d_source_m"] * 1e9, "current_A": p["current_A"], "cs_mm": p["Cs"] * 1e3,
                "cc_mm": p["Cc"] * 1e3, "d50_nm": d["d50_m"] * 1e9, "defocus_nm": float(q.get("defocus_nm", 0.0))}

    def TwinSet(self, key, value):
        if key == "drift":
            self.sem._drift_on = bool(value)
            return OK
        return E_SET_TRANSLATE                    # the harness's specimen seed is the session's seed

    def TwinRandomize(self, seed=None):
        return OK                                 # the harness's hidden state comes from the session's seed

    def TwinStatus(self):
        s = self.sem
        return {"backend": "harness", "clock_s": s.clock_s, "stage": dict(s.stage), "kv": s.eht_kv, "mag": s.mag}


# ---------------------------------------------------------------------------------------- helpers on both backends
SCAN_OFFSET_DEG = SEMCAL["scan_offset_deg"]      # calibrated: image axes against stage axes at scan rotation 0


def image_angle_deg(twin):
    """Angle (deg) from the image axes (x right, y up) to the stage axes, as the twin and the calibrated GeminiSEM
    show it: a vector (u, v) in the image is (cos a u - sin a v, sin a u + cos a v) on the stage."""
    on = str(twin.Get("DP_SCAN_ROT", 0)[1]).lower() in ("on", "1")
    rot = float(twin.Get("AP_SCANROTATION", 0)[1]) if on else 0.0
    return -(SEMCAL["scan_rotation_sign"] * rot + SCAN_OFFSET_DEG)


def grab(twin, path=None, reduction=0):
    """Grab the full frame through the SmartSEM API and read it back (uint8 numpy array)."""
    from PIL import Image
    path = os.path.abspath(str(path or Path(tempfile.gettempdir()) / ("mlm3_grab_%d.tif" % os.getpid())))
    # absolute: the twin resolves a relative path in its own folder
    code = twin.Grab(0, 0, 1024, 768, reduction, path)
    if code != OK:
        raise RuntimeError("Grab failed with code %s" % code)
    return np.array(Image.open(path))


def last_truth(twin, fields=None):
    """Truth of the last grabbed frame (practice): scalars and the per-pixel maps material, height_nm,
    wd_true_m, clean (and world_nm, normal on 3-D scenes) as numpy arrays."""
    t = twin.TwinLastTruth(fields)
    d = np.load(io.BytesIO(base64.b64decode(t.pop("npz_b64"))))
    t.update({k: d[k] for k in d.files})
    return t


def wait_idle(twin, name="DP_STAGE_IS", timeout=120.0):
    """Wait until a state reads Idle (stage moves, auto functions), as on the microscope."""
    t0 = time.time()
    time.sleep(0.2)
    while str(twin.Get(name, 0)[1]) not in ("Idle", "Ready") and time.time() - t0 < timeout:
        time.sleep(0.3)


def set_kv(twin, kv, timeout=120.0):
    """AP_MANUALKV, then wait until the high tension has arrived (AP_ACTUALKV), as on the microscope."""
    twin.Set("AP_MANUALKV", float(kv) * 1e3)
    t0 = time.time()
    while abs(float(twin.Get("AP_ACTUALKV", 0)[1] or 0.0) - float(kv) * 1e3) > 1.0 and time.time() - t0 < timeout:
        time.sleep(0.3)


def move_stage(twin, x_mm=None, y_mm=None, z_mm=None, t_deg=None, r_deg=None):
    """MoveStage with only the axes given changed (mm, degrees), then wait until the stage is idle."""
    _, x, y, z, t, r, m = twin.GetStagePosition()
    twin.MoveStage(x if x_mm is None else x_mm * 1e-3, y if y_mm is None else y_mm * 1e-3,
                   z if z_mm is None else z_mm * 1e-3, t if t_deg is None else t_deg, r if r_deg is None else r_deg, m)
    wait_idle(twin)


def region_view(pivot_mm, roi_um, tilt_deg, rot_deg=0.0, z_um=0.0):
    """Stage x, y (mm) that put a region point (roi_um: x, y from the pivot, the centre of the stub surface; z_um
    above the stub) under the beam at this tilt and rotation, and how far it rises towards the gun (um). The stage
    turns the specimen by stage_r_sign x rotation (calibrated sense, -1), then tilts it about the x axis."""
    a = math.radians(SEMCAL["stage_r_sign"] * rot_deg)
    t = math.radians(tilt_deg)
    x, y = roi_um
    u, v = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    return (pivot_mm[0] + u * 1e-3, pivot_mm[1] + (v * math.cos(t) - z_um * math.sin(t)) * 1e-3,
            v * math.sin(t) + z_um * math.cos(t))


def view_to_region(h_um, pixel_um, stage_mm, tilt_deg, rot_deg, pivot_mm, roi_um, angle_deg):
    """Specimen points (um, in the region frame of task S3: x, y from the region's centre along the stage axes at zero
    tilt and rotation, z from the stub surface) of every pixel of a frame, from its height towards the gun h_um (per
    pixel, relative to the pivot height): undo the scan angle, the tilt and the rotation about the pivot."""
    H, W = np.shape(h_um)
    u = (np.arange(W) - W / 2 + 0.5) * pixel_um
    v = (H / 2 - np.arange(H) - 0.5) * pixel_um
    U, V = np.meshgrid(u, v)
    ph = math.radians(angle_deg)
    A = math.cos(ph) * U - math.sin(ph) * V + (stage_mm[0] - pivot_mm[0]) * 1e3      # chamber, from the pivot
    B = math.sin(ph) * U + math.cos(ph) * V + (stage_mm[1] - pivot_mm[1]) * 1e3
    t = math.radians(tilt_deg)
    y1 = B * math.cos(t) + np.asarray(h_um) * math.sin(t)                            # undo the tilt
    z1 = -B * math.sin(t) + np.asarray(h_um) * math.cos(t)
    r = math.radians(SEMCAL["stage_r_sign"] * rot_deg)                                # undo the rotation
    x2 = A * math.cos(r) + y1 * math.sin(r)
    y2 = -A * math.sin(r) + y1 * math.cos(r)
    return np.stack([x2 - roi_um[0], y2 - roi_um[1], z1], -1)


def open_session(task="S1-a", seed=3, prefer="edmore", **kw):
    """Option A (the EDMORE twin) if it answers, else option B (the harness), with a note which one runs."""
    if prefer == "edmore":
        try:
            s = Session(task, seed, backend="edmore", **kw)
            print("option A: the SEM twin in EDMORE (SmartSEM API on port %d)" % kw.get("port", 8300))
            return s
        except (ConnectionError, OSError) as ex:
            print("no SEM twin on port %d (%s): option B, the challenge harness, with the same calls" % (kw.get("port", 8300), ex))
    s = Session(task, seed, backend="harness", **{k: v for k, v in kw.items() if k not in ("port", "host")})
    if prefer != "edmore":
        print("option B: the challenge harness")
    return s


class _TimedTwin:
    """The twin's SmartSEM object with an instrument clock: a Grab counts the frame time (AP_FRAME_TIME) of the scan
    it delivers, not the twin's computing time, as the harness's clock does; everything else counts wall time."""

    def __init__(self, api):
        self._api = api
        self.extra_s = 0.0

    def Grab(self, *a):
        ft = float(self._api.Get("AP_FRAME_TIME", 0)[1] or 0.0) / 1e3          # ms, as SmartSEM answers
        frozen = str(self._api.Get("DP_FROZEN", 0)[1]) == "Frozen"
        t0 = time.time()
        code = self._api.Grab(*a)
        if not frozen:
            self.extra_s += ft - (time.time() - t0)
        return code

    def Execute(self, cmd):
        if str(cmd).strip().upper() == "CMD_FREEZE_ALL":
            ft = float(self._api.Get("AP_FRAME_TIME", 0)[1] or 0.0) / 1e3
            t0 = time.time()
            code = self._api.Execute(cmd)
            self.extra_s += ft - (time.time() - t0)
            return code
        return self._api.Execute(cmd)

    def __getattr__(self, name):
        return getattr(self._api, name)


# ---------------------------------------------------------------------------------------- the task session
class Session:
    """A challenge task on one backend.

    ``backend``: "edmore" (option A, default: the SEM twin over the SmartSEM API, port 8300) or "harness"
    (option B: in-process). ``task``: "S1-a" ... "S3-d" (or "S1", "S2" for free practice). ``stage_errors``: the
    twin's calibrated stage errors and drift (off by default, as on the harness). The session puts the
    specimen of the task under the beam (the task's stub; for S3 the region of interest), switches the beam on and
    focuses near the stub surface; ``twin`` is the SmartSEM object, ``clock_s`` the instrument time since the start
    (on the twin: wall time; on the harness: its instrument clock)."""

    def __init__(self, task="S1-a", seed=3, backend="edmore", specimen=None, port=8300, host="127.0.0.1",
                 stage_errors=False):
        from .score import S1_TASKS, S2_TASKS, S3_TASKS
        self.task, self.seed, self.backend = task, int(seed), backend
        T = {**S1_TASKS, **S2_TASKS, **S3_TASKS}.get(task, {})
        fam = task.split("-")[0]
        self.specimen = specimen or T.get("specimen") or ("gold_on_carbon" if fam == "S1" else "tin_balls")
        r = np.random.default_rng(5000 + self.seed)
        self.roi_um = None
        if fam == "S3":                                    # region of interest: 0.2-1 mm from the stub centre
            a = r.uniform(0, 2 * np.pi); d = 1000.0 * math.sqrt(r.uniform(0.04, 1.0))
            self.roi_um = (d * math.cos(a), d * math.sin(a))
        cx, cy = STUBS[self.specimen]
        self.start_mm = (cx + (self.roi_um[0] * 1e-3 if self.roi_um else 0.0),
                         cy + (self.roi_um[1] * 1e-3 if self.roi_um else 0.0))
        if backend == "harness":
            self.sem = GeminiSEM(task=task if fam == "S3" else fam, seed=self.seed, specimen=self.specimen,
                                 drift=bool(stage_errors))
            self.sem.roi_um = self.roi_um
            self.twin = HarnessEmApi(self.sem)
            self.twin.MoveStage(self.start_mm[0] * 1e-3, self.start_mm[1] * 1e-3, self.sem.stage["z_mm"] * 1e-3, 0, 0)
            self.twin.Set("AP_WD", self.sem.stage_wd_mm() * 1e-3)
            self.sem.clock_s = 0.0
        elif backend == "edmore":
            from .. import edmore
            edmore.setup()
            from sem_twin.client import Dispatch
            self.sem = None
            self.twin = _TimedTwin(Dispatch("CZ.EMApiCtrl.1", host=host, port=port))
            self.twin.InitialiseRemoting()
            self.twin.TwinRandomize(self.seed)
            self.twin.TwinSet("specimen_seed", self.seed)
            # the twin's calibrated stage error (tens of um on 0.1-1 mm moves) and drift: off by default, as on the
            # harness; stage_errors=True for a test closer to the real stage (re-centre by image registration)
            self.twin.TwinSet("stage_error", bool(stage_errors))
            self.twin.TwinSet("drift", bool(stage_errors))
            self.twin.Execute("CMD_BEAM_ON")
            self.twin.Set("DP_COLUMN_CHAMBER_VALVE", 1)
            t0 = time.time()
            while self.twin.Get("DP_RUNUPSTATE", 0)[1] != "Beam On" and time.time() - t0 < 180:
                time.sleep(0.5)
            z_mm = 41.5                                    # stub surface at about WD 5.8 mm (stage Z at most 41.92 mm)
            code = self.twin.MoveStage(self.start_mm[0] * 1e-3, self.start_mm[1] * 1e-3, z_mm * 1e-3, 0.0, 0.0, 0.0)
            if code != OK:
                raise RuntimeError("MoveStage to the task's stub failed (code %s)" % code)
            wait_idle(self.twin)
            # focus near the stub surface, with a small error (as the harness's hidden WD offset): focus from images
            tt = self.twin.TwinTruth()
            wd = (Z_TOP_MM - z_mm) * 1e-3 + float(r.normal(0.0, 4e-6))   # the stub surface (height 0), as on the harness
            self.twin.Set("AP_WD", wd)
            if self.roi_um is not None:                    # the region is where the beam really is (stage error)
                err = tt.get("stage_err_m") or [0.0, 0.0]
                dn = tt.get("drift_nm") or [0.0, 0.0]
                self.roi_um = (self.roi_um[0] + err[0] * 1e6 + dn[0] * 1e-3, self.roi_um[1] + err[1] * 1e6 + dn[1] * 1e-3)
            self._t0 = time.time()
        else:
            raise ValueError("backend: 'edmore' (option A) or 'harness' (option B)")
        if T.get("eht_kv"):
            set_kv(self.twin, T["eht_kv"])
        if backend == "harness":
            self.sem.clock_s = 0.0
        else:
            self._t0 = time.time()
            self.twin.extra_s = 0.0

        self.wd0_m = None

    @property
    def clock_s(self):
        """Instrument time since the task started: the harness's clock (option B); on the twin (option A) wall time
        with every grabbed frame counted at its scan time instead of the twin's computing time."""
        if self.backend == "harness":
            return self.sem.clock_s
        return max(0.0, time.time() - self._t0 + self.twin.extra_s)

    def goto_region(self, tilt_deg, rot_deg=0.0, z_um=0.0, wd_correction_m=0.0):
        """Put the region's centre under the beam at this tilt and rotation (it moved and rose with the tilt), and
        focus on it: AP_WD = WD of the stub surface at the pivot - its rise + wd_correction_m (a focus correction
        found from images). Returns the rise (um)."""
        if self.wd0_m is None:
            self.wd0_m = float(self.twin.Get("AP_WD", 0)[1])
        x, y, rise = region_view(self.pivot_mm(), self.roi_um, tilt_deg, rot_deg, z_um)
        move_stage(self.twin, x_mm=x, y_mm=y, t_deg=tilt_deg, r_deg=rot_deg)
        self.twin.Set("AP_WD", self.wd0_m - rise * 1e-6 + wd_correction_m)
        return rise

    def pivot_mm(self):
        """Stage x, y (mm) of the centre of the stub surface: the pivot of tilt and rotation."""
        return STUBS[self.specimen]

    def truth(self):
        """Hidden state (practice seeds < 1000)."""
        if self.seed >= 1000:
            raise PermissionError("practice seeds only")
        return self.twin.TwinTruth()

    def last_truth(self, fields=None):
        """Truth of the last grabbed frame with its per-pixel maps (practice seeds < 1000)."""
        if self.seed >= 1000:
            raise PermissionError("practice seeds only")
        return last_truth(self.twin, fields)
