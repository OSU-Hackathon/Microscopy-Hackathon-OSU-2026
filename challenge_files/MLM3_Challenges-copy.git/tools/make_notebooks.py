"""Generates the example notebooks of every challenge (edit here, then run, then execute with nbconvert)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def nb_of(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(t.strip()) if k == "md" else nbf.v4.new_code_cell(t.strip()) for k, t in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


SETUP = r"""
import sys, json, time, math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore", category=DeprecationWarning)
plt.rcParams["figure.dpi"] = 80

ROOT = Path.cwd()
while not (ROOT / "mlm3").is_dir():                # the repository root, from any challenge folder
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
# EDMORE (emtwin, TEM twin, SEM twin): the folder in $EDMORE, or EDMORE / edmore next to this repository (see README)
"""

# ------------------------------------------------------------------------------------------------ Titan
TITAN_PART_A = {
    "L1": r"""
col.reset()
col.set_lens("c3_lens", 0.5)                       # a wide, nearly parallel beam over the grating
shots = [("nominal projection system", col.acquire(binning=8))]
col.set_lens("intermediate_lens", 0.85)            # hidden: changes magnification, rotation and focus
shots.append(("intermediate lens 0.85", col.acquire(binning=8)))
col.set_lens("intermediate_lens", 1.0)
col.set_deflector("image_deflector_upper", 0.3, 0.0)   # hidden: moves the image
shots.append(("image deflector upper x = 0.3", col.acquire(binning=8)))
col.set_deflector("image_deflector_upper", 0.0, 0.0)
col.set_lens("projector_lens_2", 1.05)             # hidden: the last lens
shots.append(("projector 2 at 1.05", col.acquire(binning=8)))
""",
    "L2": r"""
col.reset()
col.set_lens("c3_lens", 0.5)                       # hidden at L2: spreads the beam
shots = [("C3 0.5", col.acquire(binning=8))]
col.set_lens("objective_lens", 1.002)              # hidden: 0.2 % more objective excitation defocuses strongly
shots.append(("objective 1.002", col.acquire(binning=8)))
col.set_lens("objective_lens", 1.0)
col.set_deflector("beam_deflector_lower", 2.0, 0.0)   # hidden: shifts and tilts the beam at the specimen
shots.append(("beam deflector lower x = 2", col.acquire(binning=8)))
col.set_deflector("beam_deflector_lower", 0.0, 0.0)
col.set_lens("mini_condenser", 0.6)                # hidden: illumination angle and size
shots.append(("mini-condenser 0.6", col.acquire(binning=8)))
""",
    "L3": r"""
col.reset()
col.set_lens("c3_lens", 0.5)
shots = [("C3 0.5", col.acquire(binning=8))]
for c1 in (0.9, 1.1):                              # hidden at L3: C1 changes the current through the C2 aperture
    col.set_lens("c1_lens", c1)
    s = col.acquire(binning=8)
    print("C1 %.1f: beam current %.3f nA" % (c1, s["beam_current_A"] * 1e9))
    shots.append(("C1 %.1f" % c1, s))
col.set_lens("c1_lens", 1.0)
# hysteresis: the same command reached from above and from below gives different fields
col.set_lens("intermediate_lens", 1.05); col.set_lens("intermediate_lens", 1.0)
down = col.acquire(binning=2, exposure_s=0.02)
col.set_lens("intermediate_lens", 0.95); col.set_lens("intermediate_lens", 1.0)
up = col.acquire(binning=2, exposure_s=0.02)
shots.append(("intermediate 1.0 from below - from above",
              dict(up, image=up["image"].astype(float) - down["image"].astype(float))))
""",
}

GRATING = r"""
GRATING_M = 463e-9

def grating(img, px, pad=8):
    # strongest grating peak of the zero-padded power spectrum, refined by a parabola
    im = (img - img.mean()) * np.outer(np.hanning(img.shape[0]), np.hanning(img.shape[1]))
    n = img.shape[0] * pad
    P = np.abs(np.fft.fftshift(np.fft.fft2(im, s=(n, n))))**2
    c = n // 2; r = 3 * pad
    P[c-r:c+r+1, c-r:c+r+1] = 0
    j, i = np.unravel_index(np.argmax(P), P.shape)
    def vertex(a, b, d): return 0.5 * (a - d) / (a - 2 * b + d) if (a - 2 * b + d) != 0 else 0.0
    dj = vertex(P[j-1, i], P[j, i], P[j+1, i]); di = vertex(P[j, i-1], P[j, i], P[j, i+1])
    ky, kx = (j + dj - c) / (n * px), (i + di - c) / (n * px)
    return 1 / np.hypot(kx, ky), np.degrees(np.arctan2(-ky, kx))

def crop(img, half=256):
    c = img.shape[0] // 2
    return img[c-half:c+half, c-half:c+half].astype(float)

col.reset(); col.set_lens("c3_lens", 0.5)
print("%-22s %14s %12s" % ("intermediate lens", "magnification", "rotation"))
for e in (0.95, 1.0, 1.05):
    col.set_lens("intermediate_lens", e)
    s = col.acquire(binning=1, exposure_s=0.02)
    p, ang = grating(crop(s["image"]), s["pixel_size_m"])
    print("%-22.2f %14.0f %11.1f°" % (e, p / GRATING_M, ang % 90))
col.reset()
"""

TEM_TWIN_OPERATOR = r"""
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType
OPERATOR = backend_of(twin) == "edmore"           # the operator controls exist on the TEM twin only (option A)
if OPERATOR:
    col.stop()                                    # free lens control off: the twin's own optics again
    cfg = twin.service.autoscript.server.configuration
    cfg.get_value("twin.holder=in")               # specimen holder through the airlock
    t0 = time.time()
    while twin.vacuum.state != "Ready" and time.time() - t0 < 180:
        time.sleep(2)
    twin.vacuum.column_valves.open()
    twin.optics.unblank()
    cfg.get_value('twin.state={"drift": false}')
    print("vacuum", twin.vacuum.state, "| examples:", ", ".join(json.loads(cfg.get_value("twin.mexamples"))))
else:
    print("option B: the operator controls need the TEM twin in EDMORE (option A); skipped")
"""

TEM_TWIN_SAMPLE = r"""
if OPERATOR:
    # the default specimen: Au nanoparticles on holey carbon (another one: cfg.get_value("twin.msample=<name>"))
    cfg.get_value("twin.sample=default")
    twin.specimen.stage.absolute_move(StagePosition(x=0.5e-6, y=-0.3e-6))     # metres
    mags = list(twin.optics.magnification.available_values)
    images = {}
    for nominal, intensity, defocus in ((20000, 0.75, 0.0), (1050000, 0.50, -60e-9)):
        twin.optics.magnification.value = next(x for x in mags if x.nominal == nominal)
        twin.optics.intensity = intensity                          # C2 excitation: spread or condense the beam
        twin.optics.focusing.tem.defocus = defocus                 # about Scherzer focus at high magnification
        t0 = time.time()
        img = twin.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.2)
        images[twin.optics.magnification.value.label] = img.data
        print("%-18s 1024 px image in %.1f s" % (twin.optics.magnification.value.label, time.time() - t0))
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for a, (k, v) in zip(ax, images.items()):
        lo, hi = np.percentile(v, [1, 99]); a.imshow(v, cmap="gray", vmin=lo, vmax=hi); a.set_title("TEM twin, " + k); a.axis("off")
    plt.show()
"""

TEM_TWIN_FULLSIM = r"""
if OPERATOR:
    print(cfg.get_value("twin.fullsim?"))
    t0 = time.time()
    r = json.loads(cfg.get_value("twin.fullsim=tem,512"))        # takes minutes, not seconds
    full = np.load(r["image_npy"])
    print("full simulation: %.0f s, image %s, NeXus file %s" % (time.time() - t0, full.shape, r["file"]))
    print("applied from the twin:", {k: r["applied"][k] for k in ("objective_astigmatism_nm", "beam_tilt_mrad") if k in r["applied"]})
    plt.figure(figsize=(5, 5)); plt.imshow(full, cmap="gray"); plt.title("full simulation: MoS2 reference, 8 nm field"); plt.axis("off"); plt.show()
"""


def titan_notebook(level):
    hidden = {"L1": "the projection system (diffraction, intermediate, projector 1 and 2 lenses; image deflectors)",
              "L2": "the projection system, the objective, C3, the mini-condenser and the beam deflectors",
              "L3": "the whole column, with lens hysteresis"}[level]
    cells = [
        ("md", f"""
# Titan column, level {level[1]}: example

Hidden at this level: {hidden}.

**Option A (default): the TEM twin in EDMORE.** Start it first: EDMORE app → TEM card → Open twin, or
`python -m tem_twin3 --headless` in EDMORE's `vendor/talos-twin` (AutoScript on port 7524). **Option B (backup):
the same hidden column in-process** (no server): set `BACKEND = "harness"`, or leave `"edmore"`: without a running
twin the notebook falls back to option B by itself.

Both are an object called `twin` that answers the **same AutoScript calls**: free lens control through the twin's
configuration key (`twin.service.autoscript.server.configuration.get_value('twin.column=...')`) and camera images
with `twin.acquisition.acquire_camera_image(...)`. `col = ColumnControl(twin)` wraps the `twin.column` calls
(`col.set_lens`, `col.acquire`, ...); every cell of Part A runs unchanged on either option.

**Part A, free lens control:** set lens excitations and deflector currents one by one, take the calibration
specimen in or out, and record camera images; measure magnification and image rotation from the grating. Your
solution may use only these calls.

**Part B, operator controls (option A only):** choose a specimen and a stage position, go to high magnification,
record images with the twin's fast model, and run a full simulation (emtwin ray tracing + abTEM multislice), with
the computation time it costs.
"""),
        ("code", SETUP + f"""
from mlm3.column_oracle.twin import open_titan, ColumnControl, backend_of
BACKEND = "edmore"                                  # option A: the TEM twin in EDMORE; option B: "harness"
twin = open_titan("{level}", seed=3, prefer=BACKEND)  # free lens control of the hidden column, level {level}, seed 3
col = ColumnControl(twin)                           # the twin.column calls, wrapped (the same on both options)
print("hidden:", json.dumps(col.hidden_parameters()))
"""),
        ("md", "## Part A: the column, element by element\n\nThe public design: every element and its nominal position. "
               "The hidden column deviates from it."),
        ("code", r"""
hidden = {e["name"]: e["hidden"] for e in col.elements()}
for n, v in sorted(col.nominal().items(), key=lambda kv: kv[1]["z_mm"]):
    print("%-24s %-9s z = %7.1f mm   %s" % (n, v["kind"], v["z_mm"], "HIDDEN" if hidden.get(n) else ""))
"""),
        ("md", "Set a state of the microscope with the free lens controls and record an image for each state:"),
        ("code", TITAN_PART_A[level] + r"""
fig, ax = plt.subplots(1, len(shots), figsize=(4.2 * len(shots), 4.2))
for a, (t, s) in zip(np.atleast_1d(ax), shots):
    im = s["image"].astype(float)                                   # the whole camera (57 mm), binned 8x
    half = im.shape[0] / 2 * s["pixel_size_m"] * 1e3
    a.imshow(np.sign(im) * np.log1p(np.abs(im)), cmap="gray", extent=[-half, half, -half, half])
    a.set_title(t, fontsize=9); a.set_xlabel("camera x (mm)")
plt.tight_layout(); plt.show()
print("state:", json.dumps(col.state()["lens"]))
"""),
        ("md", "A measurement from the images: the grating period gives the magnification (463 nm on the specimen), "
               "its direction the image rotation (modulo 90°)."),
        ("code", GRATING),
        ("md", f"""
## Submission

Estimate every hidden parameter with an uncertainty, say which are identifiable, and score on practice seeds
(`python -m mlm3.column_oracle.score submission.json`). The nominal design as a baseline:
"""),
        ("code", f"""
from mlm3.column_oracle.score import score, prior_sigma
truth = col.truth()                                   # practice seeds only
nom = col.public_nominal                              # the public design
baseline = {{"level": "{level}", "seed": 3, "estimates": {{
    n: {{k: [nom[n].get(k, 1.0 if k == "gain" else 0.0), prior_sigma(k, nom[n])] for k in d}}
    for n, d in truth.items()}}}}
r = score(baseline, truth, nom)
print("nominal design: score %.3f (accuracy %.3f, interval %.3f)" % (r["total"], r["accuracy"], r["interval"]))
"""),
        ("md", """
## Part B: operator controls on the TEM twin (option A)

Free lens control off, the specimen holder in, column valves open: the twin as an operator drives it, with the
same `twin` object. Skipped on option B.
"""),
        ("code", TEM_TWIN_OPERATOR),
        ("md", "Choose the specimen and the stage position, then image at 20 000x and at 1 050 000x with the twin's fast "
               "model (about 1-2.5 s per image):"),
        ("code", TEM_TWIN_SAMPLE),
        ("md", """
**Full simulation.** At high magnification you may want the full physics: emtwin traces rays through the Titan
column with the twin's present optical state (high tension, apertures, defocus, astigmatism, beam tilt), turns them
into a wave, abTEM propagates it through a reference specimen (a MoS2 layer, 8 nm field: the full simulation does not
use the twin's own specimen) and the result is written as a NeXus file. Expect about **60-80 s per image** on a
2-core machine; use it for a few reference images, not inside loops.
"""),
        ("code", TEM_TWIN_FULLSIM),
    ]
    return nb_of(cells)


# ------------------------------------------------------------------------------------------------ SEM
SEM_TWIN = r"""
try:
    sys.path.insert(0, str(Path(EDMORE) / "vendor" / "sem-twin")) if EDMORE else None
    from sem_twin.client import Dispatch                    # EDMORE's drop-in SmartSEM client
    twin = Dispatch("CZ.EMApiCtrl.1", port=8300); twin.InitialiseRemoting()
    print("SEM twin:", twin.Get("AP_MANUALKV", 0), twin.Get("AP_IPROBE", 0))
except Exception as ex:
    twin = None
    print("No SEM twin on port 8300 (start EDMORE, or python -m sem_twin in vendor/sem-twin):", ex)
"""

SEM_TWIN_IMAGE = r"""
# the twin's holder, two rows of stubs: stub -> (stage x, y in m, a magnification that suits it, focus above the stub
# surface in m). The second row (y 45 mm) holds the fully 3-D specimens.
STUBS = {"calibration_grid": (0.045, 0.065, 5000, 0.0), "tin_balls": (0.065, 0.065, 2000, 0.0),
         "gold_on_carbon": (0.085, 0.065, 50000, 0.0), "paper": (0.105, 0.065, 2500, 30e-6),
         "spheres": (0.045, 0.045, 60000, 0.0), "cubes": (0.065, 0.045, 5000, 3e-6),
         "fracture": (0.085, 0.045, 10000, 0.0), "pollen": (0.105, 0.045, 100000, 0.5e-6)}
if twin is not None:
    stub_x, stub_y, twin_mag, above = STUBS[TWIN_SAMPLE]
    if TWIN_AT is not None:
        stub_x, stub_y = TWIN_AT
    twin_mag = TWIN_MAG or twin_mag
    twin_kv = TWIN_KV or 15.0
    if TWIN_SEED is not None:
        twin.TwinSet("specimen_seed", TWIN_SEED)       # another sample of the same kind (twin only)
    Z_TOP = 47.3248e-3                  # calibrated stage Z of the specimen surface at WD 0 (EDMORE calibration)
    z = 41.5e-3                         # stage Z (max 41.92 mm): specimen at about WD 5.8 mm
    twin.Execute("CMD_BEAM_ON"); twin.Set("DP_COLUMN_CHAMBER_VALVE", 1)     # EHT on, gun valve open
    t0 = time.time()
    while twin.Get("DP_RUNUPSTATE", 0)[1] != "Beam On" and time.time() - t0 < 120:   # wait for the run-up
        time.sleep(0.5)
    tilt, rot = globals().get("TWIN_TILT", 0.0), globals().get("TWIN_ROT", 0.0)   # degrees; pivot: centre of the stub surface
    twin.MoveStage(stub_x, stub_y, z, tilt, rot, 0.0)                     # metres, degrees; the stub of the specimen
    time.sleep(0.5); t0 = time.time()
    while twin.Get("DP_STAGE_IS", 0)[1] != "Idle" and time.time() - t0 < 60:
        time.sleep(0.3)
    twin.Set("AP_MANUALKV", twin_kv * 1e3); twin.Set("AP_MAG", float(twin_mag)); twin.Set("DP_IMAGE_STORE", "1024 * 768")
    twin.Set("AP_WD", Z_TOP - z - above)  # focus near the specimen first: autofocus only searches a narrow range
    twin.Execute("CMD_SCANRATE5"); twin.Execute("CMD_AUTO_FOCUS_COARSE" if above else "CMD_AUTO_FOCUS_FINE"); time.sleep(0.3)
    while twin.Get("DP_AUTO_FN_STATUS", 0)[1] != "Idle":
        time.sleep(0.3)
    time.sleep(8)                       # a full frame at the new focus
    twin.Execute("CMD_FREEZE_ALL"); time.sleep(1)
    out = str(Path.cwd() / "sem_twin_grab.tif")
    t0 = time.time(); twin.Grab(0, 0, 1024, 768, 0, out); twin.Execute("CMD_UNFREEZE_ALL")
    from PIL import Image
    im = np.array(Image.open(out))
    print("%s: grabbed in %.1f s, mag %.0f, WD %.3f mm, probe current %.2f nA" % (
        TWIN_SAMPLE, time.time() - t0, twin.Get("AP_MAG", 0)[1], twin.Get("AP_WD", 0)[1] * 1e3, twin.Get("AP_IPROBE", 0)[1] * 1e9))
    plt.figure(figsize=(7, 5.2)); plt.imshow(im, cmap="gray", vmin=0, vmax=255); plt.title("EDMORE SEM twin: %s, tilt %.0f°" % (TWIN_SAMPLE, tilt)); plt.axis("off"); plt.show()
"""


def sem_notebook(task):
    if task == "S1":
        body = [
            ("md", """
# GeminiSEM: an image of a given resolution, sampled and dosed right (example)

**Part A** uses the challenge harness: free lens control (condenser excitation and aperture set probe current and
probe size), focus and stigmation from images, Nyquist sampling and dose, and the score. **Part B** shows the same
operations on the SEM twin in EDMORE through the SmartSEM Remote API.
"""),
            ("code", SETUP + r"""
import os
EDMORE = os.environ.get("EDMORE")   # path of an EDMORE checkout, if sem_twin is not importable otherwise
from mlm3.sem import GeminiSEM, SEMCAL, probe_diameters
from mlm3.sem.score import score_s1, S1_TASKS
sem = GeminiSEM(task="S1", seed=3)
print(S1_TASKS)
"""),
            ("md", """
## Part A: probe current against probe size

The condenser excitation and the aperture trade probe current against probe size. The harness reports the current
(as a Faraday cup would); the probe size here comes from `truth()` (practice only): your tool has to judge it from
images.
"""),
            ("code", r"""
sem.set_eht(15.0)
rows = []
for ap in (1, 2, 0):
    sem.set_aperture(ap)
    c1, c2 = sem.col.branch(sem.eht_kv)                           # operating branch of the condenser
    for c in np.round(np.geomspace(c1, c2, 6), 2):
        sem.set_condenser(c)
        p = sem._probe()                                            # practice: the probe model behind the image
        rows.append((sem.state()["aperture_um"], c, sem.probe_current() * 1e9, probe_diameters(p)["d50_m"] * 1e9))
print("%8s %10s %12s %10s" % ("aperture", "condenser", "current nA", "d50 nm"))
for r in rows:
    print("%6.0f um %10.1f %12.3f %10.2f" % r)
"""),
            ("md", "Choose a setting, then **focus from images**: a through-focus series with a sharpness measure "
                   "(the WD read-back has a hidden offset)."),
            ("code", r"""
sem.set_aperture(0); sem.set_condenser(sem.col.branch(15.0)[1])   # 20 um aperture, strongest condenser of the branch
sem.set_scan(store=1, mag=300_000, scan_rate=8)
def sharpness(im):
    # specimen power at low-mid spatial frequencies over the white shot-noise floor at the highest ones
    im = im.astype(float); g = np.abs(np.fft.fft2((im - im.mean()) / im.mean()))**2
    k = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.fftfreq(im.shape[1])[None, :])
    return g[(k > 0.02) & (k < 0.2)].sum() / g[k > 0.4].sum()
def focus_series(wds):
    sh = []
    for wd in wds:
        sem.set_wd(wd); sh.append(sharpness(sem.acquire()["image"]))
    return wds[int(np.argmax(sh))], sh
wds = np.arange(4.985, 5.0151, 0.003)                      # coarse: 3 um steps at 300 kx
best, sh = focus_series(wds)
plt.figure(figsize=(5, 3)); plt.plot(wds, sh, "o-"); plt.axvline(best, ls="--"); plt.xlabel("WD (mm)"); plt.ylabel("sharpness"); plt.show()
sem.set_scan(store=1, mag=1_000_000, scan_rate=8)          # fine: 0.3 um steps at 1 Mx
best, _ = focus_series(best + np.arange(-0.0015, 0.00151, 0.0003))
sem.set_wd(best)
print("best WD %.4f mm; instrument time so far %.1f s" % (best, sem.clock_s))
"""),
            ("md", "**Stigmate** the same way (a small search over the two stigmators), then set the **sampling** "
                   "(pixel = target / 2.5) and the **dose** (dwell, line averaging) for task S1-a (2 nm at 15 kV):"),
            ("code", r"""
best_s, best_v = (0.0, 0.0), -1
for sx in (-1.0, -0.5, 0.0, 0.5, 1.0):
    for sy in (-1.0, -0.5, 0.0, 0.5, 1.0):
        sem.set_stigmator(sx, sy); v = sharpness(sem.acquire()["image"])
        if v > best_v: best_s, best_v = (sx, sy), v
sem.set_stigmator(*best_s)
target = S1_TASKS["S1-a"]["target_nm"]
w = SEMCAL["store_resolutions"][0][0]
mag = SEMCAL["reference_width_mm"] * 1e-3 / (w * target / 2.5 * 1e-9)       # pixel = target / 2.5
sem.set_scan(store=0, mag=mag, scan_rate=9)
shot = sem.acquire()
print("stigmators", best_s, "| pixel %.2f nm, dwell %.1f us, frame %.2f s, dose %.0f e/nm^2" % (
    shot["pixel_size_nm"], shot["dwell_s"] * 1e6, shot["frame_time_s"], shot["dose_e_per_nm2"]))
print(score_s1(sem, shot, "S1-a"))
plt.figure(figsize=(7, 5.2)); plt.imshow(shot["display"], cmap="gray", vmin=0, vmax=255); plt.title("S1-a candidate (as SmartSEM shows it)"); plt.axis("off"); plt.show()
"""),
            ("md", """
This simple baseline reaches about 5 nm against the 2 nm target. Its 0.3 µm focus grid alone leaves up to 0.15 µm
of defocus, which widens a probe with an 8.7 mrad convergence angle by about 2 α Δz = 2.6 nm, and the stigmator grid
is coarse. A finer focus search (e.g. a parabola fit through the sharpness values), a finer stigmator search, a better
choice of condenser and aperture, and less instrument time are what your tool has to add.

**Computation time** of the harness: about 1-2 s per 1024 × 768 frame of this flat specimen, plus about 0.5 s the
first time a new high tension / condenser combination is ray traced. The *instrument* time that the score counts is
`sem.clock_s` (frame times, stage moves, high-tension changes).

The horizontal tearing in the candidate is drift during its 20 s frame (8 nm/√s random walk, measured on the
instrument). Faster scans with line or frame averaging, or drift correction between frames, avoid it.

## Part B: the SEM twin in EDMORE

The same instrument through the SmartSEM Remote API. The cell goes to the place of the S1-a candidate on the twin's
gold-on-carbon stub, with the same specimen seed, magnification and high tension. It then switches the beam on,
autofocuses and grabs a frame. Skipped when no SEM twin is running.

**Challenge harness and SEM twin.** They share the specimens, the contrast model and the probe-forming column, so the
same place looks the same. The twin's frame is turned by its calibrated scan rotation (about 171°) and moved by its
stage error, a few µm.

- **The harness** is for the scored tasks. It has free lens control, every pixel blurred at its own defocus, a hidden
  truth per seed, an instrument clock and drift during the frame.
- **The twin** stands in for the real microscope. It offers only the SmartSEM API, which it answers as the physical
  instrument does, with a live page and one point-spread function per frame.

See the README.
"""),
            ("code", SEM_TWIN),
            ("code", 'TWIN_SAMPLE = "gold_on_carbon"   # stub: calibration_grid, tin_balls, gold_on_carbon or paper\n'
                     'SAME_AS_HARNESS = True           # the place, seed, magnification and kV of the S1-a candidate\n'
                     'TWIN_SEED = sem.seed if SAME_AS_HARNESS else None\n'
                     'from mlm3.sem.specimen import TWIN_STUBS\n'
                     'TWIN_AT = ((TWIN_STUBS[TWIN_SAMPLE][0] + sem.stage["x_mm"] - sem._specimen_origin[0]) * 1e-3,\n'
                     '           (TWIN_STUBS[TWIN_SAMPLE][1] + sem.stage["y_mm"] - sem._specimen_origin[1]) * 1e-3) if SAME_AS_HARNESS else None\n'
                     'TWIN_MAG, TWIN_KV = (sem.mag, sem.eht_kv) if SAME_AS_HARNESS else (None, None)\n' + SEM_TWIN_IMAGE),
        ]
    else:
        body = [
            ("md", """
# GeminiSEM: in focus everywhere on a 3-D surface (example)

**Part A** uses the challenge harness:

- the 3-D field and its height range;
- depth of field against aperture;
- a focus stack with height from focus;
- the four segments of the annular backscatter detector and their gain calibration;
- the score;
- training data from the microscope.

**Part B** shows the SEM twin in EDMORE.

Choose the **specimen** at the top of each part:

- Part A: `tin_balls` or `paper` (handmade silk paper). These are the SEM twin's own specimens, so the same seed gives
  the same sample in the harness and in the twin.
- Part B: one of the twin's eight stubs (calibration grid, tin balls, gold on carbon, paper; spheres, cubes,
  fracture, pollen).

The paper model gives images like the SEM gallery of The Paper Project (100 % silk handmade paper at 100×, 1000× and
2500×; experimental images at https://paperproject.org/semgallery/semgallery4c.html).

**Collecting the training data on the (virtual) microscope is part of this project.** Every specimen seed gives a
different, reproducible, multiscale sample covering a whole stub, so any amount of data can be acquired. The
digital twin has been shown to respond to API calls as the physical microscope.
"""),
            ("code", SETUP + r"""
import os
EDMORE = os.environ.get("EDMORE")
from mlm3.sem import GeminiSEM, SEMCAL, probe_diameters
from mlm3.sem.score import score_s2, S2_TASKS, s2_truth_heights

SPECIMEN = "paper"                 # "paper" (silk paper, tasks S2-c, S2-d) or "tin_balls" (tasks S2-a, S2-b)
SEED = 3                            # practice seed: another seed gives another sample of the same kind
TASK = {"tin_balls": "S2-a", "paper": "S2-c"}[SPECIMEN]
HEIGHTS_UM = {"tin_balls": (-2.0, 12.0), "paper": (-12.0, 72.0)}[SPECIMEN]      # range the focus stack covers

sem = GeminiSEM(task="S2", seed=SEED, specimen=SPECIMEN)
T = S2_TASKS[TASK]; print(TASK, T)
sem.set_eht(T["eht_kv"]); sem.set_scan(store=T["store"], mag=T["mag"], scan_rate=7)
"""),
            ("md", "## Part A: the field, and what one focus setting gives"),
            ("code", r"""
t0 = time.time(); shot = sem.acquire(); dt = time.time() - t0
L = sem.truth()["last"]                                           # practice only
print("frame computed in %.1f s; heights %.2f ... %.2f um" % (dt, L["height_um"].min(), L["height_um"].max()))
p = sem._probe()
d = [probe_diameters(p, x)["d50_m"] * 1e9 for x in np.percentile(L["defocus_m"], [0, 50, 100])]
print("probe d50 at the lowest / median / highest point: %.0f / %.0f / %.0f nm (target %.0f nm)" % (*d, T["target_nm"]))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].imshow(shot["display"], cmap="gray", vmin=0, vmax=255); ax[0].set_title("InLens, one focus"); ax[0].axis("off")
im = ax[1].imshow(L["height_um"]); ax[1].set_title("height (truth, um)"); ax[1].axis("off"); plt.colorbar(im, ax=ax[1])
plt.show()
"""),
            ("md", "**Depth of field against aperture**: the range of defocus within the target resolution, and the "
                   "current you pay for it. It is searched over ±1 mm of defocus (bisection on the probe diameter), "
                   "far more than the relief of the specimen, so the apertures really differ."),
            ("code", r"""
def dof_um(p, target_nm, zmax=1e-3):
    # defocus range (um) in which the probe d50 stays within the target: both sides, by bisection
    total = 0.0
    for sgn in (1, -1):
        lo, hi = 0.0, zmax
        if probe_diameters(p, sgn * hi)["d50_m"] * 1e9 <= target_nm:
            total += hi; continue
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if probe_diameters(p, sgn * mid)["d50_m"] * 1e9 <= target_nm else (lo, mid)
        total += lo
    return total * 1e6
print("%8s %12s %10s %14s" % ("aperture", "current nA", "d50 nm", "DOF (um)"))
DOF = {}
for ap in (0, 2, 1):
    sem.set_aperture(ap); p = sem._probe()
    DOF[ap] = dof_um(p, T["target_nm"])
    print("%6.0f um %12.2f %10.1f %14.1f" % (sem.state()["aperture_um"], sem.probe_current() * 1e9,
                                             probe_diameters(p)["d50_m"] * 1e9, DOF[ap]))
print("relief of this field: %.1f um" % (L["height_um"].max() - L["height_um"].min()))
sem.set_aperture(0)
"""),
            ("md", "**Focus stack**: frames at several WDs over the height range of the specimen, spaced by half the "
                   "depth of field; per pixel, the frame with the highest local sharpness gives the image value and "
                   "the WD, i.e. the height (WD of the stage plane minus WD of best focus). The fine surface "
                   "structure (striations, grains, roughness) is what the sharpness measure sees."),
            ("code", r"""
from scipy.ndimage import uniform_filter, laplace
wd_stage = sem.stage_wd_mm()
step_um = max(1.0, DOF[0] / 2)                                     # 20 um aperture
heights = np.arange(HEIGHTS_UM[1], HEIGHTS_UM[0] - 1e-9, -step_um)
wds = wd_stage - heights * 1e-3
stack = []
t0 = time.time()
disp = []
for wd in wds:
    sem.set_wd(wd); f = sem.acquire(); stack.append(f["image"].astype(float)); disp.append(f["display"])
stack = np.array(stack); disp = np.array(disp)
from scipy.ndimage import median_filter
# local sharpness: Laplacian energy of the (slightly smoothed) frame over a window, relative to its shot-noise level
sharp = np.array([uniform_filter(laplace(uniform_filter(s, 2))**2, 25) / (uniform_filter(s, 25) + 1) for s in stack])
k = median_filter(np.argmax(sharp, axis=0), 15)                    # the sharpest frame per pixel, smoothed
fused = np.take_along_axis(disp, k[None], 0)[0]
wd_px = wds[k]                                                     # WD (as reported) of every pixel
height = (wd_stage - wd_px) * 1e3                                  # um
print("%d frames (%.1f um apart), %.0f s of computing, instrument time %.1f s" % (len(wds), step_um, time.time() - t0, sem.clock_s))
print(score_s2(sem, height, wd_px, TASK))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].imshow(fused, cmap="gray", vmin=0, vmax=255); ax[0].set_title("all-in-focus (fused)"); ax[0].axis("off")
im = ax[1].imshow(height); ax[1].set_title("height from focus (um)"); ax[1].axis("off"); plt.colorbar(im, ax=ax[1]); plt.show()
"""),
            ("md", "**The annular 4-segment backscatter detector.** Each segment sees the surface from one azimuth; "
                   "their gains and offsets differ and are hidden. On a flat region all four should read the same: "
                   "the ratios calibrate the gains."),
            ("code", r"""
sem.set_detector("aBSD"); sem.set_wd(wd_stage - np.median(height) * 1e-3)
seg = sem.acquire()["image"]
flat = (sem.truth()["last"]["material"] == 0)                       # practice: substrate pixels; your tool must find flat regions itself
means = np.array([seg[s][flat].mean() for s in "ABCD"])
gain_est = means / means.mean()
print("segment means on the substrate:", np.round(means, 1), "-> relative gains", np.round(gain_est, 3))
print("hidden gains (truth):", np.round(np.array(sem.truth()["bsd_gain"]) / np.mean(sem.truth()["bsd_gain"]), 3))
cal = {s: seg[s] / g for s, g in zip("ABCD", gain_est)}
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(sum(cal.values()), cmap="gray"); ax[0].set_title("A+B+C+D (material)")
ax[1].imshow(cal["A"] + cal["D"] - cal["B"] - cal["C"], cmap="gray"); ax[1].set_title("x slope: A+D-B-C")
ax[2].imshow(cal["A"] + cal["B"] - cal["C"] - cal["D"], cmap="gray"); ax[2].set_title("y slope: A+B-C-D")
for a in ax: a.axis("off")
plt.show()
sem.set_detector("InLens")
"""),
            ("md", """
The slope images integrate to a height map (shape-from-shading). Combined with the focus heights, they can beat
either alone.

**Computation time** of the harness: 5-15 s per frame of the 3-D field (one convolution per depth-of-field slice).
The score counts the instrument time, `sem.clock_s`.

## Training data from the (virtual) microscope

Collecting the training data is part of the project. `mlm3.sem.dataset.fields` walks over the chosen sample at
random positions (anywhere on the 12.7 mm stub), magnifications and focus settings. It returns each frame with its
height and defocus per pixel, reproducibly for a given seed; truth is given for practice seeds only. The same can be
done on the SEM twin in EDMORE through the SmartSEM API (Part B).
"""),
            ("code", r"""
from mlm3.sem.dataset import fields
data = list(fields(4, specimen=SPECIMEN, seed=SEED, mags=(500, 20000), store=1))
fig, ax = plt.subplots(2, 4, figsize=(18, 7))
for k, f in enumerate(data):
    m = f["meta"]
    ax[0, k].imshow(f["display"], cmap="gray", vmin=0, vmax=255); ax[0, k].set_title("mag %.0f, |defocus| %.0f um" % (m["mag"], np.abs(f["defocus_m"]).mean() * 1e6)); ax[0, k].axis("off")
    im = ax[1, k].imshow(f["defocus_m"] * 1e6, cmap="coolwarm"); ax[1, k].set_title("defocus (um), truth"); ax[1, k].axis("off"); plt.colorbar(im, ax=ax[1, k])
plt.tight_layout(); plt.show()
"""),
            ("md", """
## Part B: the SEM twin in EDMORE

The same through the SmartSEM Remote API. Choose a stub of the twin's holder and, optionally, a specimen seed. With
`SAME_AS_HARNESS = True` the twin goes to the very place of Part A, with the same specimen seed, so the two images
show the same sample. The twin's image is turned by its calibrated scan rotation (about 171°) and moved by its stage
error, a few µm.

**Challenge harness and SEM twin.** They share the specimens, the contrast model and the probe-forming column, so the
same place looks the same. They differ in purpose:

- **The harness** is for the scored tasks. It has free lens control, every pixel blurred at its own defocus, a hidden
  truth per seed and an instrument clock.
- **The twin** stands in for the real microscope. It offers only the SmartSEM API, which it answers as the physical
  instrument does, with a live page and one point-spread function per frame.

See the README.
"""),
            ("code", SEM_TWIN),
            ("code", 'TWIN_SAMPLE = SPECIMEN if SPECIMEN in ("tin_balls", "paper") else "paper"   # or calibration_grid, gold_on_carbon\n'
                     'SAME_AS_HARNESS = True           # the place and seed of Part A\n'
                     'TWIN_SEED = SEED if SAME_AS_HARNESS else None\n'
                     'from mlm3.sem.specimen import TWIN_STUBS\n'
                     'TWIN_AT = ((TWIN_STUBS[TWIN_SAMPLE][0] + sem.stage["x_mm"] - sem._specimen_origin[0]) * 1e-3,\n'
                     '           (TWIN_STUBS[TWIN_SAMPLE][1] + sem.stage["y_mm"] - sem._specimen_origin[1]) * 1e-3) if SAME_AS_HARNESS else None\n'
                     'TWIN_MAG, TWIN_KV = (T["mag"], T["eht_kv"]) if SAME_AS_HARNESS else (None, None)\n' + SEM_TWIN_IMAGE),
        ]
    return nb_of(body)


def sem3d_notebook():
    """Task S3: a 3-D model of a fully 3-D specimen from tilt series (sem_3d_surface/example_3d_model.ipynb)."""
    body = [
        ("md", """
# GeminiSEM: a 3-D model from tilt series (task S3, example)

**Part A** uses the challenge harness on one of the four fully 3-D specimens (spheres, cubes, a fracture surface,
pollen-like particles): stage tilt and rotation about the centre of the stub surface, re-centring and re-focusing,
the surface sensitivity of the high tension, the four aBSD segments, a 3-D model as a mesh, and the score.
**Part B** shows the same specimen, tilted, on the SEM twin in EDMORE through the SmartSEM Remote API.

The model is a PLY, OBJ or STL file in µm that opens in any standard 3-D viewer (MeshLab, Blender, ParaView, the
Windows 3D Viewer, macOS Preview). See the README for the coordinates and the score.
"""),
        ("code", SETUP + r"""
import os
EDMORE = os.environ.get("EDMORE")
from mlm3.sem import GeminiSEM
from mlm3.sem.score import score_s3, S3_TASKS, heightmap_mesh

TASK = "S3-d"          # S3-a spheres, S3-b cubes, S3-c fracture, S3-d pollen
SEED = 3               # practice seed: another seed gives another sample of the same kind
sem = GeminiSEM(task=TASK, seed=SEED)
T = S3_TASKS[TASK]
print(TASK, T, "| region of interest at", np.round(sem.roi_um, 1), "um from the stub centre")

FIELD_UM = 1.3 * T["roi_um"]                       # a little more than the region
sem.set_eht(5.0); sem.set_scan(store=1, mag=1003.4e3 / FIELD_UM, scan_rate=5)    # 512 x 384 frames
START = dict(sem.stage)
PIVOT = (START["x_mm"] - sem.roi_um[0] * 1e-3, START["y_mm"] - sem.roi_um[1] * 1e-3)   # centre of the stub surface
PX_UM = sem.scan_info()["pixel_size_nm"] * 1e-3
print("field %.2f um, pixel %.1f nm, tau %.0f nm" % (FIELD_UM, PX_UM * 1e3, T["tau_nm"]))
"""),
        ("md", """
## Part A: tilt about the centre of the stub surface

Tilt and rotation pivot about the centre of the stub surface, 0.2-1 mm away from the region. After a tilt the region
has moved sideways and up or down: `goto` puts it back under the beam and focuses on it. For a point (x, y) from the
pivot at height z, rotation R and tilt T, the rotation turns (x, y) into (u, v); the beam then sees the point at stage
(x0 + u, y0 + v cos T − z sin T), and the point rises by v sin T + z cos T towards the gun.
"""),
        ("code", r"""
def goto(tilt, rot=0.0, z_um=0.0):
    # put the region's centre (height z_um) under the beam at this tilt and rotation, and focus on it
    a, t = math.radians(rot), math.radians(tilt)
    x, y = sem.roi_um
    u, v = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    sem.move_stage(x_mm=PIVOT[0] + u * 1e-3, y_mm=PIVOT[1] + (v * math.cos(t) - z_um * math.sin(t)) * 1e-3,
                   t_deg=tilt, r_deg=rot)
    rise_um = v * math.sin(t) + z_um * math.cos(t)
    sem.set_wd(sem.stage_wd_mm() - rise_um * 1e-3 + globals().get("FOCUS_CORR_MM", 0.0))
    return rise_um

def sharpness(im):
    from scipy.ndimage import laplace, uniform_filter
    s = uniform_filter(im.astype(float), 2)
    return float(np.mean(laplace(s) ** 2) / (s.mean() + 1))

# The WD that SmartSEM reports has a small hidden offset: find focus from images once, at 0° tilt, and keep the
# correction for every later set_wd (it does not depend on tilt or high tension)
FOCUS_CORR_MM = 0.0
goto(0)
wd0 = sem.get_wd(); d_um = np.linspace(-8, 8, 9)
sh = []
for d in d_um:
    sem.set_wd(wd0 + d * 1e-3); sh.append(sharpness(sem.acquire()["image"]))
k = int(np.clip(np.argmax(sh), 1, len(sh) - 2))
a, b, c = sh[k - 1], sh[k], sh[k + 1]
best = d_um[k] + 0.5 * (a - c) / (a - 2 * b + c) * (d_um[1] - d_um[0])          # parabola through the peak
FOCUS_CORR_MM = best * 1e-3
print("focus correction %.2f um (truth, practice: %.2f um)" % (best, -sem.truth()["focus_offset_mm"] * 1e3))

def view_to_roi(h_um, stage, tilt, rot):
    # specimen points (um, region frame) of every pixel of a frame, from its height towards the gun (h_um, per
    # pixel, relative to the pivot): undo the tilt and rotation about the pivot
    H, W = h_um.shape
    a_ = (np.arange(W) - W / 2 + 0.5) * PX_UM + (stage["x_mm"] - PIVOT[0]) * 1e3
    b_ = -(np.arange(H) - H / 2 + 0.5) * PX_UM + (stage["y_mm"] - PIVOT[1]) * 1e3
    A, B = np.meshgrid(a_, b_)
    t, r = math.radians(tilt), math.radians(rot)
    y1 = B * math.cos(t) + h_um * math.sin(t)          # undo the tilt (about the stage x axis)
    z1 = -B * math.sin(t) + h_um * math.cos(t)
    x2 = A * math.cos(r) + y1 * math.sin(r)            # undo the rotation (about the stub normal)
    y2 = -A * math.sin(r) + y1 * math.cos(r)
    return np.stack([x2 - sem.roi_um[0], y2 - sem.roi_um[1], z1], -1)

views = {}
t0 = time.time()
for tilt in (0, 30, 60):
    rise = goto(tilt)
    shot = sem.acquire(); L = sem.truth()["last"]                       # truth: practice seeds only
    views[tilt] = dict(display=shot["display"], h=L["height_um"], world=L["world_um"], stage=dict(sem.stage))
    print("tilt %2d: region rose %8.1f um, WD %.3f mm" % (tilt, rise, sem.get_wd()))
print("%.0f s of computing, instrument time %.0f s" % (time.time() - t0, sem.clock_s))
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for k, tilt in enumerate(views):
    ax[0, k].imshow(views[tilt]["display"], cmap="gray", vmin=0, vmax=255); ax[0, k].set_title("InLens, tilt %d°" % tilt)
    im = ax[1, k].imshow(views[tilt]["world"][..., 2]); ax[1, k].set_title("height above the stub (truth, um)")
    plt.colorbar(im, ax=ax[1, k])
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()
# the geometry: the specimen points from the heights agree with the truth
P = view_to_roi(views[30]["h"], views[30]["stage"], 30, 0)
W_ = views[30]["world"] - np.array([*sem.roi_um, 0.0])
print("view_to_roi against truth at 30°: median error %.1f nm" % (np.median(np.linalg.norm(P - W_, axis=-1)) * 1e3))
"""),
        ("md", """
**Surface sensitivity of the high tension.** The information depth of backscattered electrons grows with the high
tension (0.15 × the Kanaya-Okayama range per layer). At 1 kV the aBSD sum shows the surface and its coating; at 20 kV
it also shows what lies beneath: gold cores in the silica spheres (`S3-a`), ZrO2 inclusions in the alumina grains
(`S3-c`), the polystyrene core under the small silica spheres (`S3-d`). The low-kV probe is larger.
"""),
        ("code", r"""
goto(0); wd = sem.get_wd()
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for k, kv in enumerate((1.0, 20.0)):
    sem.set_eht(kv); sem.set_wd(wd)                     # the objective excitation for this WD depends on the high tension
    sem.set_detector("InLens"); ax[2 * k].imshow(sem.acquire()["display"], cmap="gray", vmin=0, vmax=255)
    ax[2 * k].set_title("InLens, %.0f kV" % kv)
    sem.set_detector("aBSD"); seg = sem.acquire()["image"]
    ax[2 * k + 1].imshow(sum(seg[s].astype(float) for s in "ABCD"), cmap="gray"); ax[2 * k + 1].set_title("aBSD sum, %.0f kV" % kv)
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()
sem.set_eht(5.0); sem.set_wd(wd); sem.set_detector("InLens")
"""),
        ("md", """
## A baseline: shape from shading with the four aBSD segments

Each segment sees the surface from one azimuth (A 45°, B 135°, C 225°, D 315°), so (A + D − B − C) and (A + B − C − D)
over the sum follow the surface slopes along x and y. The segments' gains are hidden: here they are equalised on
flat ground and the slope scale is fitted to the truth (practice). On the real instrument one calibrates both by
imaging a flat region at known stage tilts. The slopes are integrated to a height map (Frankot-Chellappa).
"""),
        ("code", r"""
goto(0)
sem.set_detector("aBSD"); seg = {s: v.astype(float) for s, v in sem.acquire()["image"].items()}
L = sem.truth()["last"]; nrm = L["normal"]
flat = nrm[..., 2] > 0.995                                          # practice: flat ground; find it yourself
g = np.array([seg[s][flat].mean() for s in "ABCD"]); g /= g.mean()
c = {s: seg[s] / gi for s, gi in zip("ABCD", g)}
from scipy.ndimage import gaussian_filter
tot = gaussian_filter(sum(c.values()), 1) + 1e-6
sx = gaussian_filter(c["A"] + c["D"] - c["B"] - c["C"], 1) / tot
sy = gaussian_filter(c["A"] + c["B"] - c["C"] - c["D"], 1) / tot
nz = np.clip(nrm[..., 2], 0.2, 1)
kx = np.sum(sx * -nrm[..., 0] / nz) / np.sum(sx * sx)              # slope scale, fitted on the truth (practice)
ky = np.sum(sy * -nrm[..., 1] / nz) / np.sum(sy * sy)
p, q = kx * sx, -ky * sy                                            # dz/dcolumn, dz/drow (rows run towards -y)

def frankot_chellappa(p, q):
    H, W = p.shape
    WX, WY = np.meshgrid(np.fft.fftfreq(W) * 2 * np.pi, np.fft.fftfreq(H) * 2 * np.pi)
    d = WX ** 2 + WY ** 2; d[0, 0] = 1
    Z = (-1j * WX * np.fft.fft2(p) - 1j * WY * np.fft.fft2(q)) / d; Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z))

h_sfs = frankot_chellappa(p, q) * PX_UM
h_sfs -= np.percentile(h_sfs, 5)
sem.set_detector("InLens")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(sx, cmap="gray"); ax[0].set_title("x slope: (A+D-B-C)/sum")
im = ax[1].imshow(h_sfs); ax[1].set_title("height from shading (um)"); plt.colorbar(im, ax=ax[1])
im = ax[2].imshow(views[0]["h"]); ax[2].set_title("height, truth (um)"); plt.colorbar(im, ax=ax[2])
for a in ax: a.axis("off")
plt.show()
"""),
        ("md", """
## The 3-D model: a mesh, a viewer, the score

`heightmap_mesh` writes a height map as a triangle mesh (PLY, µm, centred on the field). Open `model_sfs.ply` in
MeshLab, Blender or any 3-D viewer. For comparison, the true height map of the top view and the true surface points of
the three tilted views (practice only) show what a top view can reach and what the tilt series adds.
"""),
        ("code", r"""
heightmap_mesh(h_sfs, PX_UM, "model_sfs.ply")
print("shape from shading:   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in score_s3(sem, "model_sfs.ply", TASK).items() if k in ("f_score", "precision", "recall", "score")})
heightmap_mesh(views[0]["h"], PX_UM, "model_top_truth.ply")
print("true top-view heights:", {k: round(v, 3) for k, v in score_s3(sem, "model_top_truth.ply", TASK).items() if k in ("f_score", "precision", "recall")})
from sem_twin import scene3d
pts = np.concatenate([view_to_roi(v["h"], v["stage"], tilt, 0).reshape(-1, 3) for tilt, v in views.items()])
scene3d.save_ply("model_views_truth.ply", pts)                         # a point cloud also scores
print("true points, 3 tilts: ", {k: round(v, 3) for k, v in score_s3(sem, "model_views_truth.ply", TASK).items() if k in ("f_score", "precision", "recall")})

V, F = scene3d.load_mesh("model_sfs.ply")
fig = plt.figure(figsize=(12, 5))
for k, (name, h) in enumerate((("shape from shading", h_sfs), ("truth", views[0]["h"]))):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    s = max(1, h.shape[1] // 128)
    hh = h[::s, ::s]; X, Y = np.meshgrid(np.arange(hh.shape[1]) * s * PX_UM, -np.arange(hh.shape[0]) * s * PX_UM)
    ax.plot_surface(X, Y, hh, cmap="viridis", linewidth=0); ax.set_title(name); ax.set_box_aspect((1, 0.75, 0.4))
plt.show()
"""),
        ("md", """
The tilt series is where the rest of the score lies: the sides of the particles, the faces of the cubes and grains,
what hides under overhangs. Ways to get there: stereo between views (the views above share the region, with known
tilt), depth from focus on each tilted view (S2), shading per view, and learned models trained on data from the
microscope, where `truth()["last"]["world_um"]` gives the specimen point seen by every pixel (practice seeds).

## Part B: the SEM twin in EDMORE

The fully 3-D specimens sit on the second row of the twin's holder (y = 45 mm). The cell below goes to the stub of
Part A's specimen, at `TWIN_TILT`, and grabs an image through the SmartSEM API.
"""),
        ("code", SEM_TWIN),
        ("code", 'TWIN_SAMPLE = T["specimen"]        # spheres, cubes, fracture, pollen (or calibration_grid, tin_balls, gold_on_carbon, paper)\n'
                 'TWIN_TILT, TWIN_ROT = 30.0, 0.0     # degrees; the stage pivots about the centre of the stub surface\n'
                 'TWIN_SEED, TWIN_AT, TWIN_MAG, TWIN_KV = SEED, None, None, 5.0\n' + SEM_TWIN_IMAGE),
    ]
    return nb_of(body)


def sem_nb(task):
    """The SEM notebooks: option A (EDMORE's SEM twin, default) and option B (the harness) with the same calls."""
    from sem_notebooks import s1_cells, s2_cells, s3_cells
    return nb_of({"S1": s1_cells, "S2": s2_cells, "S3": s3_cells}[task]())


if __name__ == "__main__":
    for lev in ("L1", "L2", "L3"):
        nbf.write(titan_notebook(lev), ROOT / f"titan_column_{lev}" / "example.ipynb")
    nbf.write(sem_nb("S1"), ROOT / "sem_resolution_dose" / "example.ipynb")
    nbf.write(sem_nb("S2"), ROOT / "sem_3d_surface" / "example.ipynb")
    nbf.write(sem_nb("S3"), ROOT / "sem_3d_surface" / "example_3d_model.ipynb")
    print("written")
