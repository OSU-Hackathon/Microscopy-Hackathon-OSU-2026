"""SEM example notebooks (S1, S2, S3): option A = EDMORE's SEM twin (default), option B = the challenge harness.
Both are driven with the same SmartSEM Remote API calls on an object called ``twin``. Imported by make_notebooks.py."""

SEM_SETUP = r"""
import sys, json, time, math, os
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
from mlm3.sem import open_session, grab, last_truth, move_stage, wait_idle, set_kv, image_angle_deg
"""

OPTIONS_MD = """
**Option A (default): the SEM twin in EDMORE.** Start it first: EDMORE app → SEM card → Open twin, or
`python -m sem_twin` in EDMORE's `vendor/sem-twin`. Its page (http://127.0.0.1:8310) shows what the script does.
**Option B (backup): the challenge harness**, in-process, no server. Set `BACKEND = "harness"`, or leave
`"edmore"`: without a running twin the session falls back to the harness by itself.

Both answer the **same SmartSEM Remote API calls** (`twin.Get`, `twin.Set`, `twin.Execute`, `twin.MoveStage`,
`twin.Grab`), the calls a script makes on the real GeminiSEM 500, so every cell below runs unchanged on either. The
calls whose names start with `Twin` (truth, probe model) exist only on the twin and the harness, for practice.
"""


def s1_cells():
    return [
        ("md", """
# GeminiSEM: an image of a given resolution, sampled and dosed right (example)
""" + OPTIONS_MD + """
The steps: probe current against probe size (aperture and condenser), focus and stigmation from images, sampling and
dose, and the score of task S1-a.
"""),
        ("code", SEM_SETUP + r"""
from mlm3.sem.score import score_s1, S1_TASKS
BACKEND = "edmore"                 # option A: the SEM twin in EDMORE; option B: "harness"
TASK, SEED = "S1-a", 3             # practice seeds < 1000
s = open_session(TASK, SEED, prefer=BACKEND)
twin = s.twin                      # the SmartSEM object: the same calls on both options
print(TASK, S1_TASKS[TASK], "| stage", np.round(twin.GetStagePosition()[1:3], 4), "m | WD %.4f mm" % (twin.Get("AP_WD", 0)[1] * 1e3))
"""),
        ("md", """
## Probe current against probe size

The condenser and the aperture trade probe current against probe size. `TwinColumn` evaluates the probe-forming
column for any setting without changing the microscope (twin and harness only; on the real GeminiSEM the current
is read with `AP_IPROBE`, the probe size judged from images).
"""),
        ("code", r"""
print("%8s %12s %12s %10s" % ("aperture", "condenser", "current nA", "d50 nm"))
for ap in (1, 2, 0):
    lo, hi = twin.TwinColumn({"aperture": ap})["current_range_A"]
    for I in np.geomspace(max(lo, 5e-12), hi, 5):
        c = twin.TwinColumn({"aperture": ap, "current_A": float(I)})
        print("%6.0f um %12.2f %12.4f %10.2f" % (c["aperture_um"], c["condenser"], c["current_A"] * 1e9, c["d50_nm"]))
"""),
        ("md", "Choose a setting, then **focus from images**: a through-focus series with a sharpness measure "
               "(the WD you set is not exactly where the probe is focused on the specimen)."),
        ("code", r"""
twin.Set("DP_APERTURE", 0)                                   # 20 um aperture
twin.Set("AP_IPROBE", 50e-12)                                # 50 pA: the condenser follows
twin.Set("DP_IMAGE_STORE", "512 * 384"); twin.Set("AP_MAG", 300000.0); twin.Execute("CMD_SCANRATE6")
def sharpness(im):
    # specimen power at low-mid spatial frequencies over the white shot-noise floor at the highest ones
    im = im.astype(float); g = np.abs(np.fft.fft2((im - im.mean()) / max(im.mean(), 1)))**2
    k = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.fftfreq(im.shape[1])[None, :])
    return g[(k > 0.02) & (k < 0.2)].sum() / g[k > 0.4].sum()
def focus_series(wds):
    sh = []
    for wd in wds:
        twin.Set("AP_WD", wd); sh.append(sharpness(grab(twin)))
    k = int(np.clip(np.argmax(sh), 1, len(sh) - 2))
    a, b, c = sh[k - 1], sh[k], sh[k + 1]
    best = wds[k] + 0.5 * (a - c) / (a - 2 * b + c) * (wds[1] - wds[0])     # parabola through the peak
    return best, sh
wd0 = twin.Get("AP_WD", 0)[1]
wds = wd0 + np.arange(-12e-6, 12.1e-6, 3e-6)                 # coarse: 3 um steps at 300 kx
best, sh = focus_series(wds)
plt.figure(figsize=(5, 3)); plt.plot(wds * 1e3, sh, "o-"); plt.axvline(best * 1e3, ls="--"); plt.xlabel("WD (mm)"); plt.ylabel("sharpness"); plt.show()
twin.Set("AP_MAG", 1000000.0)                                # fine: 0.3 um steps at 1 Mx
best, _ = focus_series(best + np.arange(-1.5e-6, 1.51e-6, 0.3e-6))
twin.Set("AP_WD", best)
print("best WD %.5f mm; instrument time so far %.1f s" % (best * 1e3, s.clock_s))
"""),
        ("md", "**Stigmate** the same way (a small search over the two stigmators), then set the **sampling** "
               "(pixel = target / 2.5) and the **dose** (scan rate) for task S1-a (2 nm at 15 kV):"),
        ("code", r"""
best_s, best_v = (0.0, 0.0), -1
x0, y0 = twin.Get("AP_STIG_X", 0)[1], twin.Get("AP_STIG_Y", 0)[1]
for dx in (-2.0, -1.0, 0.0, 1.0, 2.0):
    for dy in (-2.0, -1.0, 0.0, 1.0, 2.0):
        twin.Set("AP_STIG_X", x0 + dx); twin.Set("AP_STIG_Y", y0 + dy); v = sharpness(grab(twin))
        if v > best_v: best_s, best_v = (x0 + dx, y0 + dy), v
twin.Set("AP_STIG_X", best_s[0]); twin.Set("AP_STIG_Y", best_s[1])
target = S1_TASKS[TASK]["target_nm"]
twin.Set("DP_IMAGE_STORE", "1024 * 768")
twin.Set("AP_MAG", 1003.4e-3 / (1024 * target / 2.5 * 1e-9))   # field = 1003.4 mm / mag: pixel = target / 2.5
twin.Execute("CMD_SCANRATE9")
img = grab(twin, "s1_candidate.tif")
print("stigmators %.1f %.1f %% | pixel %.2f nm, dwell %.1f us, frame %.1f s" % (*best_s, twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e9,
      twin.Get("AP_PIXEL_DWELL", 0)[1] * 1e6, twin.Get("AP_FRAME_TIME", 0)[1] / 1e3))
print(score_s1(s))
plt.figure(figsize=(7, 5.2)); plt.imshow(img, cmap="gray", vmin=0, vmax=255); plt.title("S1-a candidate (%s)" % s.backend); plt.axis("off"); plt.show()
"""),
        ("md", """
This simple baseline focuses on a 0.3 µm grid with a parabola through the sharpness peak and searches the stigmators
on a 1 % grid; it does not yet reach the 2 nm target on every seed. A finer focus and stigmator search, a better
choice of current and aperture, and less instrument time are what your tool has to add. `score_s1(s)` scores the
last grabbed frame; the instrument time `s.clock_s` counts from the start of the session (on the twin: wall time,
including the twin's computing; on the harness: its instrument clock).

**Option A against option B.** They share the specimens, the contrast model and the probe-forming column, and the
calibrated scan geometry (the image is turned by about 171° against the stage axes, `image_angle_deg(twin)`). They
differ where the twin goes further: its page, the auto functions (`CMD_AUTO_FOCUS_FINE`), more detectors (ESB, AsB,
STEM) and, with `open_session(..., stage_errors=True)`, the calibrated stage errors and drift of the real GeminiSEM.
"""),
    ]


def s2_cells():
    return [
        ("md", """
# GeminiSEM: in focus everywhere on a 3-D surface (task S2, example)
""" + OPTIONS_MD + """
The steps: the field and its height range, depth of field against aperture, a focus stack with height from focus,
the score, the four segments of the annular backscatter detector, and training data from the microscope.

The specimens are the twin's `tin_balls` (tasks S2-a, S2-b) and its handmade silk `paper` (S2-c, S2-d), which
gives images like the SEM gallery of The Paper Project (https://paperproject.org/semgallery/semgallery4c.html).
**Collecting the training data on the (virtual) microscope is part of this project.**
"""),
        ("code", SEM_SETUP + r"""
from mlm3.sem.score import score_s2, S2_TASKS
BACKEND = "edmore"                 # option A: the SEM twin in EDMORE; option B: "harness"
TASK, SEED = "S2-c", 3             # S2-a / S2-b: tin balls; S2-c / S2-d: silk paper
HEIGHTS_UM = {"tin_balls": (-2.0, 12.0), "paper": (-12.0, 72.0)}[S2_TASKS[TASK]["specimen"]]   # range the stack covers
s = open_session(TASK, SEED, prefer=BACKEND)
twin = s.twin
T = S2_TASKS[TASK]; print(TASK, T)
store = ["1024 * 768", "512 * 384", "2048 * 1536"][T["store"]]
twin.Set("DP_IMAGE_STORE", store); twin.Set("AP_MAG", T["mag"]); twin.Execute("CMD_SCANRATE5")
WD0 = twin.Get("AP_WD", 0)[1]                  # near the stub surface (height 0)
"""),
        ("md", "## The field, and what one focus setting gives"),
        ("code", r"""
t0 = time.time(); img = grab(twin); dt = time.time() - t0
L = last_truth(twin)                                              # practice only
h_um = -(L["wd_true_m"] - WD0) * 1e6
d = np.array(twin.TwinProbe(list(np.percentile(WD0 - L["wd_true_m"], [0, 50, 100])))["d50_m"]) * 1e9
print("frame in %.1f s; heights %.1f ... %.1f um; probe d50 at the lowest / median / highest point: %.0f / %.0f / %.0f nm (target %.0f nm)"
      % (dt, h_um.min(), h_um.max(), *d, T["target_nm"]))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].imshow(img, cmap="gray", vmin=0, vmax=255); ax[0].set_title("InLens, one focus (%s)" % s.backend); ax[0].axis("off")
im = ax[1].imshow(h_um); ax[1].set_title("height (truth, um)"); ax[1].axis("off"); plt.colorbar(im, ax=ax[1])
plt.show()
"""),
        ("md", "**Depth of field against aperture**: the range of defocus within the target resolution, and the "
               "current you pay for it (bisection over ±1 mm of defocus with the column model, `TwinColumn`)."
               " For comparison only: S2 is scored at full resolution, with an aperture of 20 µm or larger, so the depth of field of the 20 µm aperture is what a focus stack has to cover."),
        ("code", r"""
def dof_um(ap, target_nm, zmax=1e-3):
    total = 0.0
    for sgn in (1, -1):
        lo, hi = 0.0, zmax
        d = lambda z: twin.TwinColumn({"aperture": ap, "defocus_nm": sgn * z * 1e9})["d50_nm"]
        if d(hi) <= target_nm:
            total += hi; continue
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if d(mid) <= target_nm else (lo, mid)
        total += lo
    return total * 1e6
print("%8s %12s %10s %14s" % ("aperture", "current nA", "d50 nm", "DOF (um)"))
DOF = {}
for ap in (0, 2, 1):
    c = twin.TwinColumn({"aperture": ap})
    DOF[ap] = dof_um(ap, T["target_nm"])
    print("%6.0f um %12.3f %10.1f %14.1f" % (c["aperture_um"], c["current_A"] * 1e9, c["d50_nm"], DOF[ap]))
print("relief of this field: %.1f um" % (h_um.max() - h_um.min()))
twin.Set("DP_APERTURE", 0)
"""),
        ("md", "**Focus stack**: frames at several WDs over the height range, spaced by half the depth of field; per "
               "pixel, the frame with the highest local sharpness gives the image value and the WD, i.e. the height "
               "(WD of the stub surface minus WD of best focus)."),
        ("code", r"""
from scipy.ndimage import uniform_filter, laplace, median_filter
step_um = max(1.0, DOF[0] / 2)
heights = np.arange(HEIGHTS_UM[1], HEIGHTS_UM[0] - 1e-9, -step_um)
wds = WD0 - heights * 1e-6
stack = []
t0 = time.time()
for wd in wds:
    twin.Set("AP_WD", wd); stack.append(grab(twin).astype(float))
stack = np.array(stack)
sharp = np.array([uniform_filter(laplace(uniform_filter(f, 2))**2, 25) / (uniform_filter(f, 25) + 1) for f in stack])
k = median_filter(np.argmax(sharp, axis=0), 15)                    # the sharpest frame per pixel, smoothed
fused = np.take_along_axis(stack, k[None], 0)[0]
wd_px = wds[k]                                                     # WD (as reported, m) of every pixel
height = (WD0 - wd_px) * 1e6                                       # um
twin.Set("AP_WD", float(np.median(wd_px))); grab(twin)             # the scored field: grabbed last, at the task setting
print("%d frames (%.1f um apart), %.0f s, instrument time %.0f s" % (len(wds), step_um, time.time() - t0, s.clock_s))
print(score_s2(s, height, wd_px * 1e3))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].imshow(fused, cmap="gray", vmin=0, vmax=255); ax[0].set_title("all-in-focus (fused)"); ax[0].axis("off")
im = ax[1].imshow(height); ax[1].set_title("height from focus (um)"); ax[1].axis("off"); plt.colorbar(im, ax=ax[1]); plt.show()
"""),
        ("md", "**The annular 4-segment backscatter detector** (`DP_DETECTOR_TYPE` aBSD, segment by "
               "`DP_ABSD_SEGMENT`, a twin name not confirmed on SmartSEM). Each segment sees the surface from one "
               "azimuth; their gains and offsets differ and are hidden. On flat ground all four should read the same: "
               "the ratios calibrate the gains."),
        ("code", r"""
twin.Set("DP_DETECTOR_TYPE", "aBSD"); twin.Set("AP_WD", float(np.median(wd_px)))
seg = {}
for n in "ABCD":
    twin.Set("DP_ABSD_SEGMENT", n); seg[n] = grab(twin).astype(float)
Lt = last_truth(twin, ("normal", "height_nm"))
hh = Lt["height_nm"]
flat = (Lt["normal"][..., 2] > 0.995) & (hh >= np.percentile(hh, 80))   # practice: flat and on top (no shadows)
means = np.array([seg[n][flat].mean() for n in "ABCD"])
gain_est = means / means.mean()
print("segment means on flat ground:", np.round(means, 1), "-> relative gains", np.round(gain_est, 3))
print("hidden gains (truth):", np.round(np.array(s.truth()["bsd_gain"]) / np.mean(s.truth()["bsd_gain"]), 3),
      "| the hidden offsets bias a ratio of means: calibrate gain and offset with two grey levels for a better estimate")
cal = {n: seg[n] / g for n, g in zip("ABCD", gain_est)}
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(sum(cal.values()), cmap="gray"); ax[0].set_title("A+B+C+D (material)")
ax[1].imshow(cal["A"] + cal["D"] - cal["B"] - cal["C"], cmap="gray"); ax[1].set_title("stage-x slope: A+D-B-C")
ax[2].imshow(cal["A"] + cal["B"] - cal["C"] - cal["D"], cmap="gray"); ax[2].set_title("stage-y slope: A+B-C-D")
for a in ax: a.axis("off")
plt.show()
twin.Set("DP_DETECTOR_TYPE", "InLens")
"""),
        ("md", """
The segments sit at fixed azimuths in the chamber (stage axes), while the image is turned by
`image_angle_deg(twin)` against them: turn the slope pair by that angle before integrating it to a height map
(shape-from-shading, see the S3 notebook). Combined with the focus heights, it can beat either alone.

## Training data from the (virtual) microscope

Collecting the training data is part of the project. The same calls give it on both options: random places on the
stub, magnifications and focus settings, each frame with its height and defocus per pixel (`last_truth`, practice
seeds; another seed is another sample).
"""),
        ("code", r"""
rng = np.random.default_rng(SEED)
px0, py0 = s.pivot_mm()
fig, ax = plt.subplots(2, 4, figsize=(18, 7))
twin.Set("DP_IMAGE_STORE", "512 * 384")
for k in range(4):
    move_stage(twin, x_mm=px0 + rng.uniform(-3, 3), y_mm=py0 + rng.uniform(-3, 3))
    mag = float(np.exp(rng.uniform(np.log(500), np.log(20000)))); twin.Set("AP_MAG", mag)
    twin.Set("AP_WD", WD0 + rng.normal(0, 20e-6))
    img = grab(twin); L = last_truth(twin, ("wd_true_m",))
    dfoc_um = (L["wd_reported_m"] + L["wd_offset_m"] - L["wd_true_m"]) * 1e6
    ax[0, k].imshow(img, cmap="gray", vmin=0, vmax=255); ax[0, k].set_title("mag %.0f, |defocus| %.0f um" % (mag, np.abs(dfoc_um).mean())); ax[0, k].axis("off")
    im = ax[1, k].imshow(dfoc_um, cmap="coolwarm"); ax[1, k].set_title("defocus (um), truth"); ax[1, k].axis("off"); plt.colorbar(im, ax=ax[1, k])
plt.tight_layout(); plt.show()
"""),
    ]


def s3_cells():
    return [
        ("md", """
# GeminiSEM: a 3-D model from tilt series (task S3, example)
""" + OPTIONS_MD + """
The steps on one of the four fully 3-D specimens (spheres, cubes, a fracture surface, pollen-like particles): stage
tilt and rotation about the centre of the stub surface, re-centring and re-focusing, the surface sensitivity of the
high tension, the four aBSD segments, a 3-D model as a mesh, and the score. The model is a PLY, OBJ or STL file in
µm that opens in any standard 3-D viewer (MeshLab, Blender, ParaView, the Windows 3D Viewer, macOS Preview).
"""),
        ("code", SEM_SETUP + r"""
from mlm3.sem import view_to_region
from mlm3.sem.score import score_s3, S3_TASKS, heightmap_mesh
BACKEND = "edmore"                 # option A: the SEM twin in EDMORE; option B: "harness"
TASK, SEED = "S3-d", 3             # S3-a spheres, S3-b cubes, S3-c fracture, S3-d pollen
s = open_session(TASK, SEED, prefer=BACKEND)
twin = s.twin
T = S3_TASKS[TASK]
print(TASK, T, "| region of interest at", np.round(s.roi_um, 1), "um from the stub centre (the pivot)")
FIELD_UM = 1.3 * T["roi_um"]
set_kv(twin, 5.0); twin.Set("DP_IMAGE_STORE", "512 * 384")
twin.Set("AP_MAG", 1003.4e-3 / (FIELD_UM * 1e-6)); twin.Execute("CMD_SCANRATE5")
PX_UM = twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e6
ANGLE = image_angle_deg(twin)                     # image axes against stage axes (calibrated scan geometry)
print("field %.2f um, pixel %.1f nm, tau %.0f nm, image turned %.1f deg" % (FIELD_UM, PX_UM * 1e3, T["tau_nm"], ANGLE))
"""),
        ("md", """
## Tilt about the centre of the stub surface

Tilt and rotation pivot about the centre of the stub surface, 0.2-1 mm away from the region. After a tilt the region
has moved sideways and up or down: `s.goto_region(tilt, rot)` puts it back under the beam and focuses on it
(`mlm3.sem.region_view` has the geometry: the stage turns the specimen by −R, then tilts it about the x axis; a point
(x, y) from the pivot, turned to (u, v), is seen at stage (x0 + u, y0 + v cos T − z sin T) and rises by
v sin T + z cos T). First a focus correction from images: the WD you set is not exactly where the probe is focused.
"""),
        ("code", r"""
def sharpness(im):
    from scipy.ndimage import laplace, uniform_filter
    f = uniform_filter(im.astype(float), 2)
    return float(np.mean(laplace(f) ** 2) / (f.mean() + 1))
s.goto_region(0)
wd0 = twin.Get("AP_WD", 0)[1]; d_um = np.linspace(-8, 8, 9)
sh = []
for d in d_um:
    twin.Set("AP_WD", wd0 + d * 1e-6); sh.append(sharpness(grab(twin)))
k = int(np.clip(np.argmax(sh), 1, len(sh) - 2))
a, b, c = sh[k - 1], sh[k], sh[k + 1]
CORR = (d_um[k] + 0.5 * (a - c) / (a - 2 * b + c) * (d_um[1] - d_um[0])) * 1e-6     # m, parabola through the peak
print("focus correction %.2f um" % (CORR * 1e6))

views = {}
t0 = time.time()
for tilt, rot in ((0, 0), (30, 0), (60, 0), (45, 90)):
    rise = s.goto_region(tilt, rot, wd_correction_m=CORR)
    img = grab(twin); L = last_truth(twin, ("height_nm", "world_nm"))       # truth: practice seeds only
    views[(tilt, rot)] = dict(img=img, h=L["height_nm"] * 1e-3, world=L["world_nm"] * 1e-3, stage=L["stage"])
    print("tilt %2d, rotation %3d: region rose %8.1f um" % (tilt, rot, rise))
print("%.0f s of computing, instrument time %.0f s" % (time.time() - t0, s.clock_s))
fig, ax = plt.subplots(2, 4, figsize=(19, 7))
for k, (key, v) in enumerate(views.items()):
    ax[0, k].imshow(v["img"], cmap="gray", vmin=0, vmax=255); ax[0, k].set_title("InLens, tilt %d°, rotation %d°" % key)
    im = ax[1, k].imshow(v["world"][..., 2]); ax[1, k].set_title("height above the stub (truth, um)"); plt.colorbar(im, ax=ax[1, k])
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()

def to_region(v, key):
    # the specimen points of every pixel of a view, from its heights towards the gun (region frame, um)
    st = v["stage"]
    return view_to_region(v["h"], PX_UM, (st["x"] * 1e3, st["y"] * 1e3), key[0], key[1], s.pivot_mm(), s.roi_um, ANGLE)
for key in ((30, 0), (45, 90)):
    P = to_region(views[key], key)
    W_ = views[key]["world"] - np.array([*s.pivot_mm(), 0.0]) * np.array([1e3, 1e3, 0]) - np.array([*s.roi_um, 0.0])
    print("view_to_region against truth at tilt %d, rotation %d: median error %.1f nm" % (*key, np.median(np.linalg.norm(P - W_, axis=-1)) * 1e3))
"""),
        ("md", """
**Surface sensitivity of the high tension.** The information depth of backscattered electrons grows with the high
tension (0.15 × the Kanaya-Okayama range per layer). At 1 kV the aBSD sum shows the surface and its coating; at 20 kV
it also shows what lies beneath: gold cores in the silica spheres (`S3-a`), ZrO2 inclusions in the alumina grains
(`S3-c`), the polystyrene core under the small silica spheres (`S3-d`). The low-kV probe is larger.
"""),
        ("code", r"""
s.goto_region(0, wd_correction_m=CORR); wd = twin.Get("AP_WD", 0)[1]
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for k, kv in enumerate((1.0, 20.0)):
    set_kv(twin, kv); twin.Set("AP_WD", wd)
    twin.Set("DP_DETECTOR_TYPE", "InLens"); ax[2 * k].imshow(grab(twin), cmap="gray", vmin=0, vmax=255); ax[2 * k].set_title("InLens, %.0f kV" % kv)
    twin.Set("DP_DETECTOR_TYPE", "aBSD"); twin.Set("DP_ABSD_SEGMENT", "A+B+C+D")
    ax[2 * k + 1].imshow(grab(twin), cmap="gray"); ax[2 * k + 1].set_title("aBSD sum, %.0f kV" % kv)
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()
set_kv(twin, 5.0); twin.Set("AP_WD", wd); twin.Set("DP_DETECTOR_TYPE", "InLens")
"""),
        ("md", """
## A baseline: shape from shading with the four aBSD segments

Each segment sees the surface from one azimuth in the chamber (A 45°, B 135°, C 225°, D 315°), so (A + D − B − C)
and (A + B − C − D) over the sum follow the surface slopes along the stage axes; turned by the image angle they give
the slopes along the image axes. The segments' gains are hidden: here they are equalised on flat ground and the
slope scale is fitted to the truth (practice; on the real instrument: image a flat region at known stage tilts). The
slopes are integrated to a height map (Frankot-Chellappa).
"""),
        ("code", r"""
from scipy.ndimage import gaussian_filter
s.goto_region(0, wd_correction_m=CORR)
twin.Set("DP_DETECTOR_TYPE", "aBSD")
seg = {}
for n in "ABCD":
    twin.Set("DP_ABSD_SEGMENT", n); seg[n] = grab(twin).astype(float)
Lt = last_truth(twin, ("normal", "height_nm"))
nrm, hh = Lt["normal"], Lt["height_nm"]
flat = (nrm[..., 2] > 0.995) & (hh <= np.percentile(hh, 30))      # practice: flat ground; find it yourself
g = np.array([seg[n][flat].mean() for n in "ABCD"]); g /= g.mean()
c = {n: seg[n] / gi for n, gi in zip("ABCD", g)}
tot = gaussian_filter(sum(c.values()), 1) + 1e-6
sx = gaussian_filter(c["A"] + c["D"] - c["B"] - c["C"], 1) / tot   # along stage x
sy = gaussian_filter(c["A"] + c["B"] - c["C"] - c["D"], 1) / tot   # along stage y
ph = math.radians(ANGLE)
su, sv = math.cos(ph) * sx + math.sin(ph) * sy, -math.sin(ph) * sx + math.cos(ph) * sy     # along image x, y
nz = np.clip(nrm[..., 2], 0.2, 1)
tx, ty = -nrm[..., 0] / nz, -nrm[..., 1] / nz                       # true slopes along stage x, y
tu, tv = math.cos(ph) * tx + math.sin(ph) * ty, -math.sin(ph) * tx + math.cos(ph) * ty
ku, kv_ = np.sum(su * tu) / np.sum(su * su), np.sum(sv * tv) / np.sum(sv * sv)   # slope scale, fitted (practice)
p, q = ku * su, -kv_ * sv                                           # dz/dcolumn, dz/drow (rows run towards -v)

def frankot_chellappa(p, q):
    H, W = p.shape
    WX, WY = np.meshgrid(np.fft.fftfreq(W) * 2 * np.pi, np.fft.fftfreq(H) * 2 * np.pi)
    d = WX ** 2 + WY ** 2; d[0, 0] = 1
    Z = (-1j * WX * np.fft.fft2(p) - 1j * WY * np.fft.fft2(q)) / d; Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z))

h_sfs = frankot_chellappa(p, q) * PX_UM
h_sfs -= np.percentile(h_sfs, 5)
twin.Set("DP_DETECTOR_TYPE", "InLens")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(su, cmap="gray"); ax[0].set_title("slope along the image x")
im = ax[1].imshow(h_sfs); ax[1].set_title("height from shading (um)"); plt.colorbar(im, ax=ax[1])
im = ax[2].imshow(views[(0, 0)]["h"]); ax[2].set_title("height, truth (um)"); plt.colorbar(im, ax=ax[2])
for a in ax: a.axis("off")
plt.show()
"""),
        ("md", """
## The 3-D model: a mesh, a viewer, the score

`heightmap_mesh` writes a height map as a triangle mesh (PLY, µm, centred on the field, turned by the image angle
into the stage frame). Open `model_sfs.ply` in MeshLab, Blender or any 3-D viewer. For comparison, the true height
map of the top view and the true surface points of the tilted views (practice only) show what a top view can reach
and what the tilt series adds.
"""),
        ("code", r"""
def short(r):
    return {k: round(v, 3) for k, v in r.items() if k in ("f_score", "precision", "recall", "score")}
heightmap_mesh(h_sfs, PX_UM, "model_sfs.ply", angle_deg=ANGLE)
print("shape from shading:   ", short(score_s3(s, "model_sfs.ply")))
heightmap_mesh(views[(0, 0)]["h"], PX_UM, "model_top_truth.ply", angle_deg=ANGLE)
print("true top-view heights:", short(score_s3(s, "model_top_truth.ply")))
from sem_twin import scene3d
pts = np.concatenate([to_region(v, key).reshape(-1, 3) for key, v in views.items()])
scene3d.save_ply("model_views_truth.ply", pts)                         # a point cloud also scores
print("true points, 4 views: ", short(score_s3(s, "model_views_truth.ply")))

fig = plt.figure(figsize=(12, 5))
for k, (name, h) in enumerate((("shape from shading", h_sfs), ("truth", views[(0, 0)]["h"]))):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    st = max(1, h.shape[1] // 128)
    hh = h[::st, ::st]; X, Y = np.meshgrid(np.arange(hh.shape[1]) * st * PX_UM, -np.arange(hh.shape[0]) * st * PX_UM)
    ax.plot_surface(X, Y, hh, cmap="viridis", linewidth=0); ax.set_title(name); ax.set_box_aspect((1, 0.75, 0.4))
plt.show()
"""),
        ("md", """
The tilt series is where the rest of the score lies: the sides of the particles, the faces of the cubes and grains,
what hides under overhangs. Ways to get there: stereo between views (the views above share the region, with known
tilt and rotation), depth from focus on each tilted view (S2), shading per view, and learned models trained on data
from the microscope, where `last_truth(twin)["world_nm"]` gives the specimen point seen by every pixel (practice
seeds).

With `open_session(TASK, SEED, stage_errors=True)` the twin adds its calibrated stage errors (tens of µm on moves of
0.1-1 mm) and drift, as on the real GeminiSEM: then re-centre each view by image registration before trusting the
geometry.
"""),
    ]
