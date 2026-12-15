"""Writes the README.md of every challenge folder from shared blocks (edit here, then run: python tools/make_readmes.py)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ====================================================================================== shared: Titan column
TITAN_SETUP = """
## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
pip install -r requirements.txt
```

Everything runs on **EDMORE** (https://github.com/ben-mengz/EDMORE), the Microscopy Hackathon 3 desktop app:
the harnesses import its emtwin (`vendor/emtwin`), its TEM twin with the hidden column (`vendor/talos-twin`) and
its SEM twin with the emtwin column (`vendor/sem-twin`). Use EDMORE's main branch:

```sh
git clone https://github.com/ben-mengz/EDMORE
export EDMORE=$PWD/EDMORE                 # or keep EDMORE next to this repository
```

**Option A (default): the TEM twin in EDMORE.** Start the app, open the TEM twin (Overview → TEM card → Open twin)
and it listens for AutoScript on port 7524; without the app: `python -m tem_twin3 --headless` in EDMORE's
`vendor/talos-twin` (needs `playwright install chromium`). **Option B (backup): the same hidden column in-process**,
no server. `open_titan(level, seed)` takes option A when the twin answers and falls back to option B otherwise
(`prefer="harness"` forces B). Both are an object called `twin` with the same AutoScript calls.
"""

ORACLE_API = """
## Free lens control: one command set on option A and option B (what your solution may call)

AutoScript has no call for single lens currents; the TEM twin offers them through its configuration key
`twin.column` (the column oracle behind the twin's camera). Option B answers the same key in-process:

```python
from mlm3.column_oracle.twin import open_titan, ColumnControl
twin = open_titan("{level}", seed=3)       # option A (the TEM twin over AutoScript) if it runs, else option B
cfg = twin.service.autoscript.server.configuration
cfg.get_value('twin.column={{"lens": {{"intermediate_lens": 0.95}}}}')        # the raw call, the same on both options
img = twin.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.01)   # .data, pixel size in .metadata
col = ColumnControl(twin)                  # the twin.column calls wrapped: the methods below
```

The same column is also served on its own (`python -m mlm3.column_oracle.server --level {level} --seed 3`, port
8790, `mlm3.column_oracle.client.ColumnClient`) and in-process (`mlm3.column_oracle.ColumnOracle`), with the same
methods.

| Call | Arguments | Effect / returns |
|---|---|---|
| `info()` | | level, seed, acquisition budget, images taken (`acquisitions`), budget used (`budget_used`, in full acquisitions), camera |
| `elements()` | | every controllable element: name, kind (lens, deflector, aperture), command range, present value, whether it is hidden at this level |
| `nominal()` | | the public design: position (`z_mm` from the source), Glaser half-width (`half_width_mm`), nominal gain, deflector gain (`gain_mT_per_unit`) and rotation, aperture position and size |
| `hidden_parameters()` | | `{{element: [parameter, ...]}}`: what you have to estimate at this level |
| `set_lens(name, excitation)` | lens name; excitation 0-2 | excitation relative to the nominal design (1.0 = the setting that focuses the nominal column for TEM imaging, about 1100x on the camera). Lenses: `c1_lens`, `c2_lens`, `c3_lens`, `mini_condenser`, `objective_lens`, `diffraction_lens`, `intermediate_lens`, `projector_lens_1`, `projector_lens_2` |
| `set_deflector(name, x, y)` | deflector name; x, y in units (±10) | current of a dipole deflector, one unit = nominally 0.1 mT. Deflectors: `gun_deflector`, `beam_deflector_upper`, `beam_deflector_lower`, `image_deflector_upper`, `image_deflector_lower` |
| `set_specimen(inserted)` | bool | calibration specimen in or out: cross grating, 463 nm period, bars 35 % wide, on a gold [001] film that sends 25 % of the electrons into the four {{200}} reflections |
| `set_ht_offset(volts)` | ±20 V | high-tension offset (chromatic effects) |
| `reset()` | | every command back to nominal; the hidden column and any hysteresis history stay |
| `acquire(exposure_s=0.01, binning=8)` | binning 1, 2, 4, 8 or 16 | camera image (BM-Ceta, 4096 x 4096 px of 14 µm) with shot noise: `image` (uint32 counts; rows run towards -y), `pixel_size_m`, `beam_current_A`, `electrons`, `exposure_s`, its budget `cost` and `budget_used` |
| `state()` | | present commands, images taken, budget used |
| `truth()` | | practice seeds (< 1000) only: the hidden values |

One new set of commands costs about 1 s (rays traced through the hidden column, third-order transfer maps fitted);
another image with the same commands about 1 s. The C2 aperture (70 µm) is always in, objective and SA apertures are
out; the beam current follows the source solid angle the C2 aperture accepts, so it changes with C1 and C2.

Helpers: `mlm3.column_oracle.identifiability.fisher(level, design)` (Cramér-Rao bounds of every hidden parameter
for an experiment design on the public design; reference results in `mlm3/column_oracle/reference/`),
`mlm3.column_oracle.score` (scoring, below).
"""

TEM_TWIN_API = """
## The TEM twin in EDMORE: samples, positions, high magnification, full simulation

The oracle images one calibration specimen through a column you control element by element. The TEM twin (Titan 300
profile, tem-alignment-twin by Manish Kumar and Meng Zhao) is the operator's view of the same instrument: real
specimens, stage, magnification steps, and an optional full simulation with emtwin and abTEM. It speaks Thermo
Fisher's AutoScript protocol on port 7524 (`pip install` the wheels in EDMORE's `vendor/talos-twin/wheels`).

```python
from autoscript_tem_microscope_client import TemMicroscopeClient
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType
m = TemMicroscopeClient(); m.connect("127.0.0.1", 7524)
cfg = m.service.autoscript.server.configuration          # twin-only extras: cfg.get_value("twin....")
```

| What | Call |
|---|---|
| Specimen holder in, column vacuum, valves, beam | `cfg.get_value("twin.holder=in")`; wait for `m.vacuum.state == "Ready"`; `m.vacuum.column_valves.open()`; `m.optics.unblank()` |
| The default specimen (Au nanoparticles on holey carbon) | `cfg.get_value("twin.sample=default")`; read it with `cfg.get_value("twin.sample")` |
| Another specimen | `cfg.get_value("twin.mexamples")` lists them (MgO cubes, composite powders, Si wedge with dislocations, SrTiO3, nanotubes, ...); `cfg.get_value("twin.msample=<name>")` activates one, `twin.msample=off` returns; `twin.mtruth`, `twin.mdescribe` give ground truth |
| Your own crystal | `cfg.get_value('twin.cif={"path": "file.cif", "zone": [0, 0, 1]}')` |
| Stage | `m.specimen.stage.absolute_move(StagePosition(x=..., y=..., z=..., a=...))` (m, rad); `m.specimen.stage.position` |
| Magnification | `mags = list(m.optics.magnification.available_values)`; `m.optics.magnification.value = mags[k]` (a `MagnificationData` from that list, e.g. the Mh 1 050 000x step) |
| Focus, intensity, spot | `m.optics.focusing.tem.defocus = -50e-9`; `m.optics.intensity = 0.5`; `m.optics.spot_size_index = 3` |
| Deflectors, stigmators | `m.optics.deflectors.beam_shift`, `.beam_tilt`, `.image_shift`; `m.optics.stigmators.objective_stigmator` (`Point(x, y)`) |
| Image (the twin's fast model) | `m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.2)` → `.data` (numpy) |
| Full simulation (emtwin + abTEM) | `cfg.get_value("twin.fullsim?")`; `json.loads(cfg.get_value("twin.fullsim=tem,512"))` → `image_npy`, `seconds`, NeXus `file`, `applied` (the twin state it used). It images a MoS2 reference layer (8 nm field) with the twin's optical state, not the twin's specimen |
| Drift, misalignment level | `cfg.get_value('twin.state={"drift": false, "level": "perfect"}')` |
| Hidden misalignments | `cfg.get_value("twin.metrics")`; new column: `cfg.get_value("twin.randomize=42")` |

**Computation time** (measured on a 2-core cloud machine, 7 GB RAM): an image of the twin's fast model takes about
1.3 s at 1024 px at 20 000x and 2.6 s at 1 050 000x. A **full simulation** (Runge-Kutta ray tracing through the
column, rays turned into a wave, abTEM multislice through the reference specimen, NeXus file) takes **60-80 s** per
image; plan on a minute or more for each full-simulation image, and run them in batches. Multiscale specimens rendered at
more than about 500 000x need more than 6 GB of memory.

The TEM twin also has an MCP server (port 8000 in EDMORE) for agents: `microscope_status`, `list_magnifications`,
`acquire_image`, `measure_beam`, `set_magnification`, `set_optics`, `move_stage`, `set_deflector`, `set_stigmator`,
`aperture`, `beam_control`, `specimen_holder`, `auto_align`, `run_auto_function`, `twin_ground_truth`,
`twin_randomize`, `list_workbench_functions`, `run_workbench_function`.

With free lens control off (`col.stop()`), the twin's own optics are the nominal design, not the hidden column:
your reverse-engineering code must use the free-lens-control calls only.
"""

TITAN_SUBMIT = """
## Submission and scoring

**Your solution is a program the organisers run.** Start from [solve.py](solve.py) and keep its command line.
For the final evaluation the organisers start the column-oracle server with a secret seed (1000 or above) and the
budget, and run, for **3 secret seeds per level** and every level you enter:

```sh
python solve.py --level {level} --seed <secret> --url http://127.0.0.1:8790 --out {level}_<secret>.json --team "name"
```

Your program talks to the column only through the calls above and writes one JSON per level and seed, with every
hidden parameter as `[value, 1-sigma]`, your verdict per parameter (`well`, `coarse` or `not` identifiable, from your
own posterior: σ / prior σ below 0.10, 0.10-0.50, 0.50 or more) and the full acquisitions used. `--local` runs the
oracle in-process for practice; as it comes, the template submits the public design with the prior uncertainty
(score about 0.4). A submission looks like this:

```json
{{"team": "name", "level": "{level}", "seed": 3, "acquisitions": 812,
 "estimates": {{"intermediate_lens": {{"z_mm": [1157.2, 0.3], "half_width_mm": [5.18, 0.05], "gain": [1.075, 0.002]}}}},
 "identifiability": {{"intermediate_lens.z_mm": "well"}}}}
```

`python -m mlm3.column_oracle.score submission.json` (practice seeds). Per parameter: accuracy = max(0, 1 − |error| /
prior σ) and the interval score of your ±2σ interval (honest, narrow uncertainties score best). Total = 0.6 × mean
accuracy + 0.4 × mean interval score, averaged over the 3 secret seeds of the level; each level is scored separately,
ties are broken by the full acquisitions used. Submitting the nominal design
scores about 0.4. The identifiability map is compared with the organisers' Cramér-Rao reference and judged by the jury.
Prior σ: positions 2 mm, field half-widths 15 %, lens gains 5 %, deflector gains 10 %, coil rotations 5°, hysteresis
0.2 % (cut at 2.5σ).
"""

TITAN_LEVELS = {
    "L1": dict(folder="titan_column_L1", title="Titan column, level 1: the projection system",
               hidden="diffraction, intermediate, projector 1 and projector 2 lenses (position, field half-width, gain) "
                      "and the upper and lower image deflectors (position, gain, coil rotation): 18 parameters",
               ref="all 18 parameters are identifiable well (Cramér-Rao bound below 10 % of the prior) with the "
                   "default design of 37 settings"),
    "L2": dict(folder="titan_column_L2", title="Titan column, level 2: projection system, objective and condenser",
               hidden="L1 plus the objective lens, C3 and the mini-condenser (position, half-width, gain) and the upper "
                      "and lower beam deflectors (position, gain, rotation): 33 parameters",
               ref="31 well, 2 coarse (the positions of the two beam deflectors) with the default design of 69 settings"),
    "L3": dict(folder="titan_column_L3", title="Titan column, level 3: the whole column, with hysteresis",
               hidden="L2 plus C1 and C2 (position, half-width, gain), the height of the C2 aperture, the gun deflector "
                      "(position, gain, rotation), and the hysteresis of every lens (the field is higher by this fraction "
                      "after the excitation was raised, lower after it was lowered): 52 parameters",
               ref="37 well, 10 coarse, 5 not identifiable (C1 and C2 positions, C2 gain, C2-aperture height, "
                   "gun-deflector position) with the default design of 87 settings"),
}


def titan_readme(level):
    L = TITAN_LEVELS[level]
    head = f"""# {L['title']}

Challenge 2.4 of the ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

You get a Titan 300 TEM column whose **as-built** geometry is hidden; the design drawing is public. Drive the lenses
and deflectors one by one, record camera images of a calibration specimen, and find out where the elements really
are and how strong they are. Say which of these properties can be determined well, only coarsely, or not at all.

**Hidden at this level:** {L['hidden']}. Everything else is exactly the nominal design
(EDMORE `vendor/talos-twin/nexus/titan_3217_tem.yaml`, the column of the TEM twin).

**How far you can get:** {L['ref']} (EDMORE `challenges/column-reverse-engineering/reference/identifiability_{level}.json`). Better experiments
can beat this; real image analysis will do worse.

**Example notebook:** [example.ipynb](example.ipynb), on option A (the TEM twin, default) or option B (in-process)
with the same calls: it drives the column with the free lens controls to a chosen state and records images, and
scores the nominal design (Part A); then, on option A only, the TEM twin's own controls: choosing a specimen and a
stage position, going to high magnification, and a full abTEM simulation with its computation time (Part B).

**Rules:** your code talks to the column only through the free-lens-control calls below. Building your own model of the column
from the public design (with emtwin or anything else) is allowed and encouraged; reading the oracle's internal state
is not.

**Acquisition budget: 3000 full acquisitions per seed.** One image costs max(1, floor(exposure_s / 5)) /
sqrt(binning) full acquisitions: an unbinned image with an exposure of up to 9.99 s costs 1, 10-14.99 s cost 2, 15 s
cost 3 (exposures are meant to be at most 5 s; longer ones count several times); binning lowers the cost by
1/sqrt(binning), to 1/2 at binning 4 and 1/4 at binning 16. The server refuses an image that would exceed the
budget. Changing the commands costs nothing from the budget, only time (about 1 s per new setting).

**Time limit: 1.5 h of wall clock per seed**, counted from your program's first call to the column; after that the server refuses every call but `info()` (`--time-limit 5400`), so write your submission JSON before then.
"""
    return head + TITAN_SETUP + ORACLE_API.format(level=level) + TITAN_SUBMIT.format(level=level) + TEM_TWIN_API


# ====================================================================================== shared: SEM
SEM_SETUP = """
## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
pip install -r requirements.txt
```

Everything runs on **EDMORE** (https://github.com/ben-mengz/EDMORE), the Microscopy Hackathon 3 desktop app:
the harnesses import its emtwin (`vendor/emtwin`), its TEM twin with the hidden column (`vendor/talos-twin`) and
its SEM twin with the emtwin column (`vendor/sem-twin`). Use EDMORE's main branch (the hackathon release v0.4.1).
Task S3 and the fully 3-D specimens need the SEM twin's `scene3d.py`, which comes with
[EDMORE PR #8](https://github.com/ben-mengz/EDMORE/pull/8); until it is merged, check out its branch:

```sh
git clone https://github.com/ben-mengz/EDMORE
export EDMORE=$PWD/EDMORE                 # or keep EDMORE next to this repository
git -C EDMORE checkout sem-3d-specimens   # for task S3, until EDMORE PR #8 is merged
```

**Option A (default): the SEM twin in EDMORE.** Start it before the notebook: EDMORE app → SEM card → Open twin
(SmartSEM Remote API on port 8300), or `python -m sem_twin` in EDMORE's `vendor/sem-twin`. **Option B (backup): the
challenge harness**, in-process, no server: `open_session(..., prefer="harness")`, or without a running twin the
session falls back to it by itself. Both answer the same SmartSEM calls (below), so a script moves between them, and
on to the real GeminiSEM 500, unchanged.
"""

SEM_MODEL = """
## The microscope model

The probe-forming column is the SEM twin's own: EDMORE's emtwin ray tracing of the ZEISS GeminiSEM 500 (Schottky
source, condenser, aperture strip, beam booster at +8 kV below 20 kV retarding in the gap below the pole piece, Gemini
objective; EDMORE `vendor/sem-twin/instruments/geminisem_500_column.yaml`, `sem_twin/emtwin_column.py`). For every
high tension, condenser excitation, aperture and WD it gives the convergence angle, the source demagnification and the
probe's Cs and Cc. Both options use the same probes (`twin.TwinColumn({...})`).
emtwin's numbers are scaled to the real GeminiSEM 500 (EDMORE
`vendor/sem-twin/instruments/geminisem_500_calibration.yaml`, measured on 3 Dec 2026):

| Calibrated | Value | From |
|---|---|---|
| convergence semi-angle, 20 µm aperture, 20 kV, WD 5 mm, reference condenser | 7.46 mrad (emtwin angles × 0.80) | through-focus blur growth |
| source image | scaled so that the best probe at 15 kV is 0.6 nm (data sheet) | resolution specification |
| probe current scale | SmartSEM `AP_IPROBE` at the reference setting: 3.70 nA (1 kV) … 10.6 nA (20 kV) | `AP_IPROBE` table, detector calibration |
| Cs, Cc at WD 5 mm, 15 kV | 1.3 mm, 1.6 mm (profile values; emtwin gives the dependence on kV, condenser, WD) | instrument profile |
| field width | 1003.4 mm / magnification | `AP_WIDTH × AP_MAG` over 24 magnifications |
| pixel dwell, line overhead | 62 ns … 1.64 ms over scan rates 0-15 | frame times |
| detected electrons per incident electron | InLens 0.00264 (SE2 0.0018 and aBSD 0.06 are estimates) | noise of frame pairs |
| WD against stage z | dWD/dz = −1.099, WD 0 at z = 47.32 mm | three heights |
| stage | 0.97 s + distance / 7.93 mm/s | moves |
| high-tension change | 3.7 s | |
| stigmator | line-focus separation 0.54 / 0.79 µm per %; residual astigmatism at start 0.33 / 0.85 µm | through-focus series |
| drift | random 8.2 nm/s^½, steady −0.19 / −0.23 nm/s | 18 frames over 170 s |

The best probes the model reaches (d50, diameter with half the current): 0.47 nm at 30 kV, 0.57 nm at 15 kV,
0.8 nm at 5 kV, 1.2 nm at 2 kV, 1.4 nm at 1 kV (data sheet 1.1 nm). On the condenser's operating branch (about 5-14)
a stronger condenser gives a smaller current and a smaller probe.

Probe intensity: wave optics (aperture, defocus, Cs, two-fold astigmatism) with the chromatic defocus spread (0.6 eV)
and the Gaussian source image; geometric optics when the probe is far out of focus. Images: the probe convolved with
the specimen at the defocus of every pixel (the specimen surface is 3-D), sampled at the pixel centres with drift,
and shot noise.

### Challenge harness and SEM twin: what is the same, what differs

The harness (`mlm3.sem.GeminiSEM`) and EDMORE's SEM twin (`python -m sem_twin`, SmartSEM Remote API on port 8300)
share three things:

- **The specimens.** The harness renders the twin's specimen models (`sem_twin/specimen.py`: calibration grid, tin
  balls, gold on carbon, silk paper; `sem_twin/scene3d.py`: the fully 3-D spheres, cubes, fracture surface and
  pollen-like particles, and every tilted or rotated view). The same seed gives the same sample on the same stub
  coordinates.
- **The contrast model.** Secondary-electron yield, edge effect and interaction range follow `sem_twin/imaging.py`.
  A grabbed frame is the image as SmartSEM shows it at brightness = contrast = 50 %.
- **The probe-forming column.** Both use emtwin's GeminiSEM ray tracing, calibrated as above.

The same place therefore looks the same in both, including the calibrated scan geometry (the image turned by about
171° against the stage axes).

They differ in purpose:

| | Challenge harness | SEM twin |
|---|---|---|
| Role | option B: the backup, in-process, no server | option A: the default, a stand-in for the real microscope with a live page and MCP tools |
| Control | the SmartSEM calls of the table above (plus its own Python calls) | the SmartSEM Remote API, as the physical GeminiSEM 500 answers it |
| Focus | every pixel blurred by the wave-optical probe at its own defocus | every pixel blurred by a Gaussian point-spread function at its own defocus (bins of working distance) |
| Hidden per seed | WD read-back offset, astigmatism, drift, aBSD gains | misalignments, aBSD gains, specimen seed; stage error and backlash, drift (`open_session(..., stage_errors=True)`) |
| Speed | 1-30 s per frame (3-D fields at 2048 px) | 0.1-10 s per grabbed frame, live page |
| Detectors | InLens, SE2, 4-segment aBSD | InLens, SE2, ESB, AsB, STEM, 4-segment aBSD |
| Auto functions | none (focus from images) | CMD_AUTO_FOCUS_FINE, CMD_AUTO_STIG, ... |

Both run the same scripts (the SmartSEM calls above) and both are scored (`score_s1(s)`, `score_s2(s, ...)`,
`score_s3(s, ...)` read the truth of the session's backend). The twin is the default because it is closest to the
real instrument; the harness is the backup that needs no server.
"""

SEM_API = """
## One command set: the SmartSEM Remote API on option A and option B

```python
from mlm3.sem import open_session, grab, last_truth, set_kv, move_stage
s = open_session("{task}-a", seed=3)       # option A (EDMORE's SEM twin) if it runs, else option B (the harness)
twin = s.twin                               # the SmartSEM object: twin.Get / Set / Execute / MoveStage / Grab
img = grab(twin)                            # Grab the frame to a file and read it back (uint8)
```

On the real GeminiSEM 500 the same object is `win32com.client.Dispatch("CZ.EMApiCtrl.1")`. `open_session` puts the
task's specimen under the beam (its stub on the twin's holder; for S3 the region of interest), switches the beam on
and focuses near the stub surface; `s.clock_s` is the instrument time since then (option B: the harness's clock;
option A: wall time, every grabbed frame counted at its scan time).

| What | Call (SI units, as SmartSEM) |
|---|---|
| high tension | `twin.Set("AP_MANUALKV", 15000.0)`, read `AP_ACTUALKV`; `set_kv(twin, 15)` waits until it has arrived |
| aperture, current | `DP_APERTURE` (index: 20, 7, 10, 15, 30, 60, 120 µm), `AP_IPROBE` (A; the condenser follows), `DP_HIGH_CURRENT` |
| **free lens control** | `AP_TWIN_CONDENSER` (condenser excitation; 1.0 = 20 mT at 30 kV), read `AP_TWIN_ALPHA`, `AP_TWIN_CS`, `AP_TWIN_CC`, `AP_TWIN_SOURCE_IMAGE` (twin names, not on SmartSEM) |
| focus, stigmation | `AP_WD` (m; not exactly where the probe is focused: focus from images), `AP_STIG_X`, `AP_STIG_Y` (%) |
| scan | `AP_MAG` (field width = 1003.4 mm / mag), `DP_IMAGE_STORE` ("1024 * 768", "512 * 384", "2048 * 1536", ...), `twin.Execute("CMD_SCANRATE5")` (0-15: dwell 62 ns … 1.64 ms), read `AP_PIXEL_SIZE`, `AP_PIXEL_DWELL`, `AP_FRAME_TIME` (ms) |
| scan geometry | `AP_SCANROTATION`, `DP_SCAN_ROT`; `image_angle_deg(twin)`: the image axes against the stage axes (calibrated, about −171°) |
| detector | `DP_DETECTOR_TYPE`: `InLens`, `SE2`, `aBSD` (twin also ESB, AsB, STEM); `DP_ABSD_SEGMENT`: `A`, `B`, `C`, `D` or `A+B+C+D` (azimuths 45°, 135°, 225°, 315°; hidden gains and offsets; a twin name not confirmed on SmartSEM) |
| stage | `twin.MoveStage(x, y, z, t, r, 0)` (m, deg), `twin.GetStagePosition()`, `DP_STAGE_IS` (Idle / Busy); `move_stage(twin, x_mm=...)` changes the axes given and waits. WD of the stub surface ≈ 47.32 mm − z. Tilt −4 … 70° and rotation pivot about the centre of the stub surface |
| image | `twin.Grab(0, 0, 1024, 768, 0, "file.tif")` (the full frame at any store), `CMD_FREEZE_ALL` / `CMD_UNFREEZE_ALL` |
| twin only (practice) | `twin.TwinColumn({{...}})` (probe for any setting: current, d50, alpha), `twin.TwinProbe([defocus_m])` (d50 now, with the hidden astigmatism), `twin.TwinTruth()`, `last_truth(twin)`: the last grabbed frame's truth with per-pixel maps (material, height_nm, wd_true_m, clean electrons, and on 3-D scenes world_nm, normal) |

The harness's own Python calls (`mlm3.sem.GeminiSEM`: `set_eht`, `set_condenser`, `acquire`, ...) remain available
behind option B (`s.sem`), but a solution written with the SmartSEM calls above runs on both options and on the real
instrument.
"""

SEM_TWIN_API = """
## The SEM twin in EDMORE: specimens, stage, auto functions

The same instrument as an operator sees it, scripted through ZEISS's SmartSEM Remote API (EDMORE `vendor/sem-twin`,
EM API on port 8300). Its holder carries eight 12.7 mm stubs in two rows (stage x / y in mm):

| y = 65 mm | x = 45: Si calibration grid | x = 65: tin balls on carbon | x = 85: Au nanoparticles on carbon | x = 105: silk paper |
|---|---|---|---|---|
| **y = 45 mm (fully 3-D)** | **x = 45: SiO2 spheres** (some Au cores) | **x = 65: MgO / Cu2O cubes** | **x = 85: Al2O3 fracture surface** | **x = 105: pollen-like particles** |

Stage tilt (−4 … 70°) and rotation pivot about the centre of the stub surface. The session (`open_session`) moves
to the task's stub; any other stub is a `MoveStage` away. What the twin offers beyond the common calls above:

| What | Call |
|---|---|
| Auto functions | `CMD_AUTO_FOCUS_FINE`, `CMD_AUTO_STIG`, `CMD_FOCUS_STIG`; poll `DP_AUTO_FN_STATUS` (set `AP_WD` near the specimen first: they search a narrow range) |
| More detectors | `DP_DETECTOR_TYPE`: ESB, AsB, STEM |
| Twin only | `twin.TwinRandomize(seed)` (new hidden misalignments), `twin.TwinSet("specimen_seed", n)`, `twin.TwinSet("stage_error", True)` / `("drift", True)` (the calibrated stage errors and drift) |

MCP server (port 8001 in EDMORE): `microscope_status`, `smartsem_get`, `list_parameters`, `acquire_image`,
`set_beam`, `set_imaging`, `move_stage`, `auto_function`, `align`, `smartsem_set`, `smartsem_execute`, `ground_truth`,
`column_physics`, `new_misalignment`, `go_to_stub`.

**Computation time:** the harness forms a 1024 × 768 image of a flat specimen in 1-2 s; a 3-D field needs one
convolution per depth-of-field slice and takes 5-15 s (2-core cloud machine). The first image of a new high tension
or condenser setting adds about 0.5 s of ray tracing. The SEM twin grabs a flat 1024 × 768 frame in about a second,
a 3-D scene in 1-10 s.
"""

SEM_CHALLENGES = {
    "S1": dict(folder="sem_resolution_dose", title="GeminiSEM: an image of a given resolution, sampled and dosed right",
               body="""Build a tool that, given a target resolution and a high tension, acquires **one image** of the gold-on-carbon
resolution specimen that

1. **has that resolution**: the probe (diameter d50 at the specimen, including defocus and astigmatism) is no larger
   than the target. The tool chooses aperture, condenser excitation (probe current against probe size) and high-current
   mode, focuses and corrects astigmatism from images;
2. **is sampled at Nyquist**: pixel size between target / 3 and target / 2, by choosing magnification and store;
3. **has enough dose**: a gold / carbon contrast-to-noise ratio of at least 5 per pixel (Rose criterion), by choosing
   dwell time and line averaging, without wasting dose and time.

The tool works from images (and the probe-current read-back) only; it may not read the hidden state.

| Task | High tension | Target resolution | Store |
|---|---|---|---|
| S1-a | 15 kV | 2 nm | 1024 × 768 |
| S1-b | 5 kV | 4 nm | 1024 × 768 |
| S1-c | 15 kV | 10 nm | 2048 × 1536 |

**Score** (`mlm3.sem.score.score_s1(s)`, the last grabbed frame of the session, either option): a passing image scores 1 / (1 + t / 60 s), t the instrument
time from the start (focus series, test images and stage moves included); a failing one 0. Averaged over secret
seeds and tasks.

**Example notebook:** [example.ipynb](example.ipynb), on option A (the SEM twin, default) or option B (the
harness) with the same calls: probe current against probe size (aperture and condenser), a through-focus series,
stigmation, Nyquist sampling and dose, the score."""),
    "S2": dict(folder="sem_3d_surface", title="GeminiSEM: 3-D surfaces: all-in-focus height maps (S2) and 3-D models from tilt series (S3)",
               body="""The challenge has two parts. **S2** asks for an image in focus everywhere and a height map from a top view.
**S3** asks for a full **3-D model** of fully 3-D specimens, from images at several stage tilts and rotations, high
tensions and detectors. S3 is new; see [below](#s3-a-3-d-model-from-tilt-series).

## S2: in focus everywhere, with the height map

Two 3-D specimens are available:

- `tin_balls` (the default): the SEM twin's tin-ball stub, with balls from 7 nm to 8 µm on carbon. Heights vary by
  6-9 µm over a 25 µm field.
- `paper`: handmade **silk paper**, a network of 10-14 µm silk filaments and thin fibrils crossing over each other in
  several layers above open pores, with about 60 µm of relief. The model gives images like the SEM gallery of
  The Paper Project, which shows 100 % silk handmade paper at 100×, 1000× and 2500×; see
  [paperproject.org/semgallery](https://paperproject.org/semgallery/semgallery4c.html) for the experimental images.
  Tasks S2-c and S2-d (`open_session("S2-c", seed)`).

Both specimens carry **fine surface structure at every magnification**, so an algorithm can judge focus on the
surface itself: striations along the filaments, sericin residues, grains on the tin and roughness down to about
10 nm.

Build a tool that acquires an image of a given field that is **in focus everywhere** at a target resolution, and
**keeps the focus information to recover the 3-D surface**: a height for every pixel.

Strategies include:

- focus stacking: frames at several working distances, each pixel taken from the frame where it is sharpest; its WD
  gives its height;
- dynamic focus per region.

The image must be **in focus everywhere and at full resolution**: the task is scored with an aperture of 20 µm or
larger (a run that ends with the 15, 10 or 7 µm aperture scores 0). Stopping down would widen the depth of field,
but at the cost of resolution (and current), so it is not a way out here.

**Optional:** select the ZEISS annular **4-segment backscatter detector** (`set_detector("aBSD")`). Its four segments
see the surface from four directions, so their differences give the surface slopes (shape-from-shading). But each
segment has its own **hidden gain and offset**: calibrate them first (e.g. on a flat region, or by comparing segment
pairs), then combine shading and focus.

All tasks use 2048 × 1536 frames. The target resolution is about twice the pixel. Depth of field is given for the
20 / 10 / 7 µm apertures.

| Task | Specimen | High tension | Field | Pixel | Target resolution | Depth of field | Relief of the field |
|---|---|---|---|---|---|---|---|
| S2-a | tin balls | 15 kV | 25 µm (mag 40 000) | 12.2 nm | 25 nm | 4 / 8 / 12 µm | 6-9 µm |
| S2-b | tin balls | 5 kV | 12.5 µm (mag 80 000) | 6.1 nm | 15 nm | 2 / 4 / 6 µm | 2-7 µm |
| S2-c | silk paper | 15 kV | 201 µm (mag 5 000) | 98 nm | 200 nm | 33 / 65 / 93 µm | about 70 µm |
| S2-d | silk paper | 5 kV | 50 µm (mag 20 000) | 24.5 nm | 50 nm | 7 / 13 / 19 µm | about 60 µm |

**Depth of field is smaller than the structure.** At high magnification the depth of field within the target is
only 2-5 µm with the 20 µm aperture, while the field has 6-9 µm of relief (tin balls) or about 60 µm (paper): no
single frame is in focus everywhere. Focus stacking or dynamic focus is therefore a real trade-off against time and
dose. The example notebook computes the depth of field by bisection over ±1 mm of defocus; the depth of field of the
smaller apertures in the table is for comparison only.

**Training data: collected on the (virtual) microscope.** Collecting the training data is part of this project.
Every specimen seed gives a different, reproducible sample. It covers a whole 12.7 mm stub, with structure from
millimetres down to about 10 nm, so any amount of training data can be acquired from the microscope:

- on either option, the same SmartSEM calls give frames at random positions, magnifications and focus settings,
  and `last_truth(twin)` gives each frame's height and defocus per pixel (practice seeds); the example notebook has
  the loop;
- the twin's eight stubs (calibration grid, tin balls, gold on carbon, silk paper, and the 3-D specimens of S3) and
  any specimen seed; on option B also `mlm3.sem.dataset.fields(n, specimen, seed, mags=...)`.

The digital twin has been shown to respond to API calls as the physical microscope, so tools developed on it can be
moved to the real instrument.

**Deliverable:** the all-in-focus image, the WD (as SmartSEM reports it) at which every pixel was recorded, and a
height map (µm) of the field at the stage position the task gives.

**Score** (`mlm3.sem.score.score_s2(s, height_um, focus_wd_mm)`, against the last grabbed frame, the task field; either option): in-focus fraction (pixels whose probe d50 at
their WD is within the target) × 1 / (1 + height RMS error / 100 nm) × 1 / (1 + t / 600 s); an overall height offset is
not scored.

**Example notebook:** [example.ipynb](example.ipynb), on option A (the SEM twin, default) or option B (the harness)
with the same calls; choose the task at the top. It shows:

- the 3-D field and the depth of field against aperture;
- a focus stack with height from focus, and the score;
- the four aBSD segments and their gain calibration;
- training data from the microscope.

## S3: a 3-D model from tilt series

**Goal: reconstruct the specimen in a region of interest as a 3-D model** (a triangle mesh, or a point cloud) that
opens in a standard 3-D viewer (MeshLab, Blender, ParaView, the Windows 3D Viewer, macOS Preview, or an online
viewer). Formats: **PLY** (ASCII or binary), **OBJ** or **STL**, in µm.

Four fully 3-D specimens, modelled after real SEM images (silica spheres at 50 000×, MgO cubes with their size
histograms, a polycrystalline fracture surface at 5 µm and 2 µm scale bars, raspberry-like particles at 500 nm):

| Task | Specimen | Region of interest | τ | What it is |
|---|---|---|---|---|
| S3-a | `spheres` | 2 µm | 15 nm | SiO2 spheres, 120-300 nm, in hexagonal domains with vacancies, a partial second layer in the hollows; 15 % have a gold core |
| S3-b | `cubes` | 25 µm | 150 nm | MgO cubes, 1-8 µm (lognormal), flat or tumbled, piled; 8 % Cu2O |
| S3-c | `fracture` | 10 µm | 80 nm | fracture surface of polycrystalline Al2O3: grains of 1-4 µm, intergranular facets, cleaved and pulled-out grains, buried ZrO2 inclusions, ZrO2 particles on the facets |
| S3-d | `pollen` | 3 µm | 20 nm | polystyrene spheres, 0.5-0.9 µm, covered with ~50 nm silica spheres and 4 nm AuPd |

```python
s = open_session("S3-c", seed=3)       # the stage starts at the centre of the region of interest, at 0° tilt
s.roi_um                               # where that is on the stub (µm from the stub centre): 0.2-1 mm away
s.goto_region(tilt_deg, rot_deg)       # back to the region after a tilt / rotation, and focus on it
```

**The specimens are fully 3-D.** The beam is cast through the scene, so a tilted view shows the sides of the
spheres, cubes and grains, what hides behind them, and the larger range of depth along the tilted surface. The
twin's models are solid objects: round particles are full spheres (the tin balls of S2 too), the paper's fibres are
cylinders, the cubes are cubes, and the pollen-like particles are nearly perfect spheres carrying nearly perfect
smaller spheres. A reconstruction can only recover what the beam sees, and it is scored only on that (the truth is
the surface seen from tilts of 0, 30 and 60° and 8 rotations). Every surface carries a multiscale texture for judging
focus: fine roughness from 2 pixels upwards mixed with a few larger bumps and pits (about 1/8 and 1/25 of the
object), and it blurs out of focus like the rest: each pixel is blurred at its own defocus.

**Stage tilt and rotation** (`MoveStage(x, y, z, t, r)`, tilt −4 … 70°) pivot about the centre of the stub surface,
the stub's centre on the holder (`s.pivot_mm()`). The region of interest is 0.2-1 mm from that pivot, so it moves
sideways and changes working distance when you tilt. The stage turns the specimen by −R (the calibrated sense),
then tilts it about the x axis: a point (x, y) from the pivot at height z, turned to (u, v), is seen at stage
(x0 + u, y0 + v cos T − z sin T), and it rises by v sin T + z cos T towards the gun (`mlm3.sem.region_view`):
re-centre and re-focus after every tilt (`s.goto_region`). The image is turned against the stage axes by
`image_angle_deg(twin)`; `mlm3.sem.view_to_region` maps pixels with known heights into the region frame. Tilt and rotation can be combined with the 4-segment aBSD.

**Contrast and the high tension.** The images come from the same signal models as the twin's:

- InLens (SE1): secant law of the local tilt, edge brightening, material yield;
- SE2 (Everhart-Thornley): SE2 from backscattered electrons, shadowing towards the detector;
- aBSD: backscatter yield η(Z) (Reuter), tilt law of Arnal et al.; each segment sees the surface from its azimuth,
  with shadowing; the segments have hidden gains and offsets.

The **information depth of backscattered electrons grows with the high tension** (0.15 × the Kanaya-Okayama range per
layer). At 1 kV the image shows the surface and its coating; at 15-20 kV gold cores in the silica spheres and the
ZrO2 inclusions under the alumina show through (Boughorbel et al. 2012). Low kV, on the other hand, gives a larger
probe. Both can be used: low kV for the surface, high kV for what lies below it.

**Score** (`mlm3.sem.score.score_s3(s, "model.ply")`, either option): the model is compared with the true surface, sampled as
it is seen from tilts 0, 30 and 60° at eight rotations. Coordinates: µm, x and y along the stage axes at zero tilt and
rotation, relative to the centre of the region of interest; z up. The overall position is not scored: the best
translation is found first. Then

- precision P = fraction of the model within τ of the true surface,
- recall R = fraction of the true surface within τ of the model,
- F = 2PR / (P + R), and **score = F × 1 / (1 + t / 1800 s)**, t the instrument time.

A height map from a top view (S2's method) reaches only part of the recall, because it misses the sides and what lies
under overhangs (spheres, tumbled cubes, pulled-out grains). Tilt series recover them.
`mlm3.sem.score.heightmap_mesh(height_um, pixel_um, "model.ply", angle_deg=image_angle_deg(twin))` turns a height
map into a mesh in the stage frame.

**Methods** that transfer to the real GeminiSEM 500 once the twin is calibrated to it:

- stereo pairs and tilt series: stereophotogrammetry (Tondare et al. 2017), multi-view stereo, structure from motion;
- shape from shading with the four aBSD segments (Reimer, Böngeler & Desai 1987; Paluszyński & Słówko 2005), with
  the segment gains calibrated, for example at known stage tilts on a flat region;
- depth from focus (S2), which fixes the absolute heights;
- learned reconstruction trained on data collected from the twin (any number of seeds and views, with truth);
  neural fields have been used for 3-D SEM (NFH-SEM, arXiv 2508.04728).

**Literature on the image model** (the twin's `sem_twin/scene3d.py`):

- H. Seiler, J. Appl. Phys. 54, R1 (1983): secondary electron emission; secant law.
- L. Reimer, *Image Formation in Low-Voltage Scanning Electron Microscopy*, SPIE (1993); L. Reimer, *Scanning
  Electron Microscopy*, Springer (1998).
- F. Arnal, P. Verdier, P.-D. Vincensini, C. R. Acad. Sci. Paris 268, 1526 (1969): backscatter coefficient against
  tilt.
- K. Kanaya, S. Okayama, J. Phys. D 5, 43 (1972): electron range.
- J. I. Goldstein et al., *Scanning Electron Microscopy and X-Ray Microanalysis*, 4th ed., Springer (2018):
  information depth of BSE and SE.
- F. Boughorbel, X. Zhuge, P. Potocek, B. Lich, Microsc. Microanal. 18 (S2), 560 (2012): depth from the variation of
  the landing energy.
- L. Reimer, R. Böngeler, V. Desai, Scanning Microsc. 1, 963 (1987): shape from shading with several detectors;
  J. Paluszyński, W. Słówko, Vacuum 78, 533 (2005).
- P. Cizmar, A. E. Vladár, B. Ming, M. T. Postek, Scanning 30, 381 (2008): ARTIMAGEN; P. Cizmar, C. G. Frase,
  H. Bosse (2013): fast 3-D SEM simulation.
- J. S. Villarrubia, V. N. Tondare, A. E. Vladár, Proc. SPIE 9778, 977809 (2016): virtual rough samples.
- L. van Kessel, C. W. Hagen, SoftwareX 12, 100605 (2020): Nebula, GPU Monte Carlo (for calibrating the yields).
- V. N. Tondare, J. S. Villarrubia, A. E. Vladár, Microsc. Microanal. 23, 967 (2017): 3-D from SEM
  stereophotogrammetry.

**Training data** come from the microscope as in S2: every seed is another sample, and both options give the true
surface point and normal seen by every pixel (`last_truth(twin)["world_nm"]`, `["normal"]`, practice seeds). The
specimens are on the second row of stubs of the twin's holder.

On option A, `open_session(task, seed, stage_errors=True)` adds the twin's calibrated stage errors (tens of µm on
moves of 0.1-1 mm) and drift, as on the real GeminiSEM: then re-centre each view by image registration.

**Example notebook:** [example_3d_model.ipynb](example_3d_model.ipynb), on option A (the SEM twin, default) or
option B (the harness) with the same calls. It shows:

- the region at 0°, 30°, 60° tilt and 45° tilt with 90° rotation, re-centred and re-focused after each move;
- the surface sensitivity at 1 and 20 kV;
- the four aBSD segments and a shape-from-shading height map;
- the model as a mesh (PLY), viewed in 3-D and scored."""),
}


def sem_readme(task):
    C = SEM_CHALLENGES[task]
    head = f"""# {C['title']}

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

{C['body']}
"""
    return head + SEM_SETUP + SEM_API.format(task=task) + SEM_MODEL + SEM_TWIN_API


if __name__ == "__main__":
    for lev, L in TITAN_LEVELS.items():
        d = ROOT / L["folder"]; d.mkdir(exist_ok=True)
        (d / "README.md").write_text(titan_readme(lev), encoding="utf-8")
    for t, C in SEM_CHALLENGES.items():
        d = ROOT / C["folder"]; d.mkdir(exist_ok=True)
        (d / "README.md").write_text(sem_readme(t), encoding="utf-8")
    print("written")
