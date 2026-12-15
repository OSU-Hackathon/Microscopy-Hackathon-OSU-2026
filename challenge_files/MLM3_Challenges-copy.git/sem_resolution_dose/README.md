# GeminiSEM: an image of a given resolution, sampled and dosed right

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

Build a tool that, given a target resolution and a high tension, acquires **one image** of the gold-on-carbon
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
stigmation, Nyquist sampling and dose, the score.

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

## One command set: the SmartSEM Remote API on option A and option B

```python
from mlm3.sem import open_session, grab, last_truth, set_kv, move_stage
s = open_session("S1-a", seed=3)       # option A (EDMORE's SEM twin) if it runs, else option B (the harness)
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
| twin only (practice) | `twin.TwinColumn({...})` (probe for any setting: current, d50, alpha), `twin.TwinProbe([defocus_m])` (d50 now, with the hidden astigmatism), `twin.TwinTruth()`, `last_truth(twin)`: the last grabbed frame's truth with per-pixel maps (material, height_nm, wd_true_m, clean electrons, and on 3-D scenes world_nm, normal) |

The harness's own Python calls (`mlm3.sem.GeminiSEM`: `set_eht`, `set_condenser`, `acquire`, ...) remain available
behind option B (`s.sem`), but a solution written with the SmartSEM calls above runs on both options and on the real
instrument.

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
