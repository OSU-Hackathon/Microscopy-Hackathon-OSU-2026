# Titan column, level 3: the whole column, with hysteresis

Challenge 2.4 of the ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

You get a Titan 300 TEM column whose **as-built** geometry is hidden; the design drawing is public. Drive the lenses
and deflectors one by one, record camera images of a calibration specimen, and find out where the elements really
are and how strong they are. Say which of these properties can be determined well, only coarsely, or not at all.

**Hidden at this level:** L2 plus C1 and C2 (position, half-width, gain), the height of the C2 aperture, the gun deflector (position, gain, rotation), and the hysteresis of every lens (the field is higher by this fraction after the excitation was raised, lower after it was lowered): 52 parameters. Everything else is exactly the nominal design
(EDMORE `vendor/talos-twin/nexus/titan_3217_tem.yaml`, the column of the TEM twin).

**How far you can get:** 37 well, 10 coarse, 5 not identifiable (C1 and C2 positions, C2 gain, C2-aperture height, gun-deflector position) with the default design of 87 settings (EDMORE `challenges/column-reverse-engineering/reference/identifiability_L3.json`). Better experiments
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

## Free lens control: one command set on option A and option B (what your solution may call)

AutoScript has no call for single lens currents; the TEM twin offers them through its configuration key
`twin.column` (the column oracle behind the twin's camera). Option B answers the same key in-process:

```python
from mlm3.column_oracle.twin import open_titan, ColumnControl
twin = open_titan("L3", seed=3)       # option A (the TEM twin over AutoScript) if it runs, else option B
cfg = twin.service.autoscript.server.configuration
cfg.get_value('twin.column={"lens": {"intermediate_lens": 0.95}}')        # the raw call, the same on both options
img = twin.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.01)   # .data, pixel size in .metadata
col = ColumnControl(twin)                  # the twin.column calls wrapped: the methods below
```

The same column is also served on its own (`python -m mlm3.column_oracle.server --level L3 --seed 3`, port
8790, `mlm3.column_oracle.client.ColumnClient`) and in-process (`mlm3.column_oracle.ColumnOracle`), with the same
methods.

| Call | Arguments | Effect / returns |
|---|---|---|
| `info()` | | level, seed, acquisition budget, images taken (`acquisitions`), budget used (`budget_used`, in full acquisitions), camera |
| `elements()` | | every controllable element: name, kind (lens, deflector, aperture), command range, present value, whether it is hidden at this level |
| `nominal()` | | the public design: position (`z_mm` from the source), Glaser half-width (`half_width_mm`), nominal gain, deflector gain (`gain_mT_per_unit`) and rotation, aperture position and size |
| `hidden_parameters()` | | `{element: [parameter, ...]}`: what you have to estimate at this level |
| `set_lens(name, excitation)` | lens name; excitation 0-2 | excitation relative to the nominal design (1.0 = the setting that focuses the nominal column for TEM imaging, about 1100x on the camera). Lenses: `c1_lens`, `c2_lens`, `c3_lens`, `mini_condenser`, `objective_lens`, `diffraction_lens`, `intermediate_lens`, `projector_lens_1`, `projector_lens_2` |
| `set_deflector(name, x, y)` | deflector name; x, y in units (±10) | current of a dipole deflector, one unit = nominally 0.1 mT. Deflectors: `gun_deflector`, `beam_deflector_upper`, `beam_deflector_lower`, `image_deflector_upper`, `image_deflector_lower` |
| `set_specimen(inserted)` | bool | calibration specimen in or out: cross grating, 463 nm period, bars 35 % wide, on a gold [001] film that sends 25 % of the electrons into the four {200} reflections |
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

## Submission and scoring

**Your solution is a program the organisers run.** Start from [solve.py](solve.py) and keep its command line.
For the final evaluation the organisers start the column-oracle server with a secret seed (1000 or above) and the
budget, and run, for **3 secret seeds per level** and every level you enter:

```sh
python solve.py --level L3 --seed <secret> --url http://127.0.0.1:8790 --out L3_<secret>.json --team "name"
```

Your program talks to the column only through the calls above and writes one JSON per level and seed, with every
hidden parameter as `[value, 1-sigma]`, your verdict per parameter (`well`, `coarse` or `not` identifiable, from your
own posterior: σ / prior σ below 0.10, 0.10-0.50, 0.50 or more) and the full acquisitions used. `--local` runs the
oracle in-process for practice; as it comes, the template submits the public design with the prior uncertainty
(score about 0.4). A submission looks like this:

```json
{"team": "name", "level": "L3", "seed": 3, "acquisitions": 812,
 "estimates": {"intermediate_lens": {"z_mm": [1157.2, 0.3], "half_width_mm": [5.18, 0.05], "gain": [1.075, 0.002]}},
 "identifiability": {"intermediate_lens.z_mm": "well"}}
```

`python -m mlm3.column_oracle.score submission.json` (practice seeds). Per parameter: accuracy = max(0, 1 − |error| /
prior σ) and the interval score of your ±2σ interval (honest, narrow uncertainties score best). Total = 0.6 × mean
accuracy + 0.4 × mean interval score, averaged over the 3 secret seeds of the level; each level is scored separately,
ties are broken by the full acquisitions used. Submitting the nominal design
scores about 0.4. The identifiability map is compared with the organisers' Cramér-Rao reference and judged by the jury.
Prior σ: positions 2 mm, field half-widths 15 %, lens gains 5 %, deflector gains 10 %, coil rotations 5°, hysteresis
0.2 % (cut at 2.5σ).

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
