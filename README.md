# Microscopy-Hackathon-OSU-2026

**MLM3 challenge 3.11 (`tem_zone_axis`): autonomous nanoparticle search and zone-axis alignment** on the EDMORE TEM
twin, using vendor AutoScript calls only.

From a misaligned column and a randomly tilted specimen, `run()` aligns the column, sets the eucentric height, finds
a crystalline particle and centres it, tilts it onto a low-index zone axis using nano-beam diffraction, and records an
HRTEM image at Scherzer defocus. It uses no ground truth.

## Quick start for new users

### 1. Requirements
- Python 3.10 or newer, with `numpy`.
- The TEM twin and its AutoScript client. Follow the setup in the
  [MLM3_Challenges README](https://github.com/christophys/MLM3_Challenges/tree/main/tem_zone_axis):
  ```sh
  git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
  git clone https://github.com/ben-mengz/EDMORE ../EDMORE      # or set $EDMORE
  pip install -r requirements.txt
  pip install ../EDMORE/vendor/talos-twin/wheels/*.whl         # AutoScript client for the TEM twin
  playwright install chromium
  ```
- A running twin. The Microscopy Hackathon 3 app starts one with AutoScript on port 7524, which is the default.
  A twin started some other way works too; pass its port with `--port`.

### 2. Get this solution
```sh
git clone https://github.com/OSU-Hackathon/Microscopy-Hackathon-OSU-2026.git
```
Nothing needs installing: `solution.py` adds its own folder to `sys.path`, so `zalib/` is found wherever the repo is
cloned.

### 3. Run it (from the `MLM3_Challenges` folder)
```sh
# one specimen (practice; about 1.5-4.5 min)
python -m mlm3.zone_axis /path/to/Microscopy-Hackathon-OSU-2026/solution.py --samples MgO_cubes_on_lacey --seed 27

# the full test: all eight specimens, specimen i prepared with seed + i (about 25-35 min)
python -m mlm3.zone_axis /path/to/Microscopy-Hackathon-OSU-2026/solution.py --seed 2026
```

| Option | Meaning |
|---|---|
| `--samples NAME ...` | Only these specimens: `Au_on_holey_carbon`, `MgO_cubes_on_lacey`, `MgO_small_cubes`, `FeOx_core_shell`, `nanotubes_on_lacey`, `needles_on_holey`, `Ag_nanoprisms`, `MgO_Au_ZnO_powder`. The others count as 0 in the printed total |
| `--seed N` | The random misalignment, stage position and tilt (default 2026) |
| `--port N` | The twin's AutoScript port (default 7524) |
| `--out DIR` | Where the HRTEM images (`.npy`) and `result.json` are written (default `zone_axis_runs`) |
| `--beta-z UM` | Give the beta tilt axis its own eucentric height (robustness test; not used in scoring) |

**Warning:** each run loads a new specimen and misaligns the twin's column. Don't run two at once on the same twin.

### 4. Reading the output
- A time-stamped log line for every stage (`[ 14.2s] column aligned`, `zone axis it=2 ... mis_mrad=0.4`, ...).
- One JSON line per specimen: `found`, `misorientation_mrad`, `zone_axis`, `focus`, `camera`, `seconds`, `score`.
- Then the total: the mean over all eight specimens, so a single-specimen practice run prints about score/8.

### 5. Development tools (optional)
`dev_run.py` prepares one specimen like the test, runs the pipeline, and prints the twin's ground truth after each
stage (the pipeline itself never sees it). It needs `MLM3_Challenges` on the path:
```sh
MLM3=/path/to/MLM3_Challenges TWIN_PORT=7524 python dev_run.py --sample MgO_small_cubes --seed 11 --out runs/dev
```
The `scripts_dev/` probes are one-off diagnostics used while developing; [RESULTS.md](RESULTS.md) says what each
finding led to. Settling times can be changed for a slower real stage with `ZA_SETTLE_XY_S`, `ZA_SETTLE_TILT_S` and
`ZA_SETTLE_TIMEOUT_S` (seconds), and `ZA_DEBUG_DIR=<folder>` keeps frames from failed centring attempts.

### Troubleshooting
| Symptom | Cause |
|---|---|
| `ModuleNotFoundError: autoscript_tem_microscope_client` | The AutoScript wheel isn't installed in this Python (step 1) |
| `ModuleNotFoundError: mlm3` | The command wasn't run from the `MLM3_Challenges` folder |
| Connection refused | No twin on that port: start the app, or pass `--port` |
| A specimen scores 0 with `found: false` | The search missed or lost the particle (most often Ag prisms or nanotubes; see Results) |

## How it works

| Stage | What it does | Typical time |
|---|---|---|
| Column alignment | Measured from the screen current, with no camera frames: gun tilt (parabola vertex), C2 aperture 70 µm and its centring walk, gun shift (spot 1 to spot 9), condenser stigmator, objective aperture | ~13 s |
| Eucentric height, pivots | Particle walk under alpha tilt at 9.5 and 23 kx, then pivot points and a beam refresh | ~20 s |
| Prior state checks | Mode, screen, beam stop, blanker, C2 and beam current are checked before each stage, with one realignment if the column moved | < 1 s each |
| Particle search | Blob detection at 46 kx, falling back to wide 23 kx tiles. Each specimen has a search profile: Ag prisms are found by their Fresnel outline, and carbon knots are ignored | ~10-60 s |
| Centring | 94, 200 then 330 kx, to 3 % of the field | ~10 s |
| Fine height | Focus on the particle at 330 kx (±5° frames) | ~10 s |
| Zone axis | Nano-beam diffraction with a predicted safe dose. A joint Laue fit of 5 or 9 patterns locks the lattice, then the crystal is followed and the beam kept on it until the misorientation is 0.3-1.5 mrad | 15-50 s |
| Indexed rescue | When the crystal is far off, no axis is within reach, or the axis is high-index: a whole-pattern fit of two patterns 2° apart, using the specimen's phases, names every counted zone axis (\|uvw\| ≤ 3) and tilts to the nearest. For FeOx core-shell it targets the shell's cube axes, which are core axes whatever the core variant, anywhere in the goniometer's range (tilts up to ~60°). If no axis is confirmed, it moves on to another particle (up to 4) | when needed |
| Final record | The crystal is centred by image shift, a check frame confirms it, then HRTEM at Scherzer defocus | ~5 s |

The camera is never driven above about 45 % of its damage rate, so no frame is a damage risk.

## Results (betaZ = 0, the scoring condition)

The score per specimen is found × images × (1 − θ/10 mrad) × focus × camera / (1 + t/1800).

| Specimen | Typical score | Reliability over test seeds |
|---|---|---|
| MgO cubes on lacey carbon | 0.84 | 100 % |
| MgO small cubes | 0.84 | 100 % |
| MgO/Au/ZnO powder | 0.82 | 100 % |
| Au on holey carbon | 0.79 (5-seed mean) | 5/5 after the zone-naming fix |
| Ag nanoprisms | 0.76-0.82 when found | ~70 % |
| Needles on holey carbon | 0.51 | ~78 % |
| FeOx core-shell | 0.81 when the shell locks | 1 of 3 seeds: often no particle locks a shell lattice |
| Nanotubes on lacey carbon | 0 | open: the 3 nm tubes are not found by the search |

Most runs take 200-270 s per specimen. [RESULTS.md](RESULTS.md) has the full log of test runs and fixes.

The solution also holds up when the beta axis is not eucentric (`--beta-z 10`). Each tilt axis gets its own height
correction, but that condition is not scored.

## Files

| Path | Contents |
|---|---|
| `solution.py` | `run(microscope, sample, out_dir)`, the entry point the harness calls |
| `zalib/` | The pipeline: `align.py` (column), `stages.py` (height, search, centring, fine height), `nanobeam.py` (diffraction and zone-axis loop), `index.py` (lattices, indexed fit, zone naming), `checks.py` (prior state checks), `scope.py` (AutoScript wrapper), `pipeline.py`, plus `diffraction.py`, `imaging.py` and `needle.py` (needle-specific handling) |
| `dev_run.py`, `scripts_dev/` | Development only: a single-run driver and probes that read the twin's ground truth. `run()` never uses them |
| `RESULTS.md` | Test runs, failures found and fixes, by date |

## Team

- **Joshua Maile**: the core pipeline (column alignment by screen current, height, search and centring, the nano-beam zone-axis
  loop), the consolidation and testing.
- **Xiangchao Ma**: the indexed whole-pattern orientation fit (`zalib/index.py`), the prior state checks and the final
  centre check, ported from his method. His square-net idea for FeOx was also tested.
- **Wayland Fung**: a CNN approach to particle recognition (MgO) and a faster pivot-point step.
- **Galileo Resca-Candini**: an independent pipeline with a diffraction-pattern indexer and FFT analysis, used in the comparisons
  that shaped this version.
