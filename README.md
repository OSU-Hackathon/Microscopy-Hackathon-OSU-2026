# Microscopy-Hackathon-OSU-2026

**MLM3 challenge 3.11 (`tem_zone_axis`): autonomous nanoparticle search and zone-axis alignment** on the EDMORE TEM
twin, using vendor AutoScript calls only.

From a misaligned column and a randomly tilted specimen, `run()` aligns the column, sets the eucentric height, finds
a crystalline particle and centres it, tilts it onto a low-index zone axis using nano-beam diffraction, and records an
HRTEM image at Scherzer defocus. It uses no ground truth.

## Running it

Set up the challenge repo, EDMORE and the AutoScript client as described in the
[MLM3_Challenges README](https://github.com/christophys/MLM3_Challenges/tree/main/tem_zone_axis). The solution needs only
`numpy` and the AutoScript client. Then, from the `MLM3_Challenges` folder:

```sh
python -m mlm3.zone_axis /path/to/this/repo/solution.py --samples Au_on_holey_carbon   # one specimen
python -m mlm3.zone_axis /path/to/this/repo/solution.py --seed 2026                    # all specimens
```

`solution.py` adds its own folder to `sys.path`, so `zalib/` is found wherever the repo is cloned.

## How it works

| Stage | What it does | Typical time |
|---|---|---|
| Column alignment | Measured from the screen current, with no camera frames: gun tilt (parabola vertex), C2 aperture 70 µm and its centring walk, gun shift (spot 1 to spot 9), condenser stigmator, objective aperture | ~13 s |
| Eucentric height, pivots | Particle walk under alpha tilt at 9.5 and 23 kx, then pivot points and a beam refresh | ~20 s |
| Prior state checks | Mode, screen, beam stop, blanker, C2 and beam current are checked before each stage, with one realignment if the column moved | < 1 s each |
| Particle search | Blob detection at 46 kx, falling back to wide 23 kx tiles. Each specimen has a search profile: Ag prisms are found by their Fresnel outline, and carbon knots are ignored | ~10-60 s |
| Centring | 94, 200 then 330 kx, to 3 % of the field. A pick too far off for the 94 kx window is centred at 46 kx first | ~10 s |
| Fine height | Focus on the particle at 330 kx (±5° frames) | ~10 s |
| Zone axis | Nano-beam diffraction with a predicted safe dose. A joint Laue fit of 5 or 9 patterns locks the lattice, then the crystal is followed and the beam kept on it until the misorientation is 0.3-1.5 mrad | 15-50 s |
| Indexed rescue | When the crystal is far off, no axis is within reach, or the axis is high-index: a whole-pattern fit of two patterns 2° apart, using the specimen's phases, names every counted zone axis (\|uvw\| ≤ 3) and tilts to the nearest. If no axis is confirmed, it moves on to another particle (up to 4) | when needed |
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
| Ag nanoprisms | 0.67-0.82 when found | ~75 % |
| Needles on holey carbon | 0.51 | ~78 % |
| FeOx core-shell | 0 | open: the particles reached are 35-45° from a counted core axis |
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

- **Josh**: the core pipeline (column alignment by screen current, height, search and centring, the nano-beam zone-axis
  loop), the consolidation and testing.
- **Xiangchao**: the indexed whole-pattern orientation fit (`zalib/index.py`), the prior state checks and the final
  centre check, ported from his method. His square-net idea for FeOx was also tested.
- **Wayland**: a CNN approach to particle recognition (MgO) and a faster pivot-point step.
- **Galileo**: an independent pipeline with a diffraction-pattern indexer and FFT analysis, used in the comparisons
  that shaped this version.
