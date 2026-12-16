# Consolidated zone-axis model (from josh)

**This is the consolidated version from josh**: one solution for MLM3 challenge 3.11 (`tem_zone_axis`) that combines
josh's pipeline (`zone_axis/` on branch `josh`) with the best parts of Xiangchao's method (indexed whole-pattern
orientation fit, prior state checks, final identity check), with credit to Xiangchao for the ported code
(`zalib/index.py`).

Run it the same way as josh's solution:

```bash
source consolidated/env.sh headless        # or: source consolidated/env.sh   (app twin, 7524)
$PY consolidated/dev_run.py --sample Au_on_holey_carbon --seed 31 --out ~/mlm3/runs/cons    # changes that twin
cd MLM3_Challenges && $PY -m mlm3.zone_axis ../consolidated/solution.py --port $TWIN_PORT --out ~/mlm3/runs/<name>
```

## What comes from where

| Step | Source | Why this one |
|---|---|---|
| Column alignment by screen current (C2 70 um, gun tilt, C2 aperture walk, gun shift, condenser stigmator, objective aperture) | josh | ~13 s, measured, no camera frames; Xiangchao's takes ~190 s |
| Eucentric height, pivots, beam refresh | josh | ~20 s together |
| Particle search and centring 46 -> 94 -> 200 -> 330 kx | josh | ~9 s |
| Nano-beam diffraction set-up, dose prediction (no beam stop), exposure checks | josh | the camera is never above 45 % of its damage rate |
| Zone-axis loop: joint Laue fit of 5/9 patterns, lattice lock, follow/relocate | josh | 0.3-1.5 mrad at the end, 15-50 s |
| **Indexed fallback** (far crystal, no axis within reach, poor or high-index end): whole-pattern fit of two patterns 2 deg apart; at a high-index axis the orientation straight from the locked lattice | **Xiangchao** (fit), josh (lattice) | names every counted zone axis (\|uvw\| <= 3) from the specimen's phase; josh's loop alone abandons crystals > ~30 mrad off |
| **Prior state check before each stage** (mode, screen, beam stop, blank, C2; beam current +-25 % before the search) | **Xiangchao** (adapted) | catches a column that moved; realigns once |
| **Final centre check** (one frame before the HRTEM record) | **Xiangchao** idea, josh's detector | the crystal is in the picture, or the blob is centred |
| **Stage settling** after every move and tilt | new | read-back polled to target and steady; fixed waits for a real column |
| **Search profiles by specimen** (Ag prisms: found by their outline, carbon knots < 30 nm ignored) and the outline detector as a fallback at search magnifications | new (josh's detectors) | Ag scored 0 for every pipeline: 8 nm plates show only an outline |

Xiangchao's own search/centring (NCC identity, StageMap), Thon-ring astigmatism and tilt-in-small-steps are not used:
they are robust but slow (t ~ 470-620 s per specimen), and josh's equivalents reach the same tolerances in seconds
on the twin. They remain the natural next additions for a real column (see "Real-microscope notes").

## The points asked for

### 1. The C2 bug in the twin's auto aligner
`EDMORE/vendor/talos-twin/tem_twin3/autoalign.py`, `AutoAligner.step_beam`: on the first pass `best` is assigned
inside the `try`; if the first `spread_c()` already raises `TypeError` (spread beam clipped by the aperture) the
`except` uses `best[1]` before it exists and the step dies with `UnboundLocalError` instead of restoring the C2
position. Neither josh nor this model calls the AutoAligner (grep: no `AutoAligner`/`run_auto` use), so it does
not affect the score: C2 is centred by our own aperture walk on the screen current (`align.Column.c2_aperture`,
tolerance 100 nm on the beam-centre shift between crossover and spread). The twin code was not changed (the
judges' twin is upstream EDMORE); the fix, if wanted, is one line before the loop:
`best = (float("inf"), c2.position)`.

### 2. Is the particle in the centre, and does it stay there?
- Search: blob detection at 46 kx, then three refinements at 94 / 200 / 330 kx (`stages.find_and_centre`,
  tolerance 3 % of the field, accepted at 20 %).
- During diffraction: before every pattern series the nano-beam is aimed at the particle where the last frame saw it
  (`relocate`), and after tilts the crystal is followed by its own lattice (`follow`, rings at 16/32/48 nm) and the
  beam put on the crystal by its Bragg signal (`centre_on_crystal`, 8 nm steps).
- At the end: the place of the crystal under the beam is turned into an image shift (`6b_centre_crystal`), and
  **new** a check frame (`6c_verify_centre`) confirms a particle lies within half its size (>= 8 nm) of the centre;
  otherwise the blob is centred by image shift (`6b_recenter`, `6c_centre_image_shift`, 2 nm).
  The score's limit is 0.25 of the 660 kx field (~22 nm).

### 3. The 20-step alignment SOP: what is kept, what is left out
| SOP step | Here | Reason |
|---|---|---|
| 1-5 vacuum, holder, HT, valves, beam on | harness / `safe_start` | done by the harness |
| 6 gun tilt | kept (parabola vertex, ~20 readings) | the current and the beam centre depend on it |
| 7 C2 aperture size | kept (70 um) | current for search frames |
| 8 C2 aperture centring | kept (walk) | spread beam stays centred over intensity |
| 9 gun shift (spot 1 <-> 9) | kept | the nano-beam (spot 9) lands where spot 1 is |
| 10 condenser stigmator | kept | round nano-beam: a clean diffraction disc |
| 11 beam shift / centre | kept (refresh after height) | |
| 12 eucentric height | kept (walk under tilt) | tilting must not move the particle away |
| 13 pivot points | kept | beam tilt for the rotation centre must not shift the beam |
| 14 rotation centre | kept, from the pattern (null tau) | the vendor routine made it worse on the twin |
| 15 diffraction pattern centring | **left out** (`do_centre_pattern = False`) | the image-shift coils also move the beam off the particle here; the fit uses the known beam centre |
| 16 objective aperture centring | kept (~0.6 s) | cheap; lattice images need it centred |
| 17 focus on the particle | kept (fine height 330 kx +-5 deg) | |
| 18 objective astigmatism (Thon rings) | **left out** | the score's focus factor uses the defocus only; Xiangchao's Thon fit costs ~60 s (the first step to add on a real column) |
| 19 coma-free alignment | **left out** | not scored; beam tilt nulled from the pattern instead |
| 20 Scherzer defocus, record | kept | focus factor 0.94-1.0 |

### 4. Tolerances per step (and whether they can be tightened)
| Step | Tolerance | Comment |
|---|---|---|
| Gun tilt | vertex of a parabola fit, 0.004 | at the noise of 20 readings |
| C2 aperture | 100 nm beam-centre shift | far below what the nano-beam notices |
| Gun shift | 3 nm spot1-spot9 | |
| Condenser stigmator | 6e-5 | |
| Pivot points | 1 nm | |
| Eucentric height | ~20 nm after the walk, then fine height | |
| Particle centring | 3 % of the field (330 kx: ~11 nm), final image shift 2 nm | |
| Zone axis | done at 0.5 mrad (nine-pattern), "ok" below 4 mrad | score falls 10 %/mrad; the end is 0.3-1.5 mrad |
| **Indexed fallback** | fit cost < 0.8 (good fits 0.01-0.6), move <= 20 deg, <= 90 s | the josh loop finishes at the predicted axis (no blind far search inside it) |
| **"High-index" rule** | now the indexed zone: rejected only if max \|uvw\| > 3 | was: < 9.5 lattice points in 23.6 mrad, which also rejected counted axes such as Au [113]; falls back to the count when the phase is unknown (nanotubes) |
| Stage settle | 5 nm (xy), 0.02 deg (tilt), timeout 5 s | |
| State check | beam current +-25 % of the reference | as Xiangchao |
| Camera | peak < 45 % of the damage rate, 40 % of the full well | predicted, not tested |

### 5. Comparison with prior checks (thresholds per stage)
`zalib/checks.py` logs one line per stage (`state check`): projector, screen, beam stop, blank, C2 against the
reference taken after the column alignment (`1b_state_reference`). Before every particle search the beam current at
the reference condition must be within +-25 %; otherwise the column alignment runs again once and a new reference is
taken. Inside the zone-axis loop the thresholds are josh's: fit score >= 0.72, an estimate that grows by > 20 % is
undone, nine-pattern confirmation below 0.5 mrad, two estimates averaged when they agree within it.

### 6. Stage movement: waiting for the microscope, not the twin
`Scope.move_xy / move_z / tilt_to` now call `Scope.settle`: the stage read-back is polled (50 ms) until it is at the
target and steady (two reads agree), up to `ZA_SETTLE_TIMEOUT_S` (5 s). On the twin that is one read. For a real
column set fixed waits per move, e.g.

```bash
export ZA_SETTLE_XY_S=0.5 ZA_SETTLE_TILT_S=1.0
```

The approach direction is always the same (+x/+y, +alpha/+beta preload) so backlash is taken up at the target.
The total settle time is logged (`sc.settle_s`).

## Real-microscope notes
- Settle waits as above; thermal drift after large tilts is handled by `relocate` / `follow` already.
- The beam stop is not used: the dose is predicted from the screen current. Keep the 45 % margin on a real camera.
- Xiangchao's Thon-ring astigmatism is the step to add for a real objective lens.

## Files
- `zalib/index.py`: Xiangchao's lattice, structure factors, dynamical two-beam whole-pattern fit (ported), plus
  hematite, the phase map for all eight specimens and the adapter for josh's patterns (lattice origin = transmitted
  beam + tau).
- `zalib/nanobeam.py`: `rescue()` and `index_view()` (new), hooked into `run()` and `run_needle()`.
- `zalib/checks.py`: prior state checks (new).
- `zalib/scope.py`: stage settling (new).
- `zalib/stages.py`: `verify_centre`, search profiles and the outline fallback (new).
- `scripts_dev/probe_search.py`: development probe (uses ground truth; not part of the solution).
- `zalib/pipeline.py`: the checks, the reference, the centre check.
- Everything else as on branch `josh`.

## Results
See `RESULTS.md`.
