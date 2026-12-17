# Pivot-point time save

A faster version of the column-alignment pivot-point step (`zalib/align.py`, `Column.pivot_points`). It does the
same calibration to the same precision, and the step went from **26–158 s (mean 94 s) to 13 s** in a paired test on
MgO_cubes_on_lacey. It is applied as a wrapper (`pivot_wrapper.py`): `consolidated/` itself is unchanged.

## What the pivot-point step does

The pipeline tilts the beam on purpose: `NanoBeam.null_tau` uses beam tilt (up to ~5 mrad) to put the diffraction
pattern's rotation centre right, and the zone-axis work relies on that. Ideally a beam tilt swings the beam about a
fixed point on the specimen (the *pivot point*), so the beam stays where it is and only its angle changes. If the
pivot points are off, tilting also shifts the beam sideways. At the 100–230 nm per mrad seen at the start of runs,
a 5 mrad tilt moves the beam 0.5–1 µm, far off a 15–40 nm particle under a 12 nm probe.

The step (SOP 13) calibrates the pivot-point settings so that the sideways movement is under 1 nm per mrad. It
runs once per specimen, after the eucentric-height step (`Column.after_height`), before any particle is looked at,
so it applies to every specimen.

For each axis (x, then y):

1. Wobble the beam tilt to +w and −w (w = 0.5 mrad) and measure how far the beam moves on the screen.
2. Nudge the pivot setting by 0.3 along each of its two components and repeat the wobble: this gives the 2×2
   response of the movement to the setting.
3. Solve for the setting that cancels the movement and apply it.
4. Refine with a larger wobble (2.5 mrad), up to twice, until the movement is under 1 nm/mrad.

## Why the original is slow

The beam position is measured by screen current. A cheap measurement (`BeamTrack.measure`, about 10 readings)
parks the beam at the half-current points of its edges and reads how far each edge has moved. It works only while
the beam has moved less than the width of its edge (the *flank*) from the tracker's last estimate. Otherwise it falls
back to a **full sweep** of the beam across the screen (`Column.beam`, up to 300 readings, about 15 s on the twin).

In the original step, each wobble measures +w starting from the tracker's last estimate, then −w starting from
where +w left it. With a pivot error of 200 nm/mrad, the beam moves about 100 nm each way, so the −w measurement
starts **2 × 100 nm** from the beam. That is off the flank, so the tracker does a full sweep, and this repeats on most
wobbles. Slow runs did up to 10 full sweeps (3,110 readings, 158 s). The cost depends on the starting error, which
varies from run to run.

## The change

The calibration steps, tilt sizes, solves and tolerances are the same. Only the **starting estimate of each beam
measurement** is changed, to where the beam is predicted to be:

| Measurement | Original starting estimate | Predicted starting estimate |
|---|---|---|
| +w | the tracker's last estimate | the untilted position plus the expected movement |
| −w | where +w left it (2d from the beam) | the mirror image of the +w result about the untilted position |
| between wobbles | where −w left it | the midpoint of the +w and −w results (the untilted position) |
| first wobble on each axis | full wobble straight away | a small wobble (w/5) first, to predict the full one |
| refining wobbles (after the solve) | the tracker's last estimate | the untilted position (little movement expected) |

A wrong prediction still falls back to the same full sweep, so the precision cannot get worse; a good prediction
avoids the sweep. The only added cost is the small first wobble on each axis (about 40 readings in all).

## Results

### Paired test (the fair comparison)

In each run, at the pivot step, the original method runs first (timed, its result thrown away). Then the pivot
settings, beam tilt, beam shift, intensity and tracker state are put back exactly, and the predicted method runs
from the same state. Both methods face the same starting error (checked: identical in every log). MgO_cubes_on_lacey,
Titan twin, one run per seed:

| Seed | Starting error x, y (nm/mrad) | Original | Predicted | Saved |
|---|---|---|---|---|
| 2027 | 172, 49 | 25.8 s, 472 readings, 1 full sweep | 13.3 s, 220 readings, 0 sweeps | 12.5 s |
| 27 | 110, 225 | 85.0 s, 1,650 readings, 5 sweeps | 13.1 s, 220 readings, 0 sweeps | 72 s |
| 42 | 227, 158 | 84.4 s, 1,640 readings, 5 sweeps | 13.1 s, 220 readings, 0 sweeps | 71 s |
| 31 | 176, 159 | 114.4 s, 2,238 readings, 7 sweeps | 13.1 s, 220 readings, 0 sweeps | 101 s |
| 11 | 201, 158 | 158.2 s, 3,110 readings, 10 sweeps | 13.3 s, 220 readings, 0 sweeps | 145 s |
| **Mean** | | **93.6 s** | **13.2 s** | **80 s** |

Remaining error after the step: original 0–0.09 nm/mrad, predicted 0–0.03 nm/mrad (target < 1).

- The predicted method took 13.1–13.3 s and needed no full sweep in all 5 runs, whatever the starting error.
- The original method's time follows the number of full sweeps it hits, which follows the starting error.
- The precision is the same (both far under the 1 nm/mrad target).

### Whole runs with the predicted method only

The same 5 seeds with only the predicted method. The "before" column is the unchanged pipeline on the same seeds
(earlier runs), so other differences (particle choice, other alignment steps) are mixed in:

| Seed | Pivot step before | Pivot step predicted | Zone-axis stage starts (before → predicted) | Score (before → predicted) | Total time (before → predicted) |
|---|---|---|---|---|---|
| 2027 | 158 s | 13.6 s | 420 → 259 s | 0.709, 0.697, 0.710 → **0.770** | 496–528 → **403 s** |
| 27 | 158 s | 13.6 s | 427, 440 → 265 s | 0.722, 0.693 → **0.757** | 508, 552 → **401 s** |
| 42 | 158, 115 s | 13.6 s | 343, 404 → 323 s | 0.713, 0.349 → **0.746** | 506, 561 → **414 s** |
| 31 | 173 s | 13.6 s | 466 → 255 s | 0.705 → **0.736** | 552 → **434 s** |
| 11 | 114, 41 s | 13.6 s | 382, 296 → 239 s | 0.727, 0.750 → **0.787** | 466, 383 → **321 s** |

Mean score 0.759 with the predicted method against 0.678 for the 10 earlier runs on these seeds (0.714 without the
seed-42 run that ended 5.3 mrad off); all 5 runs aligned (θ 0.29–0.73 mrad).

### What it is worth

The score has a time factor 1 / (1 + t/1800). Saving 80 s on a ~450 s run raises the score by about 4% of its value,
**about +0.02–0.03 per specimen** on average (from +0.004 when the original happens to be fast to +0.05 when it
is slow). The step runs once per specimen, so the saving applies to all 8 specimens, depending on each run's
starting error. The full-run table above shows somewhat larger gains, but those runs also differ in particle choice.

## Caveats

- One specimen (MgO_cubes_on_lacey), 5 seeds, on the EDMORE twin. The step does not depend on the specimen, but
  it has not been run on the others.
- The time per screen-current reading (~50 ms) is the twin's; real hardware differs. The number of readings
  (3,110 → 220 at worst) is what the change reduces.
- The starting pivot error depends partly on what the previous run left on the twin (`za.prepare` does not reset
  the pivot points, and running the same seed twice in a row starts already aligned). This is why the paired test
  was used rather than comparing separate runs.
- The paired runs' scores include the original method's time and do not count as results.

## Files

- `pivot_wrapper.py`: runs `consolidated/solution.py` with `Column.pivot_points` replaced. `PIVOT` in the
  environment selects the method: unset = predicted, `orig` = original (logs its full sweeps), `paired` = both from
  the same state. It is a drop-in solution file for `python -m mlm3.zone_axis pivot_wrapper.py ...`.
- `run_pivot.sh`: runs MgO_cubes_on_lacey on several seeds (`UPSTREAM`, `EDMORE`, `PY`, `OUT`, `SEEDS` from the
  environment). Prepares the shared twin for each run.
- `run_paired.sh`: the same, with `PIVOT=paired`.
- `logs/`: the run logs. `pivot_s*.log` are the predicted-only runs; `pivot_s11_orig.log` is an original-method run
  that started already aligned (see Caveats); `paired_s*.log` are the paired runs. Search for `PAIRED original` and
  `variant=predicted`.

To make it part of the solution, the change goes into `Column.pivot_points` in `zalib/align.py` (the predicted
starting estimates in `move()`, and the small first wobble).
