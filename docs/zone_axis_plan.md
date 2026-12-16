# Challenge 3.11: nanoparticle search and zone-axis alignment, plan and notes

Working document for the MLM3 challenge `tem_zone_axis`. Started 2026-12-15. Update the **Log** at the end as work
progresses.

- Challenge text: [MLM3_Challenges/tem_zone_axis/README.md](../MLM3_Challenges/tem_zone_axis/README.md)
- Worked calls: [MLM3_Challenges/tem_zone_axis/example.ipynb](../MLM3_Challenges/tem_zone_axis/example.ipynb)
- Test harness and scoring: [MLM3_Challenges/mlm3/zone_axis.py](../MLM3_Challenges/mlm3/zone_axis.py)
- Upstream: https://github.com/christophys/MLM3_Challenges (cloned 2026-12-15 at `7043f1d`). Treat the clone as
  read-only reference. Our own code goes in `zone_axis/`.

## 1. The task

Write `run(microscope, sample, out_dir) -> {"images": [...]}` using **vendor AutoScript calls only**. For each
of 8 particle specimens it must do five things:

1. Find a particle suitable for HRTEM.
2. Bring it to the eucentric height. It starts with a hidden error of tens of µm.
3. Find its orientation (nano-beam diffraction) and tilt to the nearest zone axis [uvw] with |u|, |v|, |w| ≤ 3.
4. Save HRTEM images. The last one must be centred, at the zone axis, near Scherzer defocus, and the run must
   end in TEM imaging mode.
5. Never over-expose the BM-Ceta camera.

**Score per specimen:**

```
found × images × max(0, 1 − θ/10 mrad) × max(0, 1 − |Δf − Δf_Scherzer|/100 nm) × camera / (1 + t/1800 s)
```

- `found`: the crystalline object nearest the centre lies within ¼ of the field from the centre.
- `camera`: 0 if any frame is a damage risk (more than 1e5 e/native px/s). Otherwise it is 0.5^(number of
  saturated frames). The full well is 2500 e per native pixel and frame.
- The total is the mean over the 8 specimens.

**Test start, per specimen:** `za.prepare()` loads the specimen and applies `twin.randomize=<seed>`. It then
resets the beam shift, spot size (3), intensity (0.75) and C2 aperture (150), and moves the stage to within
2 µm of the grid centre at α 2–6°, β 1–4°.

**Goniometer backlash:** a reversing tilt loses 0.02–0.08°, and a reversing x/y move loses 7–17 nm.

**Forbidden inside `run()`:** `twin.mtruth`, `twin.metrics`, `za.zone_misorientation`, `za.object_at_centre`.
These are ground truth and may be used only for development checks.

## 2. Environment (this Mac)

**The twin code we run is our own clone of EDMORE main**, in `~/mlm3/EDMORE` (`82263a1`, 2026-12-11, v0.4.2). Edit
it freely when the twin itself gets in the way. `git -C ~/mlm3/EDMORE diff` shows our changes, and
`git checkout .` undoes them. The app's original code is never modified.

**The app's window and twin run the clone.** The Microscopy Hackathon 3 app (0.4.1) runs its twin from
`~/Library/Application Support/Microscopy Hackathon 3/runtime/<id>/twin` and `.../emtwin`. The script
`~/mlm3/app_twin_source.sh` (copy in `zone_axis/app_twin_source.sh`) has three commands:
- `clone`: renames those two folders to `twin.bundled` / `emtwin.bundled` (the untouched baseline) and puts
  symlinks to the clone in their place.
- `bundled`: puts the originals back.
- `status`: shows which code is in use.

Quit the app (menu bar → Quit Completely) before `clone` or `bundled`. **After an app update, run `clone`
again**, because the update creates a new runtime folder with the bundled code. Twin code changes take effect when
the twin restarts. Tested: the app's venv runs the clone's twin, and the challenge test gives the same result as
with the conda env.

| | App twin (default) | Headless twin (optional, second instance) |
|---|---|---|
| Code | the clone (through the switch) | the clone |
| Start | open the app | `~/mlm3/start_twin.sh` (`--fast` = no atoms) |
| AutoScript | `127.0.0.1:7524` | `127.0.0.1:7525` |
| View | app window | http://127.0.0.1:8790/twin?link=8797 |
| Twin's Python | the app's venv | conda env `mlm3` |
| Data folder | `~/tem_twin_data` | `~/mlm3/twin_home/tem_twin_data` |
| MCP server | `tem-twin` at `http://127.0.0.1:8000/mcp` (Claude Code, user scope) | none |

Our scripts use conda env `mlm3` (`~/Documents/miniconda3/envs/mlm3`, AutoScript client installed) for either twin.

- Both twins simulate a Titan 300 kV (`titan_3217`) with Scherzer defocus about −61 nm.
- **Setup:** run `source zone_axis/env.sh` (app twin) or `source zone_axis/env.sh headless` first. It sets `$PY`,
  `$EDMORE`, `$TWIN_PORT` and `PYTHONPATH`, so that `from mlm3 import zone_axis as za` works.
- **Running the test:** `source zone_axis/env.sh && cd MLM3_Challenges && $PY -m mlm3.zone_axis <solution.py> --samples MgO_small_cubes --port $TWIN_PORT --out ~/mlm3/runs/<name>`.
  Send outputs to `~/mlm3/runs`, outside OneDrive.
- **The machine has about 17 GB of RAM.** An HRTEM frame at 660 kx needs 2–6 GB in the twin, and the start
  script sets `TEM_TWIN_LEAN=1`. Keep at least about 10 GB of disk free.
- **Camera limits:** read them from `twin.camlog` (`limits`). With the app's twin, the camera log reported a full
  well of 2500 e⁻ per native pixel per frame and a 1e5 e⁻/px/s damage limit. An earlier reading of 267 came from a
  different state of the headless twin. Imaging with a spread beam (intensity 0.75) peaks at about 35 e⁻/px/s at
  46 kx, far below the limit.

### Version gap: the app's bundled twin is older than the challenge expects (solved by the switch)

The bundled twin is EDMORE main-dev from 28 Nov to 2 Dec. These configuration keys **return `''`** on it:

| Key | Effect of the gap |
|---|---|
| `twin.camlog` | The camera-safety score can't be computed locally, and `za.camera_safety` crashes. |
| `twin.lod=meso` | No fast development mode. Frames below 660 kx are fast anyway, about 1 s. |
| `twin.diffraction` | The progressive two-beam/dynamical nano-beam diffraction may differ. |

To reproduce the official scoring, clone https://github.com/ben-mengz/EDMORE (main branch) and run its twin with
`python -m tem_twin3 --headless` from `vendor/talos-twin`. **Resolved 2026-12-15:** the clone, which the app now
runs (above). On it, `twin.camlog`, `twin.lod` and `twin.diffraction` all answer, and the full test runs.

## 3. How to use the twin for development

The twin's state between runs does not matter, because `prepare()` overwrites it. The useful controls are:

| Purpose | Call |
|---|---|
| perfect column (every hidden error 0) | `cfg.get_value('twin.state={"level":"perfect"}')` |
| other difficulty levels | `slight`, `realistic`, `poor`, `severe` |
| test-like seeded misalignment | `cfg.get_value("twin.randomize=<seed>")`, or `za.prepare(m, sample, seed)` for the full test start |
| drift off | `cfg.get_value('twin.state={"drift": false}')` |
| ground truth, development only | `json.loads(cfg.get_value("twin.metrics"))` (eucentricZ_um, defocus_nm, scherzer_nm, ...), `twin.mtruth` |
| save or restore an alignment | `tem_twin3.alignment_store.save(m, name)` / `.load(m, name)` |

`cfg = m.service.autoscript.server.configuration`.

What the `perfect` level does and does not change:
- It zeroes: eucentric height, defocus, objective and condenser stigmation, coma-free/rotation centre, beam shift,
  C2 aperture, gun, pivot points, and intensity walk.
- It leaves: **specimen orientation and stage tilt** (the zone-axis problem stays), threefold astigmatism (about
  200 nm), and drift (unless turned off).

**Ladder for development:** calibrate on `perfect`, then develop each stage there, then move up through `slight`,
`realistic` and `twin.randomize=<seed>`. Score with `za.prepare` and `za.score_sample`.

**Calibrations to measure once.** These belong to the instrument, so they are legitimate to reuse in `run()`:
- pixel size for each magnification;
- image rotation compared with the stage axes;
- the stage's real step compared with what it reads (about 0.9×);
- camera length in diffraction, from MgO a = 0.421 nm;
- screen current against BM-Ceta dose rate;
- intensity at crossover for each spot size.

**Do not hard-code** values that depend on misalignment (crossover intensity, the beam shift that centres the
beam, Z). In `run()`, measure them or treat stored values only as starting guesses.

## 4. Findings so far

**Probe, 2026-12-15.** Specimen MgO_small_cubes, seed 11. Script: `zone_axis/scripts/probe_search_and_walk.py`.
Image: `zone_axis/runs/probe_seed11_search.png`.

- **5 kx:** the beam disc does **not** fill the field and is displaced to one side. The beam needs recentring and
  spreading before a low-magnification search.
- **46 kx (2.5 nm px) and 94 kx (1.25 nm px):** the MgO cubes are clearly visible as dark squares along the lacey
  carbon strands. A 512 px frame takes about 1 s.
- **Eucentric height from the walk under tilt:** a +1° tilt in α gave a walk of (−53, 492) nm, so |z| = 28.35 µm.
  The hidden value was −28.51 µm. The magnitude is accurate, but **the sign must come from the walk direction**.
  This error also makes the starting defocus −28.5 µm.

**Skeleton build, 2026-12-15.** These are lessons from building the stages, each verified against the twin's ground
truth (dev scripts in `zone_axis/scripts/dev`).

- **Specimen contrast near focus is tiny.**
  - At 46–94 kx a 15 nm MgO cube is invisible in focus. It appears at 3–8 µm underfocus as a dark square with a
    bright fringe.
  - The lacey support is invisible in focus at 5–23 kx. It appears with tens of µm of defocus.
  - Most of a lacey or holey field is vacuum. That's why the vendor beam-tilt autofocus refuses ("no specimen
    contrast") and was unreliable far from focus.
- **The objective defocus range is about ±30 µm**; larger values are clipped. The height error adds to the objective
  defocus, so one sign of contrast defocus can cancel the height error. `contrast_defocus()` tries both signs and
  keeps the one with more structure.
- **`prepare()` does not reset stage Z.** The hidden eucentric error includes whatever Z the previous run left. On
  the twin a stage-Z move changes the error 1:1, and the true defocus = objective defocus + eucentric error.
- **Walk under tilt** (stage `eucentric_height`): 9.5 kx then 23 kx, intensity 0.95, objective defocused for
  contrast, 0.5 s frames, tilt chosen so the walk is about 1/6 of the field.
  - Use the image pixel size for the walk length, not the stage calibration: the stage moves the specimen about
    0.7–0.85× what it reads.
  - A weak correlation is used only when two measurements in a row agree within 10%.
  - Result: from −60 to +100 µm, the height ends within ±22 nm in 19–28 s (16 starts, 2 seeds). That alone gives
    focus within about 25 nm of Scherzer once the objective is set to −61 nm.
- **Stage calibration** is a 2×2 matrix in physical units (image m per stage m), so it works for any frame size.
  Higher magnifications reuse the 94 kx matrix, because the rotation hardly changes and extra moves would disturb
  the centring.
  - A bug fixed on the way: pixel units from 512 px calibration frames applied to 1024 px search frames.
- **Particle detection:**
  - 46/94 kx: dark compact blobs, background flattened over at least 80 nm. Against `twin.classmap` labels
    (12 positions, 134 particles) it found 125. The top pick (`pick_particle`, ≥5 nm) was a particle in 23/23 frames.
  - At 200–330 kx a cube shows mainly as an outline of fringes, so these use `mode="energy"`: local high-pass power
    averaged over a third of the particle size.
- **The twin's ground truth** for development:
  - `twin.mtruth` → `last.objects.particles` lists position, size, orientation matrix and beam direction [uvw].
  - `twin.classmap=<n>` is a per-pixel label map (unlit, hole, film, particle, grid) aligned with the frame.
  - **MgO cubes lie flat: their beam direction is close to [001]**, so their nearest zone axis is mostly a matter
    of undoing the stage tilt.

**Orientation and zone-axis build, 2026-12-15.** Stages 5–6 are in `zalib/diffraction.py` (pattern analysis) and
`zalib/nanobeam.py` (beam, camera and tilt loop). Each finding below was checked against ground truth (dev scripts
`zone_axis/scripts/dev/nbtest.py`; exploration scripts in `~/mlm3/runs/explore`).

- **Diffraction calibration.** In diffraction the frame `pixel_size` is in 1/m: angle per px = pixel_size × λ
  (λ = 1.9687 pm at 300 kV).
  - The twin renders reflections only up to |g| = 12 nm⁻¹, which is 23.6 mrad at 300 kV.
  - So CL 460 mm (43.5 mrad across) shows the whole zero-order zone. For MgO [001] that is 200/220/400/420, 9.3–21 mrad.
- **The spot lattice's origin is offset from the central beam by τ**, the beam tilt off the objective axis (twin
  `fullsim.tilt_mrad`; seed 11: (−1.77, +2.66) mrad).
  - The lattice fit measures τ to about 0.02 mrad. The excitation error also uses τ.
  - **Model:** s·λ = −((τ − c)·φ + |φ|²/2), where c is the crystal's zone-axis tilt from the optic axis and φ is
    measured from the lattice origin.
  - `fit_joint` fits t = τ − c and gives c = τ − t. No indexing or structure is needed.
- **One pattern cannot give the tilt far from the zone axis.** At 20–100 mrad the Laue circle is much larger than
  the 21 mrad of rendered spots: the excited band looks like a straight line through the origin, and its width trades
  off against the unknown thickness.
  - **Fix:** fit several patterns jointly at known stage offsets, with c_k = c₀ + stage_to_c(Δα, Δβ).
  - Twin geometry: +α moves c along −y and +β along +x, both 17.45 mrad/°. The pattern frame is aligned with the
    stage axes.
  - Five patterns (base, ±d in α and β) work. Near the zone axis the single-pattern estimates follow the truth
    (x gain ≈ 1, y gain ≈ 0.5), and iterating converges.
- **Harness scoring (fixed upstream on 2026-12-15, commit `61944f0`):** the old `zone_misorientation` used a
  rounded orientation matrix without normalising, which put a floor of about 2.5 mrad on some particles and read
  exactly 0.0 on others; `score_sample` then treated 0.0 as missing. Pull `MLM3_Challenges` before scoring.
- **Nano-beam on the twin** (all from the Flucam, which images the beam through the specimen):
  - The column starts with a large C2 astigmatism (seed 11: 0.56). The smallest beam is then a ~500 nm circle
    between two line foci. The beam is also about 2 µm off centre (beam shift and C2-aperture walk).
  - `AutoAligner` steps `beam`, `c2stig`, `pivot` and `rot` all failed from this state (160 s). Our own procedure
    works instead:
    1. 11.5 kx crossover sweep, keeping the beam centred.
    2. Stigmate at crossover (smallest major radius).
    3. Stigmate again for a round beam at crossover + 0.004.
    4. Step up in intensity by 0.0002 to a 20 nm radius.
    - Result: C2 astigmatism 0.002, beam 20 × 16 nm, about 80 s.
  - The intensity walk is about 6.3 µm per intensity unit. Near crossover the radius grows about 26 nm per 0.001.
  - A small beam's centroid on the Flucam moves by a few px with whatever lies under it. Calibration steps must be
    50–90 px; centring is best-effort.
  - **Thermal drift after magnification changes moves the specimen by 20–40 nm.** After converging (five
    magnification changes) and after each tilt over 0.4°, `relocate()` restores the spread beam, recentres the
    particle with the stage at 330 kx, then re-centres the nano-beam.
  - Beam tilt moves the beam by about 100 nm per mrad (pivot-point error). So nulling τ by calibrating the beam tilt
    knocks the beam off the particle. It is not needed (see above) and is off by default.
  - `za.prepare` resets beam shift, spot size and intensity, but **not** beam tilt or the stigmators. Dev scripts
    zero those first.
- **Camera:** spot 9 gives about 0.093 nA. At CL 460 the central-disc rate is about 4.5e4 e/native px/s (45% of the
  damage rate). Four frames of 0.028 s each reach 0.43 of the full well. Every run so far: 0 over-exposed, 0 damage.
- **Zero-tilt prior:** the harness mounts the specimen 2–6° off axis, and flat-lying faceted particles have a
  low-index zone near the film normal. Tilting to α = β = 0 first brings MgO cubes within 10–40 mrad, where the
  joint fit is reliable.

**Column alignment (stage 1), 2026-12-15.** Code: `zalib/align.py`; dev test with ground truth:
`zone_axis/scripts/dev/aligntest.py`. Until now the pipeline corrected only the eucentric height and (late) the
condenser astigmatism and worked around the rest.

- **The screen current is the fast instrument.** One reading takes about 2 ms; a Flucam frame takes 0.5–1.2 s on
  the twin whatever the exposure. Stage 1 therefore uses the screen current for almost everything.
- **Gun tilt:** the current is a Gaussian in gun tilt, so ln I is a parabola along each axis. Five readings (centre,
  ±h in x and y) give the optimum in closed form; a second pass confirms. Truth error 0.37–0.55 → 0.000 on five
  seeds, in under 0.1 s, and the beam current rises ×2.0–4.6.
- **Beam position by screen current:** the round screen is a knife edge. Sweeping the beam across it with beam
  shift gives a plateau with two flanks. The midpoint of the half-current points centres the beam along that axis;
  the 10–90% flank width is the beam's extent (1.37 × radius for a uniform disc).
  - A Flucam check agrees within 1–4 nm.
  - For small changes, `BeamTrack` re-reads only the four half-current points (about 10 readings).
- **C2 aperture:** the beam centre moves linearly with intensity, straight through crossover. Stage 1 measures the
  centring beam shift at one beam below and one above crossover, then solves the aperture move through a measured
  2×2 response.
  - Truth walk 2100–6200 → 30–100 nm per intensity unit on five seeds, in 5–7 s with one Flucam frame (for the
    screen size).
  - **The walk has two parts:** the aperture offset and a fixed lens walk of 2000 nm per unit (the twin's
    `startup.intensity_beam_shift_nm`). The C2 aperture is not retractable on this column, so they cannot be told
    apart, and nothing else in the twin depends on the aperture offset. The target is therefore "no walk".
  - That leaves the truth `c2Aperture` at 0.29 on every seed: the offset that cancels the lens walk. The code
    compares aperture in and out where an aperture can be retracted.
- **By-products for later stages** (`Column.info`): the line foci along x and y (seed 11: 0.462 and 0.497, i.e.
  the condenser astigmatism), the radius growth (about 27.5 µm per intensity unit), the beam-shift scale (1.03).
- **Beam shift depends on the height:** off the eucentric height the beam lands elsewhere, so the beam is
  re-centred after the height stage (one tracked look, 0.1 s).
- **`za.prepare` also leaves the C2 aperture position and gun tilt/shift** as the last run set them. An AutoAligner
  run from the first session had left the aperture at (6.9, −8.4) µm. `dev_run.py` and the dev tests now zero these
  first, like a freshly started twin.

**Alignment in SOP order, wide diffraction field, final centring, 2026-12-15 (night).** The twin's GUI lists a
20-step alignment procedure; stage 1 now follows it. Every number below was checked against ground truth
(`scripts/dev/aligntest.py`, `aligntest2.py`, `coords.py`, `tiltgrid.py` + `tiltgrid_eval.py`, `rate_vs_beam.py`).

- **Stage 1, all by screen current** (about 13 s before the height, 2–4 s after it), on five seeds:

  | SOP step | Method | Truth before → after | Time |
  |---|---|---|---|
  | 6 gun tilt | parabola vertex of ln I | 0.37–0.55 → 0.000 | 0.1 s |
  | 8 C2 aperture | beam centre below and above crossover, solved | walk 2100–6200 → 30–100 nm per unit | 5–6 s |
  | 9 gun shift | beam position equal at spot 3 and spot 9, solved | 0.20–0.34 → 0.000 | 0.4 s |
  | 10 condenser stigmator | edge widths along 0/45/90/135°, both sides of crossover; coarse at 7.3 kx, fine at 46 kx | 0.35–0.56 → 0.0000–0.0006 | 7–10 s |
  | 5 beam shift | centring value at crossover, again after the height | 0.45–0.70 → 0.000–0.002 | 3 s |
  | 13 pivot points | beam tracked under ± beam tilt, solved | 0.7–1.3 → 0.000 | 1 s |
  | 14 rotation centre | from the diffraction pattern (stage 5) | 2.2–3.2 → 0.01–0.06 mrad | 1 s |

  - The crossover seen on the screen moves with the height error (0.470 at +45 µm against 0.479 at height), so the
    beam is measured again after the height stage.
  - The vendor's `RunRotationCenterAlignment` made the tilt worse (2.2 → 5.3 mrad) while reporting "Improved".
  - With the pivot points aligned, the beam tilt is set straight from the measured τ (the lattice origin follows it
    one to one).
- **Nano-beam setup** takes about 4 s: intensity = crossover + radius / growth, trimmed by screen current. Round
  beams from 5 to 20 nm radius.
- **The central diffraction disc does not change size with the beam** (0.87 mrad for 5–20 nm beams): its peak rate
  depends only on the current and the camera length. With the aligned gun and the 150 µm C2 aperture it is 3.1e4
  e/px/s at 730 mm, so a wide field would exceed the damage rate (1.1e5 at 380 mm). The twin has no spot above 9.
  - **Fix: the 70 µm C2 aperture** from the start of stage 1. Then 380 mm (52.6 mrad across, all rendered
    reflections with their flanks) runs at 16–24% of the damage rate.
  - The dose estimate is now the screen current times the Flucam's peak fraction (no disc-shape assumption), and
    the first pattern checks the exposure (predicted 0.40 of the full well, measured 0.36–0.43).
- **Spot finder:** real Bragg spots hold at least 5e-4 of the central beam, noise peaks about 6e-5. Spots below
  2.5e-4 (or below four times the median peak) are dropped. Before this, a pattern far from a zone axis gave
  hundreds of "spots" and a lattice fitted to noise.
- **Estimator precision** (7×7 tilt grid around the true zone axis, 13 nm cube, wide field, τ nulled):

  | Design | At the axis | 4–10 mrad off | 10–30 mrad off |
  |---|---|---|---|
  | 5 patterns, ±0.4° | 0.44 mrad | 0.96 | 1.57 |
  | 5 patterns, ±0.8° | 0.27 | 1.41 | 0.71 |
  | 9 patterns, ±0.4° and ±0.8° | 0.27 | 0.39 | 0.44 |

  - With the narrow field (8 nodes) and τ not nulled, a thin 7 nm cube gave 1.7 mrad at best, a constant offset of
    about 0.65 τ, and often a wrong solution tens of mrad away.
  - The loop uses ±1.5° far away, ±0.8° closer and the nine-pattern star near the axis. Near the axis the fit only
    searches around the last estimate. The fitted thickness is kept within 4–80 nm.
- **One crystal's lattice is followed** (`lock_lattice`) once a pattern shows five or more indexed spots. A second
  set of spots off that lattice means a cluster; a particle with no lattice at zero tilt and none one step to
  either side is too far from a zone axis. Both are left for another particle (up to four).
- **Blobs can hold two crystals** (seen at 25–32 nm apart). The beam is walked onto the crystal whose lattice is
  followed by its Bragg signal (8 nm steps), and that crystal, not the blob centre, is brought to the frame centre.
- **Coordinates** (the cause of several wrong final centrings):
  - Beam shift moves the beam along specimen x and y, metre for metre.
  - Flucam: (col, row) = (x, −y). BM-Ceta at 330 kx: (col, row) = (y, x); the picture turns about 6° between 94
    and 330 kx. The twin draws the beam disc in screen coordinates on both cameras, so imaging the beam does not
    relate it to the specimen picture.
  - The stage calibration's rotation does (`picture_to_specimen`, `specimen_to_picture`). Its gain varies from
    move to move (0.5–1.0), so only the rotation is used, with a nominal gain of 0.8, and a measurement must be
    plausible (two nearly perpendicular columns of similar length).
  - Image shift moves the picture by 0.21 of its value with a rotation, the same at 94, 330 and 660 kx; the
    scorer's view centre follows it. Its response is calibrated at 94 kx by phase correlation.
- **Fine height on the particle** (SOP 17): frames at α ∓5°, twice; two drift-compensated estimates that must
  agree. Took 20–25 nm errors to 2–8 nm. The specimen drifts 0.1–0.5 nm/s after stage moves.
- **OneDrive:** during the unattended run OneDrive turned source files and git objects into cloud-only
  placeholders; reads timed out and `git push` failed. Work continued in a local clone, `~/mlm3/work`, pushed from
  there.

## 5. Strategy: a sequential pipeline

Each stage is one function with a "done" check. During development, verify each stage against ground truth.

**Status (2026-12-15, night):** `zone_axis/solution.py` runs the whole pipeline: column alignment in SOP order,
height, particle, fine height, nano-beam diffraction with rotation centre, zone-axis tilt, crystal centring, HRTEM.

Five seeds, MgO_small_cubes, `dev_run.py --fast`, fixed harness:

| Seed | Score | Misorientation | Focus | Centre offset | Time |
|---|---|---|---|---|---|
| 11 | 0.893 | 0.29 mrad | 0.96 | 0.03 | 84 s |
| 2026 | 0.875 | 0.84 mrad | 1.00 | 0.03 | 82 s |
| 7 | 0.869 | 0.83 mrad | 0.99 | 0.03 | 85 s |
| 3 | 0.829 | 0.44 mrad | 0.91 | 0.03 | 79 s |
| 42 | 0.828 | 1.29 mrad | 0.99 | 0.05 | 69 s |

Mean 0.859. No over-exposed and no damage-risk frames in any run.

Stage times (typical): alignment 13 s, height 18–24 s, alignment after height 2–4 s, find and centre 11–13 s, fine
height 2 s, zone axis 19–24 s, HRTEM 2–4 s.

What the remaining 14% is: the time factor (about 4.3% at 80 s), the misorientation (3–13%), the focus (0–9%).

**Next:**
1. Official run with atoms on; the other seven specimens (particle detection and sizes differ).
2. Precision: average two nine-pattern measurements at the end; a finer focus measure.
3. Speed: the height stage (two stage calibrations and contrast-defocus trials) is the largest block.
4. Stretch: how the twin's simplifications limit transfer to a real microscope (see the accuracy overview).

Run: `source zone_axis/env.sh && $PY zone_axis/dev_run.py --sample MgO_small_cubes --seed 11 [--fast]`, which
prints ground truth after each stage. Official test: `cd MLM3_Challenges && $PY -m mlm3.zone_axis
../zone_axis/solution.py --samples MgO_small_cubes --seed 2026 --port $TWIN_PORT --out ~/mlm3/runs/<name>`.


| # | Stage | Method | Done when |
|---|---|---|---|
| 0 | Safe start | Read the screen current. Use imaging mode, screen up, a spread beam. Route **every** BM-Ceta frame through a `safe_acquire` guard that predicts the peak e/px/frame and e/px/s and shortens or sums frames. Use the Flucam for any focused beam. | No frame over the full well or the damage limit. |
| 1 | Column alignment (SOP 5–10, 13) | By screen current: C2 aperture 70 µm, gun tilt, C2 aperture centring and beam shift, gun shift, condenser stigmator; after the height: beam again, pivot points. | Truth: gun tilt, gun shift, pivots 0.000; walk < 100 nm per unit; C2 astigmatism < 0.001. |
| 2 | Eucentric height (SOP 12) | Walk under α tilt at 9.5 and 23 kx with contrast defocus, corrected with stage Z. | Within about 20 nm. |
| 3 | Find a particle | Dark compact blobs at 46 kx, centred at 94, 200 and 330 kx; the image-shift response is calibrated at 94 kx. Search again elsewhere when lost. | A blob within 3% of the field at 330 kx. |
| 4 | Fine height (SOP 17) | Drift-compensated walk on the particle at 330 kx, α ∓5°, two estimates that must agree. | Within a few nm. |
| 5 | Nano-beam diffraction (SOP 14) | 12 nm beam from the known crossover and growth; aimed at the particle in specimen coordinates; 380 mm camera length after a dose check; lattice lock; beam walked onto the crystal; rotation centre from the lattice origin. | A locked lattice, τ < 0.1 mrad, peak rate < 45% of the damage rate. |
| 6 | Tilt to the zone axis | Zero-tilt prior; joint Laue fit over 5 patterns (±1.5°, then ±0.8°), then 9 patterns (±0.4° and ±0.8°); tilt to null; relocate after larger tilts; clusters and far-off crystals are left for another particle. | Nine-pattern estimate below 0.5 mrad. |
| 7 | Centre and HRTEM (SOP 20) | The aligned crystal's position (where the beam sat) to the frame centre with the image shift; 660 kx; Scherzer defocus. | Crystal within a few nm of the centre; defocus within about 10 nm of Scherzer. |

**Time budget:** the score is divided by (1 + t/1800), so 15 minutes costs about 33%. Aim for under 5 minutes
per specimen.

**Build order:**
1. Shared pieces: `safe_acquire`, `set_mag`, cross-correlation, logging.
2. Stages 2, 3 and 7. This gives a working end-to-end skeleton that is centred and in focus.
3. Stages 5 and 6, where most of the score is.
4. Robustness across the other 7 specimens (Au, Ag prisms, ZnO needles, FeOx core-shell, nanotubes, ...).

## 6. Folder layout

```
Josh/
  CLAUDE.md                 short pointer for Claude Code sessions
  docs/zone_axis_plan.md    this file
  MLM3_Challenges/          upstream challenge repo (read-only reference; git pull to update). Not in our git
                            repo: run `git clone https://github.com/christophys/MLM3_Challenges` in this folder
  zone_axis/
    env.sh                  source first: $PY, $EDMORE shim, PYTHONPATH
    scripts/                exploration and probe scripts
    calib/                  instrument calibrations (JSON) measured on the perfect column
    runs/                   outputs: images, logs, scores
```

## 7. Open questions

- Which particle-detection settings hold across all 8 specimens? Needles, tubes and 60 nm prisms fail the current
  size and aspect limits; the beam size (12 nm) should follow the particle size.
- C2 aperture: "no walk" leaves the aperture 0.29 units from its true centre, cancelling the fixed lens walk. On
  this column the two cannot be distinguished by any measurement.
- The stage-to-pattern geometry (+α moves c along −y, +β along +x) is taken from the twin. A real column needs it
  measured (two extra patterns).
- Objective astigmatism (SOP 18), coma-free alignment (19), pattern centring (15) and the objective aperture (16)
  are not done: none affects the score here, but the HRTEM image would gain from 18 and 19.

## Log

- **2026-12-15:**
  - Registered the `tem-twin` MCP server.
  - Cloned MLM3_Challenges.
  - Confirmed the harness runs with the app's Python through the EDMORE shim.
  - Ran the probe (section 4).
  - Found the version gap (section 2).
  - Confirmed the `perfect` level zeroes the hidden misalignment.
  - The twin was left at level `perfect` with MgO_small_cubes loaded, tilted, drift on.
  - Set up our own twin: EDMORE main in `~/mlm3/EDMORE`, conda env `mlm3`, `~/mlm3/start_twin.sh`, port 7525.
    `env.sh` now targets it by default.
  - Baseline on our own twin: skeleton solution, MgO_small_cubes, seed 2026 → **score 0**. Particle not found;
    defocus error 16.3 µm (hidden eucentric error 16.28 µm, not corrected); 1 image saved; no over-exposed frames;
    15 s.
  - Switched the app's twin to the clone (`app_twin_source.sh clone`). The originals are kept as
    `twin.bundled` / `emtwin.bundled`. `env.sh` now defaults to the app twin on 7524.
  - Built the end-to-end skeleton (stages 0, 2, 3, 7) in `zone_axis/solution.py` + `zone_axis/zalib`, with the
    development runner `zone_axis/dev_run.py` and dev checks in `zone_axis/scripts/dev`. MgO_small_cubes: found
    and focus on 4/4 seeds, score 0 until the zone-axis stages exist.
  - Built stages 5–6 (`zalib/diffraction.py`, `zalib/nanobeam.py`): nano-beam diffraction, joint Laue fit over
    five tilts, tilt loop with relocation. First scores: seed 11 0.70, seed 7 0.62.
  - Alignment review with the user: the pipeline had been working around the column misalignments. Built stage 1
    (`zalib/align.py`): gun tilt and C2 aperture by screen current, 6 s, verified on five seeds. Full run with
    stage 1, seed 11: 0.64 (0.80 corrected).
  - Found two scoring quirks in the harness (non-normalised beam vector; `mis or 1e9`), see section 4.
  - Organisers fixed the two scoring quirks (`61944f0`); pulled.
  - Stage 1 extended to the SOP order (gun shift, condenser stigmator, pivot points; rotation centre from the
    pattern). Nano-beam setup rebuilt on it: 80 s → 4 s.
  - Found and fixed: narrow pattern field after the gun alignment (70 µm C2 aperture), noise peaks taken as spots,
    camera/beam/picture coordinate mix-up, clusters of two crystals, far-off crystals, bad stage calibrations,
    final centring. Added fine height and image-shift centring.
  - First clean sweep: five seeds 0.83–0.89, mean 0.859, 80 s.
