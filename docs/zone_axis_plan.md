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
- The total is the mean over the 8 specimens. A specimen that fails scores 0, so every specimen is worth an eighth.
- In a full run the harness prepares specimen number i with `seed + i`: with `--seed 2026`, Au 2026, MgO cubes on
  lacey 2027, small MgO cubes 2028, FeOx 2029, nanotubes 2030, needles 2031, Ag prisms 2032, powder 2033.
- The harness does not check the image itself, only that a saved file exists; `found` is judged on a fresh frame
  at the run's last magnification (¼ of its field: 22 nm at 660 kx).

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

### Findings from the eight-specimen work (2026-12-16)

- **The eight specimens** (the layout is fixed; the seed only sets the start position, tilt and misalignment):

  | Specimen | Particles | What it needs |
  |---|---|---|
  | Au_on_holey_carbon | 8–15 nm spheres, random orientation | a zone axis up to 9° away; thin crystals, 1–3 mrad precision |
  | MgO_cubes_on_lacey | 15–60 nm cubes on strands, ±2° about [001] | thick crystals, clusters, cubes on strands |
  | MgO_small_cubes | 10–20 nm cubes | the development specimen |
  | FeOx_core_shell | 16 nm hematite/FeO, random | two lattices in one particle, 120–250 mrad from a zone: not solved |
  | nanotubes_on_lacey | 3 nm tubes, 0.08 per µm² | not attempted |
  | needles_on_holey | ZnO 25 nm × 900 nm, c axis in the film | its own path (`zalib/needle.py`) |
  | Ag_nanoprisms | 60 nm prisms on the strands, 0.25 per µm²; hBN flakes | not found by the search: not solved |
  | MgO_Au_ZnO_powder | 30 nm MgO cubes, Au spheres, ZnO rods | the large faceted particle is preferred |

- **The transmitted beam must be known, not guessed.** Near a zone axis a crystal of 30–60 nm empties its
  transmitted beam into reflections, which are then the brightest discs. The code took the brightest disc for the
  transmitted beam, so the lattice origin moved by a lattice vector and the fit went wrong by 12–38 mrad (tilt
  grid on a 40 nm cube). Now a pattern beside the particle gives the beam's place, size and undepleted strength
  (`NanoBeam.reference_beam`), and every pattern looks for it only there. Same grid: 0.2–0.7 mrad at 10–40 mrad
  off axis, about 1 mrad at 40–70 mrad with ±1.5° offsets.
- **Two-beam rocking curve near the axis.** A crystal as thick as its extinction distance has a dip, not a peak,
  at zero excitation error. `fit_joint(model="twobeam")` fits |sin(π t s_eff)| / (ξ s_eff) with one thickness and
  one extinction distance: 0.07 mrad against 0.2–0.3 mrad for the kinematic curve on the 40 nm cube, and no worse
  on the 13 nm cube. Far from the axis the kinematic curve is used (as good there, and faster).
- **Near the axis the estimates are averaged.** Each nine-pattern measurement names a stage tilt for the zone axis;
  two that agree within 0.5 mrad, or the mean of three, end the loop. (A 59 nm cube gave estimates scattering
  0.5–2 mrad and the loop ran to its limit.)
- **The crystal is followed by its own lattice.** After a tilt step the image-based re-location sometimes centred
  a neighbour 50–60 nm away, and the final centring did the same (zone axis found to 0.06 mrad, picture centred on
  the neighbour: score 0). Now a pattern is taken first where the beam is; spots on the locked lattice mean the
  crystal is still there. If not, the beam is stepped around on rings of 16, 32 and 48 nm until the lattice
  shows (`NanoBeam.follow`). The image is only the fallback.
- **Exposure can only be shortened.** The first-pattern check had lengthened the exposure on a thick crystal
  (depleted beam), and 26 later frames were over-exposed. The check now runs beside the particle, can only
  shorten, and every later pattern near the full well shortens the next ones. The Flucam peak fraction is never
  taken below one over the disc's area (all the current in the disc).
- **A poor result is not a result.** A zone-axis estimate above 4 mrad at the end means the crystal was lost or the
  blob held two: another particle is taken (up to four), and the stage moves a whole field away first, because a
  shorter move left the same particle in the next search.
- **An estimate at the edge of the search range (150 mrad) says only "further that way".** Two such steps are
  followed (an Au sphere reached its axis 9° away like this); a third is not, nor more than 20° in all (a loop had
  walked to 47°).
- **Look magnification by size.** Without an objective aperture a particle shows only as an outline of Fresnel
  fringes. The detector merges it into one blob while it spans up to about 50 pixels: 330 kx below 11 nm, 200 kx to
  34 nm, 94 kx above. If the particle is lost there, the next lower step is tried once.
- **Objective aperture (SOP 16).** Without it the twin gives no mass-thickness or diffraction contrast (cut-off
  120 mrad). With the 10 µm aperture centred, crystals near a strong reflection are black and carbon strands are
  solid dark bands. `Column.objective_aperture` centres it by screen current in 0.3 s (truth: 14 mrad off before,
  0.04 mrad after). The pipeline centres it but does not image with it yet: the detector is tuned on Fresnel
  outlines and lost particles in aperture images.
- **Ag prisms sit on the carbon strands** and are no darker than the strands, with or without the aperture; only
  0.25 per µm². The search does not find them.
- **Needles** (`zalib/needle.py`): a needle is a straight dark line at 23 kx (whole needle in the 2.8 µm field).
  - Midpoint to the centre with the stage, looked at again until within 10 nm.
  - Height from the walk under ±5° α, read across the needle (a twentieth of a pixel): two estimates agree within
    1 nm.
  - The beam is set across the needle by its diffraction signal.
  - The c axis lies in the film, so zone axes follow one another every 10–20° of rotation about the needle. The
    crystal is rotated about the needle axis in 2° steps over ±10° and left where the reflections off the c* row
    are strongest; the usual loop takes it from there.
  - Four seeds: 0.71–0.84, 80–105 s.
- **The harness keeps the beam tilt from one specimen to the next** and gives the column a new misalignment
  (`prepare` does not reset it; the dev runner does). The old correction plus the new error reached 6 mrad off the
  objective axis. On one powder particle the lattice was then locked on a sublattice (220 instead of 200, six
  spots), its origin was read a reflection off, and the rotation-centre correction moved the beam tilt by a wrong
  4.9 mrad: every later particle of that run failed. `safe_start` now sets the beam tilt to zero, and the rotation
  centre is corrected only from a pattern with seven or more indexed spots and by at most 5.5 mrad (the largest
  true error seen is 4.5 mrad, seed 2033). Test multi-specimen behaviour with the official harness, not only with
  the dev runner.
- **Pattern centring (SOP 15), not finished.** The transmitted beam sits 7–19 mrad from the camera centre
  (projector misalignment, different per seed), so up to a third of the 26 mrad half-field is off the camera. The
  image-shift coils move the pattern (10.6 mrad per µm) and `NanoBeam.centre_pattern` centres it to a pixel, but
  with that shift applied no pattern of the particle showed its lattice: the coils also move the illuminated
  area. It is switched off (`do_centre_pattern`); it needs a compensating beam shift.
- **Zone axes the scorer does not count.** Au spheres were aligned to 0.1–0.2 mrad on [114] (reflections 220 and
  311 at 64.8°) and on [125] (two 311 at 84.8°); the scorer counts indices up to 3 and reads 100 and 135 mrad (the
  angles to [113] and the next counted axis). Three of twelve Au runs ended like this. These axes have sparse
  patterns of 0.14 and 0.12 nm reflections, which no image resolves anyway. Rule (`NanoBeam.sparse_axis`): the
  cell of the locked lattice must leave at least 9.3 lattice points inside 23.6 mrad ([110] 26, [100] 19, [112]
  15, [013] 11, [111] 11, [123] 10; [114] 8.9, [125] 6.9), unless strong spots off the lattice show a sublattice
  lock. Such a result is "poor" and another particle is taken. Six Au runs after it: all scored (0.68–0.80). It is
  material-blind, so it also refuses a few counted axes ([233], [133]); indexing with the lattice type would be
  exact (Open questions).

## 5. Strategy: a sequential pipeline

Each stage is one function with a "done" check. During development, verify each stage against ground truth.

**Status (2026-12-16, morning):** `zone_axis/solution.py` runs the whole pipeline: column alignment in SOP order,
height, particle or needle, fine height, nano-beam diffraction with rotation centre, zone-axis tilt, crystal
centring, HRTEM. Five of the eight specimens score.

Development runs (`dev_run.py --fast`, no atoms), with the seed the official run gives each specimen:

| Specimen | Seed | Score | Misorientation | Focus | Time | Other seeds |
|---|---|---|---|---|---|---|
| Au_on_holey_carbon | 2026 | 0.73, 0.78, 0.62, **0** | 1.5–3.0 mrad; once [114] | 0.94–0.98 | 70–110 s | seed 7: 0.86–0.91 |
| MgO_cubes_on_lacey | 2027 | 0.81 | 0.3–1.1 mrad | 0.88–0.97 | 90–120 s | seeds 2026, 7, 42, 3: 0.82–0.90 |
| MgO_small_cubes | 2028 | 0.87–0.88 | 0.4–0.5 mrad | 0.97 | 85–115 s | five seeds: 0.78–0.93, mean 0.86 |
| FeOx_core_shell | 2029 | 0 | | | | |
| nanotubes_on_lacey | 2030 | 0 | | | | |
| needles_on_holey | 2031 | 0.71–0.81 | 0.8–1.7 mrad | 0.90–0.95 | 105–135 s | seeds 2026, 7, 42: 0.81–0.84 |
| Ag_nanoprisms | 2032 | 0 | | | | |
| MgO_Au_ZnO_powder | 2033 | 0.83–0.85 | 0.4–1.0 mrad | 0.98 | 90–170 s | seeds 2026, 7: 0.78–0.87 |

Expected total: about 0.5 (the first official all-specimen run was 0.05). Times above include runs made while the
second twin was busy on the same machine; alone, a run takes 80–100 s.

Run-to-run variation is real: which particle is picked depends on image noise, so the same seed gives different
runs. Test on several seeds and repeats.

Stage times (typical): alignment 13–17 s, height 10–25 s, alignment after height 2–5 s, find and centre 11–20 s,
fine height 2–4 s, zone axis 20–35 s per particle, HRTEM 2–4 s.

**Next:**
1. Random orientations (Au, FeOx): index the pattern to refuse zone axes with an index above 3 (needs the lattice
   type), and a search that does not depend on a first rich pattern.
2. Ag prisms: a search that tells crystals from carbon (dark field with a displaced objective aperture, or
   bright-field diffraction contrast with the aperture in).
3. Image with the objective aperture in: solid particles instead of outlines, and the darkest ones are near a zone
   axis. The detector must be tuned for it.
4. Speed: the height stage and the particle search are the largest blocks after the zone axis.
5. Stretch: how the twin's simplifications limit transfer to a real microscope (`docs/accuracy_overview.md`).

Run: `source zone_axis/env.sh && $PY zone_axis/dev_run.py --sample MgO_small_cubes --seed 11 [--fast]`, which
prints ground truth after each stage. Several at once: `zone_axis/scripts/dev/batch.sh "<samples>" "<seeds>"
[tag]` (`TWIN=headless` for the second twin). Official test: `cd MLM3_Challenges && $PY -m mlm3.zone_axis
../zone_axis/solution.py --seed 2026 --port $TWIN_PORT --out ~/mlm3/runs/<name>`.


| # | Stage | Method | Done when |
|---|---|---|---|
| 0 | Safe start | Read the screen current. Use imaging mode, screen up, a spread beam. Route **every** BM-Ceta frame through a `safe_acquire` guard that predicts the peak e/px/frame and e/px/s and shortens or sums frames. Use the Flucam for any focused beam. | No frame over the full well or the damage limit. |
| 1 | Column alignment (SOP 5–10, 13) | By screen current: C2 aperture 70 µm, gun tilt, C2 aperture centring and beam shift, gun shift, condenser stigmator; after the height: beam again, pivot points. | Truth: gun tilt, gun shift, pivots 0.000; walk < 100 nm per unit; C2 astigmatism < 0.001. |
| 2 | Eucentric height (SOP 12) | Walk under α tilt at 9.5 and 23 kx with contrast defocus, corrected with stage Z. | Within about 20 nm. |
| 3 | Find a particle | Dark compact blobs at 46 kx (then 23 kx), centred at 94 kx and at the look magnification for its size (330, 200 or 94 kx); the image-shift response is calibrated at 94 kx. Search again a field away when lost. No compact particle but straight lines: the needle path. | A blob within 3% of the field at the look magnification. |
| 4 | Fine height (SOP 17) | Drift-compensated walk on the particle at 330 kx, α ∓5°, two estimates that must agree. | Within a few nm. |
| 5 | Nano-beam diffraction (SOP 14) | 12 nm beam from the known crossover and growth; aimed at the particle in specimen coordinates; 380 mm camera length after a dose check; a pattern beside the particle for the transmitted beam and the exposure; lattice lock; beam walked onto the crystal; rotation centre from the lattice origin. | A locked lattice, τ < 0.1 mrad, peak rate < 45% of the damage rate. |
| 6 | Tilt to the zone axis | Zero-tilt prior; joint Laue fit over 5 patterns (±1.5°, then ±0.8°), then 9 patterns (±0.4° and ±0.8°) with the two-beam curve; tilt to null; the crystal followed by its lattice after each step; near the axis the estimates are averaged. Clusters, far-off crystals and poor results are left for another particle (up to four). | Nine-pattern estimate below 0.5 mrad, or the mean of three. |
| 5n–6n | Needles | Midpoint centred at 23 kx; height across the needle; beam across the needle by its diffraction signal; rotation about the needle axis (±10° in 2° steps) to the strongest off-row reflections; then stage 6. Up to three needles. | As stage 6; midpoint within 10 nm of the centre. |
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

- **Indexing.** The scorer counts zone axes with indices up to 3; the fit finds any axis with a two-dimensional
  pattern ([114] of Au once). Refusing such an axis needs the pattern indexed, and that needs the lattice type and
  parameters: for a cubic crystal the two shortest reflections and their angle are enough, but a ZnO pattern also
  fits a cubic indexing with a high index, so a material-blind test would refuse good needles. Should `run()` use
  what the specimen name says about the material (Au, MgO, ZnO)? It is what an operator knows, but it makes the
  solution specimen-aware. Not done.
- **Random orientations** (FeOx, some Au): the nearest counted zone axis is 4–14° away and the first pattern shows
  three to six spots, from core and shell together. The joint fit needs a lattice to start from.
- **Ag prisms:** no imaging mode on the twin tells an 8 nm Ag prism on a strand from the strand by darkness. Dark
  field (objective aperture displaced onto the 220 ring) or bright-field diffraction contrast are the candidates.
- **Imaging with the objective aperture:** centred, but the particle detector is tuned on Fresnel outlines.
- C2 aperture: "no walk" leaves the aperture 0.29 units from its true centre, cancelling the fixed lens walk. On
  this column the two cannot be distinguished by any measurement.
- The stage-to-pattern geometry (+α moves c along −y, +β along +x; pattern x, y = specimen x, y) is taken from
  the twin. A real column needs it measured (two extra patterns).
- Objective astigmatism (SOP 18; 250–280 nm hidden on the twin), coma-free alignment (19) and pattern centring
  (15) are not done: none affects the score here, but the HRTEM image would gain from 18 and 19.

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
- **2026-12-16 (night, unattended):**
  - Thick crystals: the transmitted beam was taken from the brightest disc; now from a pattern beside the particle.
    Two-beam rocking curve near the axis. Estimates averaged near the axis.
  - The crystal is followed by its lattice after tilt steps and for the final centring.
  - Exposure can only be shortened; dose estimate bounded by the disc area; per-pattern guard.
  - Poor results (above 4 mrad) go to another particle; a whole field away between particles.
  - Look magnification by particle size (330 / 200 / 94 kx).
  - Objective aperture centred by screen current (SOP 16); not used for imaging yet.
  - Needles: `zalib/needle.py`, four seeds 0.71–0.84.
  - MgO_cubes_on_lacey (was 0): five seeds 0.81–0.90. Powder 0.78–0.87. Au 0.62–0.91, once on [114] (0).
  - Second twin (`~/mlm3/start_twin.sh`, port 7525) used for parallel tests: `TWIN=headless batch.sh ...`.
  - Dev tools: `far_eval.py` (rocking-curve models on a tilt grid), `objap.py`, `objlook.py`, `look_search.py`,
    `batch.sh`; `tiltgrid.py` records wide grids with re-location per row.
