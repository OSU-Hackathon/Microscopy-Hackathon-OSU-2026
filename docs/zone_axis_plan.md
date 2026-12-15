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

## 5. Strategy: a sequential pipeline

Each stage is one function with a "done" check. During development, verify each stage against ground truth.

**Status (2026-12-15):** `zone_axis/solution.py` (library `zone_axis/zalib`) runs stages 0, 2, 3 and 7 end to end.

Official test, MgO_small_cubes, atoms on:

| Seed | Found (centre offset) | Focus factor | Camera | Misorientation | Time |
|---|---|---|---|---|---|
| 2026 | yes (0.04) | 0.97 | 1.0 | 56 mrad | 36 s |
| 7 | yes (0.06) | 0.86 | 1.0 | 117 mrad | 40 s |
| 42 | yes (0.03) | 0.76 | 1.0 | 68 mrad | 34 s |
| 3 | yes (0.03) | 0.84 | 1.0 | 126 mrad | 44 s |

The score is still 0, because the misorientation (the stage tilt, all [001]) is beyond 10 mrad: stages 5–6 are next.

Other specimens (fast mode, seed 2026):
- found: Au, MgO on lacey, MgO/Au/ZnO powder;
- not found: FeOx core-shell, nanotubes, ZnO needles, Ag prisms;
- height failed on Au_on_holey_carbon (focus 15 µm off).

Run: `source zone_axis/env.sh && $PY zone_axis/dev_run.py --sample MgO_small_cubes --seed 11 [--fast]`, which
prints ground truth after each stage. Official test: `cd MLM3_Challenges && $PY -m mlm3.zone_axis
../zone_axis/solution.py --samples MgO_small_cubes --seed 2026 --port $TWIN_PORT --out ~/mlm3/runs/<name>`.


| # | Stage | Method | Done when |
|---|---|---|---|
| 0 | Safe start | Read the screen current. Use imaging mode, screen up, a spread beam. Route **every** BM-Ceta frame through a `safe_acquire` guard that predicts the peak e/px/frame and e/px/s and shortens or sums frames. Use the Flucam for any focused beam. | No frame over the full well or the damage limit. |
| 1 | Usable beam | At low magnification on the Flucam, centre the beam with beam shift and spread it with intensity. `AutoAligner` (allowed) can centre the beam, C2 and gun. | The disc is centred and larger than the field. |
| 2 | Coarse eucentric height | At 46 kx, image at α and α + 1°, cross-correlate, z ≈ shift/sin Δα (sign from direction), correct with stage Z. Repeat with ±2–5° until the walk is under about 20 nm/°. Do this **before** searching, because the starting defocus blurs everything. | `eucentricZ_um` about 0. |
| 3 | Find a particle | At 46–94 kx, threshold and pick blobs by size, contrast and shape. Prefer an isolated particle. Centre it with stage x/y, approaching each move from the same direction (backlash). | A crystal within about 5% of the field centre. |
| 4 | Fine height | Repeat stage 2 on the particle at 94–200 kx. Recentre after each tilt. | The walk is under a few nm/°. |
| 5 | Orientation | Nano-beam diffraction: converge the beam (crossover), place it on the particle with beam shift, look on the Flucam first, estimate the dose rate (I / (e · area per native px)), then a safe BM-Ceta frame (beam stop or short exposure with frame summing). Detect the spots, calibrate camera length, index (MgO rock salt a = 0.421 nm; other specimens differ), solve for the beam direction in the crystal frame. | A consistent index with low residual. |
| 6 | Tilt to the zone axis | Pick the [uvw] that needs the smallest reachable (α, β) change (α ±70°, β ±30°; stage model as `fields.stage_rotation`). Tilt in 0.5–1° steps, recentre and re-measure after each step, and make the final approach from one direction. Near the axis, refine on the symmetry of the spot pattern or Laue circle. | θ < 2 mrad. The score falls linearly to 0 at 10 mrad. |
| 7 | HRTEM | Go to 660 kx in imaging mode and recentre. Set focus at Scherzer (about −61 nm), measured (FFT/Thon rings, or `beam_tilt_autofocus`) and not assumed. Save the `.npy` and end in imaging mode. | Centred, defocus within ±20 nm of Scherzer. |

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

- Index the diffraction pattern directly, or tilt-scan for maximum pattern symmetry? Possibly both, as coarse and
  fine steps.
- Which particle-detection settings hold across all 8 specimens? Size and shape priors per specimen: needles,
  tubes and 60 nm prisms fail the current size and aspect limits.
- Why does the height stage fail on Au_on_holey_carbon (holey film: large holes, little edge)?
- Stage 1 (beam centring) is not implemented. Prepare's beam was usable at 9.5–330 kx with intensity 0.75–0.95.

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
