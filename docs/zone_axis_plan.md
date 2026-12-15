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

- **The twin** is run by the Microscopy Hackathon 3 app. AutoScript listens on `127.0.0.1:7524`. It simulates a
  Titan 300 kV (`titan_3217`) with Scherzer defocus about −61 nm.
- **The MCP server** `tem-twin` is at `http://127.0.0.1:8000/mcp`, registered at user scope in Claude Code. Use it
  to look at the twin and change it interactively.
- **Python:** use the app's own environment, which already has AutoScript, numpy, `tem_twin3` and
  `tem_twin3.autoalign.AutoAligner`. Run `source zone_axis/env.sh` first. It sets `$PY`, `$EDMORE` (a symlink shim
  in `~/.mlm3/EDMORE` that points at the app runtime) and `PYTHONPATH`, so that `from mlm3 import zone_axis as za`
  works.
- **Running the test:** `source zone_axis/env.sh && cd MLM3_Challenges && $PY -m mlm3.zone_axis <solution.py> --samples MgO_small_cubes`
- **The machine has about 17 GB of RAM.** An HRTEM frame at 660 kx needs 2–6 GB in the twin. The challenge
  suggests starting the twin with `TEM_TWIN_LEAN=1`.

### Version gap: the app's twin is older than the challenge expects

The bundled twin is EDMORE main-dev from 28 Nov to 2 Dec. These configuration keys **return `''`** on it:

| Key | Effect of the gap |
|---|---|
| `twin.camlog` | The camera-safety score can't be computed locally, and `za.camera_safety` crashes. |
| `twin.lod=meso` | No fast development mode. Frames below 660 kx are fast anyway, about 1 s. |
| `twin.diffraction` | The progressive two-beam/dynamical nano-beam diffraction may differ. |

To reproduce the official scoring, clone https://github.com/ben-mengz/EDMORE (main branch) and run its twin with
`python -m tem_twin3 --headless` from `vendor/talos-twin`. **Decision still open.**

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

## 5. Strategy: a sequential pipeline

Each stage is one function with a "done" check. During development, verify each stage against ground truth.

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

- Should we use the app's twin as it is, or install EDMORE main for the official camlog and diffraction behaviour?
- Index the diffraction pattern directly, or tilt-scan for maximum pattern symmetry? Possibly both, as coarse and
  fine steps.
- Which particle-detection settings hold across all 8 specimens?

## Log

- **2026-12-15:**
  - Registered the `tem-twin` MCP server.
  - Cloned MLM3_Challenges.
  - Confirmed the harness runs with the app's Python through the EDMORE shim.
  - Ran the probe (section 4).
  - Found the version gap (section 2).
  - Confirmed the `perfect` level zeroes the hidden misalignment.
  - The twin was left at level `perfect` with MgO_small_cubes loaded, tilted, drift on.
