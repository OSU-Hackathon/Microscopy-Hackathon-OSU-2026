# Status and next steps (saved 2026-12-15)

## Where we are
- `zone_axis_solution.py` runs end to end under the official scorer (`run_test.py`, seed 2026, MgO_small_cubes, lod auto).
- Best official run (#5, log `za_dev/score5.log`):
  - Scored 0. The only failing factor is the zone axis.
  - found = true (offset 0.15), camera = 1.0, focus = 0.605, 253 s, eucentric error 0.036 µm.
  - Misorientation was 70 mrad. The score needs < 10 mrad.
- Since run #5, `nbd_pattern` uses `spot_chain` and aims the beam at the particle, so patterns are clean (~12–16 spots).
- Dataset: `za_dev/pats2/` holds 25 nano-beam patterns of one particle on a ±1° α/β grid, with truth in `pats2/index.json` (`beam_crystal`, mis).
  - The collection's camlog showed 1 over-exposed and 1 damage-risk frame out of 133. Check which frame before the next scored run.

## Key findings this session (twin diffraction model, `multiscale/engine.py::diffraction`)
1. **The twin runs at 300 kV:** λ = 1.9687 pm, so MgO 200 sits at 9.35 mrad. The metadata pixel scale (1/m × λ) is correct; the old 200 kV assumption was wrong.
2. **Spot positions = λ·G_beam + τ**, where τ is the hidden beam tilt. The transmitted beam is where the beam lands. So the **spot lattice origin is offset from the central beam by about (1.2, 1.9) mrad** in this session.
   - This was measured by voting on Friedel-pair midpoints over all patterns.
   - The offset must be estimated in each run (beam tilt is randomised).
3. **Excitation:** s_g = −(G_z + λg²/2). Intensity is two-beam: q² sin²(πγt)/γ², with γ² = s² + q².
   - `dev/refl_MgO.json` holds the MgO q values, built with `dev/mk_refl.py` (offline only).
4. **Scoring:** any zone with |u|,|v|,|w| ≤ 3 counts. MgO cubes lie on a {100} facet (tilt sd 2°), so [001] is within a few degrees of the beam at stage (0,0).
5. **The pattern rotation is stable:** the [001] square-lattice angle ψ ≈ 59° (mod 90°) in every pattern.

## Estimator (`dev/zfit.py`, run from `za_dev/` where the data is)
- `measure(pat, mrad_px, origin)`:
  - Finds ψ.
  - Samples the intensity at every [001] ZOLZ lattice point, absent spots included.
- `fit_single`:
  - Grid-fits the crystal tilt τ (mrad).
  - Matches truth `beam_crystal` xy to about 5–15 mrad on most patterns, with occasional sign flips of one component.
  - Raise `tmax` from 60 to about 110; true |τ| reaches 80.
- `fit_joint` + `refine_joint` + `zone_move`:
  - Fits 3 patterns at (α,β), (α+1°,β), (α,β+1°) with τ_k = τ0 + 17.45·R(θ)·F·Δtilt_k, then gives the stage move to τ = 0.
  - **Not validated yet.** The first triple tested (ref −1,−1) was wrong: 132 mrad residual, with a 2nd-best cost ratio of 1.01, so the result was ambiguous.
  - The ref pattern of that triple had an outlier ψ (65°), so first try fixing ψ to the median over the patterns.
  - Test script: `dev/zjoint_test.py`. Truth stage Jacobian from the grid ≈ [[15, −9], [9, 15]] mrad/deg.
- `indexer.py`: general SO(3) indexer. Single patterns are ambiguous (one systematic row), so it is kept for reference only.

## Next steps
1. In `zfit`:
   - Fix ψ to a shared median value.
   - Raise `tmax` to 110.
   - Rerun `zjoint_test.py` on several triples. The goal is a residual after the move < 10 mrad.
   - If the result is still ambiguous, add a 4th pattern or use the truth-free prior that θ is the same for every particle in a run.
2. Integrate into `zone_axis_solution.py::zone_axis()`:
   - Estimate the origin offset from Friedel midpoints.
   - Measure 3 patterns, do the joint fit, then move in steps of ≤ 1–2° with recentre.
   - At the new tilt, take a pattern and refit with all patterns.
   - Stop when |τ| < 3 mrad.
3. Rerun `python galileo/run_test.py` (port 7534, lod auto), then `--all`.
4. Improve focus (currently 0.6) and wall time.

## How to restart
- Start the twin on port 7534 with the app venv python, as in the README "Setup" section. Do not touch the desktop app's twin on 7524.
- Development scratch, logs and pattern data live in `za_dev/`. Copies of the estimator code are in `galileo/dev/`.
