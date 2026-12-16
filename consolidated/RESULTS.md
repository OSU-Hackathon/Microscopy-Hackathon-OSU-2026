# Results: consolidated model (from josh)

Score per specimen = found x images x max(0, 1 - theta/10 mrad) x focus x camera / (1 + t/1800); total = mean over
the eight specimens. Runs on the TEM twin (EDMORE clone), each specimen prepared with its official seed (2026 + its
index in the list), one specimen per harness call, split over the app twin (7524) and the headless twin (7525).
Runs on the same seed differ (image noise decides which particle is picked).

## 1. Baseline on the official seeds (2026-12-16)

Code: this branch before the Ag search profile and the hematite fixes (see section 2).

| Specimen | Seed | Consolidated | theta (mrad) | Time (s) | josh official (all2026e) |
|---|---|---|---|---|---|
| Au_on_holey_carbon | 2026 | 0.859 | 0.45 | 109 | 0.805 |
| MgO_cubes_on_lacey | 2027 | 0.827 | 0.20 | 261 | 0.894 |
| MgO_small_cubes | 2028 | 0.760 | 1.47 | 178 | 0.865 |
| FeOx_core_shell | 2029 | **0.543** | 1.22 | 853 | 0 |
| nanotubes_on_lacey | 2030 | 0 (no particle found) | - | 227 | 0 |
| needles_on_holey | 2031 | 0.721 | 1.04 | 202 | 0.784 |
| Ag_nanoprisms | 2032 | 0 (no particle found) | - | 160 | 0 |
| MgO_Au_ZnO_powder | 2033 | 0.851 | 0.49 | 164 | 0.856 |
| **Total** | | **0.570** | | | **0.526** |

- FeOx: josh's loop ended on hematite [4 0 -1] (high index, not counted); the indexed rescue took the stage to
  [-3 0 1] (145 mrad away) and josh's loop finished at 0.16 mrad. Slow (853 s): hematite fits took ~70 s each and
  a residual-length bug in the ported fit cost one particle (both fixed afterwards).
- Lacey / small / needles a little below josh's official run: within the run-to-run spread seen so far; the
  multi-seed sweep (section 3) decides.

## 2. Fixes after the baseline (single-specimen checks)

| Fix | Check | Before | After |
|---|---|---|---|
| Ag search profile: thin plates found by their outline (energy detector), carbon knots < 30 nm ignored | Ag 2032 | 0 | **0.885** (0.29 mrad, 145 s) |
| Fixed residual length in the indexed fit (hematite crash) | offline MgO patterns | crash on FeOx | same fits as before |
| Hematite reflections < 20 % of the strongest dropped (fit speed) | offline | ~70 s per fit | (sweep) |

Development checks on Au (troubleshooting specimen):

| Run | Twin | Score | Notes |
|---|---|---|---|
| Au seed 31, first version | headless | 0.774 | josh alone: 0 (all four particles far or high-index); Xiangchao: 0.547 |
| Au seed 31, 2nd | headless | 0.758 | rescue on particle 2: [0 -1 -3] predicted 9.7 mrad away, josh loop finished at 0.23 mrad |
| Au seed 31, 4th | app | 0.744 | aligned directly ([0 -1 0], 200 s) |
| Au seed 31, 3rd | headless | 0.717 | rescue on particle 3 (403 s) |
| Au seed 27 | app | 0.845 | no rescue needed (144 s) |

## 3. Multi-seed sweep

To come: seeds 11, 27, 31, 42, 77 for all eight specimens (mean, worst, best, time, failure modes, rescue use).
