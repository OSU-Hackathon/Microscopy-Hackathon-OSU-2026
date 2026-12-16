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

## 3. Multi-seed sweep, first pass (seeds 11, 27, 31, 42, 77)

Code: section 1 plus the section 2 fixes. Samples 0-3 on the app twin (7524), 4-7 on the headless twin (7525); one
harness call per (specimen, seed). Score (theta in mrad); "off" = particle centre offset / field at the end (found
needs <= 0.25); rescue = index rescues started.

| Specimen | 11 | 27 | 31 | 42 | 77 | mean | runs scoring |
|---|---|---|---|---|---|---|---|
| Au_on_holey_carbon | 0.769 | 0 (29.6) | 0.829 | 0.857 | 0.810 | 0.653 | 4/5 |
| MgO_cubes_on_lacey | 0.845 | 0.791 | 0.849 | 0 (off 0.31, theta 0.7) | 0 (no aligned particle) | 0.497 | 3/5 |
| MgO_small_cubes | 0.834 | 0.810 | 0.836 | 0.876 | 0.848 | **0.841** | 5/5 |
| FeOx_core_shell | 0 (86) | 0 (194) | 0.305 (6.2) | 0 (134) | 0 (148) | 0.061 | 1/5 |
| nanotubes_on_lacey | 0 | 0 | 0 | 0 | 0 | 0 | 0/5 (never found) |
| needles_on_holey | 0 (lost) | 0 (off 0.34, theta 0.7) | 0 (lost) | 0 (lost) | 0 (off 0.44) | 0 | 0/5 |
| Ag_nanoprisms | 0.860 | 0 (not found) | 0 (not found) | 0 (off 0.26, theta 1.2) | 0 (off 0.27, theta 0.4) | 0.172 | 1/5 |
| MgO_Au_ZnO_powder | 0.817 | 0.786 | 0.835 | 0.839 | 0.862 | **0.828** | 5/5 |

Failure modes, and whether the workflow or the specimen was at fault:

| Mode | Runs | Cause | Fix (section 4) |
|---|---|---|---|
| Right axis, particle just outside a quarter of the field | MgO lacey 42, Ag 42, Ag 77, needles 27 | workflow: at 660 kx the field is 90 nm, so the true centre of a 25-60 nm cube or prism, or a 900 nm needle's midpoint, must be within 22 nm | final frame at 330 kx with 2048 px (same 0.09 nm pixel, 184 nm field, 46 nm allowed) |
| FeOx aligned to an FeO axis | FeOx 11, 42, 77 (josh's loop at 0.03-0.1 mrad) | workflow: the twin's FeO shell is epitaxial (one orientation matrix with the core) and gives the strong reflections; the score counts the hematite core, and FeO [110]/[111] are no low-index hematite axes | composite FeO + Fe2O3 lattice, zone axes of hematite; a fit at josh's axis decides whether it counts, else the rescue |
| Needle sample: compact search first | needles 11 (250 s on two needle pieces) | workflow | needle search first on the needle specimen |
| Needle not recognised after the tilt | needles 11 (rescue reached [-1 -1 0] at 1.8 mrad, then no centring) | workflow: the re-look only accepted a needle of the same length | the nearest needle-like object instead |
| Ag search: too few wide fields, or stopped at an hBN edge taken for a needle | Ag 27, 31 | workflow (the region is sparse: ~0.2 prisms per um2 there) | 25 wide fields for Ag; no needle stop on that specimen |
| Wrong orientation from a 3-5 spot fit | Au 27 (indexed loop confident on a {210} axis 30 mrad away) | specimen (8 nm sphere far from any axis; sparse pattern) | open |
| Nanotubes not found | all | workflow (3 nm tubes) | open |

## 4. Fixes after the sweep

| Fix | Check (twin) | Before | After |
|---|---|---|---|
| Final frame at 330 kx with 2048 px (184 nm field) + Ag: 25 wide fields, no needle stop | Ag 27 (headless) | 0 (not found) | **0.820** (0.71 mrad, off 0.13, 224 s) |
| Needle search first on the needle specimen; final re-centring takes only a piece along the chosen needle | needles 27 (headless) | 0 (off 0.34) | **0.795** (0.85 mrad, off 0.04, 186 s) |
| (same) | needles 11 (headless) | 0 | 0: rescue reached [0 -1 0] at 0.72 mrad, but after the 7.6 deg tilt the needle had moved out of the 23 kx look and was not seen again (open) |
| Composite FeO + Fe2O3 lattice (epitaxial shell) | FeOx 11 (app) + ground-truth probe | 0 | not used: fits from 3-7 spots never trusted (cost 4-9), true orientation costs 1.2 > 0.8 limit, 50-230 s per fit; this particle was 210 mrad from any counted hematite axis. Back to the separate phases |

Also: the objective-aperture centring is skipped with a ZeroDivisionError on some seeds (FeOx 11, 31, 42; needles 27);
the run goes on without it (FeOx 31 scored). Its location is now logged.

Second sweep (same five seeds, code of this section): to come.
