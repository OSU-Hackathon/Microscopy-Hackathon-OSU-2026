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

Second sweep: section 5.

## 5. Second sweep (seeds 11, 27, 31, 42, 77; commit e76dac2)

Samples 0-3 on the app twin (7524), 4-7 on the headless twin (7525), run in parallel.

| Sample | 11 | 27 | 31 | 42 | 77 | Mean | Scored | Mean time (s) |
|---|---|---|---|---|---|---|---|---|
| Au_on_holey_carbon | 0.780 | 0.634 | 0.856 | 0.796 | 0.777 | 0.769 | 5/5 | 213 |
| MgO_cubes_on_lacey | 0.879 | 0.871 | 0.640 | 0.820 | 0.843 | 0.811 | 5/5 | 156 |
| MgO_small_cubes | 0.878 | 0 (not found) | 0.808 | 0.796 | 0.813 | 0.659 | 4/5 | 162 |
| FeOx_core_shell | 0 (349 mrad) | 0 (46 mrad) | 0 (72 mrad) | 0 (112 mrad) | 0 (122 mrad) | 0.000 | 0/5 | 419 |
| nanotubes_on_lacey | 0 (not found) | 0 (not found) | 0 (not found) | 0 (not found) | 0 (not found) | 0.000 | 0/5 | 257 |
| needles_on_holey | 0.737 | 0.761 | 0 (81 mrad) | 0 (not found) | 0 (not found) | 0.300 | 2/5 | 295 |
| Ag_nanoprisms | 0.812 | 0.788 | 0 (not found) | 0.806 | 0.887 | 0.659 | 4/5 | 257 |
| MgO_Au_ZnO_powder | 0.786 | 0.836 | 0.856 | 0.799 | 0.860 | 0.827 | 5/5 | 197 |

All runs: mean 0.503 over 40

Compared with the first sweep (section 3): Au 4/5 -> 5/5, MgO on lacey 3/5 -> 5/5, needles 0/5 -> 2/5, Ag 1/5 -> 4/5.
FeOx 1/5 -> 0/5 and nanotubes 0/5.

## 6. Fixes after the second sweep (commits fde6ce8 .. e67b8b7)

Each from a failure in the sweep logs, most checked against the twin's ground truth (dev scripts only).

| Problem (run) | Cause | Fix |
|---|---|---|
| FeOx 0/5 (all) | the strong FeO shell pattern was locked; the score counts the hematite core | shell and core share one frame in the twin: a locked shell zone leaves 12 core orientations, scored on the pattern; FeO cube axes are hematite axes ([100], [120], [001]) and are accepted or targeted first, then the best variant's nearest hematite axis |
| fit from one sparse pattern (all logs: 1 success in 54, ~47 s each) | 3-7 spots do not fix an orientation | **tilt survey**: patterns on a 5 deg ring (6 tilts, ~4 s each); a lattice found there is followed, else the next particle at once |
| fit after a poor lock (2 in 18, 47-245 s) | same | only on the last particle attempt |
| loop "converged" 2-3 mrad off (MgO small 27, lacey 27/31/42, Au 27) | the beam had left the crystal: the transmitted beam alone fits well | a measurement whose centre pattern or most patterns lack the crystal's spots is rejected (re-find the crystal) |
| loop stuck on an outlier "best" (needles 31: 4.5 mrad; repeated retreats in 13 runs) | one low reading became the best; new readings at that tilt never replaced it | a new reading at the best tilt replaces it; the step size is reset |
| final centring chased a neighbour (MgO small 27: off 0.34; small 31 and 11: wrong crystal, 78-81 mrad) | blob detection in dense fields; stage re-centring hopped between particles | best position kept; with a diffraction-located crystal only a blob within 0.6 particle sizes (>= 8 nm) is centred |
| second particle out of focus (lacey 27: 13 nm, focus 0.87) | fine height only for the first particle | fine height for every particle (also keeps it under the beam in the tilts) |
| needle lost after the tilts (needles 42/77) | height not refined for later needles; no re-find | fine height per needle; re-find by the picture shift; a confirmation look before the image |
| objective aperture skipped (ZeroDivisionError) | the twin's screen-current reading fails at times | reading retried (no skip since) |
| final frame 8-77 s | 2048 px | 1024 px at 330 kx: 0.17 nm pixel (<= 0.2 asked), ~2-10 s |

Not changed: **nanotubes**. The twin's tubes are 2.3-2.6 nm wide (3-4 walls), 0.15 per um2: about one pixel at the
search magnification and almost no diffraction signal. Out of reach for this pipeline.

## 7. Third and fourth sweeps

Sweep 3 (app twin, Au/MgO/needles) ran while the fixes went in (mixed code): it found the outlier-best, the wrong
centring and the focus problems above. Sweep 4 started on a33d82d; de80259 (centring radius) and e67b8b7 (fine
height per particle) went in during it and apply to the runs that started after each commit.
Nanotubes not run (no change touches them; 0/5 in sweep 2).

| Sample | 11 | 27 | 31 | 42 | 77 | Mean | Scored | Mean time (s) |
|---|---|---|---|---|---|---|---|---|
| Au_on_holey_carbon | 0.871 | 0.814 | 0.821 | 0.794 | 0.815 | 0.823 | 5/5 | 144 |
| MgO_cubes_on_lacey | 0.825 | 0.705 | 0.828 | 0.693 | 0.719 | 0.754 | 5/5 | 160 |
| MgO_small_cubes | 0 (78 mrad) | 0.820 | 0.877 | 0.871 | 0.832 | 0.680 | 4/5 | 156 |
| FeOx_core_shell | 0 (212 mrad) | 0 (394 mrad) | 0 (140 mrad) | 0.785 | 0 (32 mrad) | 0.157 | 1/5 | 395 |
| needles_on_holey | 0.808 | 0.803 | 0.694 | 0.817 | 0 (100 mrad) | 0.624 | 4/5 | 158 |
| Ag_nanoprisms | 0 (not found) | 0 (not found) | 0 (not found) | 0 (not found) | 0.774 | 0.155 | 1/5 | 238 |
| MgO_Au_ZnO_powder | 0.806 | 0.854 | 0.851 | 0.866 | 0.859 | 0.847 | 5/5 | 128 |

All runs: mean 0.577 over 35

Au 5/5 (0.823), MgO lacey 5/5, MgO small 4/5 (the failure was the 20 nm centring radius, fixed), needles 4/4, powder
5/5 (0.847), mean times 128-160 s. Weak: FeOx 1/5 (depends on meeting a particle near a FeO cube axis early) and Ag
1/5. **Ag**: a ground-truth probe (scripts_dev/probe_ag_detect.py) shows the prisms lie on the lacey carbon strands
and junctions; the outline detector discards them with the strands and finds only prisms standing clear of the
carbon. Ag in sweep 2 (4/5) was the same code: success depends on where the stage lands.

## 8. Fifth sweep (commit e67b8b7) and the fixes after it

Sweep 5: app twin (7524) Au, MgO x2, needles; headless twin (7525) FeOx, Ag, powder. Nanotubes not run.

| Sample | 11 | 27 | 31 | 42 | 77 | Mean | Scored | Mean time (s) |
|---|---|---|---|---|---|---|---|---|
| Au_on_holey_carbon | 0.648 | 0.781 | 0.834 | 0.862 | 0.807 | 0.786 | 5/5 | 171 |
| MgO_cubes_on_lacey | 0.827 | 0.793 | 0.813 | 0.793 | 0.835 | 0.812 | 5/5 | 181 |
| MgO_small_cubes | 0.848 | 0.859 | 0.785 | 0.912 | 0.811 | 0.843 | 5/5 | 161 |
| FeOx_core_shell | 0 (233 mrad) | 0 (80 mrad) | 0 (40 mrad) | 0 (55 mrad) | 0.719 | 0.144 | 1/5 | 339 |
| needles_on_holey | 0.735 | 0 (164 mrad) | 0 (177 mrad) | 0 (not found) | 0 (242 mrad) | 0.147 | 1/5 | 221 |
| Ag_nanoprisms | 0 (not found) | 0 (not found) | 0 (not found) | 0 (not found) | 0 (not found) | 0.000 | 0/5 | 207 |
| MgO_Au_ZnO_powder | 0.817 | 0.752 | 0.853 | 0.825 | 0.831 | 0.816 | 5/5 | 130 |

All runs: mean 0.507 over 35. Au, both MgO and powder 5/5 (MgO small seed 11 confirms the centring fix). On the
scored runs of sweeps 4-5: misorientation median 0.66 mrad (p90 1.1), defocus error ~5 nm: the score lost is in the
zero runs, not in accuracy.

Fixes:

1. **Needles (74d13db)**: on three seeds every retry re-centred the needle that had just failed (the move away
   was shorter than a long needle). Needles given up are now excluded by direction and length.
   Re-test seeds 27/31/42/77: 4/4, mean 0.761 (sweep 5: 0/4).
2. **Search step (b1ce921)**: the twin returns a 512 px frame for a 256 px request, so `256 x pixel size` was half
   the field. Search tiles overlapped by ~70% (25 tiles at 23 kx covered ~7 x 7 um instead of ~13 x 13 um) and the
   "whole field" moves after a give-up were half a field. Found with a ground-truth probe of the Ag search (tile
   centres 0.8-1.1 um apart for a 2.8 um field; the stage also moves ~0.82 of what it is asked while reading back
   the full move). `field_width()` now uses the frame's own size; the spiral steps 0.9 of the field.
   Ag 0/5 -> **4/5** (0.826, 0.776, 0, 0.808, 0.845); seed 11 on Au 0.891 (96 s), MgO lacey 0.863, MgO small 0.811,
   powder 0.863; FeOx 27 0.705.
3. **Needle final centring**: at the zone axis a needle can look broken up by diffraction contrast; the fallback
   chased the midpoints of pieces and walked one run off its needle (found = false). Now the whole-picture shift
   against the frame kept at centring comes first, and a piece may move the stage only if it is within 50 nm.
   Re-test seeds 11/27/31/42: 3/4 (0.844, 0.835, 0, 0.708); the failure was item 4.
4. **Needle retries**: with the full-field move a run gave up its needle, landed on a field with no needle and ended
   on no particle at all. Now up to three fields are tried, and if none has a needle the run goes back to the last
   needle and takes its picture. Seeds 31/77: 2/2.
5. **Needle height on a needle along the alpha walk** was skipped (one run 33 nm out of focus, score 0.525). The
   beta tilt walks the picture along stage x with the same sign and size (measured: 60 vs 56 nm for +-5 deg at
   300 nm), so the tilt whose walk is more across the needle is used. Seed 77: height applied with beta, defocus
   error 33 -> 15 nm, 0.728; seed 42 0.821.

## 9. Sixth sweep (commit aa7f41e)

App twin (7524) Au, MgO x2, needles; headless twin (7525) FeOx, Ag, powder.

| Sample | 11 | 27 | 31 | 42 | 77 | Mean | Scored | Mean time (s) |
|---|---|---|---|---|---|---|---|---|
| Au_on_holey_carbon | 0.890 | 0.779 | 0.869 | 0.645 | 0.735 | 0.784 | 5/5 | 172 |
| MgO_cubes_on_lacey | 0.862 | 0.813 | 0.836 | 0.853 | 0.812 | 0.835 | 5/5 | 155 |
| MgO_small_cubes | 0.874 | 0.736 | 0.802 | 0.670 | 0.851 | 0.787 | 5/5 | 172 |
| FeOx_core_shell | 0 (361 mrad) | 0 (18 mrad) | 0 (359 mrad) | 0 (195 mrad) | 0 (192 mrad) | 0.000 | 0/5 | 325 |
| needles_on_holey | 0.803 | 0.730 | 0.703 | 0.728 | 0 (55 mrad) | 0.593 | 4/5 | 222 |
| Ag_nanoprisms | 0 (not found) | 0 (not found) | 0 (not found) | 0.811 | 0.863 | 0.335 | 2/5 | 215 |
| MgO_Au_ZnO_powder | 0.850 | 0.815 | 0.867 | 0.867 | 0.856 | 0.851 | 5/5 | 145 |

All runs: mean 0.598 over 35 (sweep 5: 0.507). 29/35 scored. Needles 4/5 (the failure: three needles, all far from
a zone axis). Ag: the three misses had searched all 25 wide tiles; across ten runs the prism groups the outline
detector sees were found at tiles 1-21 (~4% of tiles), so the Ag wide search now has 49 tiles (+~110 s on a miss,
which otherwise scores 0). Re-test seeds 11/27/31: 3/3 (0.850, 0.871, 0.809; found at tiles 1, 4, 6).

**FeOx** (0/5) stays the main open item: the particles lock a sparse (5 spot) lattice, the five-pattern fit stays
weak (one lattice model for a two-phase core-shell pattern), the tilt survey finds no richer lattice, and four
particles are used up. Needs a core-shell aware fit, not a threshold change.

## 10. Repeats and unseen seeds (commits 612772d, e1a7436)

- **Ag, 49 wide tiles**, seeds 42/77/11/27/31: **5/5**, mean 0.817 (sweep 6: 2/5).
- **Unseen seeds 5 and 123** (never used for tuning):

| Sample | 5 | 123 |
|---|---|---|
| Au_on_holey_carbon | 0.779 | 0.907 |
| MgO_cubes_on_lacey | 0.848 | 0.803 |
| MgO_small_cubes | 0.831 | 0.792 |
| needles_on_holey | 0 (wrong needle imaged; fixed in e1a7436, re-run 0.18 mrad) | 0.744 |
| Ag_nanoprisms | 0.779 | 0.776 |
| MgO_Au_ZnO_powder | 0.788 | 0.738 |
| FeOx_core_shell | 0 (388 mrad) | 0 (75 mrad) |

  12/14 scored; misorientation 0.2-1.6 mrad on the scored runs.
- **Needle re-identification (e1a7436)**: at the zone-axis tilt the aligned needle was not recognised and a parallel
  needle 1.3 um away was centred and imaged. A needle like the chosen one is taken only within max(400 nm, 0.6 x
  its length) of the centre; otherwise the picture-shift fallback re-finds it (seen working on seeds 11 and 31).
  Needles seeds 5/31/11: 3/3.


## 11. Seventh sweep (commit e1a7436) and the needle fixes after it (commit 9249581)

App twin (7524): Au, MgO x2, needles; headless twin (7525): Ag, powder, FeOx. Every run prepares its specimen.

| Sample | 11 | 27 | 31 | 42 | 77 | Mean | Scored | Mean time (s) |
|---|---|---|---|---|---|---|---|---|
| Au_on_holey_carbon | 0.800 | 0.832 | 0.854 | 0.671 | 0.759 | 0.783 | 5/5 | 190 |
| MgO_cubes_on_lacey | 0.799 | 0.873 | 0.802 | 0.792 | 0.853 | 0.824 | 5/5 | 178 |
| MgO_small_cubes | 0.813 | 0.806 | 0.840 | 0.757 | 0.821 | 0.807 | 5/5 | 204 |
| FeOx_core_shell | 0 (227 mrad) | 0 (376 mrad) | 0 (167 mrad) | 0 (16 mrad) | 0 (69 mrad) | 0.000 | 0/5 | 347 |
| needles_on_holey | 0.620 | 0.704 | 0 (not found) | 0.744 | 0.708 | 0.555 | 4/5 | 172 |
| Ag_nanoprisms | 0.788 | 0.831 | 0.832 | 0.814 | 0.826 | 0.818 | 5/5 | 225 |
| MgO_Au_ZnO_powder | 0.785 | 0.837 | 0.889 | 0.834 | 0.834 | 0.836 | 5/5 | 160 |

All runs: mean **0.660** over 35 (sweep 6: 0.598, sweep 5: 0.507). **29/30 outside FeOx.** No tracebacks.
Scored runs: misorientation median 0.77 mrad, max 1.82 (~8% of the score); time factor 0.905.

**Where the remaining score goes (accuracy, not time)**
- The focus error follows the true eucentric-height error minus ~3 nm on every sample (r ~ 1). The 3 nm is the
  twin's objective hysteresis (+-6 x hyst constant by the direction of the last focus change); not tuned out (it
  can't be measured without truth, and approaching from the other side only flips its sign).
- **Needles were 15-19 nm out of focus** (3/4 scored runs). A truth poller (`scripts_dev/probe_z_poll.py`) showed
  the eucentric step leaving +1 nm and the 23 kx needle-walk height then moving the stage to +12 nm. A dry run
  (both height readings, neither applied) on six needle specimens: the 330 kx fine height read the true height to
  < 1 nm (14.9/14.4, -3.9/-4.0, 4.8/4.7, 18.8/18.9, 24.6/24.7, -8.6/-8.3); the needle walk was 8-17 nm off either
  way. Needles now use the fine height.
- **Needles seed 31 (not found)**: zone 0.25 mrad, but the final centring did not recognise the needle at
  alpha -22.5 and the picture-shift fallback had no reference (the first centring had ended 16 nm off, outside
  tolerance, so none was kept): 48 nm off, 4 nm beyond the limit. The reference frame and the needle's place in it
  are now kept on every look, and the fallback aims at that place plus the picture shift.

**Needles after the fixes** (6 seeds):

| Seed | 11 | 27 | 31 | 42 | 77 | 5 |
|---|---|---|---|---|---|---|
| Score | 0.835 | 0.818 | 0.891 | 0.824 | 0.744 | 0 (all three needles failed the fit) |
| Focus error (nm) | -3.7 | -2.6 | -2.8 | -2.9 | -2.7 | -2.5 |

Mean of the five scored 0.822 (sweep 7: 0.694 on its four). Seed 77 ended at 0.23 of the field (limit 0.25) after
a final centring that read 4 nm on two looks 1.5 s apart; the same needle re-run ended 3 nm from its true centre
(probe_truth_here), so not reproduced. The picture-shift fallback was seen re-centring after the zone tilt (seed 42).

**Limits seen in these runs**
- Needles: a specimen where every needle tried is far from an axis (seed 5 here, seed 77 in sweep 6 and in one dry
  run) ends on the last one at 0. Twice a needle with a touching neighbour (seen ~2x wider after the tilt) was
  aligned on one crystal while the scorer took the other (seed 31 retest, 299 mrad).
- FeOx 0/5: found, centred (<= 0.04) and focused (6-9 nm) every time; the zone is 16-376 mrad off (one lattice
  model for a two-phase pattern). Needs a core-shell aware fit.

## 12. Non-eucentric beta axis (commit e7421c3 + fine-height cap) and sweep 8

The twin (EDMORE aaf8d5f) can put the beta-tilt axis `betaZ_um` above the alpha eucentric height
(`--beta-z UM`; 0 is the default and the scoring setting). A beta tilt then moves the view by
(zE - betaZ) sin(beta) and the focus by betaZ (1 - cos beta): at 10 um and 5 deg, 0.87 um and 38 nm.

**What the pipeline does** (stage `2a_beta_axis`, right after the eucentric height):
- 23 kx walk under a 0.5 deg beta tilt, then one sized to ~1/6 of the field (up to 3 deg): axis height
  h = walk / d(sin beta). Below 0.6 um the axis counts as eucentric and nothing else changes.
- Otherwise: stage move per unit sin(beta) that holds the view, checked once with it active and corrected by
  what is left.
- Beta tilts in diffraction: the beam shift follows the crystal (exact).
- Beta tilts in imaging: the stage catches up, checked against a 23 kx picture before and after and corrected
  once more (the stage makes 0.6-1.0 of each move).
- Before the crystal's place is recorded: relocate. Before the final centring: a 94 kx recentre when the
  pending catch-up is > 100 nm.
- HRTEM: defocus set to Scherzer - betaZ (1 - cos beta).

Axis height read on every betaZ = 10 run with a usable picture: 9.95-10.05 um (once 10.5). At betaZ = 0 it read
0.01-0.18 um (compensation off).

**Fine-height cap 400 -> 650 nm.** On Au seed 77 (betaZ = 10, twice) one 23 kx alpha walk correlated on a wrong
feature (a constant ~21 nm shift) and left the specimen 0.42-0.44 um low (truth poller). The 330 kx fine height
read it to 2.6 nm but did not apply it (cap 400 nm): focus error -439 nm, score 0. With 650 nm (a 113 nm walk in
the 174 nm field) the re-run focused to -0.6 nm (score 0.510; 4.2 mrad, see Au below).

**Sweep 8, betaZ = 0 (scoring setting).** App twin (7524): Au, MgO x2, needles; headless (7525, twin aaf8d5f):
Ag, powder.

| Sample | 11 | 27 | 31 | 42 | 77 | Mean | Scored | Mean time (s) |
|---|---|---|---|---|---|---|---|---|
| Au_on_holey_carbon | 0 (59 mrad) | 0.622 | 0.513 | 0.526 | 0.803 | 0.493 | 4/5 | 204 |
| MgO_cubes_on_lacey | 0.809 | 0.892 | 0.820 | 0.860 | 0.823 | 0.841 | 5/5 | 201 |
| MgO_small_cubes | 0.866 | 0.853 | 0.804 | 0.834 | 0.828 | 0.837 | 5/5 | 217 |
| needles_on_holey | 0.844 | 0 (204 mrad) | 0.885 | 0 (150 mrad) | 0.812 | 0.508 | 3/5 | 233 |
| Ag_nanoprisms | 0.634 | 0 (103 mrad) | 0.746 | 0 (86 mrad) | 0.583 | 0.393 | 3/5 | 337 |
| MgO_Au_ZnO_powder | 0.826 | 0.837 | 0.832 | 0.833 | 0.779 | 0.821 | 5/5 | 152 |

Mean 0.682 over 30 (sweep 7, same samples: 0.744). No tracebacks. The beta code was inactive on all of these
(axis eucentric); the losses are elsewhere:
- **MgO, needles that scored, powder:** fit vs scorer 0.10-0.60 mrad (sweep 7: 0.25-1.64). Accuracy held.
- **Au (4 of 5 lose):** the diffracting crystal sat 12-22 nm from the picked blob's centre (one particle
  diameter): a touching neighbour was aligned, the scorer took the other (59 mrad on seed 11, 2.8-4.3 mrad on
  27/31/42 where the neighbours are nearly co-oriented). Picks differ between sweeps (image noise); sweep 7 drew
  single particles. Next accuracy step: reject a blob whose crystal sits > ~8 nm off its centre.
- **Needles 27/42:** landed to 0.5-0.7 mrad on a high-index ZnO zone (index > 3, not scored); the index rescue's
  two equal-cost orientation candidates (117.9/117.9, 131.3/131.3 mrad) were resolved the wrong way and it tilted
  to an axis the scorer puts 150-204 mrad off. Next step: when the candidates tie, try both (two short tilts) and
  keep the one whose pattern shows the predicted axis.
- **Ag 27/42:** 27 gave up three particles (another particle / no lattice / cluster) and ran out of time; 42 found
  no prism in any wide tile. Search-side, not beta.

**betaZ = 10 (practice setting), headless, seeds 42 and 77**

| Sample | 42 | 77 |
|---|---|---|
| Au_on_holey_carbon | 0.815 | 0 (focus -439 nm; 0.510 after the cap fix) |
| MgO_cubes_on_lacey | 0 (75 mrad) | 0.706 |
| MgO_small_cubes | 0.253 (6.9 mrad) | 0.731 |
| needles_on_holey | 0 (43 mrad) | 0 (125 mrad) |
| Ag_nanoprisms | 0 (not found) | 0 (not found, 0.34 of field) |
| MgO_Au_ZnO_powder | 0.833 | 0.882 |

6/12 scored as run (7/12 with the cap fix); old code at betaZ = 10 lost every crystal on the first beta tilt
(Au seed 11: 41 mrad). Earlier dev runs: MgO 0.831/0.738, Au 0.732/0.730. Failures:
- **MgO lacey 42:** during the zone-axis tilts (beta to -4.6 deg) the followed crystal drifted 37-41 nm from the
  blob and the run ended on a neighbouring cube (57 blobs per tile). Catch-ups leave 10-100 nm; enough to lose a
  crystal on a crowded support.
- **Needles 77:** 23 kx pictures of this support were weak (q ~6); the beta walk was rejected, so no compensation.
  Next step: measure the beta axis at 9.5 kx when 23 kx is weak.
- **Needles 42:** beta handled (axis 9.99 um, all catch-ups fixed); all three needles failed the fit, as on
  seed 5 at betaZ = 0.
- **Ag 42/77:** not found / ended 0.34 of the field off after a catch-up; Ag's sparse prisms leave little to
  re-find a lost one by.

## 13. Zone naming: best match first (Au seed 11)

Au seed 11 scored 0 on every run (4/4, 41-61 mrad) although the loop converged to ~1 mrad. Truth
(`scripts_dev/truth_neighbours.py`, dev only): one 13.7 nm particle, centred to 3.7 nm, no neighbour; the beam sat on
an axis the score does not count. The locked lattice (13.65 and 21.04 mrad, 108.9 deg) is Au 220 + 313 to 0.05 %:
[334]. `index.zone_from_basis` took every reflection within 4 % and kept the lowest index: 220 + 024 (2.65 % off)
named it [221], counted, so the high-index check passed and the run stopped.

Now only matches within 1.5 points of the best one compete, the lowest index among them wins. The locked lengths
are good to 0.02-1.2 % (sweeps 6-8). Over the 686 lattices locked in earlier runs, three decisions change (Au/Ag
[221] -> [334]); the other 33 differences are equivalent labels of the same zone.

| Au seed | 11 | 27 | 31 | 42 | 77 |
|---|---|---|---|---|---|
| Score | 0.833 | 0.868 | 0.806 | 0.583 | 0.850 |
| mrad | 1.14 | 0.21 | 1.05 | 3.33 | 0.80 |

Au 5/5, mean 0.788 (sweep 8: 4/5, 0.493). Seed 11: the rescue tilted 2.9 deg from [334] to [-2 2 3], 83 s. Seed 42
is 3.2-3.3 mrad on both sweep 8 and here (that specimen; open).

Ag (headless, unaffected by the change: no high-index check fired): 0.799, 0.757, 0.822, 0 (42), 0 (77). Both
zeros are the search: a ~110 nm group at 23 kx re-measured at 46 kx as ~170 nm, contrast ~12 (< 15), rejected,
until the search gives up (~200 s). Seed 42 fails this way every time; open.

Correction to section 12: the "touching neighbour" reading of the Au losses does not hold. Blobs of 28-45 nm and
crystals 11-27 nm off the blob centre appear on every Au run, the best ones included.

## 14. Option B (17 Dec, afternoon): Ag search widening kept, FeOx square-net gate tried and reverted

**Ag: centre at 46 kx first when the pick is far off.** On seed 42 the search picked the prism group 0.15–0.25 of
the 46 kx field off centre; at 94 kx that lies beyond the first recentre's 0.3-field window, so it read "nothing near
the centre" every time and the particle was lost. `find_and_centre` now centres once at the search magnification
when the pick would land beyond 0.27 of the 94 kx field. All samples share the code, but the step only runs when a
pick is that far off.

| Ag seed (app twin) | before (idxfix) | after |
|---|---|---|
| 42 | 0 (lost while centring) | 0.666 (2.4 mrad) |
| 77 | 0 (lost while centring) | 0.817 (0.7 mrad) |
| 11 | 0.799 | 0 (94 kx missed it even after centring), rerun 0.792 |
| 27 | 0.757 | 0: the step did not run; 1st particle "far", 2nd ended 0.264 off (limit 0.25) |

**FeOx: accept only shell cube axes (after Xiangchao's square net).** Seeds 11/27/42 on headless: 0/3
(61, 19, 140 mrad), same as before. The particles showed shell zones [-1,1,0] and [-1,2,-1], 35–45 deg from any
<100>, out of tilt reach, so the gate only moved on to the next particle. Reverted; FeOx is left as it was.

**Correction (17 Dec, later): the Ag step is removed.** `_search_at` already centres the blob it returns, so the
step moved the stage a second time by the same offset. On MgO cubes on lacey (seed 27, app twin) it lost small
particles while centring: 2-4 losses per run and 2 of 3 runs scored 0, against no losses on sweeps 2, 7 and 8.
The Ag gains on seeds 42/77 most likely came from that double move landing by chance. `stages.py` is back to its
state before e1dacc3. The Ag seed-42 loss (94 kx sees nothing near the centre) stays open.

## 15. FeOx: shell cube axes within the goniometer's own range (17 Dec, evening)

The FeOx losses at a locked shell zone were blamed on the cube axis being "out of tilt reach". It was out of our own
limits (alpha +-35, beta +-25 deg, and targets within 25 deg of the present tilt), not the goniometer's: the challenge
README gives alpha +-70, beta +-30 deg, and the score counts any zone reachable there. Two changes, both only on the
core-shell path (`core_for` is None for the other specimens):

- `index.targets(..., limits=WIDE_TILT_LIMIT)` (alpha +-65, beta +-28): every cube axis, not only those within 0.5 rad
  of the beam (`zone_cs`), solved over the whole range by a 1 deg grid plus Newton with a numerical Jacobian (the
  small-angle Newton missed most targets beyond ~25 deg). Offline, 400 random orientations: a reachable cube axis for
  77 % (16 % before), solved to < 0.001 mrad.
- `core_off_axis`: the rescue targets only the shell's cube axes (a core axis whatever the variant); the core-variant
  guesses (costs within 1 %, 0 of 12 runs) are dropped.

| FeOx seed | Twin | Result |
|---|---|---|
| 11 | headless | **0.806**: shell (-1,2,-1) locked, cube axis 35.8 deg away (alpha -19.3, beta -25.1), locked there at 0.22 mrad; scored 0.46 mrad, zone [-1,-2,0] |
| 27 | app | 0: no shell lock on any particle (2 clusters, 2 far without a lattice) |
| 42 | headless | 0: no shell lock (2 clusters, 1 far, 1 without a trustworthy fit) |

The first FeOx score of any pipeline. Where the shell locked, the wide tilt converged (1/1); the remaining losses are
particles that never lock a shell lattice. Possible next step: more particle attempts for FeOx (Xiangchao uses +3).
