# The current twin and a modified, more realistic twin

Written 2026-12-16. Purpose: decide which twin changes would make the zone-axis pipeline more trustworthy on a
real microscope, and how to measure the effect. The modified twin does not exist yet; its column below is a plan,
and its "expected effect" entries are predictions, not measurements.

Note on "two twins" today: the app twin (port 7524) and the headless twin (port 7525, `~/mlm3/start_twin.sh`) run
the same code. The second one was used only to test in parallel. The plan below makes the headless twin the
modified one (a branch of `~/mlm3/EDMORE`) and keeps the app twin unchanged, so the same pipeline can be run on
both with the same seeds.

## 1. Side-by-side

| Effect | Current twin (EDMORE main) | Modified twin (proposed) | What it tests in the pipeline | Expected effect on accuracy |
|---|---|---|---|---|
| Diffraction disc size | Clamped: 0.87 mrad for any 5–20 nm beam | Set by the illumination's convergence angle; overlapping discs for a focused probe | Transmitted-beam reference, lattice lock, dose estimate | Disc overlap near small beams could break spot finding; beam size may have to grow |
| Partial coherence in the pattern | None: each spot is a copy of the transmitted disc | Source size and energy spread blur the discs and the intensity inside them | Spot intensities used by the rocking-curve fit | Wider rocking curves, lower fit scores; precision near the axis likely worse than 0.2–1 mrad |
| Reflection intensities | Two-beam (Howie–Whelan) per reflection, out to 12 nm⁻¹ | Many-beam (Bloch waves or multislice; the twin already has `diffraction_dynamical` for small discs), higher-order Laue zones | The two-beam fit near the axis | The two-beam fit may develop a bias of a few mrad on thick crystals; a symmetry-based estimate (Friedel pairs, centre of intensity) would be needed |
| Background | Radial halo of amorphous carbon | Plus inelastic background and Kikuchi bands | Spot threshold, far-from-axis search | Kikuchi bands would help far from the axis (they give the orientation directly) |
| Aberrations in the pattern | None | Pattern distortion and diffraction astigmatism (the twin has a hidden `diffStig` already) | Lattice fit, basis lock | Small: the lattice fit refines the basis by a few percent |
| Stage tilt → pattern direction | Fixed (+α moves the axis along −y, +β along +x) | Rotates with camera length and lens settings; can be mirrored | `stage_to_c` in every tilt step | With a wrong rotation the tilt steps miss and the loop diverges; needs a two-pattern calibration |
| Screen current | Instant (2 ms) and noise-free | Picoammeter noise, 50–500 ms settling, soft screen edge | All of stage 1 (gun tilt, C2 aperture, stigmator, pivots) | Stage 1 slows from 13 s to minutes, or needs the camera instead; precision drops |
| Coherence in images | Envelope functions on the linear transfer | Incoherent sum over source points and focal spread | Particle detection at µm defocus | Fresnel fringes weaker; particles harder to detect at the search defocus |
| Beam position | Stays where it is put | Jitter of a few nm at mains frequency | Beam centring on the crystal by its Bragg signal | Small for 12 nm beams on 15 nm crystals; matters for the smallest particles |
| STEM probe | Defocus, Cs, C5, A1; Gaussian source; no chromatic spread, no coma or A2, no scan noise | Full aberration set, chromatic spread, scan jitter | Nothing in this pipeline (it is TEM) | Only matters for a STEM challenge |
| Stage | Gain 0.5–1.0 per move, backlash, settle drift | Plus piezo creep and µm-scale shifts with large tilts | Relocation after tilts | Lattice-following already handles most of it |

## 2. What the pipeline already reaches on the current twin

Official harness, all 8 specimens, atoms on, seed 2026: total 0.53. Five specimens score 0.78–0.89. End-of-run
zone-axis error is 0.2–1.3 mrad, the focus is within 1–12 nm of Scherzer, and crystals are centred to 1–9 nm.
This is the baseline the modified twin would be compared against.

## 3. How to compare the two twins

1. Make each change behind a switch (environment variable) in a branch of `~/mlm3/EDMORE`, so it can be turned on
   and off one at a time.
2. Run the unchanged pipeline on both twins: the five working specimens × five seeds, with
   `batch.sh` (`TWIN=headless` for the modified one). Record score, end-of-run misorientation, focus, centring and
   time.
3. Change one effect at a time; the difference in each quantity is that effect's cost to the pipeline.
4. Then adapt the pipeline (for example a symmetry-based fit near the axis) and check it recovers the accuracy
   on the modified twin without losing it on the current one.

## 4. Order of work

| Step | Change | Why first |
|---|---|---|
| 1 | Disc size and partial coherence in the pattern | The zone axis is measured from the pattern, and the pattern is where the twin is simplest |
| 2 | Many-beam intensities | Decides whether the two-beam fit holds near the axis |
| 3 | Stage-to-pattern rotation | One wrong constant breaks every tilt step; cheap to add and to calibrate |
| 4 | Screen-current noise and settling | Decides whether stage 1 transfers as it is |
| 5 | Incoherent image formation at large defocus | Particle detection |
| 6 | Beam jitter | Small expected effect |
| 7 | STEM probe | Only for a STEM task |
