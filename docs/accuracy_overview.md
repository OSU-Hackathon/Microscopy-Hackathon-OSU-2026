# Accuracy overview: where the zone-axis pipeline can still gain, and what a real microscope will ask of it

Written 2026-12-16, after the eight-specimen work. Numbers are measured against the twin's ground truth unless
stated. The pipeline itself is described in [zone_axis_plan.md](zone_axis_plan.md).

## 1. Where the accuracy stands

| Quantity | Reached on the twin | How it was checked | What limits it now |
|---|---|---|---|
| Gun tilt, gun shift, pivot points | 0.000 (logical units) | truth, five seeds | nothing on the twin |
| Beam walk with intensity (C2 aperture) | 30–100 nm per unit (was 2100–6200) | truth | aperture and fixed lens walk cannot be told apart on this column |
| Condenser astigmatism | 0.0000–0.0006 (was 0.35–0.56) | truth | |
| Objective aperture centring (new) | 0.04 mrad (was 14 mrad) | truth | centred, not yet used for imaging |
| Rotation centre (beam tilt off the objective axis) | 0.01–0.06 mrad (was 2.2–3.2) | truth | |
| Eucentric height | 20–60 nm after the coarse stage, 1–10 nm after the fine one | true defocus at the end | fine height is done once, on the first particle |
| Final defocus against Scherzer | 1–12 nm (focus factor 0.88–0.99) | truth | height only: the objective is never focused on the image |
| Zone axis, estimator alone | 0.07–0.4 mrad | tilt grids, 13 nm and 40 nm cubes | model of the rocking curve |
| Zone axis, end of run: MgO cubes | 0.2–1.1 mrad | truth, about 30 runs | estimator scatter on thick cubes; the last step is not re-measured when estimates are averaged |
| Zone axis, end of run: ZnO needles | 0.4–1.7 mrad | truth, 12 runs | as above |
| Zone axis, end of run: Au spheres | 0.1–3.0 mrad, mostly 1.3–2.5 | truth, 25 runs | thin crystal, broad rocking curves; a constant-looking 1.5–2 mrad offset |
| Crystal centring | 1–9 nm typical, 16 nm worst (22 nm allowed) | truth | large crystals: the blob centre, not the crystal centre |
| Camera | no damage-risk frame in any run; over-exposed frames only in two runs, both since fixed | camera log | dose is predicted, not measured, before the first frame |
| Time | 80–120 s per specimen | | zone axis 20–35 s per particle, height 10–25 s |

Five of eight specimens score (0.7–0.9 each); the expected total is about 0.5.

## 2. Where accuracy can be gained on the twin

In order of what it would buy.

1. **Random orientations (Au, FeOx).**
   - The fit needs a first pattern with a two-dimensional lattice. A particle 5–14° from every counted zone axis
     shows three to six spots, and the run moves on to the next particle. A search that works from a single row of
     spots (as the needle path does: rotate about the row) would make these particles usable.
   - The fit takes any zone axis. The scorer counts indices up to 3, and Au spheres ended on [114] and [125] in
     three of twelve runs. A material-blind rule now refuses sparse patterns (fewer than about nine lattice points
     in the field), which also refuses a few counted axes. Indexing the pattern would be exact, but needs the
     lattice type. This is a decision for you: use what the specimen name says about the material, or stay
     material-blind.
2. **Thin crystals (8–12 nm Au): 1.5–3 mrad.** The estimates agree with each other to 0.3 mrad while the truth is
   3 mrad off, so this is a bias, not noise. Not yet studied: a tilt grid on an Au sphere (as done for the cubes)
   would show whether the sphere's shape transform or the heavy element's short extinction distance is the cause.
3. **The final tilt is not always confirmed.** When three near-axis estimates are averaged, the stage goes to the
   mean and stops. One more nine-pattern measurement there (4 s) would confirm it or take one more step.
4. **Fine height on every particle that is kept**, not only the first. The second and later particles keep the
   first one's height; on a wavy film that costs up to 10 nm of focus.
5. **Imaging with the objective aperture in.** Particles become solid dark objects, and the ones nearest a zone
   axis are the darkest. That makes centring independent of Fresnel outlines and lets the search pick particles
   that are already near an axis. The detector has to be re-tuned (strands become dark bands).
6. **Crystals among carbon (Ag prisms).** Needs an image in which crystals stand out from strands: dark field
   through a displaced objective aperture, or the tilt-dependence of bright-field contrast.
7. **Centre of a large crystal.** For crystals wider than the beam the Bragg signal is flat, so the blob centre is
   used. Edges found with the beam (where the signal halves) would give the crystal's own centre.

8. **Centre the diffraction pattern (SOP 15).** See section 3: it would put the whole pattern on the camera.
9. **State carried between specimens.** The harness keeps deflector settings from the previous specimen. The
   pipeline now starts each run from zero beam tilt; gun, C2 aperture, stigmator and pivot points are re-aligned in
   every run whatever they were.

## 3. What the twin makes easy and a real column will not

These are places where the pipeline's accuracy is the twin's accuracy. Each is a measurement to add before the
method is trusted on a real microscope.

| The pipeline relies on | On the twin | On a real microscope (expected, not measured) | What to add |
|---|---|---|---|
| Screen current as a 2 ms, noise-free knife-edge signal | exact | picoammeter noise, 50–500 ms settling, screen edge not sharp | average readings, fit the whole edge profile, or use the camera for the beam |
| Stage tilt to pattern geometry (+α moves the axis along −y, +β along +x; pattern x, y = specimen x, y) | hard-coded, exact | rotates with camera length and lens settings; may be mirrored | measure it: two extra patterns at +α and +β on the first crystal |
| Beam shift = specimen x, y, one to one | exact | scale and rotation per mode | the calibration the alignment stage already makes (bs_scale) covers scale; rotation is not measured |
| Picture rotation and stage calibration | measured per magnification | same, plus hysteresis | already measured; keep |
| Transmitted disc of fixed radius (0.87 mrad), rate set by current and camera length only | clamped | disc size follows the convergence angle; a 12 nm parallel beam is not always possible (needs a small C2 aperture or three-condenser optics) | measure the disc in the reference pattern (already done) and choose the camera length from it |
| Reflections only out to 12 nm⁻¹, each a copy of the transmitted disc | yes | higher-order Laue zones, Kikuchi bands, diffuse and inelastic background | the lattice lock and the spot threshold need the background model; HOLZ rings would help the far search |
| Two-beam intensity per reflection | yes (Howie–Whelan columns) | many-beam dynamical; intensities near a zone axis do not follow any single rocking curve | fit symmetry (Friedel pairs, the pattern's centre of intensity) rather than a curve near the axis; or Bloch-wave simulation once the crystal is indexed |
| Particle visible as a Fresnel outline at fixed underfocus | yes, noise only | contamination, support roughness, beam damage during the search | objective aperture, lower dose search, or STEM for the search |
| Stage: gain 0.5–1.0 per move, backlash, settle drift | modelled; handled (last approach always +α/+β, rotation-only calibration, iterate) | similar, plus piezo creep and tilt-dependent shifts of micrometres on side-entry holders | keep the lattice-following (it does not depend on the stage); re-check eucentricity after large tilts |
| Camera limits (full well, damage rate) from the twin's camera log | known numbers | detector-specific; a direct detector is far less tolerant | read them from the detector's own limits; never switch to diffraction without the beam stop or a dose check |

Alignments in the twin's 20-step procedure that the pipeline does not do:

| SOP step | State | Effect |
|---|---|---|
| 15 Centre the pattern with the projector | written, switched off: the image-shift coils centre the pattern to a pixel but also move the illuminated area | the pattern sits 7–19 mrad off the camera centre, so up to a third of the 26 mrad half-field is lost: fewer reflections in the fit |
| 16 Objective aperture | centred (new), not used | see section 2, item 5 |
| 18 Objective astigmatism | not done; 250–280 nm hidden | no effect on the score; the HRTEM image is astigmatic |
| 19 Coma-free alignment | not done beyond the rotation centre; three-fold astigmatism 140–230 nm hidden | as above |

Steps 18 and 19 do not change the score, but they decide whether the saved image is a usable lattice image. On a
real microscope they are part of "leave the particle ready for HRTEM".

## 4. How the twin models the probe and the aberration function

Your question was whether the twin is accurate enough for a probe made of coherent aberrations, partial spatial
coherence, partial temporal coherence and an unstable beam position, and how well the aberration function is
modelled. From the twin's source (`~/mlm3/EDMORE/vendor/talos-twin/tem_twin3`):

| Effect | TEM image (`atomistic.py`, `chi_env`) | STEM probe (`multiscale/engine.py`) | Diffraction (`multiscale/engine.py`) |
|---|---|---|---|
| Aberration function χ | defocus, two-fold astigmatism A1, spherical Cs, beam-tilt terms (coma through Cs), three-fold A2, optional C5 | defocus, Cs, C5 and A1 only: no A2, no coma | none: every spot is a copy of the transmitted disc |
| Partial spatial coherence | envelope on the linear transfer (illumination angle) | Gaussian source size added in quadrature | none |
| Partial temporal coherence | envelope (focal spread) | focal spread is zero: no chromatic blur of the probe | none |
| Beam or specimen instability | specimen drift, thermal drift after magnification changes, settle drift after stage moves, HT and gun drift | no scan jitter, no probe wander | drift moves the specimen under the beam |
| Dynamical scattering | multislice or zone-axis look-up at atomic level; two-beam at mesoscale | as TEM | two-beam per reflection |

What that means:

- **For this pipeline (TEM, nano-beam diffraction) the missing physics is mostly in the diffraction pattern, not in
  the probe.** The pattern is where the zone axis is measured, and there the twin has no aberrations, no
  coherence and two-beam intensities. A real nano-beam pattern has discs whose size is the convergence angle,
  intensity structure inside the discs, and many-beam intensities.
- **Coherence in the image is an envelope, not a sum.** Envelopes are right for weak phase objects and small
  defocus. They are wrong for the strong underfocus the search uses (several µm) and for thick crystals: the
  Fresnel fringes the particle detector depends on are sharper on the twin than on a real field-emission column,
  and much sharper than on a thermionic one.
- **The STEM probe is a first-order model.** If a later challenge uses STEM, the probe tails from chromatic
  spread, coma and three-fold astigmatism, and the blur from scan noise, are all absent.
- **Hidden misalignments are present** for the objective astigmatism, coma-free axis, three-fold astigmatism and
  voltage centre, so an HRTEM alignment routine can be developed and checked against truth on the twin as it is.

## 5. Stretch goal: a modified twin

What I would change in the twin, in the order of what it would teach about real-microscope transfer.

1. **Diffraction discs with the real convergence angle and partial coherence.** Disc radius from the illumination
   (not clamped); overlap and structure inside the discs for a focused probe. Test: does the lattice lock, the
   transmitted-beam reference and the dose estimate survive?
2. **Many-beam intensities in the pattern** (Bloch waves or multislice for the particle under the beam; the twin
   already has `diffraction_dynamical` for a small disc). Test: how far does the two-beam fit drift near the axis,
   and does a symmetry measure do better?
3. **Noise and response time on the screen current**, and a blurred screen edge. Test: the whole of stage 1.
4. **A measured, not fixed, stage-to-pattern rotation** (rotate the pattern with camera length). Test: the two-
   pattern geometry calibration.
5. **Incoherent sum over source points and focal spread for strongly defocused images** (in place of envelopes).
   Test: particle detection at the search defocus.
6. **Beam position instability** (probe wander of a few nm at mains frequency and its harmonics). Test: the
   lattice-following and the Bragg-signal centring, which assume the beam stays where it is put.
7. **For STEM:** A2, coma and chromatic spread in the probe, scan jitter.

Items 1, 2 and 4 bear directly on the accuracy of the zone axis. Items 3 and 6 bear on the alignment stage.
Item 5 bears on finding the particle.

## 6. Suggested order of work

1. Decide the indexing question (section 2, item 1); then the row-based search for random orientations.
2. Confirm the final tilt and take the fine height on the particle that is kept.
3. Objective astigmatism and coma-free alignment (SOP 18, 19), checked against the twin's truth.
4. Imaging with the objective aperture, then Ag prisms.
5. Twin modifications 1, 2 and 4, each with a before-and-after run of the unchanged pipeline.
