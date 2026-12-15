# Challenge 2.5: Fast physics-aware TEM sample simulation

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

link: https://github.com/christophys/MLM3_Challenges/tree/main/tem_hrtem_surrogate

**Motivation.** A digital twin is only useful for developing agentic workflows at high resolution if its
high-resolution images arrive quickly. EDMORE's TEM twin computes atoms only when the pixel is small enough
(0.12 nm or less). It then builds the atoms of every particle, crystal and film in the field, computes their
projected potentials slice by slice and runs multislice through them, which takes 5-60 s and 4-6 GB of memory per
1024 × 1024 frame. At lower magnification it draws the specimen from fast mesoscale models in about a second.

**How the twin's specimens are defined.** The specimens are procedural: a specification (`spec`) with a seed
describes populations of particles (material, shape, size distribution, density, orientation, clustering) on a
support film, or crystal domains, polycrystals and amorphous films. From it the twin knows every object in a field:
`specimen.truth(x0, y0, x1, y1)` lists each particle with its material, shape, size, position, 3-D orientation
(matrix and Bunge Euler angles) and the crystal direction along the beam, and also grains and defects.

## Main task: atomic-resolution images from the specimen description

Write a generator that turns the description of a field into the twin's atomic-resolution image, fast, without
multislice at run time:

```python
def generate(description: dict) -> np.ndarray:
    """description: the field (see below); returns the 1024 x 1024 atomic-resolution image (vacuum = 1)."""
```

* **The field:** 1024 × 1024 px at the twin's 660 000× (pixel 0.0874 nm, field 89.5 nm), 300 kV, Cs 1.2 mm,
  defocus Scherzer ± 20 nm, on all 17 example specimens of the twin, at random positions and with random specimen
  seeds (other realisations of the same specimen type).
* **The description** (`mlm3.hrtem_desc.describe(...)`): `sample` and its `spec` (with the seed); `frame` (centre,
  pixel, size); `optics` (kV, Cs, Cc, dE, convergence, defocus); `objects`: every particle, grain and defect in the
  frame and a 10 nm margin, with material, shape, size, position, orientation and beam direction; `maps`: class,
  object id and projected thickness at the frame's pixels; `meso_image`: the twin's fast mesoscale image, assembled
  from the 4 × 4 patches of 256 px.
* **Patch inputs.** `hd.patch_input(description, i0, j0, size=256)` gives, for any patch (top-left pixel i0, j0 of
  the frame; patches may overlap or reach beyond the frame), everything the twin's mesoscale model uses for its fast
  image: the **mesoscale exit wave** (complex, on the twin's computation window around the patch, which includes the
  lens delocalisation), the incoherent intensity, the projected thickness, class and instance maps, the objects and
  the optics, plus the mesoscale image itself (`hd.meso_image_from_wave` reproduces it from the wave). This is
  exactly the content of a training file. A generator may call it for as many patches as it likes, e.g. more than
  4 × 4 with overlap to avoid boundary artefacts; the calls count towards its time and memory.
* **Patches welcome, seams not.** A generator may work in patches or per object, at any size, and assemble the
  frame. The joins must not show: the score penalises steps of the error across rows and columns
  (`seam_statistic`).
* **Score** (`python -m mlm3.hrtem_desc your_solution.py`):
  * on particles and crystals: the Fourier ring correlation (FRC) with the multislice image in 128-px windows on
    the objects, as the gain in resolution over the mesoscale image, as a fraction of what is possible up to the
    Nyquist frequency;
  * on amorphous films (random textures that no generator can reproduce atom by atom): the similarity of the
    radial power spectrum in 128-px tiles, again as the gain over the mesoscale image;
  * multiplied by the seam factor `1 / (1 + max(0, S − 3) / 3)` of the seam statistic S;
  * the mean over the 17 specimens; every specimen counts with the same weight. The time and the peak memory of
    `generate` are reported next to the twin's multislice time.

  Check of the score: the mesoscale image scores 0; the multislice image with noise 0.93; the multislice image
  with a step in every 256-px patch (seam statistic 98) 0.02.
* **Training data (pre-computed; no HPC during the hackathon).** One NeXus file (`.nxs`, application definition
  NXem) per patch of 256 × 256 px: the twin's multislice image of the patch (the target), its mesoscale image, and
  everything the mesoscale model uses (exit wave, incoherent intensity, projected thickness, class and instance
  maps, objects with orientations, optics), with the frame id and patch position, so the 16 patches of a frame
  reassemble it. All 17 specimen types of the TEM twin, 20 realisations each, 10 frames each: 3400 frames, 54 400
  patches. **Download:** the set is in the NOMAD repository of HU Berlin,
  [nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A/files](https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A/files),
  one folder per specimen type (e.g. [FeOx_core_shell](https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A/files/FeOx_core_shell));
  `mlm3.hrtem_nxs.read_patch(path)` reads a file, and the notebook downloads one patch and takes it apart. The set
  is generated beforehand on a cluster with [hpc/](hpc/); `hd.patch_input(..., atomic=True)` computes more locally
  (about 1 s per patch, a few seconds for crystals).
* **Files:** [baseline_desc_solution.py](baseline_desc_solution.py) returns the mesoscale image (score 0);
  `mlm3/hrtem_desc.py` has `describe`, `patch_input`, `meso_image_from_wave`, `render_truth` (patch-wise
  multislice), `score_frame`, `test_set` and the test routine; `mlm3/hrtem_nxs.py` reads and writes the training
  files.

```sh
python -m mlm3.hrtem_desc tem_hrtem_surrogate/baseline_desc_solution.py --samples Au_on_holey_carbon   # practice
python -m mlm3.hrtem_desc my_solution.py --seed 2026 --frames 2 --out result.json                     # all 17
```

## Second track: from the 530 000× image to the 660 000× image

**Task.** Write a function that computes a resolution-enhanced image from an image taken one magnification step
below the one where the twin starts to compute atoms.

```python
def enhance(image: np.ndarray, meta: dict) -> np.ndarray:
    """image: 1024 x 1024 input; returns the 1024 x 1024 prediction of the atomic-level image."""
```

* **Where the twin switches.** On the Titan 300 profile with 1024 × 1024 px frames (BM-Ceta 4k, binning 4):
  * **530 000×** (field 110.8 nm, pixel 0.108 nm) is the last magnification without atoms;
  * **660 000×** (field 89.5 nm, pixel 0.087 nm) is the first with them, using the twin's atom-based multislice.

  (At 410 000× and 2048 px the pixel is smaller, but the window is too large for the atom budget, so the twin stays
  at meso level.) The twin's own multislice computes these images. abTEM is used only by the twin's full simulation
  (`twin.fullsim`), which images a reference crystal and not the multiscale specimens.
* **Input** `image`: the 530 000× image of the specimen (relative intensity, vacuum = 1), with shot noise at
  200 electrons/Å^2.
* **Input** `meta`: `sample` (one of the 17 example specimens), stage `x_nm`, `y_nm`, `kv` 300, `cs_mm` 1.2,
  `defocus_nm` (Scherzer, −58 nm), `alpha_mrad`, `cc_mm`, `dE_eV`, `dose_e_per_A2`, `px_nm`, `field_nm`, and the target's
  `target_mag`, `target_field_nm`, `target_px_nm`, `target_n`.
* **Output:** the predicted noise-free 660 000× image, 1024 × 1024, centred on the same specimen point (the central
  80.8 % of the input field).
* **Training data:** pre-computed input/target pairs (NeXus NXem files, with the sample type and imaging conditions
  in the metadata) are on NOMAD: [https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A](https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A). The main track's patch files are there,
  one folder per specimen type (FeOx_core_shell uploaded first); the second track's pairs will follow before the
  hackathon. Until then, or for more, generate them with `make_training_set.ipynb` (below).
* **Specimens:** all 17 example multiscale specimens of the twin (`twin.mexamples`). Particles, nanotubes, needles
  and prisms on holey and lacey carbon; a powder; a Si wedge with dislocations; ion-milled SrTiO3; a glued Si
  bicrystal; amorphous SiN and nanocrystalline carbon; a metallic glass; an HEA film; a Si3N4 ceramic; a steel with
  P segregation. **A model that covers only some of them scores lower:** every specimen counts with the same weight,
  and one that is not handled scores 0. A model can declare its coverage with `SUPPORTED_SAMPLES = [...]`.

**Option A (default) and option B (backup).** The pairs come from an object called `twin` with one call,
`twin.make_pair(sample, x_nm, y_nm, dose, seed)`:

* **option A**, `hrtem.source()` with EDMORE's TEM twin running (AutoScript, port 7524): the twin's camera images at
  530 000× (0.5 s) and 660 000× (10 s, nearly noise-free), at Scherzer focus, normalised to vacuum = 1 where the
  field has vacuum (`meta["normalised"]`). They carry what the real Titan adds: the projector rotation between the
  two magnifications, the BM-Ceta camera and the twin's alignment. The atomic level needs 4-6 GB in the twin.
* **option B**, `hrtem.source(prefer="harness")`, or automatically when no twin answers: the same multiscale engine
  in-process, noise-free target, no camera, no projector rotation.

**Score** (`python -m mlm3.hrtem your_solution.py`, option A by default, `--backend harness` for option B):
* **Resolution.** The Fourier ring correlation (FRC) of the prediction with the noise-free atomic image is
  computed, and the resolution is the first spatial frequency where the FRC (3-ring running mean) falls below 0.5.
* **Improvement.** It is measured against the input upsampled to the target grid (cubic, `hrtem.baseline`), as a
  fraction of what is possible up to the target's information limit (`k_max`, here the Nyquist frequency,
  5.7 nm⁻¹): `(k_solution − k_input) / (k_max − k_input)`, clipped to [−1, 1].
* **Total.** The score is the mean over the 17 specimens of the mean over their test positions; negative
  specimen means count as 0.
* **Test set.** The test routine draws, from a seed, reproducible random positions on every specimen: the centre
  of a random particle (3-80 nm) within 3 µm of the grid centre, or a random point with specimen in the field. The
  final evaluation uses a secret seed. The time of your function per image is reported next to the twin's
  multislice time.

**Files:**
* [example.ipynb](example.ipynb): an input/target pair, the FRC, the scoring, on option A (the TEM twin, default)
  or option B (in-process) with the same calls.
* [make_training_set.ipynb](make_training_set.ipynb) generates a training set of input/target pairs. It covers all
  17 examples, several specimen seeds and positions, defocus, tilt and dose, and writes them as NeXus NXem files with
  the sample type and imaging conditions in the metadata, ready for upload to NOMAD. The pre-computed set goes to
  the NOMAD upload above; `mlm3.hrtem_dataset.read_nxem(path)` reads one file.
* [baseline_solution.py](baseline_solution.py): cubic upsampling, which scores 0.
* `mlm3/hrtem.py`: the data generator (`make_pair`, `image`, `test_set`) and the test routine (`evaluate`, `main`).

```sh
python -m mlm3.hrtem tem_hrtem_surrogate/baseline_solution.py --positions 1 --samples Au_on_holey_carbon   # practice run
python -m mlm3.hrtem my_solution.py --seed 2026 --positions 2 --out result.json                            # all 17
```

**Training data.** `twin.make_pair(sample, x_nm, y_nm, dose, seed)` gives input, metadata and target for any
position, on either option. Option B (`hrtem.make_pair`, `hrtem.image(sample, x, y, mag)` for any magnification) uses
the twin's engine in-process, at 300 kV with Scherzer focus and no projector rotation; a pair takes 6-45 s. Option A
adds what a real session has: the projector rotation between magnifications, the camera and the alignment state. A
model that also handles those is welcome.

## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE ../EDMORE      # or set $EDMORE
pip install -r requirements.txt
pip install ../EDMORE/vendor/talos-twin/wheels/*.whl         # AutoScript client for the TEM twin
playwright install chromium                                  # headless twin pages and the GUI bench
```

Everything runs on EDMORE's twins: the TEM twin with its multiscale specimens and free lens control, and the
GeminiSEM twin, all on EDMORE's main branch.
Start the TEM twin in the EDMORE app (TEM card → Open twin; AutoScript on port 7524), or without the app:
`python -m tem_twin3 --headless` in `EDMORE/vendor/talos-twin`. On a machine with 8 GB of memory, start it with
`TEM_TWIN_WAVE_CACHE=1`: an atomic-level frame needs 2-6 GB.

## TEM twin: the calls

All of these are vendor AutoScript calls (``m``: ``TemMicroscopeClient``), except the twin's ``twin.*`` configuration
calls, which stand for what you do at the real microscope's console (loading a specimen).

| Purpose | Call |
|---|---|
| connect | `m = TemMicroscopeClient(); m.connect("127.0.0.1", 7524)` |
| specimen holder in, vacuum, beam | `cfg.get_value("twin.holder=in")`; wait for `m.vacuum.state == "Ready"`; `m.vacuum.column_valves.open()`; `m.optics.unblank()` |
| choose a multiscale specimen | `json.loads(cfg.get_value("twin.mexamples"))` (17 names); `cfg.get_value("twin.msample=Au_on_holey_carbon")` |
| stage | `m.specimen.stage.absolute_move(StagePosition(x=1e-6, y=-2e-6))` (m); `StagePosition(a=math.radians(5))` (tilt alpha; beta `b`); `m.specimen.stage.position` |
| magnification | `mags = list(m.optics.magnification.available_values)`; `m.optics.magnification.value = next(v for v in mags if v.nominal == 660000)` |
| focus | `m.optics.focusing.tem.defocus = -60e-9` (m) |
| beam size | `m.optics.intensity` (C2), `m.optics.beam_diameter` (m) |
| image | `img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)`; `img.data`, `img.metadata.binary_result.pixel_size.x` |
| what the twin computed (practice) | `json.loads(cfg.get_value("twin.mtruth"))["last"]`: level of detail (`lod`), pixel, field, centre, objects in view |
| hidden misalignment (practice) | `cfg.get_value("twin.randomize=<seed>")`; `json.loads(cfg.get_value("twin.metrics"))` (eucentricZ_um, defocus_nm, ...) |

Computation time on a 2-core machine: a frame without atoms (meso level) takes 1-5 s. A frame with atoms (atomic
level, from 660 000× at 1024 px) takes 7-45 s and 2-6 GB of memory, depending on the specimen.
