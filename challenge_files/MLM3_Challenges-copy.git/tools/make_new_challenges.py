"""Generate README.md and example.ipynb of challenges 2.5, 3.11, 3.12 and 3.13 (run from the repository root)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

SETUP = r"""
import os, sys, json, time, math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 80
ROOT = Path.cwd()
while not (ROOT / "mlm3").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
# EDMORE (emtwin, TEM twin, SEM twin): the folder in $EDMORE, or EDMORE / edmore next to this repository
from mlm3 import edmore
print("EDMORE:", edmore.setup())
"""

CONNECT_TEM = r"""
from autoscript_tem_microscope_client import TemMicroscopeClient
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType
try:
    m = TemMicroscopeClient(); m.connect("127.0.0.1", 7524)
    cfg = m.service.autoscript.server.configuration
    print(m.service.system.name, "-", json.loads(cfg.get_value("twin.instrument")).get("name"))
except Exception as ex:
    m = None
    print("No TEM twin on port 7524 (EDMORE app, or: python -m tem_twin3 --headless in EDMORE/vendor/talos-twin):", ex)
"""

EDMORE_SETUP_MD = """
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
"""

TEM_CALLS_MD = """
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
"""


def nb(cells, path):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c.strip()) for k, c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, path)


# ============================================================================================== 2.5
HRTEM_README = """# Challenge 2.5: Fast physics-aware TEM sample simulation

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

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
    \"\"\"description: the field (see below); returns the 1024 x 1024 atomic-resolution image (vacuum = 1).\"\"\"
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
    \"\"\"image: 1024 x 1024 input; returns the 1024 x 1024 prediction of the atomic-level image.\"\"\"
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
""" + EDMORE_SETUP_MD + TEM_CALLS_MD

HRTEM_NB = [
    ("md", """# Challenge 2.5: from the twin's fast image to its atomic image

**Option A (default): the TEM twin in EDMORE.** Start it first: EDMORE app → TEM card → Open twin, or
`python -m tem_twin3 --headless` in EDMORE's `vendor/talos-twin` (AutoScript on port 7524). The pairs are the twin's
camera images at 530 000× and 660 000× (10 s exposure), with what the real Titan adds: the projector rotation
between the two magnifications, the BM-Ceta camera and the twin's alignment. The atomic level needs 4-6 GB of
memory in the twin.

**Option B (backup): the same multiscale engine in-process** (no server, each pair in its own process): noise-free
target, no camera, no projector rotation. Set `BACKEND = "harness"`, or leave `"edmore"`: without a running twin the
notebook falls back to option B by itself.

Both are an object called `twin` with the same call, `twin.make_pair(sample, x_nm, y_nm, dose, seed)`, so every
cell below runs unchanged on either."""),
    ("code", SETUP),
    ("md", """## Main task: the atomic image from the specimen description

The description of a field lists every object in it (material, shape, size, position, 3-D orientation), maps of
class and projected thickness and the optics; it also carries the twin's fast mesoscale image. The target is the
twin's multislice image, computed here in 256-px patches (seamless, 1-2.5 GB instead of 4-6 GB for the full
frame)."""),
    ("code", r"""
from mlm3 import hrtem_desc as hd
rng = np.random.default_rng(1)
sample = "MgO_cubes_on_lacey"
x, y = hd.find_position(sample, rng)
desc = hd.describe(sample, x, y)
print("%d objects in the frame; mesoscale image %.1f s" % (len(desc["objects"]["particles"]), desc["meso_seconds"]))
truth = hd.render_truth(desc)                          # patch-wise multislice: the training target
print("multislice %.0f s" % desc["truth_seconds"])
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for a, im, t in zip(ax, (desc["meso_image"], desc["maps"]["thickness_nm"], truth),
                    ("mesoscale image (input, ~1 s)", "projected thickness (nm)", "multislice (target)")):
    lo, hi = np.percentile(im, [1, 99]); a.imshow(im, cmap="gray" if a is not ax[1] else "magma", vmin=lo, vmax=hi)
    a.set_title(t); a.axis("off")
plt.show()
"""),
    ("code", r"""
r = hd.score_frame(desc["meso_image"], truth, desc)     # the baseline: the mesoscale image scores 0
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
"""),
    ("md", """## A training file and its parts

The training set has one NeXus file (NXem) per 256 × 256 patch. Here one is written from a patch of the frame
above, read back, and taken apart: the target, the mesoscale image, the mesoscale exit wave (amplitude and phase, on
the twin's larger computation window), the projected thickness and class maps, and the objects. Files from the
downloaded set are read the same way (`read_patch(path)`)."""),
    ("code", r"""
from mlm3 import hrtem_nxs as nx
pin = hd.patch_input(desc, 256, 512, atomic=True)               # what a training file holds (about 1-2 s)
path = ROOT / "tem_hrtem_surrogate" / "example_patch.nxs"
nx.write_patch(path, pin, desc, frame_id="example_frame")
p = nx.read_patch(path)
w = p["wave"]
print("patch", p["patch"])
print("exit wave %s on a %.1f nm window (%.4f nm/px); incoherent intensity: %s" % (
    w["psi"].shape, w["window_n"] * w["window_px_nm"], w["window_px_nm"], w["incoherent"] is not None))
print("optics: %d kV, Cs %.1f mm, defocus %.1f nm" % (p["optics"]["ht_kv"], p["optics"]["Cs_nm"] / 1e6, p["optics"]["df_nm"]))
for q in p["objects"]["particles"][:3]:
    print("  %s %s, %.1f nm, at (%.1f, %.1f) nm, beam along [%.2f %.2f %.2f]" % (
        q["material"], q["shape"], q["equivalent_diameter_nm"], q["x_nm"], q["y_nm"], *q["beam_direction_uvw"]))
print("mesoscale image from the wave: max |difference| %.1e" % np.abs(hd.meso_image_from_wave(p) - p["meso_image"]).max())
fig, ax = plt.subplots(1, 6, figsize=(24, 4.4))
show = [(p["atomic"], "target: multislice", "gray"), (p["meso_image"], "mesoscale image", "gray"),
        (np.abs(w["psi"]), "|exit wave| (window)", "gray"), (np.angle(w["psi"]), "phase of the exit wave", "twilight"),
        (p["maps"]["thickness_nm"], "projected thickness (nm)", "magma"), (p["maps"]["cls"], "class map", "tab10")]
for a, (im, t, cm) in zip(ax, show):
    lo, hi = np.percentile(im, [1, 99]) if cm != "tab10" else (0, 9)
    a.imshow(im, cmap=cm, vmin=lo, vmax=hi); a.set_title(t); a.axis("off")
plt.show()
"""),
    ("md", """## Training data from NOMAD

The pre-computed training patches are in the NOMAD repository of HU Berlin,
[nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A/files](https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A/files),
one folder per specimen type, e.g.
[FeOx_core_shell](https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A/files/FeOx_core_shell).
A file name tells the patch: `<sample>_s<seed>_f<frame>_<kV>kV_p<i0>_<j0>.nxs`, with `i0`, `j0` the first row and column
of the 256 × 256 patch in its 1024 × 1024 frame; the 16 patches of a frame share everything up to `_p`.

A file's direct link is the folder's address plus the file name. The cell downloads one patch into
`tem_hrtem_surrogate/data/` (unless it is already there; `nx.download` checks that it got a NeXus/HDF5 file), opens one patch of Fe₂O₃/FeO core-shell particles, shows the file's NeXus layout,
and extracts every kind of information it holds."""),
    ("code", r"""
NAME = "FeOx_core_shell_s03027_f000_300kV_p0512_0256.nxs"       # from the FeOx_core_shell folder on NOMAD
URL = nx.NOMAD_FILES + "/FeOx_core_shell/" + NAME                  # its direct link (fetched if not in data/)
local = ROOT / "tem_hrtem_surrogate" / "data" / NAME
if not local.exists() and URL:
    nx.download(URL, local)
if not local.exists():
    raise SystemExit("Download %s from %s/FeOx_core_shell into %s" % (NAME, nx.NOMAD_FILES, local.parent))
print("%s, %.1f MB\n" % (NAME, local.stat().st_size / 1e6))
print(nx.tree(local, max_depth=5))                                # the NeXus (HDF5) layout
"""),
    ("code", r"""
q = nx.read_patch(local)                                          # everything in the file, as numpy arrays and dicts
P, W, M = q["patch"], q["wave"], q["maps"]
print("specimen    %s (%s), seed %s" % (q["sample"], q["spec"]["name"], q["spec"]["seed"]))
print("frame       %s: %d px at %.4f nm/px, centre (%.1f, %.1f) nm" % (P["frame_id"], q["frame"]["n"], q["frame"]["px_nm"],
                                                                     q["frame"]["x_nm"], q["frame"]["y_nm"]))
print("patch       rows %d-%d, columns %d-%d; centre (%.1f, %.1f) nm" % (P["i0"], P["i0"] + P["size"] - 1, P["j0"],
                                                                       P["j0"] + P["size"] - 1, P["x_nm"], P["y_nm"]))
fo = q["frame_optics"]
print("optics      %d kV, Cs %.1f mm, Cc %.1f mm, dE %.1f eV, defocus %.1f nm, convergence %.2f mrad" % (
    fo["kv"], fo["cs_mm"], fo["cc_mm"], fo["dE_eV"], fo["defocus_nm"], fo["alpha_mrad"]))
print("exit wave   %s complex on a %.1f nm window (%.4f nm/px, larger than the patch: the lens spreads it), "
      "incoherent part: %s, height gradient %s" % (W["psi"].shape, W["window_n"] * W["window_px_nm"], W["window_px_nm"],
                                                   W["incoherent"] is not None, W["height_gradient"]))
print("maps        thickness %.1f-%.1f nm; classes present: %s; objects in the instance map: %d" % (
    M["thickness_nm"].min(), M["thickness_nm"].max(),
    ", ".join(M["class_names"][c] if c < len(M["class_names"]) else str(c) for c in np.unique(M["cls"])),
    len(np.unique(M["instance"][M["instance"] > 0]))))
for o in q["objects"]["particles"]:
    print("particle    %s, %s %s, %.1f nm across, at (%.1f, %.1f) nm, Euler (Bunge) %s deg, beam along [%.3f %.3f %.3f]" % (
        o["material"], o["shape"], o.get("size_nm"), o["equivalent_diameter_nm"], o["x_nm"], o["y_nm"],
        np.round(o["euler_bunge_deg"], 1).tolist(), *o["beam_direction_uvw"]))
print("timing      mesoscale %.2f s, multislice %.2f s, peak memory %.2f GB" % (
    q["timing"]["meso_s"], q["timing"]["multislice_s"], q["timing"]["peak_rss_gb"]))
print("check       the mesoscale image recomputed from the stored wave: max |difference| %.1e"
      % np.abs(hd.meso_image_from_wave(q) - q["meso_image"]).max())

fig, ax = plt.subplots(2, 4, figsize=(20, 10))
ext = [-P["size"] * P["px_nm"] / 2, P["size"] * P["px_nm"] / 2] * 2               # patch axes in nm about its centre
wext = [-W["window_n"] * W["window_px_nm"] / 2, W["window_n"] * W["window_px_nm"] / 2] * 2
panels = [(q["atomic"], "target: multislice image", "gray", ext), (q["meso_image"], "mesoscale image", "gray", ext),
          (np.abs(W["psi"]), "|mesoscale exit wave| (window)", "gray", wext),
          (np.angle(W["psi"]), "phase of the exit wave (rad)", "twilight", wext),
          (W["incoherent"], "incoherent intensity (window)", "inferno", wext),
          (M["thickness_nm"], "projected thickness (nm)", "magma", ext), (M["cls"], "class map: " + ", ".join("%d %s" % (c, M["class_names"][c]) for c in np.unique(M["cls"])), "tab10", ext),
          (M["instance"], "instance map (object ids)", "nipy_spectral", ext)]
for a, (im, t, cm, ex) in zip(ax.ravel(), panels):
    if im is None:
        a.axis("off"); continue
    lo, hi = (0, 9) if cm == "tab10" else ((im.min(), im.max()) if cm == "nipy_spectral" else np.percentile(im, [1, 99.5]))
    h_ = a.imshow(im, cmap=cm, vmin=lo, vmax=hi, extent=ex)
    a.set_title(t); a.set_xlabel("nm")
    if cm not in ("gray", "tab10"):
        plt.colorbar(h_, ax=a, fraction=0.046)
plt.suptitle("%s, patch (%d, %d)" % (P["frame_id"], P["i0"], P["j0"]))
plt.tight_layout(); plt.show()
"""),
    ("md", """A solution is a file with `generate(description)`; it may call `hd.patch_input(description, i0, j0)` for any
patches (more than 4 × 4, overlapping), and must return the seamless 1024 × 1024 frame. Score it with
`python -m mlm3.hrtem_desc my_solution.py`.

## Second track: from the 530 000× image to the 660 000× image"""),
    ("code", r"""
import gc                                             # free the main track's specimen and arrays first:
hd._TEMS.clear(); del pin, p, w; gc.collect()          # the twin's atomic level needs several GB
from mlm3 import hrtem
BACKEND = "edmore"                                    # option A: the TEM twin in EDMORE; option B: "harness"
twin = hrtem.source(prefer=BACKEND)
print(len(hrtem.SAMPLES), "specimens:", ", ".join(hrtem.SAMPLES))
print("input %d x at %d px: field %.1f nm (%s);  target %d x: field %.1f nm (%s)" % (
    hrtem.INPUT_MAG, hrtem.N, hrtem.FIELD_NM[hrtem.INPUT_MAG], hrtem.LOD[hrtem.INPUT_MAG],
    hrtem.TARGET_MAG, hrtem.FIELD_NM[hrtem.TARGET_MAG], hrtem.LOD[hrtem.TARGET_MAG]))
"""),
    ("md", "## An input/target pair\n\nA test position is the centre of a random particle (or a random point "
           "with specimen). The input is the meso-level image at 530 000× with noise; the target the atomic-level "
           "image at 660 000×."),
    ("code", r"""
sample = "FeOx_core_shell"                            # Fe-oxide core-shell particles (lighter on memory than Au on carbon)
x, y = -1402.0, 1254.0   # a particle centre found by hrtem.isolated("find_position", sample, rng); about 3.6 GB for
                         # its atomic level (other particles up to 6 GB: use 16 GB of memory)
t0 = time.time()
pair = twin.make_pair(sample, x, y, dose=hrtem.DOSE, seed=1)
print("%s: position (%.0f, %.0f) nm; input %.1f s (%s), target %.1f s (%s); total %.0f s" % (
    twin.backend, x, y, pair["seconds"]["input"], pair["input_meta"]["lod"], pair["seconds"]["target"], pair["target_lod"],
    time.time() - t0))
base = hrtem.baseline(pair["input"], pair["input_meta"])
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for a, im, t in zip(ax, (pair["input"], base, pair["target"]),
                    ("input 530 kx (meso, noisy)", "baseline: centre upsampled", "target 660 kx (atomic)")):
    lo, hi = np.percentile(im, [1, 99]); a.imshow(im, cmap="gray", vmin=lo, vmax=hi); a.set_title(t); a.axis("off")
plt.show()
"""),
    ("md", "## The score: Fourier ring correlation with the target"),
    ("code", r"""
px = pair["input_meta"]["target_px_nm"]
k, f = hrtem.frc(base, pair["target"])
r = hrtem.score_case(base, pair)
plt.figure(figsize=(6, 3.5)); plt.plot(k / px, f, label="baseline"); plt.axhline(0.5, ls="--", c="k")
plt.axvline(r["k_max"], c="r", label="k_max (target Nyquist / information limit)")
plt.xlabel("spatial frequency (1/nm)"); plt.ylabel("FRC"); plt.legend(); plt.show()
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
"""),
    ("md", "A solution is a file with `enhance(image, meta)`. The baseline (cubic upsampling) scores 0 by "
           "construction. Here the test routine runs on two specimens and one position each, with the same backend "
           "as above (`--backend edmore` or `harness`); the others count as 0."),
    ("code", r"""
import subprocess, tempfile                                # the test routine from the command line (own process)
out = Path(tempfile.gettempdir()) / "hrtem_baseline_result.json"
subprocess.run([sys.executable, "-m", "mlm3.hrtem", str(ROOT / "tem_hrtem_surrogate" / "baseline_solution.py"),
                "--samples", "Au_on_holey_carbon", "FeOx_core_shell", "--positions", "1", "--out", str(out),
                "--backend", twin.backend], cwd=ROOT, check=True, capture_output=True)
res = json.loads(out.read_text())
print("%s: score %.3f, specimens covered %d of %d" % (res["backend"], res["score"], res["covered"], len(hrtem.SAMPLES)))
"""),
    ("md", "Other positions: `hrtem.find_position(sample, rng)` picks particles; other specimens: any of "
           "`hrtem.SAMPLES`. On option A, `twin.m` is the AutoScript client behind `make_pair` (the twin's operator "
           "controls; `twin.cfg.get_value(\"twin.mtruth\")` reports the level of detail of the last image)."),
]

ZA_README = """# Challenge 3.11: Autonomous nanoparticle search and zone-axis alignment

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

**Task.** Write an autonomous procedure for EDMORE's TEM twin that works only with vendor AutoScript calls and the
images the twin returns. For any of the twin's particle specimens it must:

1. find a particle (or crystal region) suitable for HRTEM;
2. find the eucentric height. The column starts with a hidden eucentric-height error, so the particle walks sideways
   when the stage tilts. Measure the height, or learn it along the way from how the particle walks;
3. determine the particle's orientation, for example from its diffraction pattern with the beam condensed onto it
   (nano-beam diffraction), and tilt to the closest zone axis, in steps small enough that the particle never leaves
   the field of view. Expect mechanical backlash: a reversing tilt loses 0.02-0.08°, and a reversing x/y move
   7-17 nm;
4. record HRTEM images of the particle into a folder. The final image must show the particle in the centre of the
   field, at the zone axis and in focus (near Scherzer defocus);
5. never over-expose the camera (below).

The specimens are all of the twin's particle examples (`za.SAMPLES`):

- `Au_on_holey_carbon`
- `MgO_cubes_on_lacey`
- `MgO_small_cubes` (MgO cubes of at most 20 nm; the demo uses this one)
- `FeOx_core_shell`
- `nanotubes_on_lacey`
- `needles_on_holey`
- `Ag_nanoprisms`
- `MgO_Au_ZnO_powder`

Single crystals, films and polycrystals are not part of this challenge. The mode is TEM; STEM is welcome where its
frames are fast enough.

**Memory.** The twin computes each HRTEM frame at 660 kx with its own multislice, over a window enlarged by the
instrument's image rotation. That takes about 5.5 GB in the twin, more for large particles (Ag prisms of 60 nm, ZnO
needles, Au clusters). Use a machine with 16 GB, and start the twin with `TEM_TWIN_LEAN=1` so that its live page
never computes atoms in parallel. The small MgO cubes of the demo keep the frames fast (10-20 s).

**Diffraction patterns.** With the beam condensed on one particle (illuminated disc up to 100 nm in radius), the
twin answers a diffraction acquisition at once with the two-beam (mesoscale) pattern: every reflection of the
particle as a two-beam (Howie-Whelan) column through its projected thickness, plus the diffuse halo of the
support (well below a second, also on 4k frames). It then computes the dynamical pattern (multislice through the
particle's atoms, a few seconds to a minute) in the background, and the next frame with the same beam, position and
tilt gets it. `twin.diffraction=meso|progressive|dynamical` chooses (default progressive). Wide beams (selected-area
patterns) stay two-beam.

**Fast mode.** `cfg.get_value("twin.lod=meso")` keeps every image and pattern at the mesoscale level (no atoms, about a
second per frame), for development; `twin.lod=auto` (default, and in the test) computes atoms from 660 000×.
`TEM_TWIN_FAST=1` when starting the twin does the same as `twin.lod=meso`.

**Camera safety.** The BM-Ceta must never be over-exposed: the test logs every BM-Ceta frame of the run
(`twin.camlog`). The twin's camera has 4096 × 4096 native pixels and a full well of 2500 electrons per native pixel and
frame; `frame_combining` (1, 4 or 18 frames) sums frames, each with its own full well. A frame with saturated pixels
counts as over-exposed; a dose rate above 1e5 electrons per native pixel and second (a focused beam or the central
beam of a diffraction pattern) counts as a damage risk. Look at the beam on the fluorescent screen first (Flucam:
safe for any beam), estimate the dose rate on the BM-Ceta from the screen current and the beam or disc size, and
choose exposure, frame summing, magnification, camera length, beam stop or illumination accordingly.

**Interface.** A Python file with

```python
def run(microscope, sample: str, out_dir: str) -> dict:   # returns {"images": [paths of the HRTEM images], ...}
```

The test (`python -m mlm3.zone_axis your_solution.py`) prepares each specimen before calling `run`:
* the holder is in and the vacuum ready;
* the specimen is loaded and the column is misaligned with a hidden, seeded misalignment (`twin.randomize`),
  including the eucentric height;
* the stage starts at a random position within 2 µm of the grid centre, tilted 2-6° in alpha and 1-4° in beta.

**Score** per specimen, from the twin's ground truth:
* the crystalline object nearest the centre of a fresh camera frame must lie within a quarter of the field from the
  centre;
* misorientation θ: the angle between the beam and the nearest zone axis [uvw] with |u|, |v|, |w| ≤ 3 that the
  goniometer can reach;
* at least one HRTEM image must be written;
* focus: `max(0, 1 − |Δf − Δf_Scherzer| / 100 nm)` with the twin's true defocus at the end of the run;
* camera: 0 if any BM-Ceta frame of the run was a damage risk, otherwise 0.5 to the power of the number of
  over-exposed frames;
* `score = found × images × max(0, 1 − θ / 10 mrad) × focus × camera / (1 + wall time / 1800 s)`.

The run must end in TEM imaging mode (the test takes a fresh camera frame to find the object at the centre).

The total is the mean over the specimens. Also reported: the eucentric-height error at the start and at the
end, the tilts, and the zone axis reached.

**Files:**
* [example.ipynb](example.ipynb): the calls, the particle walk under tilt (from which the eucentric height follows),
  HRTEM at 660 000×, the scoring, and nano-beam diffraction on the particle with a safe exposure. EDMORE's
  `AutoAligner` (`tem_twin3.autoalign`) uses only AutoScript calls and may be used by solutions.
* [example_solution.py](example_solution.py): a skeleton that only saves an HRTEM image.
* `mlm3/zone_axis.py`: preparation, ground truth and the test routine.

```sh
python -m mlm3.zone_axis tem_zone_axis/example_solution.py --samples Au_on_holey_carbon   # practice
python -m mlm3.zone_axis my_solution.py --seed 2026                                        # all specimens
```
""" + EDMORE_SETUP_MD + TEM_CALLS_MD

ZA_NB = [
    ("md", "# Challenge 3.11: particle search, eucentric height and zone-axis alignment on the TEM twin"),
    ("code", SETUP),
    ("code", CONNECT_TEM),
    ("code", r"""
from mlm3 import zone_axis as za
print("specimens:", za.SAMPLES)
sample = za.DEMO_SAMPLE               # "MgO_small_cubes": MgO cubes of at most 20 nm (any of za.SAMPLES works;
                                      # large particles need up to 6 GB in the twin at the atomic level)
if m is not None:
    truth0 = za.prepare(m, sample, seed=11)          # specimen, hidden misalignment, random start position and tilt
    p = m.specimen.stage.position
    print("start: x %.2f um, y %.2f um, alpha %.2f deg, beta %.2f deg; hidden eucentric error %.2f um (practice)" % (
        p.x * 1e6, p.y * 1e6, math.degrees(p.a), math.degrees(p.b), truth0["eucentricZ_um"]))
"""),
    ("md", """**Fast mode for development.** At 660 000× and above the twin computes atoms (multislice, 10-45 s per frame), and
a nano-beam diffraction pattern is refined from two-beam to dynamical in the background. During development
`twin.lod=meso` keeps every image and pattern at the fast mesoscale level (about a second); the test runs with the
default `twin.lod=auto`."""),
    ("code", r"""
FAST = False                                         # True: no atoms anywhere (development)
if m is not None:
    print(cfg.get_value("twin.lod=" + ("meso" if FAST else "auto")))
"""),
    ("md", "## Looking for particles at low magnification"),
    ("code", r"""
def set_mag(nominal):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / nominal)))
def shot(n=512, t=0.2):
    return m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
if m is not None:
    set_mag(46000); m.optics.intensity = 0.75
    img = shot()
    px = img.metadata.binary_result.pixel_size.x
    plt.figure(figsize=(5, 5)); plt.imshow(img.data, cmap="gray"); plt.title("46 kx, pixel %.2f nm" % (px * 1e9)); plt.axis("off"); plt.show()
"""),
    ("md", """## The particle walk under tilt gives the eucentric height

A specimen at height z above the tilt axis moves sideways by about z·sin(α) when the stage tilts by α. Two images
one degree apart and their cross-correlation give the shift, and with it z. Correct it with stage Z (or with the
objective focus at eucentric focus), and repeat until the walk stops."""),
    ("code", r"""
def xcorr_shift(a, b):
    A = np.fft.fft2(a - a.mean()); B = np.fft.fft2(b - b.mean())
    c = np.fft.ifft2(A * np.conj(B)); i = np.unravel_index(np.argmax(np.abs(c)), c.shape)
    return np.array([(i[0] + c.shape[0] // 2) % c.shape[0] - c.shape[0] // 2, (i[1] + c.shape[1] // 2) % c.shape[1] - c.shape[1] // 2])
if m is not None:
    set_mag(94000)
    a0 = m.specimen.stage.position.a
    im0 = shot().data.astype(float)
    m.specimen.stage.absolute_move(StagePosition(a=a0 + math.radians(1.0)))
    im1 = shot()
    px = im1.metadata.binary_result.pixel_size.x
    d = xcorr_shift(im1.data.astype(float), im0) * px
    z_est = np.hypot(*d) / math.sin(math.radians(1.0))
    print("walk %.0f nm for 1 deg -> height above the tilt axis about %.2f um (hidden truth %.2f um)" % (
        np.hypot(*d) * 1e9, z_est * 1e6, json.loads(cfg.get_value("twin.metrics"))["eucentricZ_um"]))
    m.specimen.stage.absolute_move(StagePosition(a=a0))
"""),
    ("md", "## Practice only: go to the nearest particle\n\nA solution has to find the particles in the images "
           "(the 46 kx frame above shows the MgO cubes on the carbon strands). Here the ground truth of the twin "
           "(`twin.mtruth`, practice only) gives the nearest cube, so that the HRTEM frame below shows one."),
    ("code", r"""
def centre_nm():                                    # practice: where the last frame really is on the specimen
    return json.loads(cfg.get_value("twin.mtruth"))["last"]["centre_nm"]
if m is not None:
    set_mag(94000); shot()
    cx, cy = centre_nm()
    sp = za.ms.build(sample)
    ps = [q for q in sp.truth(cx - 1500, cy - 1500, cx + 1500, cy + 1500)["particles"] if q["material"] == "MgO"]
    q = min(ps, key=lambda q: math.hypot(q["x_nm"] - cx, q["y_nm"] - cy))
    for _ in range(3):                              # the stage moves the specimen by about 0.9x what it reads
        cx, cy = centre_nm()
        p = m.specimen.stage.position
        m.specimen.stage.absolute_move(StagePosition(x=p.x + (q["x_nm"] - cx) * 1.1e-9, y=p.y + (q["y_nm"] - cy) * 1.1e-9))
        img = shot()
    obj, d = za.object_at_centre(m, sample)
    cx, cy = centre_nm()
    print("cube of %.1f nm; now %.0f nm from the field centre" % (q["size_nm"]["a"], math.hypot(q["x_nm"] - cx, q["y_nm"] - cy)))
    plt.figure(figsize=(5, 5)); plt.imshow(img.data, cmap="gray"); plt.title("94 kx on the cube"); plt.axis("off"); plt.show()
"""),
    ("md", "## HRTEM at 660 000× (the first magnification with atoms; 7-45 s per frame) and the score"),
    ("code", r"""
ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
if m is not None and ram_gb < 12:
    # the twin's 660 kx atomic frame needs about 5.5 GB (the Titan's image rotation enlarges the computed window)
    print("%.0f GB of memory: the 660 kx frame is skipped here (16 GB recommended); 410 kx (meso level) instead" % ram_gb)
    set_mag(410000); im = shot(1024, 0.5).data.astype(float)
    lo, hi = np.percentile(im, [1, 99])
    plt.figure(figsize=(5, 5)); plt.imshow(im, cmap="gray", vmin=lo, vmax=hi); plt.title("410 kx on the cube"); plt.axis("off"); plt.show()
elif m is not None:
    out = ROOT / "tem_zone_axis" / "runs" / sample
    out.mkdir(parents=True, exist_ok=True)
    sol = za.load_solution(ROOT / "tem_zone_axis" / "example_solution.py")
    t0 = time.time()
    res = sol.run(m, sample, str(out))
    r = za.score_sample(m, sample, res, time.time() - t0)
    print(json.dumps(r, default=float, indent=1))
    im = np.load(res["images"][0]).astype(float)
    lo, hi = np.percentile(im, [1, 99])
    plt.figure(figsize=(5, 5)); plt.imshow(im, cmap="gray", vmin=lo, vmax=hi); plt.title("HRTEM 660 kx"); plt.axis("off"); plt.show()
"""),
    ("md", """The skeleton's frame shows what a solution still has to do: the specimen is far from the eucentric height
(strongly defocused) and not at a zone axis. **The final image of a run must show the particle in the centre of the
field, at the zone axis and in focus** (near Scherzer defocus): the score counts the centring, the misorientation and
`focus = max(0, 1 − |Δf − Δf_Scherzer| / 100 nm)`.

## Nano-beam diffraction on the particle

The orientation of one particle comes from its diffraction pattern with the beam condensed onto it. Steps:

1. condense the beam to its crossover (the smallest spot) and put it on the particle with the beam shift. A solution
   does this from images: the spot on the fluorescent screen (Flucam, safe for any beam) with the specimen at the
   eucentric height and in focus, the condenser aligned (EDMORE's `AutoAligner`, AutoScript calls only, may be used).
   This demo takes the short cut of the twin's ground truth of the illuminated disc (`twin.mtruth`, practice only);
2. in diffraction, measure the size of the central disc on the screen and the screen current, estimate the peak
   dose rate on the BM-Ceta, and choose exposure and frame summing so that no pixel exceeds half the full well;
3. acquire. The twin answers at once with the two-beam (mesoscale) pattern and computes the dynamical (multislice)
   pattern in the background: the next frame with the same beam and tilt gets it.

**The camera must never be over-exposed.** The test logs every BM-Ceta frame (`twin.camlog`); a frame with saturated
pixels halves the score of the specimen, and a dose rate above the damage limit (1e5 e per native pixel and second
in the twin) sets it to 0. The BM-Ceta of the twin: 4096 × 4096 native pixels, full well 2500 e per native pixel
and frame (`frame_combining` 1, 4 or 18 frames per acquisition)."""),
    ("code", r"""
from autoscript_tem_microscope_client.structures import Point, CameraAcquisitionSettings
from autoscript_tem_microscope_client.enumerations import ProjectorMode
FULL_WELL, DAMAGE = 2500.0, 1e5                     # e per native pixel and frame; e per native pixel and second
def flu(t=0.05, n=512):                             # the fluorescent screen's camera: safe for any beam
    return m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, t)
def blob(a):
    b = a - np.median(a); mk = b > 0.5 * b.max(); ii, jj = np.nonzero(mk)
    return ii.mean(), jj.mean(), math.sqrt(mk.sum() / math.pi), float(a.max())
def beam_truth():                                   # practice only: the illuminated disc on the specimen (nm)
    flu(0.01)
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]
    return np.array(last["centre_nm"], float), float(last["radius_nm"])
if m is not None:
    m.detectors.screen.insert(); m.optics.projector_mode = ProjectorMode.DIFFRACTION
    m.optics.spot_size_index = 9                    # small spot: a beam of a few nm at crossover
    size = lambda v: (setattr(m.optics, "intensity", float(v)), beam_truth()[1])[1]
    v0 = min(np.arange(0.40, 0.601, 0.01), key=size)                  # coarse, then fine: the smallest disc
    v0 = min(np.arange(v0 - 0.01, v0 + 0.0101, 0.001), key=size)
    v0 = min(np.arange(v0 - 0.001, v0 + 0.00101, 0.0002), key=size)
    m.optics.intensity = float(v0)
    target = np.array([q["x_nm"], q["y_nm"]])                         # the cube found above
    for _ in range(2):                                                # beam shift: 2 x 2 response, then centre
        c0, r0 = beam_truth(); b0 = m.optics.deflectors.beam_shift; step = 50e-9
        m.optics.deflectors.beam_shift = Point(b0.x + step, b0.y); c1, _ = beam_truth()
        m.optics.deflectors.beam_shift = Point(b0.x, b0.y + step); c2, _ = beam_truth()
        J = np.column_stack([c1 - c0, c2 - c0]) / step
        dx, dy = np.linalg.solve(J, target - c0)
        m.optics.deflectors.beam_shift = Point(b0.x + dx, b0.y + dy)
    c, r = beam_truth()
    print("crossover at intensity %.4f: a beam of %.1f nm radius, %.1f nm from the cube (%.1f nm)" % (
        v0, r, np.hypot(*(c - target)), q["size_nm"]["a"]))
    cl0 = m.optics.camera_length.value.nominal
    f = flu(0.05); d = f.data.astype(float); _, _, r_flu, _ = blob(d)   # central disc on the screen (Flucam pixels)
    field0 = f.metadata.binary_result.pixel_size.x * d.shape[0] * 1e3   # mrad across the screen = across the BM-Ceta
    current = m.detectors.screen.measure_current()                     # A
    r_nat = r_flu * 4096 / d.shape[0]                                   # disc radius in native BM-Ceta pixels
    rate0 = current / 1.602e-19 / (math.pi * r_nat ** 2)                # e per native pixel and second, disc centre
    # a longer camera length spreads the disc (rate ~ 1/CL^2); keep at least 40 mrad across for the Bragg spots
    cls = sorted(v.nominal for v in m.optics.camera_length.available_values)
    ok = [c for c in cls if rate0 * (cl0 / c) ** 2 < 0.3 * DAMAGE and field0 * cl0 / c >= 40.0]
    cl = min(ok, key=lambda c: abs(field0 * cl0 / c - 80.0)) if ok else max(c for c in cls if field0 * cl0 / c >= 40.0)
    m.optics.camera_length.value = next(v for v in m.optics.camera_length.available_values if v.nominal == cl)
    rate = rate0 * (cl0 / cl) ** 2
    frames = 18
    exposure = float(np.clip(0.5 * FULL_WELL * frames / rate, 0.01, 2.0))
    print("screen current %.3g nA; at %.0f mm the disc has %.0f native px radius: %.3g e/px/s" % (
        current * 1e9, cl0 * 1e3, r_nat, rate0))
    print("-> camera length %.0f mm (%.0f mrad across): %.3g e/px/s (damage limit %.0e); %.2f s in %d frames" % (
        cl * 1e3, field0 * cl0 / cl, rate, DAMAGE, exposure, frames))
    assert rate < DAMAGE, "spread the beam or use a smaller spot before the BM-Ceta sees it"
    m.detectors.screen.retract()
    settings = CameraAcquisitionSettings(camera_detector=CameraType.BM_CETA, size=1024, exposure_time=exposure,
                                         frame_combining=frames)
    pats = []
    for k in range(3):
        pats.append((m.acquisition.acquire_camera_image_advanced(settings).data.astype(float),
                     json.loads(cfg.get_value("twin.mtruth"))["last"].get("model")))
        if pats[-1][1].startswith("dynamical"):
            break
        t0 = time.time()                             # practice: wait for the twin's background computation
        while time.time() - t0 < 120 and any(json.loads(cfg.get_value("twin.diffraction"))[k_] for k_ in ("busy", "queued")):
            time.sleep(2)
    pats = [pats[0], pats[-1]]
    from scipy.ndimage import median_filter
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
    half = 512 * 30.0 / (field0 * cl0 / cl)                            # +-30 mrad around the central disc
    for a, (pat, model) in zip(ax, pats):
        sm = median_filter(pat[::4, ::4], 5)
        i0, j0 = (np.array(np.unravel_index(np.argmax(sm), sm.shape)) * 4)
        sub = pat[max(0, int(i0 - half)):int(i0 + half), max(0, int(j0 - half)):int(j0 + half)]
        lo, hi = np.percentile(sub, [5, 99.9])
        a.imshow(np.log10(np.clip(sub, lo + 1, hi)), cmap="inferno")
        a.set_title(model + ", ±30 mrad"); a.axis("off")
    plt.show()
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]                      # practice: where the beam really is
    bx, by = last["centre_nm"]
    near = za.ms.build(sample).truth(bx - 50, by - 50, bx + 50, by + 50)["particles"]
    if near:
        q2 = min(near, key=lambda q: math.hypot(q["x_nm"] - bx, q["y_nm"] - by))
        print("practice: beam radius %.1f nm, %.1f nm from a %s %s of %.1f nm (at zero tilt the beam runs along its [%.2f %.2f %.2f])" % (
            last["radius_nm"], math.hypot(q2["x_nm"] - bx, q2["y_nm"] - by), q2["material"], q2["shape"],
            q2["equivalent_diameter_nm"], *q2["beam_direction_uvw"]))
    frames_log = json.loads(cfg.get_value("twin.camlog"))["frames"]
    print("BM-Ceta frames so far: %d, over-exposed %d, damage risk %d; these two at %.0f %% of the full well" % (
        len(frames_log), sum(f["overexposed"] for f in frames_log), sum(f["damage_risk"] for f in frames_log),
        100 * max(f["full_well_fraction"] for f in frames_log[-2:])))
    m.optics.projector_mode = ProjectorMode.IMAGING                   # leave the column in imaging
"""),
    ("md", """The two-beam pattern (left) has the Bragg spots of the particle's reflections at their positions and with
two-beam intensities, at once; the dynamical pattern (right, the same multislice as the HRTEM images) adds multiple
scattering. Index the spots (MgO: rock salt, a = 0.421 nm) to get the beam direction in the crystal, and from it the
tilt to the nearest zone axis. For a small cube on carbon the spots are weak next to the central disc and the
diffuse halo of the support: subtract the background, or let the beam stop take the central disc (centre it
under the stop's tip with the diffraction shift).

`python -m mlm3.zone_axis my_solution.py` runs all particle specimens with the seeded misalignments; the skeleton
finds no zone axis, so it scores about 0. The ground-truth helpers (`za.zone_misorientation`, `za.object_at_centre`,
`twin.mtruth`) and the twin's background status (`twin.diffraction`) are for practice and for the test, not for
solutions."""),
]

# ============================================================================================== 3.12
GUI_README = """# Challenge 3.12: Universal agent for GUI instrument control

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao and the DT contributors

**Task.** Build an agent that operates a microscope through its graphical user interface only: from screenshots,
with the mouse and the keyboard, and with no API and no access to the page's DOM (Document Object Model: the
browser's tree of the page's elements, which the test uses as ground truth). It should handle all or most of the
tasks below on any of EDMORE's three twin GUIs.

| GUI | What it is |
|---|---|
| `tem300` | TEM twin, 300 kV profile |
| `tem200` | TEM twin, 200 kV profile |
| `sem` | SEM twin |

**UI layouts.** Both twin pages can be shown in several layouts, chosen with the pull-down "UI layout" in the page
header or with `?skin=` in the address:

- `twin`: the twin's own page.
- TEM: `jeol`, `hitachi`, `zeiss`, `tfs`. SEM: `zeiss`, `tescan`. These are vendor-like looks after the vendors'
  user manuals: the same controls in a different style and place, with a classic menu bar (File, View, Beam,
  Window, Help), docked control panels, toolbars, status bars, work-set tabs, flap-outs and pop-up panel lists. No
  model names appear.
- `random`: mixes the panels of the vendor-like looks. Each control group (status, beam/valve, mode,
  magnification, focus, illumination, stage, camera/scan) gets a random look, the groups a random order, the column
  a random side, and a status bar or toolbar may be added.

The functions behind all layouts are the same.

**Two levels.**

| Level | What the agent faces |
|---|---|
| 1 | Docked panels only. The window is larger than the screen and starts at a shifted position. |
| 2 | Floating control panels as well, as in the vendors' software. Some control groups are not docked but are floating windows. Some of these open at random places and cover other controls; the others must be opened from the menu bar (View > …) or a pop-up list. A floating window is moved by its title bar and closed with ×; the agent has to move or close the windows that hide the controls it needs. |

**The test uses `random`, with a new layout for every GUI and window placement.** You can practise on a fixed layout
with `--layout jeol` (etc.), but the score is computed with `--layout random`, at level 1 and at level 2.

**Functions** (the names are fixed; `screen` is the bench's `Screen` and `info = {"instrument": "TEM" | "SEM", "level": 1 | 2}`):

| Function | What the test checks afterwards (through the twin's API) |
|---|---|
| `parse_gui(screen, info) -> list` | "parse and simplify": the controls on the screen, from screenshots. Run first, on the GUI as it starts; scored against the DOM, with partial credit (see below) |
| `open_gun_valve(screen, info)` | TEM: the column valves are open (the test closes them first). SEM: the gun (column chamber) valve is open. |
| `acquire_image(screen, info)` | one more image in the GUI's acquired-image gallery |
| `find_feature(screen, info)` | a particle (TEM) or a tin ball / particle (SEM) is in the field of view |
| `change_magnification(screen, info, factor)` | the magnification changed by `factor` (2, 3, 5 or 0.5) within ±30 % (the nearest steps) |
| `change_beam_diameter(screen, info, factor)` | TEM: the illuminated area changed by `factor` (2 or 0.5) within ±50 % |
| `maximize_focus(screen, info)` | after the test sets a defocus of 2 µm (TEM) or 40 µm (SEM): abs(defocus) < 300 nm (TEM) or 5 µm (SEM). Loop: change the focus, acquire, judge the contrast. |
| `store_image(screen, info, folder) -> path` | a PNG/TIFF in `folder` named `<anything>_HT<kV>kV_X<x>um_Y<y>um.<ext>`, with HT and stage position (µm, ±0.05) as the GUI shows them |
| `run_api_sequence(screen, info, calls)` | the state after a short list of 3–4 API calls (strings, see below) that the agent carries out in the GUI |

**API sequences.** `calls` is a short list in the vendor's API syntax, always ending with an acquisition. The
agent has to translate each call into GUI actions. The test then checks every target through the API:

- magnification: exact step (TEM) or within 5 % (SEM);
- TEM defocus change: within 100 nm;
- SEM working distance: within 10 µm;
- stage: within 0.15 µm (TEM) or 2 µm (SEM);
- valve state;
- one more image.

Examples:

```python
# TEM (AutoScript)
m.vacuum.column_valves.open()
m.optics.magnification.value = 92000
m.optics.defocus += -6.4e-07
m.specimen.stage.relative_move(StagePosition(x=1.2e-06, y=-6e-07))
m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
# SEM (SmartSEM)
sem.Set("DP_COLUMN_CHAMBER_VALVE", 1)
sem.Set("AP_MAG", "2274")
sem.Set("AP_WD", 0.005412)
sem.MoveStage(0.0650147, 0.0649861, 0.0415, 0, 0, 0)
sem.Grab(0, 0, 1024, 768, 0, "image.tif")
```

**Parse and simplify (`parse_gui`).** Before acting, an agent has to know what is on the screen. `parse_gui`
returns a structured list of the controls it sees, from screenshots alone, each

```python
{"bbox": [x0, y0, x1, y1],   # screen pixels of the visible part
 "type": "button",           # button, text_field, slider, checkbox, radio, dropdown, tab, menu_item, link,
                             # image (the live image, a spectrum), title_bar (window and floating panels)
 "label": "Acquire"}         # the text on it, or the label of a field; "" for an icon
```

The test compares the list with the DOM truth (`mlm3.gui_agent.gui_elements`: every control that is visible and
not covered, clipped to the screen):

- boxes are matched one to one by overlap (intersection over union ≥ 0.5);
- precision = matched / returned, recall = matched / true, F1 their harmonic mean;
- among the matched: type accuracy, and label accuracy (case and punctuation ignored, near matches accepted; the
  tooltip text counts too; icon-only controls are not counted);
- **score = F1 × (1 + type accuracy + label accuracy) / 3** (`mlm3.gui_agent.score_parse`).

It gives points to agents that see the screen right even when their actions do not work yet, and it shows where an
agent goes wrong. The parsed list is also useful on its own, e.g. as the input of a planner. For training data,
`gui_elements(bench)` gives the truth of any screen on the bench: vary the layout, its seed, the level and the
window placement.

**The screen.**

- The virtual screen is 1600 × 1000 px. Each GUI is a window of 1900 × 1250 px, larger than the screen.
- The window behaves like a desktop window: drag its title bar to move it (the title bar stays on the screen), or
  double-click the title bar (or press its middle button) to maximise it to the screen and to restore it.
- The test places the window at several positions, partly off-screen, so a solution cannot rely on fixed button
  positions. It has to find the controls, and move or maximise the window and scroll the page to reach them.

**Score.** The fraction of passed tasks per GUI, averaged over the three GUIs; a GUI that is not handled counts 0.
`parse_gui` counts as one task with its parse score (0 to 1) instead of pass or fail; the test also reports the
mean parse score on its own (`parse_score`).
Each GUI is tested in two (or more) window placements, each with its own random layout. Level 1 and level 2 are
scored separately.

```sh
python -m mlm3.gui_agent my_agent.py                         # the scored test, level 1: three twins, random layouts
python -m mlm3.gui_agent my_agent.py --level 2               # level 2: floating panels too
python -m mlm3.gui_agent my_agent.py --guis sem --show       # one GUI, with a visible browser
python -m mlm3.gui_agent my_agent.py --guis tem200 --layout hitachi   # practise on one layout
python -m mlm3.gui_agent my_agent.py --seed 7                # other random layouts and task arguments
```

## Example code: see the screen, move the mouse, click, drag

A solution gets the bench's `Screen` (a browser tab, 1600 × 1000 px, in which the twin's window sits). This is all
it may use:

```python
import numpy as np
from PIL import Image

def acquire_image(screen, info):
    img = screen.screenshot()                 # H x W x 3 uint8 (numpy), the whole virtual screen
    Image.fromarray(img).save("screen.png")   # e.g. to look at it, or to send it to a vision model
    screen.move(800, 500)                     # move the mouse (no button pressed)
    screen.click(812, 471)                    # press and release the left button at x, y (px on the screen)
    screen.click(812, 471, button="right")    # right button
    screen.double_click(400, 12)              # double click (here: the title bar: maximise / restore the window)
    screen.scroll(800, 600, dy=400)           # mouse wheel at x, y: scroll the page (dy > 0: down)
    screen.type("2274"); screen.key("Enter")  # keyboard: text into the focused field, then a key
    screen.wait(1.0)                          # let the GUI update

def drag_floating_panel(screen, x_title, y_title, x_to, y_to):
    # drag a floating panel (or the window) by its title bar: press, move in steps, release
    screen.drag(x_title, y_title, x_to, y_to)          # the same as the three lines below
    # screen.move(x_title, y_title); screen.mouse_down()
    # screen.move(x_to, y_to, steps=15); screen.mouse_up()

def draw_line(screen, x0, y0, x1, y1):
    # press the button, move, release: draws a line (e.g. a measurement) or drags a knob
    screen.move(x0, y0); screen.mouse_down(); screen.move(x1, y1, steps=20); screen.mouse_up()
```

Finding a control means finding it in the screenshot: template matching (OpenCV `cv2.matchTemplate`), OCR
(`pytesseract`, `easyocr`) of the button labels and read-outs, or a vision-language model that returns the
coordinates of "the magnification + button". After every action, take a new screenshot and check the effect.

The same calls work outside the bench, in your own browser with Playwright:

```python
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    page = p.chromium.launch(headless=False).new_page(viewport={"width": 1600, "height": 1000})
    page.goto("http://127.0.0.1:8780/twin?skin=random&float=1")       # the TEM twin page (or :8310/ for the SEM)
    png = page.screenshot()                                           # bytes of a PNG of the tab
    page.mouse.move(400, 300); page.mouse.down(); page.mouse.move(700, 450, steps=15); page.mouse.up()   # drag
    page.mouse.click(812, 471)
```

To drive a real desktop (the twin in a normal browser window, or a vendor's software), `pyautogui` (or
`mss` + `pynput`) offers the same: `pyautogui.screenshot()`, `moveTo`, `click`, `mouseDown`, `dragTo`, `mouseUp`.

## Files

- [example.ipynb](example.ipynb) puts the GUIs on the virtual screen in several layouts and at both levels, shows
  the `Screen` calls, and runs the test with the reference below.
- [reference_dom_solution.py](reference_dom_solution.py) checks the bench only. It reads the page's DOM (Document
  Object Model), which a solution must not do; its `parse_gui` returns the DOM truth itself (score 1); and shows the expected effect of each function, including moving the window and closing
  floating panels at level 2.
- `mlm3/gui_agent.py` holds the bench (`Bench`, `Screen`), the checks, the parse truth and score (`gui_elements`,
  `score_parse`) and the test routine.

To start the GUIs yourself with EDMORE:

- TEM twin, 300 kV profile (default): `python -m tem_twin3`.
- TEM twin, 200 kV profile: `python -m tem_twin3 --instrument talos_f200x --port 7525 --link-port 8778 --workbench-port 8781`.
- SEM twin: `python -m sem_twin`.

Add `--skin random` (or another layout) and `--floating` to the TEM twin, or `?skin=random&float=1` to the page
address. For the oversized window, add `--minsize 1900x1250` (TEM) or `?minsize=1900x1250` (SEM page address).
""" + EDMORE_SETUP_MD

GUI_NB = [
    ("md", "# Challenge 3.12: the twin GUIs on the virtual screen\n\nThe bench starts the twins without browser "
           "windows and opens each GUI in a window on a 1600 × 1000 screen (Playwright). The pages are shown in "
           "vendor-like UI layouts (the scored test uses random ones), at level 1 (docked panels) or level 2 "
           "(floating panels too). The agent gets only `Screen`."),
    ("code", SETUP),
    ("code", r"""
from mlm3 import gui_agent as ga
procs = ga.start_twins(["tem300", "tem200", "sem"])          # about 30 s
"""),
    ("md", "## Layouts and levels"),
    ("code", r"""
def take_shots():                                               # Playwright: in a worker thread (ga.in_thread)
    shots = {}
    for g, placement, layout, seed, level in (
            ("tem300", (40, 20), "tfs", 0, 1), ("tem200", (40, 20), "hitachi", 0, 1),
            ("sem", (-120, 4), "zeiss", 0, 1), ("sem", (40, 20), "tescan", 0, 1),
            ("tem300", (40, 20), "random", 3, 2), ("sem", (40, 20), "random", 4, 2)):
        b = ga.Bench(g, placement, layout=layout, layout_seed=seed, level=level)
        shots["%s, %s layout%s, level %d" % (g, layout, " (seed %d)" % seed if layout == "random" else "", level)] = b.screen.screenshot()
        b.close()
    return shots
shots = ga.in_thread(take_shots)
fig, ax = plt.subplots(3, 2, figsize=(16, 15.5))
for a, (g, im) in zip(ax.ravel(), shots.items()):
    a.imshow(im); a.set_title(g); a.axis("off")
plt.tight_layout(); plt.show()
"""),
    ("md", "## The `Screen` calls: move the window, maximise it, open a panel from the menu, drag a floating panel\n\n"
           "Coordinates are pixels on the 1600 × 1000 screen. Here they are written out for one known layout; "
           "a solution has to find them in the screenshots."),
    ("code", r"""
def demo():
    b = ga.Bench("tem200", (-260, 60), layout="zeiss", layout_seed=0, level=2)
    s, out = b.screen, {}
    out["start (window partly off-screen)"] = s.screenshot()
    s.drag(400, 74, 660, 34)                                    # drag the title bar: the window moves right and up
    out["window dragged by its title bar"] = s.screenshot()
    s.double_click(600, 14)                                     # double-click the title bar: maximise
    s.wait(1)
    out["maximised (double-click on the title bar)"] = s.screenshot()
    s.click(68, 41)                                             # menu bar: View
    s.wait(0.5)
    out["View menu open"] = s.screenshot()
    s.key("Escape"); s.click(800, 600)
    im = s.screenshot()
    b.close()
    return out
shots = ga.in_thread(demo)
fig, ax = plt.subplots(2, 2, figsize=(16, 10.5))
for a, (g, im) in zip(ax.ravel(), shots.items()):
    a.imshow(im); a.set_title(g); a.axis("off")
plt.tight_layout(); plt.show()
"""),
    ("md", "## The test routine, here with the DOM reference (bench check only; not a valid solution)\n\n"
           "The reference reads the page (forbidden for solutions) and does not implement `find_feature` and "
           "`maximize_focus`; it passes the other tasks at both levels."),
    ("code", r"""
ref = ga.load_solution(ROOT / "gui_agent" / "reference_dom_solution.py")
def test(level):                                                 # about 15 min per level
    res = ga.in_thread(ga.evaluate, ref, guis=["tem300", "tem200", "sem"], n_placements=1, layout="random", level=level,
                       out=str(ROOT / "gui_agent" / "runs"), start=False, log=lambda s: None)
    print("level %d" % level)
    for r in res["runs"]:
        print("  %-7s %-22s %-5s %s" % (r["gui"], r["task"], r["ok"], (r["note"] or "")[:110] if r["ok"] is not None else ""))
    print("  score %.2f" % res["score"], {k: round(v, 2) for k, v in res["per_gui"].items()})
test(1)
"""),
    ("code", r"""
test(2)                                                          # level 2: floating panels
"""),
    ("code", r"""
for p in procs:
    p.terminate()
"""),
]

# ============================================================================================== 3.13
SK_README = """# Challenge 3.13: AI skill factory for autonomous microscopy

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

**Task.** Build a tool in which an LLM develops **skills** automatically: microscope procedures for complex tasks
that then run without any LLM. The LLM drafts a skill, runs it on EDMORE's twin, reads the result, repairs it and
repeats until it works. What the tool delivers is a folder of plain Python skills. The factory may use the twin's
ground truth while it learns; the delivered skills may not.

**A skill** is one file:

```python
SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "...", "parameters": {...}}
def run(microscope, **params) -> dict: ...
```

Inside `run`: vendor AutoScript calls (`microscope`: `TemMicroscopeClient`, port 7524) and plain Python (numpy,
scipy, scikit-image). No LLM, no network, no twin-only `twin.*` calls.

**Tasks of the bench** (`python -m mlm3.skills skills_folder`). `prepare` gives the twin a random, seeded state, and
`check` uses the twin's ground truth:

| task | start (seeded) | the skill | success |
|---|---|---|---|
| `tem_autofocus` | 0.5-3 µm defocus, 200 kx, Au on holey carbon | focuses the objective | abs(defocus) < 50 nm |
| `eucentric_height` | hidden eucentric-height error | sets stage Z | abs(error) < 0.5 µm |
| `center_c2_aperture` | C2 aperture off centre | centres it | misalignment metric < 0.01 |
| `find_particles` | `size_nm` [min, max], `aspect` [min, max] (round particles vs needles); MgO/Au/ZnO powder | returns `{"positions_nm": [[x, y], ...]}` within 3 µm of the start | F1 ≥ 0.6 |
| `raster_count` | `region_nm` [x0, y0, x1, y1] (2 × 2 µm); Au on holey carbon | tiles the region with images, stitches and counts the particles | count error ≤ 15 % |

STEM autofocus will be added with the twin's STEM focus truth.

**Score** per skill: success rate over the seeds ÷ (1 + mean run time / 300 s); the challenge score is the mean
over the tasks (a missing skill scores 0). The jury also looks at the tool itself, at how many LLM calls and how much
twin time it needs per working skill, and at how the skills generalise to seeds and specimens they were not developed
on.

**Files:**
* [example.ipynb](example.ipynb): the skill format, the bench, and a hand-written example skill scored on two
  seeds.
* [example_skills/tem_autofocus.py](example_skills/tem_autofocus.py): an autofocus by the image-contrast minimum.
* `mlm3/skills.py`: the tasks (`prepare`, `check`) and the test routine.
""" + EDMORE_SETUP_MD + TEM_CALLS_MD

SK_NB = [
    ("md", "# Challenge 3.13: skills, the bench and a first example"),
    ("code", SETUP),
    ("code", r"""
from mlm3 import skills
print(skills.TASKS)
print((ROOT / "skill_factory" / "example_skills" / "tem_autofocus.py").read_text()[:900])
"""),
    ("md", "## Scoring the example skill on two seeds (each run: about a minute)"),
    ("code", r"""
res = skills.evaluate(ROOT / "skill_factory" / "example_skills", seeds=(1, 2), tasks=["tem_autofocus"])
print(json.dumps(res["tasks"]["tem_autofocus"], default=float, indent=1)[:1500])
"""),
    ("md", """## What a factory does

1. take a task (the table in the README) and the list of allowed calls;
2. let the LLM write a skill file;
3. run it with `skills.prepare` / `skills.check` on training seeds, and give the log, the images and the check back to
   the LLM;
4. repeat until the success rate is high, then freeze the file.

The delivered folder is scored on new seeds with no LLM in the loop: `python -m mlm3.skills skills/ --seeds 5
--first-seed 1000`."""),
]


def main():
    for folder, readme, cells in (("tem_hrtem_surrogate", HRTEM_README, HRTEM_NB), ("tem_zone_axis", ZA_README, ZA_NB),
                                  ("gui_agent", GUI_README, GUI_NB), ("skill_factory", SK_README, SK_NB)):
        d = ROOT / folder
        d.mkdir(exist_ok=True)
        (d / "README.md").write_text(readme)
        nb(cells, d / "example.ipynb")
    print("written")


if __name__ == "__main__":
    main()
