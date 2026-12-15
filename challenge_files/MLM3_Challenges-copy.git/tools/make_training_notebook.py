"""Writes tem_hrtem_surrogate/make_training_set.ipynb (the training-set generator for challenge 2.5)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    ("md", r"""# Challenge 2.5: generate the training set (meso model → atomic level) for NOMAD

This notebook computes pairs of TEM images of the same spot on your own PC:

- **input**: the TEM twin's fast **meso model** at **530 000×**, the last magnification without atoms, with shot noise;
- **target**: the **atomic level** at **660 000×**, the first magnification where the twin computes atoms (1024 px,
  0.087 nm per pixel), noise free.

It writes each pair as a **NeXus NXem** HDF5 file (`.nxs`) for upload to **NOMAD**, so that participants can download
the pairs instead of computing them.

**What computes the atomic level.** The twin's own NumPy multislice (`tem_twin3/multiscale`, Kirkland potentials,
exit waves of the real atomic structure of every particle, support and crystal). It is **not abTEM**; abTEM is used
only by the twin's optional full simulation (`twin.fullsim`). Every file says so in `/entry1/program`.

**What each file holds** (see `mlm3/hrtem_dataset.py`, `write_nxem`):

- **Sample:** the example's name and description, its type (particles on a support, powder, single crystal,
  bicrystal, film on a grid, polycrystal), the full specimen specification as JSON (with its seed), the position and
  the stage tilt, and every particle in the field (material, shape, size, orientation / beam direction).
- **Imaging conditions:** high tension, Cs, Cc, energy spread, convergence semi-angle, defocus (and its offset from
  Scherzer), the magnifications, field of view, pixel size, camera pixels, and the dose of the input.
- **Images:** the noisy input, the noise-free input, and the target, each an NXdata with x / y axes in nm.

**Variety.**

- All 17 multiscale examples of the twin.
- Several variants of each, i.e. the same kind of specimen with another seed: other particles, grains and holes.
- Several positions per variant, on a particle where the specimen has particles.
- A defocus within ±20 nm of Scherzer, a stage tilt up to ±3°, and a dose of 50–1000 e/Å² (log-uniform).

**Time and memory.** 10 s to 3 min per pair. Small particles need 2–3 GB; large ones (60 nm Ag prisms, ZnO needles,
Au clusters) and the crystals up to 6 GB. Use a PC with 16 GB. The run resumes where it stopped: existing files are
skipped, and `index.json` lists what is done.

**Needs:** this repository, EDMORE (`$EDMORE`, or `EDMORE` / `edmore` next to this repository), numpy, scipy, h5py,
matplotlib."""),
    ("code", r"""
import os, sys, json, time, math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path.cwd()
while not (ROOT / "mlm3").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from mlm3 import edmore
print("EDMORE:", edmore.root())
from mlm3 import hrtem, hrtem_dataset as hd
from tem_twin3 import multiscale as ms
"""),
    ("md", "## Settings"),
    ("code", r"""
OUT_DIR = ROOT / "hrtem_training"          # where the .nxs files and index.json go
SAMPLES = list(ms.EXAMPLES)                # all 17 examples; or a subset, e.g. ["MgO_small_cubes", "Au_on_holey_carbon"]
VARIANTS = 3                               # specimen seeds per example
POSITIONS = 8                              # positions per variant
SEED = 2026                                # the whole set is reproducible from this seed
N = 1024                                   # camera pixels (the twin's 660 kx atomic level is defined for 1024 px)
DEFOCUS_OFFSETS_NM = (-20.0, 20.0)         # around Scherzer
TILT_DEG = 3.0                             # stage tilt alpha, beta up to +-3 deg
DOSE_RANGE = (50.0, 1000.0)                # e / A^2 of the input image, log-uniform

print("%d examples x %d variants x %d positions = %d pairs" % (len(SAMPLES), VARIANTS, POSITIONS,
                                                               len(SAMPLES) * VARIANTS * POSITIONS))
print("input  %d x: field %.2f nm, pixel %.4f nm (meso model)" % (hrtem.INPUT_MAG, hrtem.FIELD_NM[hrtem.INPUT_MAG], hrtem.FIELD_NM[hrtem.INPUT_MAG] / N))
print("target %d x: field %.2f nm, pixel %.4f nm (atomic level)" % (hrtem.TARGET_MAG, hrtem.FIELD_NM[hrtem.TARGET_MAG], hrtem.FIELD_NM[hrtem.TARGET_MAG] / N))
print("%d kV, Cs %.1f mm, Cc %.1f mm, energy spread %.1f eV, convergence %.1f mrad" % (hrtem.KV, hrtem.CS_MM, hrtem.CC_MM, hrtem.DE_EV, hrtem.ALPHA_MRAD))
print()
for s in SAMPLES:
    e = ms.EXAMPLES[s]
    print("%-24s %-22s %s" % (s, e.get("type", ""), e.get("name", "")))
"""),
    ("md", "## Generate\n\nThe log shows one line per pair. Interrupt and rerun this cell at any time: it continues "
           "where it stopped."),
    ("code", r"""
t0 = time.time()
index = hd.generate(OUT_DIR, samples=SAMPLES, variants=VARIANTS, positions=POSITIONS, seed=SEED, n=N,
                    defocus_offsets_nm=DEFOCUS_OFFSETS_NM, tilt_deg=TILT_DEG, dose_range=DOSE_RANGE)
print("%d pairs in %s (%.1f h this run)" % (len(index), OUT_DIR, (time.time() - t0) / 3600))
"""),
    ("md", "## Look at some pairs and their metadata"),
    ("code", r"""
index = json.loads((OUT_DIR / "index.json").read_text())
pick = index[:: max(1, len(index) // 4)][:4]
fig, ax = plt.subplots(len(pick), 3, figsize=(13, 4.3 * len(pick)), squeeze=False)
for r, rec in enumerate(pick):
    a, b, c, m = hd.read_nxem(OUT_DIR / rec["file"])
    for k, (im, t) in enumerate(((a, "input, %.0f e/A^2" % m["dose"]), (b, "input, noise free"), (c, "target, atomic"))):
        ax[r, k].imshow(im, cmap="gray"); ax[r, k].set_title("%s: %s" % (m["sample"], t), fontsize=9); ax[r, k].axis("off")
plt.tight_layout(); plt.show()
a, b, c, m = hd.read_nxem(OUT_DIR / pick[0]["file"])
print(json.dumps({k: v for k, v in m.items() if k != "specification"}, indent=1, default=str)[:2000])
"""),
    ("md", r"""## Check the files and pack them for NOMAD

1. Optional: check the files with the NeXus tools of FAIRmat, `pip install pynxtools`, then
   `pynxtools` / `read_nexus -f <file>`. The files follow the NXem layout
   (`/entry1/sample`, `/entry1/em_lab/ebeam_column`, `/entry1/measurement/event1/image_*`, each image an NXdata).
2. Pack the folder (the cell below writes a zip with the files and `index.json`).
3. Upload the zip to the challenge's NOMAD upload, https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A (HU Berlin NOMAD Oasis),
   with a description (for example the first paragraph of this notebook), the authors and a licence (CC BY 4.0).
4. Publish it to get a DOI, and add the DOI to the challenge README (tem_hrtem_surrogate/README.md)."""),
    ("code", r"""
import zipfile
zpath = OUT_DIR.with_suffix(".zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:            # the .nxs files are already compressed
    for p in sorted(OUT_DIR.glob("*.nxs")) + [OUT_DIR / "index.json"]:
        z.write(p, p.name)
print(zpath, "%.1f MB" % (zpath.stat().st_size / 1e6))
"""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s.strip()) if k == "md" else nbf.v4.new_code_cell(s.strip()) for k, s in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, ROOT / "tem_hrtem_surrogate" / "make_training_set.ipynb")
    print("written")


if __name__ == "__main__":
    main()
