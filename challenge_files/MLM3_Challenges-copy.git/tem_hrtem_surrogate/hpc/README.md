# Training data for challenge 2.5 on a cluster

Generates the training set for the main task of challenge 2.5 (specimen description → atomic-resolution TEM
image) with EDMORE's TEM twin, on any Linux machine or SLURM cluster, before the hackathon: the participants get the
finished set for download and need no cluster. Only Python 3.9+ and git are needed; no GPU.

## What it computes

Frames of 1024 × 1024 px at 660 000× (pixel 0.0874 nm, field 89.5 nm), 300 kV, Cs 1.2 mm, defocus Scherzer ± 25 nm,
each cut into 4 × 4 **patches of 256 × 256 px**, one NeXus file (`.nxs`, application definition NXem) per patch:

* the twin's **multislice image** of the patch: the target;
* the twin's **mesoscale image** of the patch: its fast image;
* everything the mesoscale model uses for it: the **mesoscale exit wave** (complex, on the twin's computation window
  around the patch, which includes the lens delocalisation), the incoherent intensity, the **projected thickness**,
  class and instance maps, the **objects** (particles with material, shape, size, 3-D orientation, beam direction
  and position; grains; defects) and the optics;
* the frame id and the patch position, so that the 16 patches of a frame reassemble it.

The default set covers

* all **17 example specimens** of the TEM twin (particles on holey/lacey carbon, core-shell particles, nanotubes,
  needles, prisms, a powder, a Si wedge with dislocations, ion-milled SrTiO3, a glued Si bicrystal, amorphous SiN,
  nanocrystalline carbon, a metallic glass, an HEA film, a Si3N4 ceramic, a steel),
* **20 realisations** of each (seed index 0 is the specimen exactly as in the twin; the others are new random
  specimens of the same type),
* **10 frames** of each, at particle centres where the specimen has particles, else at random points where the
  specimen is 5-150 nm thick;

so 17 × 20 × 10 = **3400 frames, 54 400 patch files**. `--kv 300 200` adds the same at 200 kV, `--extra-patches K`
adds K patches per frame at random positions (overlapping the grid), for generators that work with overlapping
patches.

Each patch is computed on its own, so one process needs at most about 4.5 GB, and the patches are exactly those
that `mlm3.hrtem_desc.patch_input(description, i0, j0, atomic=True)` gives during the hackathon.

## Files

| File | |
|---|---|
| `setup.sh` | one-time: clones EDMORE, makes a Python venv, writes `env.sh` |
| `slurm_array.sh` | SLURM array job: 100 tasks, 1 CPU and 6 GB each |
| `generate_training.py` | the generator (also runs without SLURM) |
| `read_patch.py` | reads one patch file, or reassembles a frame from its 16 patches |
| `mlm3_src/mlm3/` | the challenge code it uses (`hrtem_desc.py`, `hrtem_nxs.py`, `edmore.py`) |
| `make_package.sh` | (in the MLM3 repository) builds this tarball |

## Run

```sh
tar xzf hrtem_desc_hpc.tar.gz && cd hrtem_desc_hpc
bash setup.sh                       # or: bash setup.sh /scratch/$USER/hrtem  (EDMORE and the venv go there)
source env.sh
python generate_training.py --out test --samples Au_on_holey_carbon --seeds 1 --fields 1     # about 20 s
python read_patch.py test/Au_on_holey_carbon/Au_on_holey_carbon_stwin_f000_300kV_p0256_0256.nxs
# edit the partition / account lines in slurm_array.sh, then
OUT=/scratch/$USER/hrtem_data sbatch slurm_array.sh
```

Without SLURM: `python generate_training.py --out data --task-id K --n-tasks M` runs every M-th frame starting at
K, so M processes on one machine share the work. Runs resume: patches already written are skipped, and a file is
only written when complete (`.tmp`, then renamed). A failed frame is logged and the task goes on. `--list` prints
the jobs.

Options: `--seeds 20 --fields 10 --kv 300 --n 1024 --defocus-range 25 --base-seed 2026 --extra-patches 0
--samples ...`.

## Cost

Measured on one CPU core, per patch (mesoscale + multislice) and peak memory of the process:

| specimens | per patch | per frame (16 patches) | peak memory |
|---|---|---|---|
| particles on carbon, films, glasses (e.g. Au on holey carbon) | about 1 s | 15-30 s | 0.5-2.5 GB |
| crystals and polycrystals (e.g. steel, Si3N4 ceramic, Si wedge) | 15-35 s | 4-9 min | up to 4.5 GB |

The 3400 frames take about **150 CPU hours**: with 100 array tasks, a few hours. The output is about **3 MB per
patch** (most of it the complex exit wave), about **150 GB** in all; `--seeds 10` halves both.

## Output

`<out>/<sample>/<frame id>_p<i0>_<j0>.nxs`, with frame id `<sample>_s<seed|twin>_f<field>_<kV>kV` and (i0, j0) the
top-left pixel of the patch in the frame (4 digits). Layout (see `mlm3/hrtem_nxs.py`):

```
/entry1                         NXentry           definition = NXem
  sample                        NXsample          is_simulation, name, atom_types, description (specimen spec JSON)
  measurement/instrument        NXem_instrument   voltage, optics (magnification, defocus, field of view, Cs, Cc, ...)
  measurement/event1/image1     NXimage           image_2d/real: multislice image (target), axes in nm
  measurement/event1/image2     NXimage           image_2d/real: mesoscale image
  mesoscale_input               NXcollection      exit_wave (real, imag), incoherent_intensity, projected_thickness,
                                                  class_map, instance_map, objects (JSON), particles (arrays),
                                                  optics (JSON), height_gradient
  patch                         NXcollection      frame_id, i0, j0, size, centre, pixel, frame (JSON), timing
```

```python
from read_patch import read_patch, read_frame
p = read_patch("data/MgO_cubes_on_lacey/MgO_cubes_on_lacey_stwin_f000_300kV_p0256_0512.nxs")
p["atomic"], p["meso_image"], p["wave"]["psi"], p["maps"]["thickness_nm"], p["objects"]["particles"][0]
target = read_frame("data/MgO_cubes_on_lacey", "MgO_cubes_on_lacey_stwin_f000_300kV")      # 1024 x 1024
```

`index_taskNNNN.jsonl` lists the patches each task wrote, with their times.
