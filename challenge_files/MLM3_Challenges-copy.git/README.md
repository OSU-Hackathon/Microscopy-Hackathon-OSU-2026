# MLM3 Challenges: digital-twin microscope challenges

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

These challenges let you control electron microscopes that exist only as software: a Thermo Fisher **Titan 300**
TEM and a ZEISS **GeminiSEM 500**. Each challenge folder has:

- a README describing every function you may call;
- an executed `example.ipynb` that drives the instrument to a chosen state and records an image;
- a scoring function.

## The challenges

| Folder | Instrument | Goal |
|---|---|---|
| [titan_column_L1](titan_column_L1/) | Titan 300 TEM column with hidden as-built geometry | **Level 1:** find the positions, field widths and gains of the diffraction, intermediate and projector lenses and the image deflectors (18 parameters) from camera images |
| [titan_column_L2](titan_column_L2/) | ditto | **Level 2:** adds the objective, C3, mini-condenser and beam deflectors (33 parameters) |
| [titan_column_L3](titan_column_L3/) | ditto | **Level 3:** the whole column, including C1, C2, the C2 aperture, the gun deflector and lens hysteresis (52 parameters); some of these are not identifiable, and saying so is part of the answer |
| [sem_resolution_dose](sem_resolution_dose/) | GeminiSEM 500 | Acquire one image at a target resolution automatically. The tool chooses aperture and condenser (probe current against probe size), focuses and stigmates from images, samples at Nyquist and uses just enough dose |
| [sem_3d_surface](sem_3d_surface/) | GeminiSEM 500 | S2: acquire an image that is **in focus everywhere**, at full resolution (aperture of 20 µm or larger), on a 3-D surface and keep the focus information as a **height map**. S3: reconstruct a **3-D model** (PLY/OBJ/STL) of fully 3-D specimens (spheres, cubes, a fracture surface, pollen-like particles) from **tilt series**, high tensions and the 4-segment backscatter detector |
| [tem_hrtem_surrogate](tem_hrtem_surrogate/) (2.5) | TEM twin, 17 multiscale specimens | **Fast physics-aware TEM sample simulation.** From the description of a field (objects with 3-D orientations; per 256-px patch the mesoscale exit wave, thickness and class maps), generate the twin's atomic-level image at 660 000× (multislice: seconds to minutes) fast, in patches that join without seams. Training patches as NeXus (NXem) files, pre-computed on HPC (`tem_hrtem_surrogate/hpc`). Scored by FRC and power-spectrum gain over the mesoscale image × a seam factor, on all 17 specimens. Second track: from the 530 000× meso-level image |
| [tem_zone_axis](tem_zone_axis/) (3.11) | TEM twin, all 8 particle specimens (demo: MgO cubes ≤ 20 nm) | **Autonomous nanoparticle search and zone-axis alignment** with vendor AutoScript calls only: find a particle, find the eucentric height, take its nano-beam diffraction pattern (two-beam at once, dynamical in the background; `twin.lod=meso` for fast development), tilt to the nearest zone axis in small steps (goniometer backlash), record HRTEM images centred, at the zone axis and in focus, without ever over-exposing the camera (scored) |
| [gui_agent](gui_agent/) (3.12) | TEM twin GUIs (300 and 200 kV) and SEM twin GUI in random vendor-like UI layouts; level 2 with floating panels | **Universal agent for GUI instrument control** from screenshots, mouse and keyboard: parse the screen into a list of controls (scored against the DOM, the page's Document Object Model), gun valve, acquire, find a feature, magnification ×2/3/5, beam diameter, focus loop, store with HT and position, carry out a short API-call sequence in the GUI, on windows larger than the screen at varying positions |
| [skill_factory](skill_factory/) (3.13) | TEM twin | **AI skill factory.** An LLM develops LLM-free skills (autofocus, eucentric height, aperture centring, particle search by size and shape, raster-stitch-count) that are scored on unseen seeds |

## The software behind them

**EDMORE** ([ben-mengz/EDMORE](https://github.com/ben-mengz/EDMORE)) is the Microscopy Hackathon 3 desktop app. It
connects to real microscopes and to their digital twins through the vendors' own remote APIs. The same script
therefore runs on the twin and, later, on the instrument.

- **TEM twin** (Titan 300, EDMORE `vendor/talos-twin`):
  - Speaks Thermo Fisher **AutoScript** on port 7524: optics, stage, vacuum, cameras.
  - Offers a library of specimens (`twin.mexamples`) and a stage you can drive across them.
  - Images are fast at any magnification: about 1-3 s for 1024 px.
  - On request, a **full simulation** traces rays through the column with emtwin, turns them into a wave and
    propagates it through the specimen with abTEM. It takes about 60-80 s per image.
- **SEM twin** (GeminiSEM 500, EDMORE `vendor/sem-twin`):
  - Speaks the ZEISS **SmartSEM Remote API** (`CZ.EMApiCtrl.1`) on port 8300.
  - The holder carries eight stubs: a calibration grid, tin balls, Au on carbon and silk paper, and four fully 3-D
    specimens (spheres, cubes, a fracture surface, pollen-like particles); the stage tilts about the stub surface.
  - It has InLens, SE2, ESB/AsB, STEM and 4-segment aBSD detectors, autofocus and autostigmation.
  - Its calibration comes from a physical GeminiSEM 500 (3 Dec 2026): field width, probe currents, scan timing,
    stage and detector gain.
- **emtwin** is the Koch group's Runge-Kutta ray tracer for electron-optical columns, now part of EDMORE
  (`vendor/emtwin`, Apache-2.0). It computes the images of the Titan challenges, the probe of the SEM twin and the
  TEM full simulation.
- **Multiscale specimens** (TEM twin): 17 complete 3 mm specimens, from particles on holey carbon to a Si wedge with
  dislocations and a steel with P segregation. They are imaged at any magnification, with atoms (multislice) once
  the pixel is small enough. Both twin pages offer selectable UI layouts (TEM: `jeol`, `hitachi`, `zeiss`,
  `tfs`; SEM: `zeiss`, `tescan`: vendor-like looks; `random`: their panels mixed; `float=1`: floating control
  panels; pull-down in the page, `?skin=` or `--skin`). The TEM twin also has goniometer backlash and free lens
  control (`twin.column`).

What the challenges use from each:

- **Titan challenges:** a **column oracle** (`mlm3/column_oracle`). It hides the true lens and deflector geometry,
  accepts free lens and deflector commands, and returns only camera images. These come from emtwin ray tracing
  through the hidden column, about 1 s per new setting. It is EDMORE's TEM twin free lens control
  (`tem_twin3.column_oracle`, also over AutoScript as `twin.column`); see [EDMORE_patch](EDMORE_patch/).
- **SEM challenges:** a **GeminiSEM harness** (`mlm3/sem`) built on the SEM twin's own emtwin column
  (`sem_twin.emtwin_column`):
  - The column: condenser, aperture strip, electrostatic booster retarding in the gap below the pole piece, and the
    combined magnetic/electrostatic objective.
  - It is scaled to the real instrument: the measured angle at 20 kV and WD 5 mm, the 0.6 nm data-sheet resolution
    at 15 kV, and the `AP_IPROBE` current scale. Best probes: 0.57 nm at 15 kV, 0.8 nm at 5 kV and 1.4 nm at 1 kV.
  - On top of the column: wave-optical probes with chromatic and source broadening; procedural specimens with real
    3-D height; SmartSEM scan rates, stores and dose; hidden focus offset, astigmatism, drift and aBSD segment gains.
  - Instrument time is counted as on the real microscope.

**Option A and option B.** Every challenge that can run on EDMORE's twins does so by default (**option A**: start
the twin first, in the EDMORE app or from its folder). The challenge harness is the backup (**option B**: in-process,
no server). Both are driven with **the same commands**, the vendor API, through an object called `twin` in every
notebook, so code moves between them, and later to the real instrument, unchanged:

| Challenges | `twin` | Commands on both options | Without a running twin |
|---|---|---|---|
| SEM (`sem_resolution_dose`, `sem_3d_surface`) | `open_session(task, seed).twin` | ZEISS SmartSEM Remote API (`Get`, `Set`, `Execute`, `MoveStage`, `Grab`) | the GeminiSEM harness answers the same calls |
| Titan column L1-L3 | `open_titan(level, seed)` | AutoScript: free lens control by `twin.column`, `acquire_camera_image` | the column oracle in-process |
| HRTEM surrogate (2.5) | `hrtem.source()` | `twin.make_pair(sample, x, y, dose, seed)` (option A through AutoScript) | the multiscale engine in-process |

Both options are scored (`score_s1(s)`, `score_s2(s, ...)`, `score_s3(s, ...)`, `mlm3.column_oracle.score`,
`python -m mlm3.hrtem ... --backend edmore|harness`). Operator-only features (the TEM twin's high magnification and full
simulation, the SEM twin's auto functions and live page) need option A. Zone-axis alignment (3.11), the GUI agent
(3.12) and the skill factory (3.13) run on the twins only.

## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE ../EDMORE      # or keep EDMORE next to this repository
export EDMORE=$PWD/../EDMORE
pip install -r requirements.txt
pip install ../EDMORE/vendor/talos-twin/wheels/*.whl         # AutoScript client for the TEM twin
playwright install chromium                                  # headless twin pages, the GUI bench (3.12)
python -m pytest tests -q                                    # about 50 s
```

The harnesses import EDMORE's code (`mlm3/edmore.py` finds it):

- emtwin (`vendor/emtwin`);
- the TEM twin with the hidden column and the multiscale specimens (`vendor/talos-twin/tem_twin3`);
- the SEM twin with the emtwin column (`vendor/sem-twin/sem_twin`).

All of this is on EDMORE's main branch (the hackathon release v0.4.1), except the fully 3-D SEM specimens of task S3
(`sem_3d_surface`), which come with [EDMORE PR #8](https://github.com/ben-mengz/EDMORE/pull/8) (branch
`sem-3d-specimens`) until it is merged. For the twins themselves:

- Start EDMORE and open the twins: the TEM twin listens on port 7524, the SEM twin on 8300.
- Without the app: run `python -m tem_twin3 --headless` in `vendor/talos-twin`, or `python -m sem_twin` in
  `vendor/sem-twin`. With 8 GB of memory set `TEM_TWIN_WAVE_CACHE=1`.

## Layout

```
mlm3/edmore.py        finds EDMORE and puts its emtwin, TEM twin and SEM twin on the path
mlm3/column_oracle/   hidden Titan column (EDMORE tem_twin3.column_oracle, re-exported)
mlm3/sem/             GeminiSEM harness on EDMORE's emtwin column: specimens, microscope, scoring
mlm3/hrtem_desc.py    challenge 2.5 (main task): descriptions, patch inputs, patch-wise multislice, score and test routine
mlm3/hrtem_nxs.py     challenge 2.5: training patches as NeXus (NXem) files
mlm3/hrtem.py         challenge 2.5 (second track): data generator and test routine
mlm3/zone_axis.py     challenge 3.11: preparation, ground truth and test routine
mlm3/gui_agent.py     challenge 3.12: virtual screen, GUI bench, checks and test routine
mlm3/skills.py        challenge 3.13: skill tasks, checks and test routine
titan_column_L*/      Titan challenges: README, example notebook
sem_*/                GeminiSEM challenges: README, example notebook
tem_hrtem_surrogate/, tem_zone_axis/, gui_agent/, skill_factory/   challenges 2.5, 3.11, 3.12, 3.13
EDMORE_patch/         the challenge 2.4 kit as a patch for EDMORE (also ben-mengz/EDMORE#2)
tools/                generators of the READMEs and notebooks
tests/                pytest
```

## Licence

This repository is under the Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), the same licence as
EDMORE, including its copy of emtwin (see EDMORE's `NOTICE`).
