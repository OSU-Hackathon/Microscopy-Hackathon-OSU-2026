# Challenge 3.13: AI skill factory for autonomous microscopy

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
