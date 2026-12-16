# galileo: challenge 3.11, autonomous nanoparticle search and zone-axis alignment

A solution for MLM3 challenge 3.11 ([`tem_zone_axis`](../MLM3_Challenges-main/MLM3_Challenges-main/tem_zone_axis/README.md)).
It runs on EDMORE's TEM twin and is scored with the challenge's own test (`mlm3.zone_axis`).

> **Status: work in progress.** On the demo specimen (`MgO_small_cubes`), particle search, eucentric height and focus
> work: the height went from −2.38 µm to −21 nm and the final focus was 14 nm from Scherzer. The zone-axis step does
> not work yet. Nano-beam diffraction is being fixed: the condenser astigmatism has to be corrected before the beam
> is small enough to diffract from one particle. The latest full test scored 0, mainly because no zone axis was reached.

## Files

| File | What it is |
|---|---|
| [`zone_axis_solution.py`](zone_axis_solution.py) | The solution: `run(microscope, sample, out_dir) -> {"images": [...], ...}` |
| [`run_test.py`](run_test.py) | Runs the challenge's test on the local twin and writes `runs/result.json` |
| [`twin_env.py`](twin_env.py) | Points the test harness at `../EDMORE` and holds the twin's host and port |
| [`NEXT_STEPS.md`](NEXT_STEPS.md) | Current status, findings about the twin's diffraction model, and the plan for the next session |
| [`dev/`](dev/) | Work in progress: zone-axis tilt estimator from nano-beam patterns (`zfit.py`) and its tests |

Nothing outside this folder was changed. The test harness and challenge text come from
`../MLM3_Challenges-main/MLM3_Challenges-main`, and the twin comes from `../EDMORE`.

## How the solution works

It uses only AutoScript calls and the images they return, plus EDMORE's `AutoAligner` for the condenser, which the
challenge allows. It never reads the twin's ground truth.

1. **Condenser.** Corrects the condenser astigmatism (AutoAligner `c2stig`) and calibrates the crossover intensity.
   It then centres the focused spot (spot size 9) on the optical axis with beam shift at 11k, 46k and 120k×, using
   the Flucam.
2. **Search (46k×).** Finds compact, isolated particles with a scale-space blob detector. If none are found, it uses
   specimen texture and searches in a spiral. Particles are centred with a stage move calibrated per magnification
   from two test moves. The final approach is always in +x/+y to keep the backlash constant.
3. **Eucentric height.** The image walks by z·sin Δα when alpha changes. The walk is measured by cross-correlation
   and Z is found by secant iteration: coarse at 46k× with 1°, fine at 120k× with 2°. Because a height error is a
   defocus error, this also focuses the specimen. The vendor beam-tilt autofocus refuses on these specimens
   ("no specimen contrast"), so it is not used.
4. **Zone axis.** Takes a nano-beam diffraction pattern of the centred particle. Before the BM-Ceta sees the
   pattern, the dose rate is estimated from the screen current and the central-disc size on the Flucam. The
   intensity-weighted centroid of the Bragg spots points to the Laue-circle centre. Alpha and beta are stepped by
   Newton's method with a measured response matrix, at most 1° per step, and the particle is re-centred in between.
5. **HRTEM (660k×).** Centres the particle, sets defocus to −60 nm (Scherzer at 300 kV), saves the images (`.npy` and
   `.png`), and ends in TEM imaging with the screen up.

## Setup on a new computer

The project folder syncs through OneDrive. These parts don't, and must be set up on each computer.

1. **Keep the files local.** If OneDrive "Files On-Demand" is on, right-click `Microscopy_3_Hackathon`, then choose
   **Always keep on this device**.
2. **Python 3.12 with the twin's packages.** Pick one:
   - **Easiest:** install the Microscopy Hackathon 3 desktop app and start it once. It builds a Python environment
     at `%APPDATA%\Microscopy Hackathon 3\runtime\<id>\venv\Scripts\python.exe` that already has everything.
   - **Standalone:** create a Python 3.12 virtual environment, then from the project folder run:
     ```powershell
     pip install -r MLM3_Challenges-main\MLM3_Challenges-main\requirements.txt
     pip install (Get-ChildItem EDMORE\vendor\talos-twin\wheels\*.whl).FullName
     ```
3. **EDMORE.** It should already be in `..\EDMORE` through OneDrive. If it's missing, clone it there:
   `git clone --depth 1 https://github.com/ben-mengz/EDMORE.git EDMORE`
4. **Memory.** 16 GB is recommended: an atomic-level 660k× frame takes 2–6 GB in the twin.

Below, `$py` is the Python from step 2.

## Run it

**1. Start the twin** in its own terminal and leave it running until it prints `Twin ready`:

```powershell
$P = "$env:USERPROFILE\OneDrive\Documents\DOCUMENTS\Microscopy_3_Hackathon"
$env:PYTHONPATH = "$P\EDMORE\vendor\talos-twin;$P\EDMORE\vendor\emtwin"
$env:TEM_TWIN_LEAN = "1"
cd "$P\EDMORE\vendor\talos-twin"
& $py -m tem_twin3 --engine python --no-browser --port 7534 --link-port 8787 --workbench-port 8790 --page-port 8771
```

The live page is at <http://127.0.0.1:8790/twin?link=8787>. It shows the beam, magnification and mode, but not the
particles: for these specimens the particles exist only in the frames the AutoScript client acquires. Ports
7534/8787/8790/8771 keep this twin clear of the desktop app's own twin on 7524.

**2. Run the test** in a second terminal:

```powershell
cd "$P\galileo"
& $py run_test.py                                   # demo specimen MgO_small_cubes, seed 2026
& $py run_test.py --samples Au_on_holey_carbon      # other specimens
& $py run_test.py --all                             # all 8 particle specimens (the official total; slow)
```

HRTEM images go to `galileo\runs\<sample>\`, and the scores go to `galileo\runs\result.json`.

## Notes

- **One computer at a time.** Don't run the twin or the test on two computers at once. Both write into the same
  synced folders.
- **Don't push these folders.** Only `galileo/` belongs in the team repository. `EDMORE/vendor/talos-twin/wheels`
  holds Thermo Fisher's licensed AutoScript client ("remove this folder before sharing … outside the group"), and
  `TEM_Twin/` contains the same wheels.
- **`TEM_Twin/` is not used.** It is an older twin copied from the desktop app, and it lacks `twin.camlog`,
  `twin.lod` and `twin.diffraction`, which the test needs.
- **Wall-time penalty.** The score is divided by (1 + wall time / 30 min). The condenser step currently takes
  several minutes and is the next thing to speed up.
- **Status (2026-12-15).** Official run #5 found the particle (camera 1.0, focus 0.6, 253 s) but scored 0 because
  it stopped 70 mrad from the zone axis. The fix in progress is in [`NEXT_STEPS.md`](NEXT_STEPS.md).
