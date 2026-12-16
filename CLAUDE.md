# Josh: Microscopy Hackathon 3 workspace

Current work: MLM3 challenge 3.11, autonomous nanoparticle search and zone-axis alignment on the TEM twin.
**Read [docs/zone_axis_plan.md](docs/zone_axis_plan.md) first.** It holds the task, environment, twin usage,
findings, pipeline strategy and log. Update its Log after meaningful progress.

- `MLM3_Challenges/` is the upstream clone. Don't edit it; our code goes in `zone_axis/`.
- The twin code is our clone of EDMORE main in `~/mlm3/EDMORE` (edit there if the twin needs fixing). The app's twin
  (AutoScript `127.0.0.1:7524`, also the `tem-twin` MCP server) runs it, through `~/mlm3/app_twin_source.sh clone`.
  Check with `~/mlm3/app_twin_source.sh status`, and re-run `clone` after an app update (quit the app first).
- Python: `source zone_axis/env.sh` (app twin, 7524) or `source zone_axis/env.sh headless` (7525), then use `$PY` and `--port $TWIN_PORT`.
  System python has no AutoScript. Send bulk run outputs to `~/mlm3/runs` (outside OneDrive).
- Ground truth (`twin.metrics`, `twin.mtruth`, `za.object_at_centre`, ...) is for development checks only, never
  inside a solution's `run()`.
- Scripts that call `za.prepare` or `twin.randomize`/`twin.state` change the shared twin. Say so when running them.
- OneDrive can turn files and git objects in this folder into cloud-only placeholders (reads time out, `git push`
  fails). A local clone for unattended work is `~/mlm3/work` (with its own `MLM3_Challenges` clone): work and push
  from there, then `git pull` here.
- `za.prepare` does not reset gun tilt/shift, beam tilt, image shift, the condenser stigmator, the C2 aperture
  position or the pivot points. `zone_axis/scripts/dev/fresh.py` puts them back (the dev runner does it itself).
- Two twins can run tests in parallel: the app twin (7524) and the headless one (`~/mlm3/start_twin.sh`, 7525).
  `zone_axis/scripts/dev/batch.sh "<samples>" "<seeds>" [tag]` runs dev runs with one summary line each
  (`TWIN=headless` for 7525). Runs on the same seed differ (image noise decides which particle is picked): test
  on several seeds. A full official run prepares specimen i with `seed + i`.
- [docs/accuracy_overview.md](docs/accuracy_overview.md): where accuracy can still be gained, what the twin
  simplifies, and the stretch goal of a modified twin.
