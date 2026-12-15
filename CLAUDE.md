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
