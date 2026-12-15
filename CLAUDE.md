# Josh: Microscopy Hackathon 3 workspace

Current work: MLM3 challenge 3.11, autonomous nanoparticle search and zone-axis alignment on the TEM twin.
**Read [docs/zone_axis_plan.md](docs/zone_axis_plan.md) first.** It holds the task, environment, twin usage,
findings, pipeline strategy and log. Update its Log after meaningful progress.

- `MLM3_Challenges/` is the upstream clone. Don't edit it; our code goes in `zone_axis/`.
- Develop on our **own twin** (EDMORE main in `~/mlm3/EDMORE`, AutoScript `127.0.0.1:7525`, started with
  `~/mlm3/start_twin.sh`; a copy is in `zone_axis/start_twin.sh`). The app's twin (`127.0.0.1:7524`, also the
  `tem-twin` MCP server) is an older build: leave it alone unless asked.
- Python: `source zone_axis/env.sh` (own twin) or `source zone_axis/env.sh app`, then use `$PY` and `--port $TWIN_PORT`.
  System python has no AutoScript. Send bulk run outputs to `~/mlm3/runs` (outside OneDrive).
- Ground truth (`twin.metrics`, `twin.mtruth`, `za.object_at_centre`, ...) is for development checks only, never
  inside a solution's `run()`.
- Scripts that call `za.prepare` or `twin.randomize`/`twin.state` change the shared twin. Say so when running them.
