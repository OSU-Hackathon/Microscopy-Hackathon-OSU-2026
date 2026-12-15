# Josh: Microscopy Hackathon 3 workspace

Current work: MLM3 challenge 3.11, autonomous nanoparticle search and zone-axis alignment on the TEM twin.
**Read [docs/zone_axis_plan.md](docs/zone_axis_plan.md) first.** It holds the task, environment, twin usage,
findings, pipeline strategy and log. Update its Log after meaningful progress.

- `MLM3_Challenges/` is the upstream clone. Don't edit it; our code goes in `zone_axis/`.
- Run Python through the hackathon app's environment: `source zone_axis/env.sh`, then use `$PY`. System python
  has no AutoScript.
- The TEM twin is at AutoScript `127.0.0.1:7524` and also at the `tem-twin` MCP server (`127.0.0.1:8000/mcp`).
- Ground truth (`twin.metrics`, `twin.mtruth`, `za.object_at_centre`, ...) is for development checks only, never
  inside a solution's `run()`.
- Scripts that call `za.prepare` or `twin.randomize`/`twin.state` change the shared twin. Say so when running them.
