"""Score the solution with the challenge's own test (mlm3.zone_axis) on the local EDMORE twin.

    python run_test.py                                   # demo specimen (MgO_small_cubes), seed 2026
    python run_test.py --samples Au_on_holey_carbon      # other specimens
    python run_test.py --all                             # every particle specimen (the official total)

The twin must be running first (see README.md). Results: runs/<sample>/ (HRTEM images) and runs/result.json.
"""
import argparse
import sys

import twin_env

twin_env.setup()
from mlm3 import zone_axis as za  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--samples", nargs="*", default=[za.DEMO_SAMPLE])
ap.add_argument("--all", action="store_true", help="all specimens (za.SAMPLES)")
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
args = [str(twin_env.HERE / "zone_axis_solution.py"), "--seed", str(a.seed), "--port", str(twin_env.PORT),
        "--out", str(twin_env.HERE / "runs")]
if not a.all:
    args += ["--samples"] + a.samples
sys.exit(za.main(args))
