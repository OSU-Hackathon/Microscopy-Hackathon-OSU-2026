"""Challenge 3.11 solution (work in progress): run(microscope, sample, out_dir) for `python -m mlm3.zone_axis`.

Stages so far: safe start, eucentric height (walk + beam-tilt autofocus with stage Z), particle search and centring,
HRTEM at Scherzer. Orientation and zone-axis tilt are still missing. Vendor AutoScript calls only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the harness loads this file by path: make zalib importable

from zalib.pipeline import run_pipeline  # noqa: E402


def run(microscope, sample: str, out_dir: str) -> dict:
    return run_pipeline(microscope, sample, out_dir, log=print)
