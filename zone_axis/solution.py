"""Challenge 3.11 solution: run(microscope, sample, out_dir) for `python -m mlm3.zone_axis`.

Pipeline (zalib/pipeline.py), vendor AutoScript calls only, no twin ground truth:
  1  column alignment by screen current: C2 aperture 70 um, gun tilt, C2 aperture centring, gun shift, condenser
     stigmator; after the height: beam refresh and pivot points
  2  eucentric height from the walk under tilt
  3  particle search and centring
  4  fine height on the particle
  5  nano-beam diffraction: rotation centre from the pattern
  6  zone-axis tilt from joint Laue fits over stage tilts
  7  the aligned crystal to the frame centre (image shift), HRTEM at Scherzer defocus"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the harness loads this file by path: make zalib importable

from zalib.pipeline import run_pipeline  # noqa: E402


def run(microscope, sample: str, out_dir: str) -> dict:
    return run_pipeline(microscope, sample, out_dir, log=print)
