"""Dev: put the controls that za.prepare leaves alone back to their start values, like a freshly started twin
(gun tilt and shift, beam tilt, image shift, condenser stigmator, C2 aperture position, pivot points).
    source zone_axis/env.sh && $PY zone_axis/scripts/dev/fresh.py"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE.parent / "MLM3_Challenges"))
from autoscript_tem_microscope_client.structures import Point, Variant  # noqa: E402
from mlm3 import zone_axis as za  # noqa: E402

m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
for k in ("beam_tilt", "beam_shift", "gun_tilt", "gun_shift", "image_shift"):
    setattr(m.optics.deflectors, k, Point(0, 0))
m.optics.stigmators.condenser_stigmator = Point(0, 0)
m.optics.aperture_mechanisms.C2.position = Point(0, 0)
for prm in m.optics.alignments.get_available_parameters():
    if "pivot" in prm.element.lower():
        m.optics.alignments.write_parameter(prm, Variant(value_double=0.0))
print("controls reset")
