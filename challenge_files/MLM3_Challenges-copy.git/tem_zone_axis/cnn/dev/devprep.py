"""Dev helper: prepare a specimen and zero the user settings prepare() leaves behind (stigmators, beam tilt)."""
import json
from autoscript_tem_microscope_client.structures import Point
from mlm3 import zone_axis as za

def fresh(m, sample, seed):
    za.prepare(m, sample, seed)
    st = m.optics.stigmators
    st.condenser_stigmator = Point(0.0, 0.0)
    m.optics.deflectors.beam_tilt = Point(0.0, 0.0)
    return json.loads(m.service.autoscript.server.configuration.get_value("twin.metrics"))
