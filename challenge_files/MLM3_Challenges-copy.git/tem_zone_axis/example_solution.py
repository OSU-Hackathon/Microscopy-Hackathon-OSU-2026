"""Skeleton for challenge 3.11: it only images what is in the field at high magnification and saves it.

It shows the calls a solution uses and the files the test expects. It does not search for a particle, find the
eucentric height or tilt to a zone axis: that is the challenge."""
import math
import time
from pathlib import Path

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType


def set_mag(m, nominal):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / nominal)))


def run(m, sample, out_dir):
    set_mag(m, 660_000)                                   # HRTEM: the first magnification with atomic simulation
    m.optics.focusing.tem.defocus = -60e-9                # about Scherzer focus
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
    a, b = (math.degrees(v) for v in (m.specimen.stage.position.a, m.specimen.stage.position.b))
    path = Path(out_dir) / ("%s_hrtem_a%.2f_b%.2f_%d.npy" % (sample, a, b, int(time.time())))
    np.save(path, img.data)
    return {"images": [str(path)]}
