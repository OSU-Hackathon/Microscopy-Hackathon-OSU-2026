"""Baseline for the main task of challenge 2.5: return the twin's mesoscale image from the description (score 0).

A solution defines generate(description) -> (n x n) image, relative intensity (vacuum = 1), rows towards -y, for
the frame in description["frame"]. It may use everything in the description (objects with their orientations, maps,
optics, the specimen specification, the mesoscale image) and its own trained models; it must not call the twin's
multislice. It may work on patches, as long as they join without seams.

    python -m mlm3.hrtem_desc tem_hrtem_surrogate/baseline_desc_solution.py --samples Au_on_holey_carbon
"""
import numpy as np


def generate(description):
    return np.asarray(description["meso_image"], np.float32)
