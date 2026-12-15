"""Baseline for challenge 2.5: the input image's central field, upsampled to the target grid (cubic).

It scores 0 by construction: the score measures the improvement over exactly this. Replace enhance() with your
model. Optional: SUPPORTED_SAMPLES = [...] declares the specimens the model covers; the others score 0."""
from mlm3 import hrtem


def enhance(image, meta):
    """image: 1024 x 1024 input at 530 kx (relative intensity with shot noise); meta: see hrtem.make_pair.
    Returns the predicted noise-free image at 660 kx, 1024 x 1024, centred on the same specimen point."""
    return hrtem.baseline(image, meta)
