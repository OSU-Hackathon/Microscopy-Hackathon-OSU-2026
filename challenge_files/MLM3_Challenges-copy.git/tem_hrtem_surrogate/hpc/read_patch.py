"""Read training patches of challenge 2.5 (NXem .nxs files), and reassemble the 4 x 4 patches of a frame.

    python read_patch.py data/MgO_cubes_on_lacey/MgO_cubes_on_lacey_stwin_f000_300kV_p0256_0512.nxs
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for c in (HERE.parent.parent, HERE / "mlm3_src"):                 # MLM3 repository root, or the packed copy
    if (c / "mlm3" / "hrtem_nxs.py").is_file():
        sys.path.insert(0, str(c))
        break

import numpy as np  # noqa: E402
from mlm3.hrtem_nxs import read_patch  # noqa: E402,F401


def read_frame(folder, frame_id, n=1024, patch=256, key="atomic"):
    """The n x n image `key` (atomic, meso_image, or a map: cls, instance, thickness_nm) of a frame from its grid
    patches."""
    out = None
    for i0 in range(0, n, patch):
        for j0 in range(0, n, patch):
            p = read_patch(Path(folder) / ("%s_p%04d_%04d.nxs" % (frame_id, i0, j0)))
            a = p[key] if key in p else p["maps"][key]
            if out is None:
                out = np.zeros((n, n), a.dtype)
            out[i0:i0 + patch, j0:j0 + patch] = a
    return out


if __name__ == "__main__":
    p = read_patch(sys.argv[1])
    print(p["sample"], p["patch"], "frame", p["frame"])
    print("atomic", p["atomic"].shape, "meso", p["meso_image"].shape, "wave", p["wave"]["psi"].shape,
          "%.4f nm/px" % p["wave"]["window_px_nm"], "incoherent", p["wave"]["incoherent"] is not None)
    print("objects:", {k: len(v) for k, v in p["objects"].items() if isinstance(v, list)}, "timing", p["timing"])
