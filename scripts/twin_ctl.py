"""Operate the local TEM twin copy (AutoScript on 127.0.0.1:7534) from the command line.

    python twin_ctl.py status
    python twin_ctl.py prepare                 # holder in, wait for vacuum, open valves, beam on
    python twin_ctl.py image [exposure] [size] # acquire a camera image -> captures/image_*.png
    python twin_ctl.py fft [exposure]          # image + power spectrum -> captures/fft_*.png
    python twin_ctl.py set <attr> <value>      # optics: defocus_nm, spot, intensity, mag_index, stage_x_um, stage_y_um, alpha_deg
    python twin_ctl.py twin <key>              # raw twin.<key> configuration query, e.g. "vacuum"
"""
import contextlib
import io
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HOST, PORT = "127.0.0.1", 7534
OUT = Path(__file__).resolve().parent.parent / "captures"


def connect():
    from autoscript_tem_microscope_client import TemMicroscopeClient
    m = TemMicroscopeClient()
    with contextlib.redirect_stdout(io.StringIO()):
        m.connect(HOST, PORT)
    return m


def twin(m, key):
    return m.service.autoscript.server.configuration.get_value("twin." + key)


def status(m):
    o, p = m.optics, m.specimen.stage.position
    return {
        "high tension (kV)": float(m.source.acceleration_voltage.value) / 1e3,
        "vacuum": str(m.vacuum.state),
        "column valves": str(m.vacuum.column_valves.state),
        "beam blanked": bool(o.is_beam_blanked),
        "projector mode": str(o.projector_mode),
        "magnification": o.magnification.value.label,
        "spot size": int(o.spot_size_index),
        "intensity (C2)": round(float(o.intensity), 4),
        "defocus (nm)": round(float(o.defocus) * 1e9, 1),
        "stage x, y, z (um)": [round(p.x * 1e6, 3), round(p.y * 1e6, 3), round(p.z * 1e6, 3)],
        "stage alpha (deg)": round(math.degrees(p.a or 0), 2),
    }


def prepare(m, timeout_s=180):
    twin(m, "holder=in")
    t0 = time.time()
    while str(m.vacuum.state) != "Ready":
        if time.time() - t0 > timeout_s:
            raise SystemExit("vacuum not Ready after %d s" % timeout_s)
        time.sleep(1)
    m.vacuum.column_valves.open()
    m.optics.unblank()
    try:
        m.detectors.screen.retract()
    except Exception:
        pass
    return status(m)


def acquire(m, exposure=0.5, size=1024):
    from autoscript_tem_microscope_client.enumerations import CameraType
    cams = [c for c in m.detectors.camera_detectors]
    cam = next((c for c in cams if "BM-Ceta" in str(c) or "Ceta" in str(c)), cams[0] if cams else CameraType.BM_CETA)
    img = m.acquisition.acquire_camera_image(cam, size, exposure)
    a = np.asarray(img.data, dtype=float)
    px = None
    try:
        px = float(img.metadata.binary_result.pixel_size.x)
    except Exception:
        pass
    return a, px


def save_png(arrays, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(arrays), figsize=(6 * len(arrays), 6))
    axes = np.atleast_1d(axes)
    for ax, (title, a, log) in zip(axes, arrays):
        d = np.log1p(a) if log else a
        lo, hi = np.percentile(d, [0.5, 99.5])
        ax.imshow(d, cmap="inferno" if log else "gray", vmin=lo, vmax=hi)
        ax.set_title(title)
        ax.axis("off")
    path = OUT / f"{name}_{datetime.now():%H%M%S}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return str(path)


def power_spectrum(a):
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    return np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * w))) ** 2


def set_value(m, attr, value):
    o, v = m.optics, float(value)
    if attr == "defocus_nm":
        o.defocus = v * 1e-9
    elif attr == "spot":
        o.spot_size_index = int(v)
    elif attr == "intensity":
        o.intensity = v
    elif attr == "mag_index":
        mags = list(o.available_magnifications)
        o.magnification = mags[int(v)]
    elif attr in ("stage_x_um", "stage_y_um", "alpha_deg"):
        from autoscript_tem_microscope_client.structures import StagePosition
        pos = {"stage_x_um": StagePosition(x=v * 1e-6), "stage_y_um": StagePosition(y=v * 1e-6),
               "alpha_deg": StagePosition(a=math.radians(v))}[attr]
        m.specimen.stage.absolute_move(pos)
    else:
        raise SystemExit("unknown attribute " + attr)
    return status(m)


def main():
    args = sys.argv[1:] or ["status"]
    cmd, rest = args[0], args[1:]
    m = connect()
    if cmd == "status":
        out = status(m)
    elif cmd == "prepare":
        out = prepare(m)
    elif cmd == "image":
        exp = float(rest[0]) if rest else 0.5
        size = int(rest[1]) if len(rest) > 1 else 1024
        a, px = acquire(m, exp, size)
        out = {"file": save_png([(f"image {exp:g} s", a, False)], "image"), "mean counts": round(float(a.mean()), 2),
               "max counts": float(a.max()), "pixel size (nm)": px and round(px * 1e9, 5),
               "magnification": m.optics.magnification.value.label}
    elif cmd == "fft":
        exp = float(rest[0]) if rest else 1.0
        a, px = acquire(m, exp, 1024)
        out = {"file": save_png([("image", a, False), ("power spectrum (log)", power_spectrum(a), True)], "fft"),
               "defocus (nm)": round(float(m.optics.defocus) * 1e9, 1)}
    elif cmd == "set":
        out = set_value(m, rest[0], rest[1])
    elif cmd == "twin":
        out = twin(m, rest[0])
    else:
        raise SystemExit(__doc__)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
