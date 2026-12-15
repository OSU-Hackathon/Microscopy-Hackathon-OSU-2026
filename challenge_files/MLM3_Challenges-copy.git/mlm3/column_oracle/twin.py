"""
One command set for the Titan column challenges (2.4, levels L1-L3): AutoScript, with the TEM twin's free lens
control through its configuration key ``twin.column``. Option A (default) is EDMORE's running TEM twin (AutoScript
on port 7524); option B (backup) is the same column oracle in-process. Both are an object called ``twin`` that
answers the same calls:

    from mlm3.column_oracle.twin import open_titan, ColumnControl
    twin = open_titan("L1", seed=3)                       # option A if the TEM twin answers, else option B
    cfg = twin.service.autoscript.server.configuration
    cfg.get_value('twin.column={"lens": {"intermediate_lens": 0.95}}')
    img = twin.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.01)   # img.data, pixel size in metadata
    col = ColumnControl(twin)                             # the same calls, wrapped: col.set_lens(...), col.acquire(...)
"""
from __future__ import annotations

import base64
import json
import zlib
from types import SimpleNamespace

import numpy as np

from mlm3 import edmore as _edmore


class _Image:
    """What AutoScript's AdornedImage offers here: data, width, height, metadata.binary_result.pixel_size."""

    def __init__(self, data, px_m):
        self.data = np.asarray(data)
        self.height, self.width = self.data.shape[:2]
        self.metadata = SimpleNamespace(binary_result=SimpleNamespace(pixel_size=SimpleNamespace(x=px_m, y=px_m)))


class _Configuration:
    def __init__(self, owner):
        self._o = owner

    def get_value(self, key):
        from tem_twin3 import column_mode
        k = str(key)
        if k.startswith("twin.column"):
            return column_mode.configure(k)
        if k.startswith("twin.instrument"):
            return json.dumps({"name": "column oracle (harness, in-process)"})
        raise RuntimeError("option B (the harness) answers only the twin.column configuration calls, not %r" % k)


class _Acquisition:
    def acquire_camera_image(self, camera=None, size=1024, exposure_time=0.01):
        from tem_twin3 import column_mode
        if not column_mode.active():
            raise RuntimeError('free lens control is off: twin.column={"start": {"level": "L1", "seed": 3}}')
        img, px_m, _, _ = column_mode.camera_image(size, exposure_time)
        return _Image(img, px_m)


class HarnessTem:
    """Option B: the AutoScript calls of the Titan column challenges, on the in-process column oracle."""

    backend = "harness"

    def __init__(self):
        _edmore.setup()
        self.service = SimpleNamespace(autoscript=SimpleNamespace(server=SimpleNamespace(configuration=_Configuration(self))),
                                       system=SimpleNamespace(name="Titan column (harness)"))
        self.acquisition = _Acquisition()

    def connect(self, *a, **k):
        return None

    def disconnect(self):
        return None


def open_titan(level="L1", seed=3, prefer="edmore", host="127.0.0.1", port=7524):
    """``twin``: option A (EDMORE's TEM twin over AutoScript) if it answers, else option B (the harness), with free
    lens control of the hidden column started for this level and seed."""
    twin = None
    if prefer == "edmore":
        _edmore.setup()
        try:
            from autoscript_tem_microscope_client import TemMicroscopeClient
            twin = TemMicroscopeClient()
            twin.connect(host, port)
            print("option A: the TEM twin in EDMORE (AutoScript on port %d)" % port)
        except Exception as ex:                                     # no twin, or no AutoScript client installed
            print("no TEM twin on port %d (%s): option B, the column oracle in-process, with the same calls" % (port, ex))
            twin = None
    if twin is None:
        twin = HarnessTem()
        if prefer != "edmore":
            print("option B: the column oracle in-process (harness)")
    cfg = twin.service.autoscript.server.configuration
    cfg.get_value("twin.column=" + json.dumps({"start": {"level": str(level).upper(), "seed": int(seed)}}))
    return twin


def backend_of(twin):
    """"edmore" (option A) or "harness" (option B)."""
    return "harness" if isinstance(twin, HarnessTem) else "edmore"


class ColumnControl:
    """The column oracle's calls on ``twin``, through ``twin.column`` (both options): the same methods as
    ``ColumnOracle`` (elements, nominal, state, hidden_parameters, set_lens, set_deflector, set_specimen,
    set_ht_offset, reset, truth for practice seeds, acquire)."""

    def __init__(self, twin):
        self.twin = twin
        self.cfg = twin.service.autoscript.server.configuration

    def _cfg(self, req):
        return json.loads(self.cfg.get_value("twin.column=" + json.dumps(req)))

    def call(self, method, **args):
        return self._cfg({"call": method, "args": args})

    def info(self):
        return self.call("info")

    def elements(self):
        return self.call("elements")

    def nominal(self):
        return self.call("nominal")

    @property
    def public_nominal(self):
        """The public design (as ColumnOracle.public_nominal)."""
        return self.nominal()

    def state(self):
        return self.call("state")

    def hidden_parameters(self):
        return self.call("hidden_parameters")

    def set_lens(self, name, excitation):
        return self._cfg({"lens": {name: float(excitation)}})

    def set_deflector(self, name, x, y):
        return self._cfg({"deflector": {name: [float(x), float(y)]}})

    def set_specimen(self, inserted):
        return self._cfg({"specimen": bool(inserted)})

    def set_ht_offset(self, volts):
        return self._cfg({"ht_offset": float(volts)})

    def reset(self):
        return self.call("reset")

    def truth(self):
        return self.call("truth")

    def acquire(self, exposure_s=0.01, binning=8):
        """One camera image: {"image": uint32 array, "pixel_size_m", "binning", "exposure_s", ...}."""
        r = self._cfg({"call": "acquire", "args": {"exposure_s": float(exposure_s), "binning": int(binning)},
                       "inline": True})
        shape = tuple(r.pop("shape"))
        r["image"] = np.frombuffer(zlib.decompress(base64.b64decode(r.pop("image_b64"))), "<u4").reshape(shape)
        r.pop("image_npy", None)
        return r

    def stop(self):
        """Free lens control off: the twin's own optics again (option A)."""
        return json.loads(self.cfg.get_value('twin.column={"stop": true}'))
