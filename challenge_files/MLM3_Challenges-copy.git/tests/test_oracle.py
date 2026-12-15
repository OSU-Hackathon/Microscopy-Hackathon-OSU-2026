"""Tests of the column oracle (EDMORE's tem_twin3.column_oracle; need EDMORE: $EDMORE or next to this repository).

    python -m pytest tests -q
"""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from mlm3 import _emtwin
    _emtwin.load()
except ImportError:                                   # pragma: no cover
    pytest.skip("EDMORE (with emtwin) not available", allow_module_level=True)

from mlm3.column_oracle import ColumnOracle  # noqa: E402
from mlm3.column_oracle.score import score  # noqa: E402


@pytest.fixture(scope="module")
def oracle():
    return ColumnOracle("L1", seed=3)


def test_hidden_column_is_reproducible_and_differs_by_seed():
    a, b, c = ColumnOracle("L1", 3), ColumnOracle("L1", 3), ColumnOracle("L1", 4)
    assert a.truth() == b.truth()
    assert a.truth() != c.truth()
    with pytest.raises(PermissionError):
        ColumnOracle("L1", 5000).truth()


def test_maps_are_accurate(oracle):
    m = oracle._maps()
    assert m["A"].residual < 1e-9 and m["B"].residual < 2e-6        # < 0.15 camera pixel


def test_image_responds_to_commands(oracle):
    oracle.reset()
    oracle.set_lens("c3_lens", 0.5)
    im0 = oracle.acquire(binning=4)["image"].astype(float)
    oracle.set_deflector("image_deflector_lower", 1.0, 0.0)
    im1 = oracle.acquire(binning=4)["image"].astype(float)
    y, x = np.indices(im0.shape)
    shift = (im1 * x).sum() / im1.sum() - (im0 * x).sum() / im0.sum()
    assert abs(shift) > 2                                               # pixels
    oracle.reset()


def test_hysteresis_depends_on_direction():
    o = ColumnOracle("L3", seed=3)
    o.set_lens("intermediate_lens", 1.05); o.set_lens("intermediate_lens", 1.0)
    f_down = o.B_nominal["intermediate_lens"] * o.lens["intermediate_lens"]
    o._apply_commands(); down = o.scope.element("intermediate_lens").params["peak_field"]
    o.set_lens("intermediate_lens", 0.95); o.set_lens("intermediate_lens", 1.0)
    o._apply_commands(); up = o.scope.element("intermediate_lens").params["peak_field"]
    assert up > down and f_down > 0


def test_score_nominal_vs_truth(oracle):
    t = oracle.truth()
    perfect = {"estimates": {n: {k: [v, 1e-6] for k, v in d.items()} for n, d in t.items()}}
    nominal = {"estimates": {n: {k: [oracle.public_nominal[n].get(k, 0.0) if k != "gain" else 1.0, 1.0]
                                 for k in d} for n, d in t.items()}}
    assert score(perfect, t, oracle.public_nominal)["total"] > 0.99
    assert score(nominal, t, oracle.public_nominal)["total"] < 0.6


def test_server_round_trip():
    from http.server import ThreadingHTTPServer
    from mlm3.column_oracle.server import Service, make_handler
    from mlm3.column_oracle.client import ColumnClient
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Service("L1", 3, budget=1)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        col = ColumnClient(port=srv.server_address[1])
        assert col.info()["level"] == "L1"
        col.set_lens("c3_lens", 0.5)
        shot = col.acquire(binning=16)                                  # costs 1/4 of a full acquisition
        assert shot["image"].shape == (256, 256) and shot["image"].sum() > 0 and shot["cost"] == 0.25
        col.acquire(binning=4)                                          # 1/2: 0.75 used
        with pytest.raises(RuntimeError):
            col.acquire(binning=1)                                      # a full one does not fit into 1
        col.acquire(binning=16)
        with pytest.raises(RuntimeError):
            col.acquire(binning=16)                                     # budget of 1 used up
        assert "z_mm" in json.dumps(col.truth())
    finally:
        srv.shutdown()


def test_free_lens_control_option_b_speaks_autoscript():
    """Option B answers the same AutoScript calls as the TEM twin (option A): twin.column and the camera."""
    from autoscript_tem_microscope_client.enumerations import CameraType
    from mlm3.column_oracle.twin import open_titan, ColumnControl, backend_of
    twin = open_titan("L1", seed=3, prefer="harness")
    assert backend_of(twin) == "harness"
    col = ColumnControl(twin)
    assert "intermediate_lens" in col.hidden_parameters()
    col.set_lens("c3_lens", 0.5)
    s = col.acquire(binning=16)
    img = twin.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.01)
    assert s["image"].shape == img.data.shape == (256, 256)
    assert abs(img.metadata.binary_result.pixel_size.x - s["pixel_size_m"]) < 1e-12
    col.stop()
