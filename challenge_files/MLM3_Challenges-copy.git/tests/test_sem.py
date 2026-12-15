"""Tests of the GeminiSEM harness (need EDMORE: $EDMORE or next to this repository).

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from mlm3 import _emtwin
    _emtwin.load()
except ImportError:                                   # pragma: no cover
    pytest.skip("emtwin not available", allow_module_level=True)

from mlm3.sem import GeminiColumn, GeminiSEM, probe_diameters  # noqa: E402
from mlm3.sem.score import score_s1  # noqa: E402


def test_calibration_reference_point():
    """20 kV, 20 um aperture, WD 5 mm: alpha and probe current as measured on the GeminiSEM 500."""
    col = GeminiColumn()
    p = col.probe(20.0, col.col.cond_ref, 0, False, 5.0)              # the reference condenser of the calibration
    assert abs(p["alpha"] - 7.456e-3) / 7.456e-3 < 0.05
    assert abs(p["current_A"] - 10.57e-9) / 10.57e-9 < 0.05


def test_condenser_branch_current_and_best_probe():
    """On the operating branch the current falls with the condenser; the best probe at 15 kV is about 0.6 nm."""
    col = GeminiColumn()
    c1, c2 = col.branch(15.0)
    ps = [col.probe(15.0, c, 0, False, 5.0) for c in np.geomspace(c1, c2, 6)]
    I = [p["current_A"] for p in ps]
    assert all(b < a for a, b in zip(I, I[1:]))
    usable = [p for p in ps if p["alpha"] < 0.0299 and p["current_A"] < 2e-8]     # not clipped by the bore
    assert 0.5e-9 < min(probe_diameters(p)["d50_m"] for p in usable) < 0.7e-9


def test_acquire_and_score_s1():
    sem = GeminiSEM(task="S1", seed=3)
    sem.set_eht(15.0); sem.set_aperture(1); sem.set_condenser(14.0)
    sem.set_scan(store=1, mag=50_000, scan_rate=5)
    shot = sem.acquire()
    assert shot["image"].ndim == 2 and shot["dose_e_per_nm2"] > 0 and sem.clock_s > 0


def test_smartsem_on_the_harness_and_score_s1():
    """Option B speaks the SmartSEM Remote API: the same calls as on the twin (option A) and the GeminiSEM."""
    from mlm3.sem import Session, grab
    s = Session("S1-a", seed=3, backend="harness")
    twin = s.twin
    assert twin.Get("AP_MANUALKV", 0) == (0, 15000.0)
    assert twin.Set("DP_IMAGE_STORE", "512 * 384") == 0 and twin.Get("DP_IMAGE_STORE", 0)[1] == "512 * 384"
    assert twin.Set("AP_MAG", 100000.0) == 0 and twin.Execute("CMD_SCANRATE3") == 0
    assert twin.Get("DP_STAGE_IS", 0)[1] == "Idle" and twin.Set("NO_SUCH_PARAMETER", 1) != 0
    _, x, y, z, t, r, m = twin.GetStagePosition()
    assert abs(x - 0.085) < 1e-9 and abs(y - 0.065) < 1e-9                   # the gold-on-carbon stub of the twin
    img = grab(twin)
    assert img.dtype == np.uint8 and img.shape == (384, 512)
    r = score_s1(s)
    assert set(r) >= {"passed", "score", "resolution_nm", "cnr"} and r["backend"] == "harness"


def test_absd_has_four_segments():
    sem = GeminiSEM(task="S2", seed=3)
    sem.set_eht(15.0); sem.set_detector("aBSD"); sem.set_scan(store=1, mag=20_000, scan_rate=3)
    shot = sem.acquire()
    assert isinstance(shot["image"], dict) and len(shot["image"]) == 4


def _twin_running(port=8300):
    import socket
    with socket.socket() as k:
        k.settimeout(0.3)
        return k.connect_ex(("127.0.0.1", port)) == 0


BACKENDS = ["harness", pytest.param("edmore", marks=pytest.mark.skipif(not _twin_running(),
                                                                         reason="no SEM twin on port 8300"))]


@pytest.mark.parametrize("backend", BACKENDS)
def test_s3_tilt_pivots_about_the_stub_centre(backend):
    """S3: after a tilt about the centre of the stub surface, the re-centred stage sees the region again, with the
    same code on option A (EDMORE twin) and option B (harness)."""
    from mlm3.sem import Session, grab
    s = Session("S3-d", seed=3, backend=backend)
    twin = s.twin
    twin.Set("DP_IMAGE_STORE", "512 * 384"); twin.Set("AP_MAG", 1003.4e-3 / 4e-6); twin.Execute("CMD_SCANRATE0")
    rise = s.goto_region(30.0, rot_deg=40.0)
    grab(twin)
    L = s.last_truth(("world_nm", "height_nm"))
    H, W = L["height_nm"].shape
    seen = L["world_nm"][H // 2, W // 2] * 1e-3 - np.array([*s.pivot_mm(), 0.0]) * 1e3
    assert abs(seen[0] - s.roi_um[0]) < 1.0 and abs(seen[1] - s.roi_um[1]) < 1.0
    assert abs(L["height_nm"][H // 2, W // 2] * 1e-3 - rise) < 2.0          # it rose (or fell) with the tilt


def test_s3_score_heightmap_beats_a_plane(tmp_path):
    from mlm3.sem import Session, grab, image_angle_deg
    from mlm3.sem.score import score_s3, heightmap_mesh
    s = Session("S3-d", seed=3, backend="harness")
    twin = s.twin
    twin.Set("DP_IMAGE_STORE", "512 * 384"); twin.Set("AP_MAG", 1003.4e-3 / 3.9e-6); twin.Execute("CMD_SCANRATE0")
    grab(twin)
    L = s.last_truth(("height_nm",))
    h, px, a = L["height_nm"] * 1e-3, L["pixel_size_m"] * 1e6, image_angle_deg(twin)
    good = score_s3(s, heightmap_mesh(h, px, tmp_path / "h.ply", angle_deg=a))
    flat = score_s3(s, heightmap_mesh(np.zeros_like(h), px, tmp_path / "f.ply", angle_deg=a))
    assert good["f_score"] > 0.6 > flat["f_score"]
    assert 0 < good["score"] <= good["f_score"]
