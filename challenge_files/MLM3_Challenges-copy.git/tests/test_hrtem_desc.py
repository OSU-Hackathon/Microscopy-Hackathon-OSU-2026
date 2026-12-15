"""Challenge 2.5 main task: the description, the patch-wise target and the score (needs EDMORE, about 1 min)."""
import numpy as np
import pytest

hd = pytest.importorskip("mlm3.hrtem_desc")


@pytest.fixture(scope="module")
def frame():
    desc = hd.describe("Au_on_holey_carbon", *hd.find_position("Au_on_holey_carbon", np.random.default_rng(3)),
                       n=512)
    return desc, hd.render_truth(desc)


def test_description(frame):
    desc, truth = frame
    assert desc["objects"]["particles"], "a particle field lists its particles"
    p = desc["objects"]["particles"][0]
    for k in ("material", "shape", "x_nm", "y_nm", "orientation_matrix"):
        assert k in p
    assert desc["maps"]["cls"].shape == (512, 512)
    assert truth.shape == desc["meso_image"].shape == (512, 512)


def test_patches_are_seamless(frame):
    desc, truth = frame
    full = hd.render_truth(desc, patch=512)                     # one window for the whole frame
    assert np.corrcoef(full.ravel(), truth.ravel())[0, 1] > 0.998
    assert hd.seam_statistic(truth, full) < 3


def test_score(frame):
    desc, truth = frame
    rng = np.random.default_rng(0)
    assert abs(hd.score_frame(desc["meso_image"], truth, desc)["score"]) < 0.05
    assert hd.score_frame(truth, truth, desc)["score"] > 0.9
    noisy = truth + rng.normal(0, 0.02, truth.shape)
    assert hd.score_frame(noisy, truth, desc)["score"] > 0.8
    stepped = truth.copy()
    for i in range(0, 512, 128):
        for j in range(0, 512, 128):
            stepped[i:i + 128, j:j + 128] += rng.uniform(-0.1, 0.1)
    r = hd.score_frame(stepped, truth, desc)
    assert r["seam_statistic"] > 10 and r["score"] < 0.3


def test_patch_input_and_nxs(frame, tmp_path):
    desc, truth = frame
    p = hd.patch_input(desc, 128, 256, atomic=True)
    assert p["atomic"].shape == p["meso_image"].shape == (256, 256)
    assert np.abs(hd.meso_image_from_wave(p) - p["meso_image"]).max() < 1e-4
    assert np.corrcoef(p["atomic"].ravel(), truth[128:384, 256:512].ravel())[0, 1] > 0.99
    nx = pytest.importorskip("mlm3.hrtem_nxs")
    pytest.importorskip("h5py")
    nx.write_patch(tmp_path / "p.nxs", p, desc, "test_frame")
    q = nx.read_patch(tmp_path / "p.nxs")
    assert np.array_equal(q["atomic"], p["atomic"]) and np.array_equal(q["wave"]["psi"], p["wave"]["psi"])
    assert q["patch"]["i0"] == 128 and q["objects"] == p["objects"]
