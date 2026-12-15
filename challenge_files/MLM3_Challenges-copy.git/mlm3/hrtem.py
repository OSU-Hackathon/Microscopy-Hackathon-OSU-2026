"""
Challenge 2.5, fast physics-aware TEM sample simulation: predict the atomic-resolution image of EDMORE's multiscale
specimens from the image one magnification step lower, where the twin does not compute atoms yet.

The TEM twin (EDMORE ``vendor/talos-twin/tem_twin3/multiscale``) chooses the level of detail from the pixel size.

* **meso**: analytic projected shapes, Gaussian amorphous tiles and two-beam diffraction contrast. A frame takes
  1-5 s.
* **atomic**: atom positions, multislice through every particle and zone-axis crystal, amorphous tiles of relaxed
  atoms. A frame takes 7-45 s and about 2-6 GB of memory.

On the Titan 300 profile with 1024 × 1024 px frames (BM-Ceta, binning 4), 530 000× (field 110.8 nm, pixel 0.108 nm)
is the last magnification without atoms, and 660 000× (field 89.5 nm, pixel 0.087 nm) the first with them.

The images here are the twin's specimen images: relative intensity, vacuum = 1. They are computed in-process with the
twin's own multiscale engine at 300 kV, Cs 1.2 mm, Scherzer defocus (-58 nm), 0.2 mrad illumination, Cc 1.4 mm and
0.8 eV, with no projector rotation and no camera model. The input carries shot noise at DOSE electrons/Å^2. The twin
itself adds the projector rotation between the two magnifications, the camera (BM-Ceta noise, gain) and its own state
(drift, misalignment, beam intensity); Part B of the example notebook takes the same pair through AutoScript.

    from mlm3 import hrtem
    pair = hrtem.make_pair("Au_on_holey_carbon", x_nm=1200.0, y_nm=-300.0, dose=200, seed=1)
    pair["input"], pair["input_meta"], pair["target"]       # 1024² noisy meso image, its metadata, 1024² atomic image

Scoring (``evaluate``): Fourier ring correlation (FRC) of the prediction with the noise-free atomic image. The
resolution is the first spatial frequency at which the FRC falls below 0.5. A solution scores by how much it
improves on the input upsampled to the target grid, relative to the largest possible improvement (up to the target's
information limit):

    improvement = (k_solution - k_input) / (k_max - k_input),

clipped to [-1, 1]. The score is the mean over all 17 example specimens. A specimen that is not handled (an error,
a wrong shape, or a solution that declares it does not cover it) scores 0, so covering only a subset lowers the
score.
"""
from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

from . import edmore

edmore.setup()
from tem_twin3 import multiscale as ms  # noqa: E402

SAMPLES = list(ms.EXAMPLES)                                  # the 17 example multiscale specimens
N = 1024                                                     # camera pixels (BM-Ceta 4k, binning 4)
INPUT_MAG, TARGET_MAG = 530_000, 660_000                     # Titan 300 profile: last meso, first atomic magnification
FIELD_NM = {410_000: 143.0966, 530_000: 110.8266, 660_000: 89.5404, 830_000: 71.0, 1_050_000: 55.0}
KV, CS_MM, ALPHA_MRAD, CC_MM, DE_EV = 300, 1.2, 0.2, 1.4, 0.8
DOSE = 200.0                                                 # electrons / Å^2 of the input image
SEARCH_RADIUS_NM = 3000.0                                    # test positions within this distance of the grid centre

_tems = {}


def tem(sample):
    """In-process VirtualTEM (the twin's multiscale engine) for one example specimen, 300 kV, Scherzer focus."""
    if sample not in _tems:
        t = ms.VirtualTEM(ms.build(sample), kv=KV, Cs_mm=CS_MM, alpha_mrad=ALPHA_MRAD, Cc_mm=CC_MM, dE_eV=DE_EV)
        t.defocus_nm = t.scherzer()
        _tems.clear()                                        # one specimen at a time: the engine caches exit waves
        _tems[sample] = t
    return _tems[sample]


LOD = {410_000: "meso", 530_000: "meso", 660_000: "atomic", 830_000: "atomic", 1_050_000: "atomic"}


def image(sample, x_nm, y_nm, mag, n=N, dose=None, seed=None):
    """{"image" (relative intensity, n × n), "image_noisy" (with dose), "px_nm", "lod", "seconds", ...}.
    The level of detail is the twin's at this magnification for 1024-px frames (LOD), whatever n is."""
    t = tem(sample)
    t.move_to(x_nm, y_nm)
    return t.image(n=n, field_nm=FIELD_NM[int(mag)], dose=dose, seed=seed, lod=LOD[int(mag)])


def make_pair(sample, x_nm, y_nm, dose=DOSE, seed=0, input_mag=INPUT_MAG, target_mag=TARGET_MAG):
    """Input (noisy meso image at input_mag) and target (noise-free atomic image at target_mag), same centre."""
    a = image(sample, x_nm, y_nm, input_mag, dose=dose, seed=seed)
    b = image(sample, x_nm, y_nm, target_mag)
    meta = dict(sample=sample, x_nm=x_nm, y_nm=y_nm, kv=KV, cs_mm=CS_MM, defocus_nm=tem(sample).defocus_nm,
                alpha_mrad=ALPHA_MRAD, cc_mm=CC_MM, dE_eV=DE_EV, dose_e_per_A2=dose,
                mag=input_mag, field_nm=FIELD_NM[input_mag], px_nm=a["px_nm"], lod=a["lod"],
                target_mag=target_mag, target_field_nm=FIELD_NM[target_mag], target_px_nm=b["px_nm"], target_n=N)
    return {"input": a["image_noisy"].astype(np.float32), "input_clean": a["image"].astype(np.float32),
            "input_meta": meta, "target": b["image"].astype(np.float32), "target_lod": b["lod"],
            "seconds": {"input": a["seconds"], "target": b["seconds"]}}


# ---------------------------------------------------------------------------------------------- option A / option B
class LocalSource:
    """Option B (backup): input/target pairs from the twin's multiscale engine in-process (no server), each in its
    own process (``isolated``) so that the memory of the atomic level is handed back."""

    backend = "harness"

    def make_pair(self, sample, x_nm, y_nm, dose=DOSE, seed=0, isolate=True):
        if isolate:
            return isolated("make_pair", sample, x_nm, y_nm, dose=dose, seed=seed)
        return make_pair(sample, x_nm, y_nm, dose=dose, seed=seed)


class TwinSource:
    """Option A (default): the same pairs from EDMORE's running TEM twin through AutoScript (port 7524): the twin's
    camera images at INPUT_MAG (short exposure) and TARGET_MAG (long exposure, nearly noise-free), at Scherzer
    focus, the specimen and stage position of the case. The images are normalised to vacuum = 1 where the field has
    vacuum (else to the field's median; meta "normalised"). The twin adds what the real Titan has: the projector
    rotation between the two magnifications, the BM-Ceta camera and its own alignment; a solution that is to work on
    the real microscope has to cope with them."""

    backend = "edmore"
    INPUT_EXPOSURE_S, TARGET_EXPOSURE_S = 0.5, 10.0                  # the BM-Ceta allows 1 ms - 10 s

    def __init__(self, host="127.0.0.1", port=7524):
        from autoscript_tem_microscope_client import TemMicroscopeClient
        self.m = TemMicroscopeClient()
        self.m.connect(host, port)
        self.cfg = self.m.service.autoscript.server.configuration
        self._ready = False
        self._sample = None

    def _prepare(self):
        m, cfg = self.m, self.cfg
        cfg.get_value("twin.holder=in")
        t0 = time.time()
        while m.vacuum.state != "Ready" and time.time() - t0 < 180:
            time.sleep(2)
        m.vacuum.column_valves.open()
        m.optics.unblank()
        cfg.get_value('twin.state={"drift": false}')
        self._ready = True

    def _shot(self, mag, exposure):
        from autoscript_tem_microscope_client.enumerations import CameraType
        m = self.m
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = next(v for v in mags if v.nominal == mag)
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, N, exposure).data.astype(np.float64)
        dt = time.time() - t0
        tr = json.loads(self.cfg.get_value("twin.mtruth"))
        last = tr.get("last") or {}
        norm = "median"
        level = float(np.median(img))
        if tr.get("labels"):
            import base64
            n = int(tr["n"])
            lab = np.frombuffer(base64.b64decode(tr["labels"]), np.uint8).reshape(n, n)
            if (lab == 0).mean() > 0.02:
                from scipy import ndimage
                vac = ndimage.zoom((lab == 0).astype(float), img.shape[0] / n, order=0) > 0.5
                level, norm = float(np.median(img[vac])), "vacuum"
        return (img / max(level, 1e-9)).astype(np.float32), last, dt, norm

    def make_pair(self, sample, x_nm, y_nm, dose=DOSE, seed=0):
        from autoscript_tem_microscope_client.structures import StagePosition
        if not self._ready:
            self._prepare()
        if sample != self._sample:
            self.cfg.get_value("twin.msample=" + sample)
            self._sample = sample
        m = self.m
        m.specimen.stage.absolute_move(StagePosition(x=x_nm * 1e-9, y=y_nm * 1e-9))
        m.optics.focusing.tem.defocus = -58e-9                               # Scherzer focus at 300 kV, Cs 1.2 mm
        a, la, ta, na = self._shot(INPUT_MAG, self.INPUT_EXPOSURE_S)
        b, lb, tb, nb = self._shot(TARGET_MAG, self.TARGET_EXPOSURE_S)
        px_a = float(la.get("field_nm", FIELD_NM[INPUT_MAG])) / N
        px_b = float(lb.get("field_nm", FIELD_NM[TARGET_MAG])) / N
        meta = dict(sample=sample, x_nm=x_nm, y_nm=y_nm, kv=KV, cs_mm=CS_MM, defocus_nm=-58.0, alpha_mrad=ALPHA_MRAD,
                    cc_mm=CC_MM, dE_eV=DE_EV, dose_e_per_A2=None, exposure_s=self.INPUT_EXPOSURE_S,
                    mag=INPUT_MAG, field_nm=px_a * N, px_nm=px_a, lod=la.get("lod"), target_mag=TARGET_MAG,
                    target_field_nm=px_b * N, target_px_nm=px_b, target_n=N, source="twin", normalised=na)
        return {"input": a, "input_clean": None, "input_meta": meta, "target": b, "target_lod": lb.get("lod"),
                "seconds": {"input": ta, "target": tb}}


def source(prefer="edmore", host="127.0.0.1", port=7524):
    """Option A (the TEM twin in EDMORE) if it answers, else option B (in-process); both have make_pair(...)."""
    if prefer == "edmore":
        try:
            s = TwinSource(host, port)
            print("option A: the TEM twin in EDMORE (AutoScript on port %d)" % port)
            return s
        except Exception as ex:
            print("no TEM twin on port %d (%s): option B, the multiscale engine in-process, with the same calls" % (port, ex))
    else:
        print("option B: the multiscale engine in-process")
    return LocalSource()


def _call(name, args, kwargs):
    return globals()[name](*args, **kwargs)


def isolated(name, *args, **kwargs):
    """Run one function of this module (by name, e.g. "make_pair" or "evaluate") in a fresh process and return its
    result. The process ends afterwards and hands its memory back: useful next to a running TEM twin on a small
    machine (the atomic level needs several GB). ``evaluate``'s ``enhance`` must then be importable (a module
    function, not a lambda)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(_call, name, args, kwargs).result()


def find_position(sample, rng, tries=40):
    """A test position drawn with rng: the centre of a random particle within SEARCH_RADIUS_NM of the grid centre
    (specimens with particles), else a random point with specimen (not vacuum) in the field. The atomic-level
    texture of amorphous material is random and cannot be predicted from a meso image; particles and crystals can."""
    sp = tem(sample).specimen
    ps = [p for p in (sp.truth(-SEARCH_RADIUS_NM, -SEARCH_RADIUS_NM, SEARCH_RADIUS_NM, SEARCH_RADIUS_NM).get("particles") or [])
          if 3.0 <= p["equivalent_diameter_nm"] <= 80.0 and math.hypot(p["x_nm"], p["y_nm"]) <= SEARCH_RADIUS_NM]
    if ps:
        p = ps[int(rng.integers(len(ps)))]
        j = rng.uniform(-0.15, 0.15, 2) * FIELD_NM[TARGET_MAG]          # not exactly centred
        return float(p["x_nm"] + j[0]), float(p["y_nm"] + j[1])
    for _ in range(tries):
        r, th = SEARCH_RADIUS_NM * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
        x, y = r * math.cos(th), r * math.sin(th)
        im = image(sample, x, y, INPUT_MAG, n=128)["image"]
        if abs(float(im.mean()) - 1.0) > 0.01 or float(im.std()) > 0.01:
            return x, y
    return x, y


def test_set(seed, samples=None, n_positions=2):
    """The test cases of a seed: [(sample, x_nm, y_nm, noise seed)], reproducible."""
    rng = np.random.default_rng(seed)
    cases = []
    for s in (samples or SAMPLES):
        for _ in range(n_positions):
            x, y = find_position(s, rng)
            cases.append((s, round(x, 3), round(y, 3), int(rng.integers(2 ** 31))))
    return cases


# ---------------------------------------------------------------------------------------------- scoring
def frc(a, b, n_rings=None):
    """Fourier ring correlation of two equal-size images: (k in cycles/pixel, FRC)."""
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.fft2(a * w), np.fft.fft2(b * w)
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    k = np.hypot(ky, kx)
    n_rings = n_rings or a.shape[0] // 4
    edges = np.linspace(0, 0.5, n_rings + 1)
    idx = np.digitize(k.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < n_rings)
    num = np.bincount(idx[ok], (A * np.conj(B)).real.ravel()[ok], n_rings)
    da = np.bincount(idx[ok], (np.abs(A) ** 2).ravel()[ok], n_rings)
    db = np.bincount(idx[ok], (np.abs(B) ** 2).ravel()[ok], n_rings)
    return 0.5 * (edges[1:] + edges[:-1]), num / np.sqrt(np.maximum(da * db, 1e-30))


def resolution(pred, truth, px_nm, threshold=0.5):
    """First spatial frequency (1/nm) at which the FRC of pred with truth falls below threshold."""
    k, f = frc(pred, truth)
    f = np.convolve(f, np.ones(3) / 3, mode="same")                 # 3-ring running mean against single-ring dips
    below = np.nonzero(f < threshold)[0]
    i = below[0] if len(below) else len(k) - 1
    return float(k[i] / px_nm)


def baseline(image, meta):
    """The input's central target field, upsampled (cubic) to the target grid: what a solution has to beat."""
    from scipy import ndimage
    n_out = int(meta["target_n"])
    scale = meta["target_px_nm"] / meta["px_nm"]                     # input pixels per target pixel
    c_in = (np.array(image.shape) - 1) / 2.0
    o = (np.arange(n_out) - (n_out - 1) / 2.0) * scale
    yy, xx = np.meshgrid(o + c_in[0], o + c_in[1], indexing="ij")
    return ndimage.map_coordinates(np.asarray(image, float), [yy, xx], order=3, mode="nearest").astype(np.float32)


def k_max(meta):
    """Largest spatial frequency to aim for (1/nm): the target's Nyquist or the information limit, the lower."""
    t = tem(meta["sample"])
    from tem_twin3.multiscale.wave import information_limit
    return min(0.5 / meta["target_px_nm"], information_limit(t.optics()))


def score_case(pred, pair):
    meta, truth = pair["input_meta"], pair["target"]
    px = meta["target_px_nm"]
    kb = resolution(baseline(pair["input"], meta), truth, px)
    kp = resolution(pred, truth, px)
    km = k_max(meta)
    imp = (kp - kb) / max(km - kb, 1e-6)
    return dict(k_input=kb, k_solution=kp, k_max=km, resolution_input_A=10 / kb if kb else None,
                resolution_solution_A=10 / kp if kp else None, improvement=float(np.clip(imp, -1, 1)))


def load_solution(path):
    spec = importlib.util.spec_from_file_location("hrtem_solution", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "enhance"):
        raise AttributeError("%s defines no function enhance(image, meta)" % path)
    return mod


def evaluate(enhance, seed=2026, samples=None, n_positions=2, log=print, supports=None, twin=None):
    """Score a solution: enhance(image, meta) -> (target_n × target_n) array, or None for a specimen it skips.
    ``twin``: where the pairs come from, ``source()`` (option A, the TEM twin, or option B, in-process); default
    in-process (the reproducible scoring).

    Every one of the 17 example specimens counts; those not in `samples` (to speed up practice runs) score 0."""
    cases = test_set(seed, samples, n_positions)
    pair_of = (lambda s, x, y, nseed: twin.make_pair(s, x, y, seed=nseed)) if twin is not None else \
        (lambda s, x, y, nseed: make_pair(s, x, y, seed=nseed))
    per_sample = {s: [] for s in SAMPLES}
    rows = []
    for s, x, y, nseed in cases:
        pair = pair_of(s, x, y, nseed)
        if pair["target_lod"] != "atomic":
            log("%s (%.0f, %.0f): target not at atomic level (%s); skipped" % (s, x, y, pair["target_lod"]))
            continue
        t0 = time.time()
        try:
            pred = None if (supports and s not in supports) else enhance(pair["input"].copy(), dict(pair["input_meta"]))
            dt = time.time() - t0
            if pred is None:
                r = dict(improvement=0.0, note="not covered")
            else:
                pred = np.asarray(pred, float)
                if pred.shape != pair["target"].shape or not np.all(np.isfinite(pred)):
                    raise ValueError("prediction has shape %s (expected %s) or non-finite values"
                                     % (pred.shape, pair["target"].shape))
                r = score_case(pred, pair)
        except Exception as ex:                                       # a failing case scores 0
            dt = time.time() - t0
            r = dict(improvement=0.0, note="error: %s" % ex)
        r.update(sample=s, x_nm=x, y_nm=y, solution_seconds=round(dt, 3),
                 twin_seconds=round(pair["seconds"]["target"], 2))
        per_sample[s].append(r["improvement"])
        rows.append(r)
        log("%-24s (%7.0f, %7.0f)  input %s Å  solution %s Å  improvement %+.3f  (%.2f s vs %.1f s multislice)%s" % (
            s, x, y, _a(r.get("resolution_input_A")), _a(r.get("resolution_solution_A")), r["improvement"],
            dt, pair["seconds"]["target"], ("  " + r["note"]) if "note" in r else ""))
    sample_scores = {s: (float(np.mean(v)) if v else 0.0) for s, v in per_sample.items()}
    total = float(np.mean([max(v, 0.0) for v in sample_scores.values()]))
    return {"score": total, "per_sample": sample_scores, "cases": rows, "seed": seed,
            "covered": sum(1 for v in per_sample.values() if v)}


def _a(v):
    return "%.2f" % v if v else "  - "


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Score a challenge 2.5 solution (a .py file with enhance(image, meta)).")
    ap.add_argument("solution")
    ap.add_argument("--seed", type=int, default=2026, help="test-set seed (the final evaluation uses a secret one)")
    ap.add_argument("--positions", type=int, default=2, help="positions per specimen")
    ap.add_argument("--samples", nargs="*", help="only these specimens (practice; the others score 0)")
    ap.add_argument("--out", help="write the result as JSON")
    ap.add_argument("--backend", choices=["edmore", "harness"], default="edmore",
                    help="edmore (option A: pairs from the running TEM twin; without one, option B) or harness "
                         "(option B: in-process)")
    a = ap.parse_args(argv)
    mod = load_solution(a.solution)
    tw = source(prefer=a.backend)
    res = evaluate(mod.enhance, a.seed, a.samples, a.positions, supports=getattr(mod, "SUPPORTED_SAMPLES", None),
                   twin=tw if tw.backend == "edmore" else None)
    res["backend"] = tw.backend
    print("\nscore %.4f  (%d of %d specimens covered)" % (res["score"], res["covered"], len(SAMPLES)))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
