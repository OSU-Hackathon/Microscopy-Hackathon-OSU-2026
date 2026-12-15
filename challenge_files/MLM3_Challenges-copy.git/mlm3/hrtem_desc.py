"""
Challenge 2.5, main task: atomic-resolution TEM images **from the specimen description**, fast and with little memory.

The TEM twin's multiscale specimens are procedural: every particle (material, shape, size, orientation, position),
grain, defect, support film and crystal domain follows from the specimen specification and its seed. At the atomic
level the twin builds the atoms of everything in a window, computes their projected potentials slice by slice
(Kirkland form factors, Debye-Waller smearing) and propagates the electron wave through them (multislice), then
forms the image through the objective lens (CTF with partial coherence). That costs 5-60 s and up to several GB per
frame. Below the atomic level the twin's mesoscale model draws the same specimen analytically in about a second.

The task: a generator that turns the **description of a field** into its atomic-resolution image, much faster and
with much less memory than multislice. It may work on patches (e.g. 256 × 256 px, a learned model per patch), but
the patches must fit **seamlessly** into the full frame: seams are measured and penalised.

    from mlm3 import hrtem_desc as hd
    desc = hd.describe("Au_on_holey_carbon", x_nm=1200.0, y_nm=-300.0)       # everything a generator may use
    truth = hd.render_truth(desc)                                            # the twin's multislice image (reference)
    r = hd.score_frame(my_generate(desc), truth, desc)

``describe`` returns a dict (JSON-serialisable except the numpy maps):

* ``frame``: centre (specimen nm), n (1024), pixel (0.0874 nm, the 660 000x frame of the Titan 300 profile);
* ``optics``: kV, Cs, Cc, energy spread, convergence semi-angle, defocus, objective aperture (none);
* ``spec``: the specimen specification (support, materials and CIF names, populations, thickness maps, seed);
* ``objects``: everything in the frame and a margin (particles with material, shape, size, 3-D orientation matrix and
  beam direction, position; grains; dislocations and stacking faults);
* ``maps`` (n/4 × n/4): class (0 vacuum, 1 film, 2 particle, 3 grid, 4 crystal, 5 interface, 6 grain boundary,
  7 defect), instance id and projected thickness (nm), from the mesoscale model;
* ``meso_image`` (n × n): the twin's fast mesoscale image of the same frame (what the twin shows below 660 000x).

Score per frame (``score_frame``): around every object (particle, crystal, grain), the FRC resolution of the prediction
against the multislice image, as an improvement over the mesoscale image, ``(k_pred - k_meso) / (k_max - k_meso)``;
on amorphous film, whose atomic texture is random, the power spectrum against the truth's, as an improvement over the
mesoscale texture; times a seam factor (straight jumps of the error along rows or columns, i.e. patch seams). ``evaluate`` runs a
solution on all 17 example specimens and reports time and peak memory per frame next to the twin's.

Low-memory reference: ``render_truth`` computes the multislice image patch by patch (``TRUTH_PATCH`` px) with a fixed
twin field of view, which reproduces the full-frame image (correlation 0.999) (the twin's windows include the lens delocalisation and
its amorphous textures are anchored to the specimen) at a fraction of the memory: 0.4-1 GB instead of 4-6 GB.
"""
from __future__ import annotations

import importlib.util
import json
import math
import resource
import time
import tracemalloc
from pathlib import Path

import numpy as np

from . import edmore

edmore.setup()
from tem_twin3 import multiscale as ms  # noqa: E402

SAMPLES = list(ms.EXAMPLES)
N = 1024
FIELD_660KX_NM = 89.5404
PX_NM = FIELD_660KX_NM / N                         # 0.0874 nm: the 660 000x frame (first atomic magnification)
TRUTH_PATCH = 256                                  # px per patch of the reference multislice (memory)
TWIN_FIELD_NM = FIELD_660KX_NM                     # fixed field of the twin's optics for every patch (textures)
MAP_BIN = 1                                        # maps at the frame's pixels
MARGIN_NM = 10.0                                   # objects listed beyond the frame
KV, CS_MM, ALPHA_MRAD, CC_MM, DE_EV = 300, 1.2, 0.2, 1.4, 0.8


def _tem(spec, kv=KV, cs_mm=CS_MM, defocus_nm=None):
    t = ms.VirtualTEM(ms.build(spec), kv=kv, Cs_mm=cs_mm, alpha_mrad=ALPHA_MRAD, Cc_mm=CC_MM, dE_eV=DE_EV)
    t.field_nm = TWIN_FIELD_NM
    t.defocus_nm = t.scherzer() if defocus_nm is None else float(defocus_nm)
    return t


_TEMS = {}


def _tem_for(desc):
    """The virtual TEM of a description (cached: building a specimen takes a moment)."""
    o = desc["optics"]
    key = json.dumps([desc["spec"], o["kv"], o["cs_mm"], o["defocus_nm"]], sort_keys=True)
    t = _TEMS.get(key)
    if t is None:
        _TEMS.clear()
        t = _TEMS[key] = _tem(desc["spec"], o["kv"], o["cs_mm"], o["defocus_nm"])
    return t


def _spec(sample, specimen_seed=None):
    spec = json.loads(json.dumps(ms.EXAMPLES[sample])) if isinstance(sample, str) else json.loads(json.dumps(sample))
    if specimen_seed is not None:
        spec["seed"] = int(specimen_seed)
    return spec


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def frame_description(sample, x_nm, y_nm, n=N, px_nm=PX_NM, specimen_seed=None, kv=KV, cs_mm=CS_MM, defocus_nm=None):
    """The frame without maps and images: sample, spec (with seed), frame geometry, optics, objects."""
    spec = _spec(sample, specimen_seed)
    t = _tem(spec, kv, cs_mm, defocus_nm)
    f = n * px_nm
    h = f / 2 + MARGIN_NM
    objects = t.specimen.truth(x_nm - h, y_nm - h, x_nm + h, y_nm + h)
    out = dict(sample=sample if isinstance(sample, str) else spec.get("name"), spec=spec,
               frame=dict(x_nm=float(x_nm), y_nm=float(y_nm), n=int(n), px_nm=float(px_nm), field_nm=float(f),
                          rows="towards -y", map_bin=MAP_BIN),
               optics=dict(kv=kv, cs_mm=cs_mm, cc_mm=CC_MM, dE_eV=DE_EV, alpha_mrad=ALPHA_MRAD,
                           defocus_nm=float(t.defocus_nm), objective_aperture=None),
               objects=_jsonable(objects))
    _TEMS.clear()
    _TEMS[json.dumps([spec, kv, cs_mm, out["optics"]["defocus_nm"]], sort_keys=True)] = t
    return out


def patch_centre(desc, i0, j0, size=TRUTH_PATCH):
    """Specimen coordinates (nm) of the centre of the size × size patch whose top-left pixel is (i0, j0) of the frame
    (rows towards -y). Patches may lie anywhere, overlap, or reach beyond the frame."""
    fr = desc["frame"]
    n, px = fr["n"], fr["px_nm"]
    return fr["x_nm"] + (j0 + size / 2 - n / 2) * px, fr["y_nm"] - (i0 + size / 2 - n / 2) * px


def patch_input(desc, i0, j0, size=TRUTH_PATCH, atomic=False):
    """Everything the twin's mesoscale model uses for the fast image of one patch, and that image:

    * ``patch``: i0, j0, size, centre (nm), pixel (nm);
    * ``meso_image`` (size × size): the mesoscale image of the patch (relative intensity, vacuum = 1);
    * ``wave``: the mesoscale exit wave ``psi`` (complex64, window_n × window_n) on the twin's computation window
      around the patch (pixel ``window_px_nm``, rows towards -y like the images, centred on the patch centre; the
      window is larger than the patch by the lens delocalisation), the ``incoherent`` intensity added after the lens
      (unresolved diffracted beams; None if there is none) and the specimen's ``height_gradient`` (tilt);
      ``meso_image_from_wave`` turns them into ``meso_image``;
    * ``maps`` (size × size): class, instance id, projected thickness (nm);
    * ``objects``: particles, grains and defects in the patch and a 10 nm margin;
    * ``optics``: the twin's optics dict of the computation;
    * ``atomic`` (only with atomic=True): the twin's multislice image of the patch, the training target.

    The test calls nothing else of the twin: a generator may call patch_input for any patches it likes (more than
    4 × 4, overlapping), and pays for it in its own time."""
    from tem_twin3.multiscale.wave import Window  # noqa: F401
    t = _tem_for(desc)
    px = desc["frame"]["px_nm"]
    cx, cy = patch_centre(desc, i0, j0, size)
    t.move_to(cx, cy)
    t0 = time.time()
    r = t.image(n=size, field_nm=size * px, lod="meso", truth=True)
    eng = t.engine
    ctx, win = eng.last["ctx"], eng.last["window"]
    w = next(v[0] for v in reversed(list(eng._waves.values())) if v[1] is ctx)
    inc = w.get("inc")
    zg = ctx.height_gradient()
    h = size / 2 * px + MARGIN_NM
    out = dict(patch=dict(i0=int(i0), j0=int(j0), size=int(size), x_nm=float(cx), y_nm=float(cy), px_nm=float(px)),
               meso_image=np.asarray(r["image"], np.float32),
               wave=dict(psi=np.ascontiguousarray(np.asarray(w["psi"], np.complex64)[::-1]),
                         incoherent=None if inc is None else np.ascontiguousarray(np.asarray(inc, np.float32)[::-1]),
                         window_n=int(win.n), window_px_nm=float(win.d), height_gradient=[float(zg[0]), float(zg[1])],
                         rows="towards -y", centre_nm=[float(cx), float(cy)]),
               maps=dict(cls=np.asarray(r["labels"], np.uint8), instance=np.asarray(r["instance"], np.int32),
                         thickness_nm=np.asarray(r["thickness_nm"], np.float32)),
               objects=_jsonable(t.specimen.truth(cx - h, cy - h, cx + h, cy + h)),
               optics=_jsonable(t.optics()), meso_seconds=round(time.time() - t0, 3))
    if atomic:
        t0 = time.time()
        out["atomic"] = np.asarray(t.image(n=size, field_nm=size * px, lod="atomic", truth=False)["image"], np.float32)
        out["multislice_seconds"] = round(time.time() - t0, 3)
    return out


def meso_image_from_wave(pin):
    """The mesoscale image of a patch from its exit wave (patch_input()["wave"]) and optics: the twin's objective lens
    (CTF with partial coherence and the defocus gradient of a tilted specimen), incoherent intensity added, sampled
    on the patch pixels. Reproduces patch_input()["meso_image"]."""
    from tem_twin3.multiscale.engine import _bilinear, _box
    from tem_twin3.multiscale.wave import Window, ctf_image_tilted
    wv, P = pin["wave"], pin["patch"]
    win = Window(0.0, 0.0, wv["window_n"], wv["window_px_nm"])
    psi = np.asarray(wv["psi"])[::-1]                         # back to the twin's rows (towards +y)
    inc = None if wv.get("incoherent") is None else np.asarray(wv["incoherent"])[::-1]
    I = ctf_image_tilted(psi, win, pin["optics"], inc, tuple(wv["height_gradient"]))
    n, px = P["size"], P["px_nm"]
    c = (np.arange(n) - (n - 1) / 2) * px
    SX, SY = np.meshgrid(c, -c)
    x0 = -(win.n - 1) / 2 * win.d
    return _bilinear(_box(I, px / win.d), (SX - x0) / win.d, (SY - x0) / win.d).astype(np.float32)


def describe(sample, x_nm, y_nm, n=N, px_nm=PX_NM, specimen_seed=None, kv=KV, cs_mm=CS_MM, defocus_nm=None,
             meso=True, patch=TRUTH_PATCH):
    """The description of a frame: what a generator receives (see the module docstring). The maps and the mesoscale
    image are those of the 4 × 4 patches of TRUTH_PATCH px (patch_input), as in the training data."""
    out = frame_description(sample, x_nm, y_nm, n, px_nm, specimen_seed, kv, cs_mm, defocus_nm)
    cls = np.zeros((n, n), np.uint8)
    inst = np.zeros((n, n), np.int32)
    thick = np.zeros((n, n), np.float32)
    img = np.zeros((n, n), np.float32)
    t0 = time.time()
    for i0 in range(0, n, patch):
        for j0 in range(0, n, patch):
            p = patch_input(out, i0, j0, patch)
            sl = (slice(i0, i0 + patch), slice(j0, j0 + patch))
            cls[sl], inst[sl], thick[sl] = p["maps"]["cls"], p["maps"]["instance"], p["maps"]["thickness_nm"]
            img[sl] = p["meso_image"]
    out["maps"] = dict(cls=cls, instance=inst, thickness_nm=thick)
    if meso:
        out["meso_image"] = img
        out["meso_seconds"] = round(time.time() - t0, 3)
    return out


def render_truth(desc, patch=TRUTH_PATCH):
    """The twin's multislice image of the described frame, computed patch by patch (low memory, seamless)."""
    fr = desc["frame"]
    t = _tem_for(desc)
    n, px = fr["n"], fr["px_nm"]
    p = min(int(patch), n)
    out = np.zeros((n, n), np.float32)
    t0 = time.time()
    for i0 in range(0, n, p):
        for j0 in range(0, n, p):
            hi, wj = min(p, n - i0), min(p, n - j0)
            cx = fr["x_nm"] + (j0 + wj / 2 - n / 2) * px
            cy = fr["y_nm"] - (i0 + hi / 2 - n / 2) * px
            t.move_to(cx, cy)
            s = max(hi, wj)
            img = t.image(n=s, field_nm=s * px, lod="atomic", truth=False)["image"]
            out[i0:i0 + hi, j0:j0 + wj] = img[:hi, :wj]
    desc["truth_seconds"] = round(time.time() - t0, 2)
    return out


# ---------------------------------------------------------------------------------------------- scoring
def frc(a, b, n_rings=None):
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
    k, f = frc(pred, truth)
    f = np.convolve(f, np.ones(3) / 3, mode="same")
    below = np.nonzero(f < threshold)[0]
    i = below[0] if len(below) else len(k) - 1
    return float(k[i] / px_nm)


def k_max(desc):
    from tem_twin3.multiscale.wave import information_limit
    o = desc["optics"]
    t = _tem_for(desc)
    return min(0.5 / desc["frame"]["px_nm"], information_limit(t.optics()))


def seam_statistic(pred, truth, seg=32):
    """Straight discontinuities of the prediction error e = pred - truth along rows and columns: for every row
    (column) boundary, the step of e averaged over segments of `seg` px, in units of its random spread; the median
    over the segments of a line, the largest over all lines. About 0.7 for an error without seams; a patch seam,
    where the error jumps along a whole line, gives several units."""
    e = np.asarray(pred, float) - np.asarray(truth, float)
    worst = 0.0
    for ax in (0, 1):
        d = np.diff(e, axis=ax)
        if ax == 1:
            d = d.T
        sd = float(np.std(d)) / math.sqrt(seg) + 1e-12
        L = d.shape[1] // seg * seg
        z = np.abs(d[:, :L].reshape(d.shape[0], -1, seg).mean(axis=2)) / sd
        worst = max(worst, float(np.median(z, axis=1).max()))
    return worst


def _windows(desc, cls_set, size_px=128):
    """Square windows (row0, col0, size) around the objects of the given classes (instance map), at least size_px."""
    m = desc["maps"]
    b = desc["frame"]["map_bin"]
    n = desc["frame"]["n"]
    out = []
    sel = np.isin(m["cls"], list(cls_set))
    for inst in np.unique(m["instance"][sel]):
        rr, cc = np.nonzero((m["instance"] == inst) & sel)
        if len(rr) < 4:
            continue
        r0, r1, c0, c1 = rr.min() * b, (rr.max() + 1) * b, cc.min() * b, (cc.max() + 1) * b
        sz = int(min(n, max(size_px, r1 - r0, c1 - c0) + 16))
        sz -= sz % 2
        rc, cc_ = (r0 + r1) // 2, (c0 + c1) // 2
        a0 = int(np.clip(rc - sz // 2, 0, n - sz)); b0 = int(np.clip(cc_ - sz // 2, 0, n - sz))
        out.append((a0, b0, sz))
    if not out and sel.mean() > 0.5:                        # one crystal / polycrystal over the frame
        out.append((0, 0, n))
    return out[:24]


def _radial_power(img, px_nm, k_hi):
    a = np.asarray(img, float)
    a = (a - a.mean()) * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    P = np.abs(np.fft.fft2(a)) ** 2
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0], px_nm), np.fft.fftfreq(a.shape[1], px_nm), indexing="ij")
    k = np.hypot(ky, kx)
    edges = np.linspace(0.5, k_hi, 30)
    idx = np.digitize(k.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    return np.bincount(idx[ok], P.ravel()[ok], len(edges) - 1) / np.maximum(np.bincount(idx[ok], None, len(edges) - 1), 1)


def score_frame(pred, truth, desc):
    """Score of one frame (either term alone when the frame has only one kind of material):

    * objects (particles, crystals, grains): FRC resolution of the prediction against the multislice image in a window
      around every object, as an improvement over the mesoscale image, (k_pred - k_meso) / (k_max - k_meso) in [-1, 1];
    * amorphous material (films, glass): the texture is random, so its power spectrum is compared, 128 px tiles of
      film: exp(-mean |log P_pred - log P_truth|) over 0.5 nm^-1 ... k_max, against the same for the mesoscale image;
    * times the seam factor 1 / (1 + max(0, S - 3) / 3), S = ``seam_statistic``."""
    px = desc["frame"]["px_nm"]
    pred = np.asarray(pred, float)
    if pred.shape != truth.shape or not np.all(np.isfinite(pred)):
        raise ValueError("prediction has shape %s (expected %s) or non-finite values" % (pred.shape, truth.shape))
    km = k_max(desc)
    meso = desc["meso_image"]
    imps = []
    for a0, b0, sz in _windows(desc, {2, 4, 6, 7}):
        sl = (slice(a0, a0 + sz), slice(b0, b0 + sz))
        kb = resolution(meso[sl], truth[sl], px)
        kp = resolution(pred[sl], truth[sl], px)
        imps.append(float(np.clip((kp - kb) / max(km - kb, 1e-6), -1, 1)))
    film = desc["maps"]["cls"] == 1
    b = desc["frame"]["map_bin"]
    T = 128
    sims_p, sims_m = [], []
    n = truth.shape[0]
    for a0 in range(0, n - T + 1, T):
        for b0 in range(0, n - T + 1, T):
            if film[a0 // b:(a0 + T) // b, b0 // b:(b0 + T) // b].mean() < 0.9:
                continue
            sl = (slice(a0, a0 + T), slice(b0, b0 + T))
            Pt = _radial_power(truth[sl], px, km)
            for img, acc in ((pred, sims_p), (meso, sims_m)):
                Pi = _radial_power(img[sl], px, km)
                acc.append(float(np.exp(-np.mean(np.abs(np.log((Pi + 1e-12) / (Pt + 1e-12)))))))
    obj = float(np.mean(imps)) if imps else None
    amo = None
    if sims_p:
        sp_, sm_ = float(np.mean(sims_p)), float(np.mean(sims_m))
        amo = float(np.clip((sp_ - sm_) / max(1 - sm_, 1e-6), -1, 1))       # improvement over the mesoscale texture
    parts = [v for v in (obj, amo) if v is not None]
    base = float(np.mean(parts)) if parts else 0.0
    S = seam_statistic(pred, truth)
    seam = 1.0 / (1.0 + max(0.0, S - 3.0) / 3.0)
    return dict(objects=obj, n_object_windows=len(imps), amorphous=amo, n_film_tiles=len(sims_p), k_max=km,
                seam_statistic=S, seam_factor=seam, score=base * seam if base > 0 else base)


# ---------------------------------------------------------------------------------------------- test set and evaluation
def find_position(sample, rng, specimen_seed=None, radius_nm=3000.0, t_range_nm=(5.0, 150.0), search_nm=60_000.0):
    """A field worth imaging at high resolution.

    Specimens with particles: a particle centre (3-80 nm particles preferred; any particle otherwise), shifted by up
    to 20 % of the field. Other specimens (films, wedges, ion-milled discs, polycrystals): a random point where the
    specimen is between 5 and 150 nm thick, searched within 60 um (ion-milled specimens are thin only near their
    holes, which may be far from the grid centre)."""
    t = _tem(_spec(sample, specimen_seed))
    sp = t.specimen
    allp = [p for p in (sp.truth(-radius_nm, -radius_nm, radius_nm, radius_nm).get("particles") or [])
            if math.hypot(p["x_nm"], p["y_nm"]) <= radius_nm]
    ps = [p for p in allp if 3.0 <= p.get("equivalent_diameter_nm", 0.0) <= 80.0] or allp
    if ps:
        p = ps[int(rng.integers(len(ps)))]
        j = rng.uniform(-0.2, 0.2, 2) * FIELD_660KX_NM
        return float(p["x_nm"] + j[0]), float(p["y_nm"] + j[1])
    for scale in (radius_nm, search_nm / 4, search_nm):
        r = scale * np.sqrt(rng.uniform(size=4000))
        th = rng.uniform(0, 2 * np.pi, 4000)
        x, y = r * np.cos(th), r * np.sin(th)
        tk = sp.thickness_at(x, y)
        ok = np.flatnonzero(np.isfinite(tk) & (tk >= t_range_nm[0]) & (tk <= t_range_nm[1]))
        if ok.size:
            k = int(ok[rng.integers(ok.size)])
            return float(x[k]), float(y[k])
    raise RuntimeError("no field with specimen %g-%g nm thick found for %s" % (t_range_nm + (sample,)))


def test_set(seed, samples=None, frames=1):
    """[(sample, x_nm, y_nm, specimen seed, defocus_nm)], reproducible from the seed."""
    rng = np.random.default_rng(seed)
    cases = []
    for s in (samples or SAMPLES):
        for _ in range(frames):
            sseed = int(rng.integers(1, 10_000))
            x, y = find_position(s, rng, sseed)
            df = float(ms.scherzer_nm(KV, CS_MM) + rng.uniform(-20, 20))
            cases.append((s, round(x, 3), round(y, 3), sseed, round(df, 2)))
    return cases


def load_solution(path):
    spec = importlib.util.spec_from_file_location("hrtem_desc_solution", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "generate"):
        raise AttributeError("%s defines no function generate(description)" % path)
    return mod


def evaluate(generate, seed=2026, samples=None, frames=1, log=print, supports=None):
    """Score generate(description) -> n × n image on every example specimen (those not in `samples` score 0).
    Reports per frame the solution's time and peak Python memory (tracemalloc) next to the multislice time."""
    per = {s: [] for s in SAMPLES}
    rows = []
    for s, x, y, sseed, df in test_set(seed, samples, frames):
        desc = describe(s, x, y, specimen_seed=sseed, defocus_nm=df)
        truth = render_truth(desc)
        d = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in desc.items()}
        d["maps"] = {k: v.copy() for k, v in desc["maps"].items()}
        tracemalloc.start()
        t0 = time.time()
        try:
            pred = None if (supports and s not in supports) else generate(d)
            dt = time.time() - t0
            peak = tracemalloc.get_traced_memory()[1] / 1e9
            r = dict(score=0.0, note="not covered") if pred is None else score_frame(pred, truth, desc)
        except Exception as ex:
            dt, peak = time.time() - t0, tracemalloc.get_traced_memory()[1] / 1e9
            r = dict(score=0.0, note="error: %s" % ex)
        tracemalloc.stop()
        r.update(sample=s, x_nm=x, y_nm=y, specimen_seed=sseed, defocus_nm=df, solution_seconds=round(dt, 3),
                 solution_peak_gb=round(peak, 3), multislice_seconds=desc.get("truth_seconds"))
        per[s].append(r["score"])
        rows.append(r)
        log("%-24s (%7.0f, %7.0f) seed %4d  score %+.3f  seam %.2f  %.2f s / %.2f GB  (multislice %.0f s)%s" % (
            s, x, y, sseed, r["score"], r.get("seam_statistic", float("nan")), dt, peak, desc.get("truth_seconds") or 0,
            ("  " + r["note"]) if "note" in r else ""))
    sample_scores = {s: (float(np.mean(v)) if v else 0.0) for s, v in per.items()}
    total = float(np.mean([max(v, 0.0) for v in sample_scores.values()]))
    return {"score": total, "per_sample": sample_scores, "cases": rows, "seed": seed,
            "covered": sum(1 for v in per.values() if v), "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Score a challenge 2.5 solution: generate(description) -> image.")
    ap.add_argument("solution")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--frames", type=int, default=1, help="frames per specimen")
    ap.add_argument("--samples", nargs="*", help="only these specimens (practice; the others score 0)")
    ap.add_argument("--out", help="write the result as JSON")
    a = ap.parse_args(argv)
    mod = load_solution(a.solution)
    res = evaluate(mod.generate, a.seed, a.samples, a.frames, supports=getattr(mod, "SUPPORTED_SAMPLES", None))
    print("\nscore %.4f  (%d of %d specimens covered)" % (res["score"], res["covered"], len(SAMPLES)))
    if a.out:
        Path(a.out).write_text(json.dumps(_jsonable(res), indent=1))


if __name__ == "__main__":
    main()
