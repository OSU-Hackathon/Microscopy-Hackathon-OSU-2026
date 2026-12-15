"""
Tasks and scoring of the SEM challenges (practice seeds < 1000; secret seeds on the organisers' machine).

S1  resolution, sampling and dose: deliver one image of gold on carbon with a target resolution.
    Passes if (a) the probe diameter d50 at the specimen (incl. defocus and astigmatism) is <= the target,
    (b) the pixel size is between target / 3 and target / 2 (Nyquist, without heavy oversampling), and
    (c) the gold / carbon contrast-to-noise ratio per pixel is >= 5 (Rose criterion).
    Score of a passing image: 1 / (1 + t / 60 s), t = instrument time used from the start (focusing, stigmating
    and test images included); 0 otherwise.

S2  3-D surface: deliver, for the task's field, an image in which every pixel was in focus, at full resolution, and
    the height of every pixel. Pass per pixel if the probe d50 at the WD you report for that pixel is <= the target
    resolution, with an aperture of 20 um or larger: stopping down (15, 10, 7 um) for depth of field gives up
    resolution, so a run that ends with a smaller aperture scores 0.
    Score = in-focus fraction x 1 / (1 + height RMS error / 100 nm) x 1 / (1 + t / 600 s); with the aBSD a team
    may also use shape-from-shading for the height map (it must calibrate the segment gains first).

S3  3-D model: reconstruct the specimen in the task's region of interest as a 3-D model (a triangle mesh or point
    cloud: PLY, OBJ or STL, in um; x, y along the stage axes at zero tilt and rotation, relative to the region's
    centre, which is the starting stage position; z up, from the stub surface). Stage tilt (-4 ... 70 deg) and
    rotation pivot about the centre of the stub surface, the high tension changes the surface sensitivity, the
    aBSD gives the slopes. Scored against the true surface as seen from tilts 0-60 deg and all rotations: after the
    best overall translation (the absolute position is not scored), precision = fraction of the model within tau
    of the true surface, recall = fraction of the true surface within tau of the model, F = 2 P R / (P + R).
    Score = F x 1 / (1 + t / 1800 s).
"""
from __future__ import annotations

import math

import numpy as np

from pathlib import Path


S1_TASKS = {
    "S1-a": dict(eht_kv=15.0, target_nm=2.0, store=0),
    "S1-b": dict(eht_kv=5.0, target_nm=4.0, store=0),
    "S1-c": dict(eht_kv=15.0, target_nm=10.0, store=2),
}
S2_TASKS = {
    # depth of field (15 kV / 5 kV, 20 / 10 / 7 um aperture) is smaller than the relief of the field: it matters
    "S2-a": dict(eht_kv=15.0, target_nm=25.0, store=2, mag=40000.0, specimen="tin_balls"),   # 25 um, 12.2 nm px; DOF ~4/8/12 um, relief ~6-9 um
    "S2-b": dict(eht_kv=5.0, target_nm=15.0, store=2, mag=80000.0, specimen="tin_balls"),    # 12.5 um, 6.1 nm px; DOF ~2/4/6 um, relief ~2-7 um
    "S2-c": dict(eht_kv=15.0, target_nm=200.0, store=2, mag=5000.0, specimen="paper"),       # 201 um, 98 nm px; DOF ~33/65/93 um, relief ~70 um
    "S2-d": dict(eht_kv=5.0, target_nm=50.0, store=2, mag=20000.0, specimen="paper"),        # 50 um, 24.5 nm px; DOF ~7/13/19 um, relief ~60 um
}


def _session(x):
    if not hasattr(x, "twin"):
        raise TypeError("score a Session (mlm3.sem.Session): option A (EDMORE twin) or option B (harness)")
    return x


def _need_practice(session, allow):
    if session.seed >= 1000 and not allow:
        raise PermissionError("practice seeds only (the organisers score the secret seeds)")


def score_s1(session, task: str = None, allow=False) -> dict:
    """Score the last grabbed frame of the session for an S1 task (either backend): probe d50 at the specimen
    (defocus and astigmatism included) <= target, pixel between target / 3 and target / 2, gold / carbon CNR >= 5."""
    from .api import last_truth
    S = _session(session)
    _need_practice(S, allow)
    task = task or S.task
    T = S1_TASKS[task]
    L = last_truth(S.twin, ("material", "clean"))
    names = list(L.get("materials", []))
    gold = names.index("Au") if "Au" in names else 2
    carb = names.index("C") if "C" in names else 0
    res = float(L["probe_d50_m"]) * 1e9
    px = float(L["pixel_size_m"]) * 1e9
    clean, mat = np.asarray(L["clean"], float), np.asarray(L["material"])
    au, c = clean[mat == gold], clean[mat == carb]
    cnr = float((au.mean() - c.mean()) / math.sqrt(max(c.mean(), 1e-9))) if len(au) and len(c) else 0.0
    ok = dict(resolution=res <= T["target_nm"], sampling=T["target_nm"] / 3 <= px <= T["target_nm"] / 2,
              dose=cnr >= 5.0, eht=abs(float(L.get("eht_kv", 0.0)) - T["eht_kv"]) < 1e-3)
    passed = all(ok.values())
    t = S.clock_s
    return dict(task=task, backend=S.backend, passed=passed, checks=ok, resolution_nm=res, pixel_nm=px, cnr=cnr,
                time_s=t, score=(1 / (1 + t / 60.0)) if passed else 0.0)


def score_s2(session, height_um: np.ndarray, focus_wd_mm: np.ndarray, task: str = None, allow=False) -> dict:
    """Score a height map (um, one value per pixel of the last grabbed frame, the task field) and the WD (mm, as
    SmartSEM reports it) at which each pixel of the delivered image was recorded (either backend). A pixel is in
    focus if the probe d50 at its defocus (reported WD + the hidden read-back offset - the surface) is <= target."""
    from .api import last_truth
    S = _session(session)
    _need_practice(S, allow)
    task = task or S.task
    T = S2_TASKS[task]
    L = last_truth(S.twin, ("wd_true_m",))
    wd_true = np.asarray(L["wd_true_m"], float)                   # m, true WD of every pixel's surface
    h_true = -wd_true * 1e6                                        # um, up to an offset
    hp = np.asarray(height_um, float)
    if hp.shape != h_true.shape:
        raise ValueError("height map %s, last grabbed frame %s: grab the task field last" % (hp.shape, h_true.shape))
    err = hp - h_true
    err -= np.nanmean(err)                                         # an overall height offset is not scored
    rms_nm = float(np.sqrt(np.nanmean(err ** 2)) * 1e3)
    dfoc = np.asarray(focus_wd_mm, float) * 1e-3 + float(L.get("wd_offset_m", 0.0)) - wd_true
    grid = np.linspace(np.nanmin(dfoc), np.nanmax(dfoc), 25)
    d = np.array(S.twin.TwinProbe(list(grid))["d50_m"]) * 1e9
    d_px = np.interp(dfoc, grid, d)
    frac = float(np.mean(d_px <= T["target_nm"]))
    t = S.clock_s
    ap_um = float(S.twin.Get("AP_APERTURESIZE", 0)[1]) * 1e6
    full_res = ap_um >= 19.5
    out = dict(task=task, backend=S.backend, in_focus_fraction=frac, height_rms_nm=rms_nm, time_s=t, aperture_um=ap_um,
               score=float(full_res) * frac / (1 + rms_nm / 100.0) / (1 + t / 600.0))
    if not full_res:
        out["note"] = "S2 is scored at full resolution: an aperture of 20 um or larger, not %.0f um" % ap_um
    return out


# ===================================================================================== S3: 3-D model
S3_TASKS = {
    # region of interest (um, square), tolerance tau (nm) of the F-score: about the size of the finest features
    "S3-a": dict(specimen="spheres", roi_um=2.0, tau_nm=15.0),     # 190 nm silica spheres, 1-2 layers
    "S3-b": dict(specimen="cubes", roi_um=25.0, tau_nm=150.0),     # MgO / Cu2O cubes, 1-8 um, piled
    "S3-c": dict(specimen="fracture", roi_um=10.0, tau_nm=80.0),   # alumina fracture surface, 1-4 um grains
    "S3-d": dict(specimen="pollen", roi_um=3.0, tau_nm=20.0),      # spheres of 0.5-0.9 um carrying 50 nm spheres
}
_TRUTH_CACHE = Path.home() / ".cache" / "mlm3_s3_truth" / "v2"      # v2: solid models, multiscale texture


def s3_truth(session, task: str = None, allow=False):
    """True surface of the task's region (points and normals, um, in the region's frame: x, y from its centre, z from
    the stub surface), as seen from tilts 0, 30, 60 deg and 8 rotations. Practice seeds; cached on disk. The same on
    both backends: it depends on the specimen, the seed and the region only."""
    S = _session(session)
    _need_practice(S, allow)
    task = task or S.task
    T = S3_TASKS[task]
    from .. import edmore
    edmore.setup()
    from sem_twin import scene3d
    kind = S.specimen
    f = _TRUTH_CACHE / ("%s_%s_%d_%.1f_%.1f.npz" % (task, kind, S.seed, S.roi_um[0], S.roi_um[1]))
    if f.is_file():
        d = np.load(f)
        return d["p"], d["n"]
    cx, cy = scene3d.STUBS3D[kind][0] * 1e6, scene3d.STUBS3D[kind][1] * 1e6
    roi = S.roi_um
    centre = (cx + roi[0] * 1e3, cy + roi[1] * 1e3)
    half = T["roi_um"] * 1e3 / 2
    P, N = scene3d.truth_points(kind, S.seed, centre, half, spacing_nm=T["tau_nm"] / 2)
    p = np.column_stack([(P[:, 0] - centre[0]) * 1e-3, (P[:, 1] - centre[1]) * 1e-3, P[:, 2] * 1e-3])
    _TRUTH_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, p=p.astype(np.float32), n=N.astype(np.float32))
    return p, N


def score_s3(session, model_path, task: str = None, allow=False, n_samples=200_000) -> dict:
    """Score a 3-D model (PLY / OBJ / STL, um, region frame) of the task's region (either backend)."""
    from scipy.spatial import cKDTree
    from .. import edmore
    edmore.setup()
    from sem_twin import scene3d
    S = _session(session)
    task = task or S.task
    T = S3_TASKS[task]
    gt, _ = s3_truth(S, task, allow=allow)
    V, F = scene3d.load_mesh(model_path)
    rec = scene3d.sample_surface(np.asarray(V, float), F, n_samples)
    tau = T["tau_nm"] * 1e-3
    half = T["roi_um"] / 2
    tree = cKDTree(gt)
    # best overall translation (robust ICP): the absolute position is not scored
    shift = np.array([0.0, 0.0, float(np.median(gt[:, 2]) - np.median(rec[:, 2]))])
    for _ in range(25):
        r = rec + shift
        inb = (np.abs(r[:, 0]) <= half * 1.2) & (np.abs(r[:, 1]) <= half * 1.2)
        if inb.sum() < 10:
            break
        d, i = tree.query(r[inb], distance_upper_bound=max(10 * tau, 0.05 * half))
        ok = np.isfinite(d)
        if ok.sum() < 10:
            d, i = tree.query(r[inb]); ok = np.ones(len(d), bool)
        step = np.median(gt[i[ok]] - r[inb][ok], axis=0)
        shift = shift + step
        if np.linalg.norm(step) < 0.05 * tau:
            break
    r = rec + shift
    r = r[(np.abs(r[:, 0]) <= half) & (np.abs(r[:, 1]) <= half)]
    if len(r) == 0:
        return dict(task=task, backend=S.backend, f_score=0.0, precision=0.0, recall=0.0, time_s=S.clock_s, score=0.0)
    d_rg, _ = tree.query(r)
    d_gr, _ = cKDTree(r).query(gt)
    P = float(np.mean(d_rg < tau)); R = float(np.mean(d_gr < tau))
    Fs = 2 * P * R / (P + R) if P + R > 0 else 0.0
    t = S.clock_s
    return dict(task=task, backend=S.backend, f_score=Fs, precision=P, recall=R, tau_nm=T["tau_nm"],
                chamfer_nm=float(0.5 * (np.mean(d_rg) + np.mean(d_gr)) * 1e3), offset_um=list(-shift),
                time_s=t, score=Fs / (1 + t / 1800.0))


def heightmap_mesh(height_um, pixel_um, path, x0_um=0.0, y0_um=0.0, angle_deg=0.0):
    """Write a height map (rows towards -y, as the images) as a triangle mesh (PLY, um, centred on the field).
    ``angle_deg``: image axes to stage axes (``mlm3.sem.api.image_angle_deg(twin)``), so that the mesh is in the
    stage frame the score uses."""
    from .. import edmore
    edmore.setup()
    from sem_twin import scene3d
    h = np.asarray(height_um, float)
    H, W = h.shape
    xx = (np.arange(W) - W / 2 + 0.5) * pixel_um + x0_um
    yy = (H / 2 - np.arange(H) - 0.5) * pixel_um + y0_um
    X, Y = np.meshgrid(xx, yy)
    if angle_deg:
        c, s_ = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
        X, Y = c * X - s_ * Y, s_ * X + c * Y
    V = np.column_stack([X.ravel(), Y.ravel(), h.ravel()])
    idx = np.arange(H * W).reshape(H, W)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.concatenate([np.column_stack([a, c, b]), np.column_stack([b, c, d])])
    scene3d.save_ply(path, V, faces=F)
    return path
