"""
Challenge 3.13, AI skill factory: an LLM writes microscope skills, and they then run without any LLM. This module is
the bench that runs and scores those skills on EDMORE's TEM twin (AutoScript, port 7524).

A skill is one Python file in a skills folder:

    SKILL = {"name": "tem_autofocus", "instrument": "TEM", "task": "tem_autofocus",
             "description": "...", "parameters": {...}}
    def run(microscope, **params) -> dict: ...

``microscope`` is a connected ``TemMicroscopeClient``. Inside ``run`` a skill uses only vendor AutoScript calls and
plain Python (numpy, scipy, scikit-image): no LLM, no network, no twin-only ``twin.*`` calls. The factory, the
participants' tool, may use an LLM as much as it likes to write, test and repair skills against this bench.

Tasks. ``prepare`` gives the twin a random, seeded state; ``check`` scores the skill with the twin's ground truth:

| task | the skill gets | the skill must | success |
|---|---|---|---|
| tem_autofocus | defocus of 0.5-3 µm either way, 200 kx, Au on holey carbon | bring the objective to focus | abs(defocus) < 50 nm |
| eucentric_height | hidden eucentric-height error of 2-15 µm | set stage Z to the eucentric height | abs(error) < 0.5 µm |
| center_c2_aperture | C2 aperture off centre | centre it (TEM, beam spread and converged) | misalignment metric < 0.01 |
| find_particles | params: size_nm [min, max], aspect [min, max]; MgO/Au/ZnO powder | return {"positions_nm": [[x, y], ...]} of matching particles within 3 µm of the start | F1 >= 0.6 (match within 0.5 × size) |
| raster_count | params: region_nm [x0, y0, x1, y1] (about 2 × 2 µm); Au on holey carbon | tile the region with images, stitch, count the particles | abs(count error) <= 15 % |

STEM autofocus is planned for the next twin release; its check needs the probe-focus truth over the STEM API.

Score of a skill: success rate over the seeds ÷ (1 + mean time / 300 s). Generalisation is tested on seeds and, for
find_particles and raster_count, specimens the factory has not seen. The challenge score is the mean over the tasks;
a missing skill scores 0.

    python -m mlm3.skills skills/ --seeds 5 [--tasks tem_autofocus eucentric_height]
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

TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]


def connect(port=7524):
    import contextlib
    import io
    from autoscript_tem_microscope_client import TemMicroscopeClient
    m = TemMicroscopeClient()
    with contextlib.redirect_stdout(io.StringIO()):
        m.connect("127.0.0.1", port)
    return m


def _cfg(m):
    return m.service.autoscript.server.configuration


def metrics(m):
    return json.loads(_cfg(m).get_value("twin.metrics"))


def _base(m, sample, seed, mag=None):
    from autoscript_tem_microscope_client.structures import StagePosition
    cfg = _cfg(m)
    cfg.get_value("twin.holder=in")
    t0 = time.time()
    while m.vacuum.state != "Ready" and time.time() - t0 < 180:
        time.sleep(2)
    cfg.get_value("twin.msample=" + sample)
    m.vacuum.column_valves.open(); m.optics.unblank()
    rng = np.random.default_rng(seed)
    m.specimen.stage.absolute_move(StagePosition(x=rng.uniform(-2e-6, 2e-6), y=rng.uniform(-2e-6, 2e-6), a=0.0, b=0.0))
    if mag:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    return rng


def prepare(m, task, seed):
    """Random, seeded start for a task; returns (params for the skill, private truth for the check)."""
    if task == "tem_autofocus":
        rng = _base(m, "Au_on_holey_carbon", seed, 200_000)
        m.optics.focusing.tem.defocus = 0.0
        df0 = metrics(m)["defocus_nm"]
        m.optics.focusing.tem.defocus = (-df0 + rng.uniform(500, 3000) * rng.choice([-1, 1])) * 1e-9
        return {}, {}
    if task == "eucentric_height":
        _base(m, "Au_on_holey_carbon", seed, 100_000)
        _cfg(m).get_value("twin.randomize=%d" % seed)
        return {}, {"start_um": metrics(m)["eucentricZ_um"]}
    if task == "center_c2_aperture":
        _base(m, "Au_on_holey_carbon", seed, 20_000)
        _cfg(m).get_value("twin.randomize=%d" % seed)
        return {}, {"start": metrics(m)["c2Aperture"]}
    if task == "find_particles":
        rng = _base(m, "MgO_Au_ZnO_powder", seed, 20_000)
        lo = float(rng.choice([10, 20, 40])); size = [lo, lo * 3]
        aspect = [1.0, 1.6] if rng.uniform() < 0.5 else [3.0, 50.0]
        p = m.specimen.stage.position
        return {"size_nm": size, "aspect": aspect}, {"centre_nm": (p.x * 1e9, p.y * 1e9)}
    if task == "raster_count":
        rng = _base(m, "Au_on_holey_carbon", seed, 20_000)
        x0, y0 = rng.uniform(-3000, 1000, 2)
        return {"region_nm": [x0, y0, x0 + 2000.0, y0 + 2000.0]}, {}
    raise KeyError(task)


def _particles(sample, x0, y0, x1, y1):
    return ms.build(sample).truth(x0, y0, x1, y1).get("particles") or []


def _aspect(p):
    s = p["size_nm"]
    if "L" in s:
        return s["L"] / max(s.get("d", 1.0), 1e-6)
    return 1.0


def check(m, task, params, truth, result):
    """(success, details) with the twin's ground truth."""
    if task == "tem_autofocus":
        d = metrics(m)["defocus_nm"]
        return abs(d) < 50, {"defocus_nm": d}
    if task == "eucentric_height":
        e = metrics(m)["eucentricZ_um"]
        return abs(e) < 0.5, {"start_um": truth["start_um"], "end_um": e}
    if task == "center_c2_aperture":
        e = metrics(m)["c2Aperture"]
        return e < 0.01, {"start": truth["start"], "end": e}
    if task == "find_particles":
        cx, cy = truth["centre_nm"]
        ps = [p for p in _particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
              if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= _aspect(p) <= params["aspect"][1]]
        found = [tuple(v) for v in (result or {}).get("positions_nm", [])]
        used, tp = set(), 0
        for x, y in found:
            for i, p in enumerate(ps):
                if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    used.add(i); tp += 1
                    break
        prec = tp / len(found) if found else 0.0
        rec = tp / len(ps) if ps else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return f1 >= 0.6, {"true": len(ps), "found": len(found), "matched": tp, "f1": f1}
    if task == "raster_count":
        n_true = len(_particles("Au_on_holey_carbon", *params["region_nm"]))
        n = int((result or {}).get("count", -1))
        err = abs(n - n_true) / max(n_true, 1)
        return err <= 0.15, {"true": n_true, "count": n, "relative_error": err}
    raise KeyError(task)


def load_skills(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.py")):
        spec = importlib.util.spec_from_file_location("skill_" + f.stem, str(f))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        meta = getattr(mod, "SKILL", None)
        if meta and hasattr(mod, "run"):
            out[meta.get("task", meta.get("name"))] = mod
    return out


def evaluate(folder, seeds=(1, 2, 3), tasks=None, port=7524, log=print):
    m = connect(port)
    skills = load_skills(folder)
    res = {}
    for task in tasks or TASKS:
        mod = skills.get(task)
        if mod is None:
            res[task] = {"score": 0.0, "note": "no skill"}
            log("%-20s no skill" % task)
            continue
        runs = []
        for seed in seeds:
            params, truth = prepare(m, task, seed)
            t0 = time.time()
            try:
                out, err = mod.run(m, **params), None
            except Exception as ex:
                out, err = {}, repr(ex)
            dt = time.time() - t0
            ok, det = check(m, task, params, truth, out)
            runs.append(dict(seed=seed, ok=bool(ok), seconds=round(dt, 1), error=err, **det))
            log("%-20s seed %d  %s  %.1f s  %s" % (task, seed, "ok  " if ok else "FAIL", dt, json.dumps(det, default=float)))
        rate = float(np.mean([r["ok"] for r in runs]))
        mean_t = float(np.mean([r["seconds"] for r in runs]))
        res[task] = {"score": rate / (1 + mean_t / 300.0), "success_rate": rate, "mean_seconds": mean_t, "runs": runs}
    total = float(np.mean([res.get(t, {"score": 0.0})["score"] for t in TASKS]))
    return {"score": total, "tasks": res}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Score a folder of generated skills (challenge 3.13) on the TEM twin.")
    ap.add_argument("folder")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--tasks", nargs="*", choices=TASKS)
    ap.add_argument("--port", type=int, default=7524)
    a = ap.parse_args(argv)
    r = evaluate(a.folder, range(a.first_seed, a.first_seed + a.seeds), a.tasks, a.port)
    print("\nscore %.3f" % r["score"])
    Path(a.folder, "result.json").write_text(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
