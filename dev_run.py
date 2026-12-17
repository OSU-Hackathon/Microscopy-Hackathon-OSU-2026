"""Development runner: prepare a specimen like the test, run the pipeline with ground-truth checkpoints after every
stage, then score it with the challenge's own scoring. Ground truth is printed here only; the pipeline never sees it.

    MLM3=/path/to/MLM3_Challenges TWIN_PORT=7524 python dev_run.py --sample MgO_small_cubes --seed 11
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("MLM3", str(HERE.parent / "MLM3_Challenges")))

from mlm3 import zone_axis as za  # noqa: E402
from zalib.pipeline import run_pipeline  # noqa: E402


def truth_line(m, sample):
    cfg = m.service.autoscript.server.configuration
    t = json.loads(cfg.get_value("twin.metrics"))
    last = json.loads(cfg.get_value("twin.mtruth")).get("last") or {}
    s = "eucZ %+.3f um | true defocus %+.0f nm (Scherzer %.0f)" % (t["eucentricZ_um"], t["defocus_nm"], t["scherzer_nm"])
    if last.get("kind") == "image":
        cx, cy = last["centre_nm"]
        field = last["field_nm"]
        sp = za.ms.build(sample)
        tt = sp.truth(cx - field, cy - field, cx + field, cy + field)
        ps = [p for p in tt.get("particles") or [] if za.ms.material(p["material"]).kind == "crystal"]
        if ps:
            q = min(ps, key=lambda p: math.hypot(p["x_nm"] - cx, p["y_nm"] - cy))
            d = math.hypot(q["x_nm"] - cx, q["y_nm"] - cy)
            s += " | nearest crystal %.0f nm from centre (%.2f field, field %.0f nm, %s)" % (d, d / field, field, q["material"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="MgO_small_cubes")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=str(Path.home() / "mlm3" / "runs" / "dev"))
    ap.add_argument("--fast", action="store_true", help="twin.lod=meso (no atoms; fast development)")
    a = ap.parse_args()
    m = za.connect(port=int(os.environ.get("TWIN_PORT", 7524)))
    cfg = m.service.autoscript.server.configuration
    out = Path(a.out) / a.sample
    out.mkdir(parents=True, exist_ok=True)
    from autoscript_tem_microscope_client.structures import Point
    for k in ("beam_tilt", "gun_tilt", "gun_shift", "image_shift"):              # za.prepare leaves these (and the stigmator and the
        setattr(m.optics.deflectors, k, Point(0, 0))              # C2 position) as the last run set them: start like
    m.optics.stigmators.condenser_stigmator = Point(0, 0)         # a freshly started twin
    m.optics.aperture_mechanisms.C2.position = Point(0, 0)
    from autoscript_tem_microscope_client.structures import Variant
    for prm in m.optics.alignments.get_available_parameters():
        if "pivot" in prm.element.lower():
            m.optics.alignments.write_parameter(prm, Variant(value_double=0.0))
    truth0 = za.prepare(m, a.sample, a.seed)
    cfg.get_value("twin.lod=" + ("meso" if a.fast else "auto"))
    print("PREPARED %s seed %d: eucZ %.2f um" % (a.sample, a.seed, truth0["eucentricZ_um"]))

    def cp(name, sc):
        line = truth_line(m, a.sample)
        if name[0] in "12":
            t = json.loads(cfg.get_value("twin.metrics"))
            line += " | gun tilt %.4f, walk %.0f nm/unit, beam shift %.4f, gun shift %.4f, C2 stig %.4f, pivots %.3f/%.3f, rot. centre %.2f mrad" % (
                t["gunTilt"], t["intensityWalk_nm"], t["beamShift"], t["gunShift"], t["c2Stig"], t["pivotX"], t["pivotY"],
                t["rotationCentre_mrad"])
        if name[0] in "567":
            t = json.loads(cfg.get_value("twin.metrics"))
            line += " | rot. centre %.2f mrad" % t["rotationCentre_mrad"]
            obj, d = za.object_at_centre(m, a.sample)
            if obj is not None:
                p = sc.pos
                mis, uvw = za.zone_misorientation(obj["R"], obj["structure"], math.degrees(p.a), math.degrees(p.b))
                line += " | particle %.3f field, misorientation %.1f mrad %s" % (d, mis, uvw)
        print("   >>> TRUTH after %-22s %s" % (name, line))
        if name[0] in "37":
            last = json.loads(cfg.get_value("twin.mtruth")).get("last") or {}
            if last.get("kind") == "image":
                cx, cy = last["centre_nm"]
                pos = sc.pos
                tt = za.ms.build(a.sample).truth(cx - 60, cy - 60, cx + 60, cy + 60)
                for q in sorted(tt.get("particles") or [], key=lambda q: math.hypot(q["x_nm"] - cx, q["y_nm"] - cy)):
                    if za.ms.material(q["material"]).kind != "crystal":
                        continue
                    R = q.get("orientation_matrix")
                    mis = za.zone_misorientation(R, za.ms.material(q["material"]).structure, math.degrees(pos.a),
                                                 math.degrees(pos.b))[0] if R is not None else float("nan")
                    print("       crystal at (%+.1f, %+.1f) nm from the centre, size %s, %.1f mrad from its zone axis now"
                          % (q["x_nm"] - cx, q["y_nm"] - cy, q.get("size_nm"), mis))

    t0 = time.time()
    res = run_pipeline(m, a.sample, str(out), log=print, checkpoint=cp)
    secs = time.time() - t0
    r = za.score_sample(m, a.sample, res, secs)
    print("\nSCORE", json.dumps(r, default=float))
    print("stage times", res["stages"], "| frames", res["frames"])
    (out / ("result_seed%d.json" % a.seed)).write_text(json.dumps({"score": r, "res": res}, default=float, indent=1))


if __name__ == "__main__":
    main()
