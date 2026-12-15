"""Development runner: prepare a specimen like the test, run the pipeline with ground-truth checkpoints after every
stage, then score it with the challenge's own scoring. Ground truth is printed here only; the pipeline never sees it.

    source zone_axis/env.sh && $PY zone_axis/dev_run.py --sample MgO_small_cubes --seed 11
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
    truth0 = za.prepare(m, a.sample, a.seed)
    cfg.get_value("twin.lod=" + ("meso" if a.fast else "auto"))
    print("PREPARED %s seed %d: eucZ %.2f um" % (a.sample, a.seed, truth0["eucentricZ_um"]))

    def cp(name, sc):
        print("   >>> TRUTH after %-22s %s" % (name, truth_line(m, a.sample)))

    t0 = time.time()
    res = run_pipeline(m, a.sample, str(out), log=print, checkpoint=cp)
    secs = time.time() - t0
    r = za.score_sample(m, a.sample, res, secs)
    print("\nSCORE", json.dumps(r, default=float))
    print("stage times", res["stages"], "| frames", res["frames"])
    (out / ("result_seed%d.json" % a.seed)).write_text(json.dumps({"score": r, "res": res}, default=float, indent=1))


if __name__ == "__main__":
    main()
