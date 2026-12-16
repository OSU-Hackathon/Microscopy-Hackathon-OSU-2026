from common import *
import zone_axis_solution as Z
from tem_twin3.multiscale import fields as fl
cfg.get_value("twin.lod=meso"); cfg.get_value("twin.camlog=reset")
r = Z.ZoneAxisRun(m, "MgO_small_cubes", OUT + "\\probe_c")
r.cal = {"i0": 0.48043, "k": 2.644e-5, "side": 1.0}
r.ensure_particle(); r.spot_chain()
obj0, _ = za.object_at_centre(m, "MgO_small_cubes"); pid = obj0.get("id")
rows = []
for a_ in (-1.0, -0.5, 0.0, 0.5, 1.0):
    for b_ in (-1.0, -0.5, 0.0, 0.5, 1.0):
        r.walk_tilt(a_, b_)
        r.recentre(120_000, tol=0.03, passes=4); r.spot_chain(r.part_off); r.screen(False)
        res = r.nbd_pattern(); L = last()
        obj, dist = za.object_at_centre(m, "MgO_small_cubes"); A, B = r.tilts()
        beam = (fl.stage_rotation(A, B) @ np.asarray(obj["R"])).T @ np.array([0.0, 0.0, 1.0])
        mis = za.zone_misorientation(obj["R"], obj["structure"], A, B)
        if res is None:
            print("no pattern", a_, b_, flush=True); continue
        name = "pats2\\p_a%+.1f_b%+.1f.npy" % (a_, b_); np.save(name, res[0])
        rows.append(dict(file=name, a=A, b=B, mrad_px=res[1], mis=mis[0], uvw=mis[1], beam_crystal=beam.tolist(), same=obj.get("id") == pid, spots=L.get("spots")))
        print(a_, b_, "mis %.1f" % mis[0], "beam_xtal", np.round(beam, 4), "same", obj.get("id") == pid, "spots", L.get("spots"), flush=True)
json.dump(rows, open("pats2\\index.json", "w"), default=str, indent=1)
print("camlog", camlog())
r.imaging(120_000)
