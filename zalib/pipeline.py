"""The sequential pipeline. `checkpoint(name, scope)` is an optional development hook (dev_run.py uses it to print
the twin's ground truth after each stage); the solution passes none."""
from __future__ import annotations

import time
import traceback

from autoscript_tem_microscope_client.enumerations import ProjectorMode
from autoscript_tem_microscope_client.structures import Point

from . import stages as S
from .checks import check_state, record_reference
from .align import Column
from .index import core_for, lattices_for
from .nanobeam import NanoBeam
from .scope import Scope


N_PARTICLES = 4          # particles tried before the picture is taken anyway
N_NEEDLES = 3            # the same for needles


def run_pipeline(m, sample: str, out_dir: str, log=print, checkpoint=None) -> dict:
    sc = Scope(m, log=log)
    S.set_profile(sample)                                    # what a particle of this specimen looks like
    cal = S.Calib(sc)
    cp = checkpoint or (lambda name, sc: None)
    res = {"images": [], "stages": {}}

    def stage(name, fn, *a, **k):
        """One stage: timed, and a failure inside it is logged with its traceback and does not stop the run (the
        final image must still be taken)."""
        t = time.time()
        try:
            out = fn(*a, **k)
        except Exception as e:                               # noqa: BLE001
            out = None
            res.setdefault("errors", []).append({"stage": name, "error": repr(e)})
            sc.log("stage failed", stage=name, error=repr(e))
            log(traceback.format_exc())
            try:                                             # back to a safe imaging state
                m.optics.projector_mode = ProjectorMode.IMAGING
                v = getattr(sc, "img_is", None)              # (the pattern-centring value is for diffraction only)
                if v is not None:
                    m.optics.deflectors.image_shift = Point(float(v[0]), float(v[1]))
                m.detectors.screen.retract()
            except Exception:
                pass
        res["stages"][name] = round(time.time() - t, 1)
        cp(name, sc)
        return out

    stage("0_safe_start", S.safe_start, sc)
    # 1: column alignment by screen current, in the order of the twin's alignment procedure (SOP 6, 8, 9, 10): gun
    # tilt, C2 aperture and beam shift, gun shift, condenser astigmatism. About 15 s.
    col = Column(sc)
    stage("1_align_column", col.run)
    stage("1b_state_reference", record_reference, sc, col)
    # 2: height (SOP 12). At the start the specimen can be tens of um from focus; the walk under tilt at 9.5 and
    # 23 kx (with contrast defocus) brings it to the eucentric height within a few tens of nm.
    stage("2_eucentric_height", S.eucentric_height, sc, cal)
    stage("2a_beta_axis", S.beta_axis, sc, cal)       # (consolidation) a beta axis off the eucentric height
    # what needs the eucentric focus: the beam again (centre, crossover), pivot points (SOP 13)
    stage("2b_align_after_height", col.after_height)
    # 3-6 for up to four particles: a blob that holds more than one crystal, or a crystal far from any zone axis
    # (it does not lie flat), is left for another one
    def recentre():
        if sc.beta_pending_m() > 100e-9:
            # (consolidation) a non-eucentric beta axis: the stage catch-up for the tilts made in diffraction is good
            # to ~0.6-1.0 of the move (the stage's gain), so look at 94 kx first (a 640 nm field)
            S.recenter(sc, cal, 94000)
        return S.recenter_fine(sc, cal, S.look_mag(sc), tol=0.12) is True
    nb = NanoBeam(sc, col, recentre=recentre)
    nb.core = core_for(sample)                      # (consolidation) FeOx: the core's axes count
    nb.lattices = lattices_for(sample)                # the indexed fallback (Xiangchao): phases by specimen name
    def compact_search():
        found = False
        for attempt in range(N_PARTICLES):
            # prior check (state, and the beam current against the reference; the column again once if it moved)
            check_state(sc, col, "particle search", current=True, realign=col.run)
            # 3: find a particle and centre it, refining at 94, 200 and 330 kx (search again elsewhere if it is lost)
            found = stage("3_find_and_centre" + ("" if attempt == 0 else "_%d" % attempt), S.find_and_centre, sc, cal)
            if not found:
                sc.log("no particle centred")
                break
            # 4: fine height on the particle (SOP 17: focus at high magnification): the walk at 23 kx leaves ~20 nm
            # (consolidation) for every particle: another one sits at another height (a second particle imaged with
            # the first one's height was 13 nm out of focus, focus factor 0.87), and the zone-axis tilts move a
            # particle off its height out from under the 12 nm beam
            stage("4_fine_height" + ("" if attempt == 0 else "_%d" % attempt), S.fine_height, sc, cal)
            # 5/6: nano-beam diffraction on the particle (rotation centre from the pattern, SOP 14), zone-axis tilt.
            # The beam is aimed at the particle where the camera sees it, so the stage only moves when it is far off.
            nb.last_attempt = attempt == N_PARTICLES - 1
            check_state(sc, col, "zone axis")
            res["zone_axis"] = stage("5_6_zone_axis" + ("" if attempt == 0 else "_%d" % attempt), nb.run)
            res["patterns"] = nb.n_patterns
            if nb.status == "ok" or nb.last_attempt:
                break                                        # aligned, or the last one: its picture is taken as it is
            sc.log("particle given up", reason=nb.status, attempt=attempt)   # a cluster, or no zone axis within reach
            sc.set_mag(46000)                                # a whole field away (the stage moves 0.5-1.0 of what it is
            sc.move_xy_rel(1.3 * S.field_width(sc), 0.0)     # asked: less would leave this particle in the next search)
        return found

    needle_first = bool(S.PROFILE.get("needle_first"))
    found = False if needle_first else compact_search()
    needle = None
    if not found:
        # no compact particle anywhere: needles or rods (a straight dark line many times longer than wide). Its
        # midpoint is centred, the zone axis found by rotating about its long axis, the midpoint centred again (to a
        # few nm at 23 kx), and the picture taken as for any particle
        from . import needle as N
        tried = []                                           # (consolidation) needles given up: not picked again
        last = None                                          # (needle, stage position) of the last one given up
        moves = [(0.7, 0.0), (0.0, 0.7), (-1.4, 0.0)]       # fields: away from it, then elsewhere if nothing there
        for attempt in range(N_NEEDLES):
            needle = stage("3n_centre_needle" + ("" if attempt == 0 else "_%d" % attempt), N.centre_needle, sc, cal,
                           avoid=tried)
            k = 1
            while needle is None and last is not None and k < len(moves):
                # (consolidation) no needle in this field: another field (a run gave up its needle, found an empty
                # field and ended on no particle at all)
                sc.move_xy_rel(moves[k][0] * S.field_width(sc), moves[k][1] * S.field_width(sc))
                k += 1
                needle = stage("3n_centre_needle_%d_%d" % (attempt, k), N.centre_needle, sc, cal, avoid=tried)
            if needle is None and last is not None:
                # none found: back to the last needle (its picture is taken as it is)
                sc.log("needle: no other needle found; back to the last one")
                p = last[1]
                sc.move_xy(p.x, p.y)
                sc.tilt_to(a=p.a, b=p.b)
                needle = last[0]
                break
            if needle is None:
                break
            # height on every needle tried: another one sits at another height, and the zone-axis tilts then carry
            # it out of the field. The height walk is along one direction (alpha): a band across the 330 kx frame
            # has a sharp position across itself, and the carbon around it gives the rest
            # (consolidation) the 330 kx fine height of the compact particles, on the needle's midpoint: on five
            # needle specimens it read the true height to < 1 nm; the 23 kx walk across the needle
            # (N.needle_height) was 8-13 nm off either way and left needles 15-19 nm out of focus
            stage("4n_fine_height" + ("" if attempt == 0 else "_%d" % attempt), S.fine_height, sc, cal)
            sc.set_mag(N.NEEDLE_MAG)
            nb.last_attempt = attempt == N_NEEDLES - 1       # (consolidation) the fallback fit on the last one only
            res["zone_axis"] = stage("5_6_needle_zone_axis" + ("" if attempt == 0 else "_%d" % attempt),
                                     nb.run_needle, needle)
            res["patterns"] = nb.n_patterns
            if nb.status == "ok" or attempt == N_NEEDLES - 1:
                break
            sc.log("needle given up", reason=nb.status, attempt=attempt)
            tried.append(needle)
            last = (needle, sc.pos)
            sc.set_mag(N.NEEDLE_MAG)
            sc.move_xy_rel(moves[0][0] * S.field_width(sc), moves[0][1] * S.field_width(sc))
        if needle is not None:
            stage("6n_centre_needle", N.centre_needle, sc, cal, needle, 8.0, 5, confirm=True)
            path, _ = stage("7_hrtem", S.hrtem, sc, out_dir, sample) or (None, None)
            if path:
                res["images"].append(path)
    if needle is None and needle_first:
        sc.log("no needle found; the compact-particle search instead")
        found = compact_search()
    if found:
        spec = getattr(sc, "crystal_spec_m", None)
        done = False
        if spec is not None:
            # the aligned crystal sat under the beam: bring that point of the picture to the centre (image shift)
            sc.set_mag(S.look_mag(sc))
            cam = S.specimen_to_picture(cal.get(512), spec)
            done = stage("6b_centre_crystal", S.shift_image, sc, cam)
            if done:
                # verification frame: is a particle where the picture will be taken?
                ok = stage("6c_verify_centre", S.verify_centre, sc) is not False
                if not ok:
                    # (consolidation) the diffraction placed the aligned crystal here; a blob farther off is likely a
                    # neighbour (dense fields of small cubes: the stage re-centring hopped between three and centred
                    # the wrong one, 81 mrad off). Only a blob within 0.6 of a particle size (at least 8 nm) is
                    # centred: the same particle, a few nm better (20 nm took a neighbour 18 nm off, 78 mrad). The
                    # diffraction place is good to ~10 nm, the score allows ~43 nm.
                    r_nm = max(8.0, 0.6 * float(getattr(sc, "particle_size_nm", None) or 12.0))
                    stage("6c_centre_near", S.centre_with_image_shift, sc, max_r_frac=r_nm / 174.0)
        if not done:
            # no crystal position from the beam: centre the blob seen in the image instead
            stage("6b_recenter", S.recenter_fine, sc, cal, S.look_mag(sc))
            stage("6c_centre_image_shift", S.centre_with_image_shift, sc)
    # 7: HRTEM at Scherzer defocus relative to eucentric focus
    if needle is None:
        check_state(sc, col, "HRTEM")
        path, _ = stage("7_hrtem", S.hrtem, sc, out_dir, sample) or (None, None)
        if path:
            res["images"].append(path)
    res["frames"] = sc.n_frames
    res["alignment"] = col.info
    res["log"] = sc.history
    return res
