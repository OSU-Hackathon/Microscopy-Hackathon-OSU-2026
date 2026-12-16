"""Prior checks before each stage (consolidation; Xiangchao's check_state, adapted).

Before a stage runs, the column must be in the state the stage assumes. Each check reads the state, corrects what is
off, and logs a one-line report:
  - projector in imaging, fluorescent screen up, beam stop out, beam unblanked;
  - C2 aperture inserted with the size stage 1 chose (70 um);
  - before the particle search only: the beam current on the screen at the reference condition recorded right after
    the column alignment (same magnification, spot and intensity), within +-25 %. A larger change means the gun or
    the condenser moved (on a real column: emission drift, an aperture knocked): the column alignment is run again
    once. Not before the zone-axis or HRTEM stages: the magnification change it needs kicks the centred particle.
"""
from __future__ import annotations

import time

from autoscript_tem_microscope_client.enumerations import ProjectorMode

TOL_CURRENT = 0.25


def _c2_name(m):
    try:
        mech = m.optics.aperture_mechanisms.get_mechanism("C2")
        return None if mech.aperture is None else str(mech.aperture.name)
    except Exception:
        return "?"


def record_reference(sc, col):
    """The reference beam current: screen in, at the present magnification, spot and intensity (call right after the
    column alignment, beam spread)."""
    m = sc.m
    try:
        col.screen_in()
        cur = col.current(3)
    finally:
        try:
            m.detectors.screen.retract()
        except Exception:
            pass
    sc.state_ref = dict(mag=sc.mag, spot=m.optics.spot_size_index, intensity=float(m.optics.intensity), current=cur,
                        c2=_c2_name(m))
    sc.log("state reference", current_pA=round(cur * 1e12, 2), mag=sc.mag, spot=sc.state_ref["spot"],
           intensity=round(sc.state_ref["intensity"], 3), c2=sc.state_ref["c2"])
    return sc.state_ref


def check_state(sc, col, stage: str, current=False, realign=None):
    """Prior check before `stage`; corrections are applied and reported. current: compare the beam current with the
    reference (see module notes); realign: callable run once if it is off by more than TOL_CURRENT. Returns the
    report (dict); never raises (a check must not stop the run)."""
    m = sc.m
    t0 = time.time()
    rep = {}
    try:
        if m.optics.projector_mode != ProjectorMode.IMAGING:
            rep["projector"] = "-> imaging"
            m.optics.projector_mode = ProjectorMode.IMAGING
            v = getattr(sc, "img_is", None)
            if v is not None:
                from autoscript_tem_microscope_client.structures import Point
                m.optics.deflectors.image_shift = Point(float(v[0]), float(v[1]))
        try:
            if "retract" not in str(m.optics.beam_stopper.insertion_state).lower():
                m.optics.beam_stopper.retract()
                rep["beam_stop"] = "-> retracted"
        except Exception:
            pass
        try:
            if "retract" not in str(m.detectors.screen.position).lower():
                m.detectors.screen.retract()
                rep["screen"] = "-> retracted"
        except Exception:
            pass
        try:
            if m.optics.is_beam_blanked:
                m.optics.unblank()
                rep["blank"] = "-> unblanked"
        except Exception:
            pass
        ref = getattr(sc, "state_ref", None)
        c2 = _c2_name(m)
        rep["C2"] = c2
        if ref is not None and ref.get("c2") not in (None, "?") and c2 != ref["c2"]:
            rep["C2"] = "%s (expected %s)" % (c2, ref["c2"])
            try:
                col.select_c2()
                rep["C2"] += " -> reselected"
            except Exception as e:                       # noqa: BLE001
                rep["C2"] += " (not corrected: %s)" % e
        if current and ref is not None:
            keep = dict(mag=sc.mag, spot=m.optics.spot_size_index, intensity=float(m.optics.intensity))
            try:
                sc.set_mag(ref["mag"])
                m.optics.spot_size_index = ref["spot"]
                m.optics.intensity = ref["intensity"]
                col.screen_in()
                cur = col.current(3)
            finally:
                try:
                    m.detectors.screen.retract()
                except Exception:
                    pass
                m.optics.spot_size_index = keep["spot"]
                m.optics.intensity = keep["intensity"]
                sc.set_mag(keep["mag"])
            ratio = cur / max(ref["current"], 1e-15)
            rep["current_ratio"] = round(ratio, 3)
            if abs(ratio - 1.0) > TOL_CURRENT and realign is not None:
                rep["realign"] = True
                sc.log("state check: beam current off the reference: column alignment again", stage=stage,
                       ratio=round(ratio, 3))
                realign()
                record_reference(sc, col)
    except Exception as e:                               # noqa: BLE001
        rep["error"] = repr(e)
    rep["secs"] = round(time.time() - t0, 2)
    sc.log("state check", stage=stage, **rep)
    return rep
