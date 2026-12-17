"""Scratch wrapper: consolidated/solution.py unchanged, except Column.pivot_points.

Same procedure, solves and tolerances as zalib/align.py pivot_points. Only change: before each cheap BeamTrack
measurement the tracker's starting estimate is set to where the beam is predicted to be (the -w measurement at the
mirror image of the +w one, each move about the midpoint of the last pair, and a w/5 probe first to predict the
full wobble). Without it the -w measurement starts 2d away from the beam, leaves the flank and costs a full sweep
(up to 300 screen-current readings). A wrong prediction still falls back to the full sweep, so precision is unchanged.
PIVOT=orig in the environment keeps the original (for comparison runs). Logs the number of full sweeps.
"""
import sys, os, time
from pathlib import Path
import numpy as np

SOL = Path(__file__).resolve().parents[2]        # consolidated/
sys.path.insert(0, str(SOL))
import importlib.util                      # noqa: E402
from zalib import align as A               # noqa: E402

_spec = importlib.util.spec_from_file_location("cons_solution", str(SOL / "solution.py"))
_sol = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sol)

_orig_beam = A.Column.beam
_SWEEPS = [0]


def _beam(self, passes=2):
    _SWEEPS[0] += 1
    return _orig_beam(self, passes)


def pivot_points(self, w=0.5e-3, w_fine=2.5e-3, hp=0.3, tol_nm=1.0):
    ref = getattr(self, "_ref", None)
    if ref is None:
        raise A.AlignError("pivot points: no reference beam")
    m, sc, defl = self.m, self.sc, self.defl
    t0, n0, s0 = time.time(), self.n_cur, _SWEEPS[0]
    self.screen_in()
    m.optics.intensity = float(ref["v"])
    track = ref["track"]
    mid = [track.measure()]                          # the beam's centring value at the untilted beam
    bt0 = np.array([defl.beam_tilt.x, defl.beam_tilt.y], float)
    nm = ref["scale"] * 1e9

    def move(axis, w, guess=None):
        """As the original: half the beam's movement between +w and -w of beam tilt. guess: the expected half
        movement (beam-shift m) to start the +w measurement from."""
        e = np.zeros(2)
        e[axis] = w
        c_mid = mid[0]
        defl.beam_tilt = A.Point(*(bt0 + e))
        track.c = c_mid + (np.zeros(2) if guess is None else np.asarray(guess, float))
        cp = track.measure()
        defl.beam_tilt = A.Point(*(bt0 - e))
        track.c = c_mid - (cp - c_mid)               # by symmetry about the untilted position
        cm = track.measure()
        defl.beam_tilt = A.Point(*bt0)
        mid[0] = 0.5 * (cp + cm)
        track.c = mid[0].copy()
        return (cp - cm) / 2

    out = {}
    for axis in (0, 1):
        get, set_ = self._pivot(axis)
        p0 = get()
        probe = move(axis, 0.2 * w)                   # small wobble: stays on the flanks; predicts the full one
        d = move(axis, w, guess=probe * 5.0)
        d_start = float(np.hypot(*d) / (w * 1e3) * nm)
        cols = []
        for e in ((hp, 0.0), (0.0, hp)):
            set_(p0 + np.array(e))
            cols.append((move(axis, w, guess=d) - d) / hp)
        K = np.array(cols).T
        if abs(np.linalg.det(K)) < 1e-30 or np.linalg.cond(K) > 20:
            set_(p0)
            raise A.AlignError("pivot points: no clear response (%s)" % "xy"[axis])
        p = p0 - np.linalg.solve(K, d)
        set_(p)
        for _ in range(2):
            d = move(axis, w_fine, guess=np.zeros(2))  # corrected: little movement expected
            if np.hypot(*d) / (w_fine * 1e3) * nm < tol_nm:
                break
            p = p - np.linalg.solve(K * (w_fine / w), d)
            set_(p)
        out["xy"[axis]] = (d_start, float(np.hypot(*d) / (w_fine * 1e3) * nm))
    c = track.measure()
    self.set_bs(c + ref["walk"] * (ref["v0"] - ref["v"]))
    self.info["pivot_points"] = dict(move_nm_per_mrad=out)
    sc.log("pivot points", move_nm_per_mrad_x=np.round(out["x"], 2), move_nm_per_mrad_y=np.round(out["y"], 2),
           secs=round(time.time() - t0, 2), current_readings=self.n_cur - n0, full_sweeps=_SWEEPS[0] - s0,
           variant="predicted")
    return out


_orig_pivot = A.Column.pivot_points


def pivot_orig_logged(self, *a, **k):
    s0 = _SWEEPS[0]
    out = _orig_pivot(self, *a, **k)
    self.sc.log("pivot sweeps", full_sweeps=_SWEEPS[0] - s0, variant="original")
    return out


def pivot_paired(self, *a, **k):
    """Both methods from the same state: the original first (timed, its result discarded), everything it touched
    put back, then the predicted one (its result kept)."""
    m, defl, ref = self.m, self.defl, self._ref
    getters = [self._pivot(ax) for ax in (0, 1)]
    pv = [g() for g, _ in getters]
    bt = (float(defl.beam_tilt.x), float(defl.beam_tilt.y))
    bs = self.bs().copy()
    inten = float(m.optics.intensity)
    tr = ref["track"]
    tr_state = (tr.c.copy(), tr.pl, tr.flanks)
    t0, n0, s0 = time.time(), self.n_cur, _SWEEPS[0]
    err = None
    try:
        out_o = _orig_pivot(self, *a, **k)
    except A.AlignError as e:
        out_o, err = None, str(e)
    t_o, n_o, sw_o = time.time() - t0, self.n_cur - n0, _SWEEPS[0] - s0
    for (_, set_), p in zip(getters, pv):                    # back to the starting state
        set_(p)
    defl.beam_tilt = A.Point(*bt)
    m.optics.intensity = inten
    self.set_bs(bs)
    tr.c, tr.pl, tr.flanks = tr_state
    self.sc.log("PAIRED original", secs=round(t_o, 2), current_readings=n_o, full_sweeps=sw_o, error=err,
                move_nm_per_mrad=None if out_o is None else {k2: np.round(v, 2).tolist() for k2, v in out_o.items()})
    self.sc.log("PAIRED restored", pivots=[np.round(p, 4).tolist() for p in pv], now=[np.round(g(), 4).tolist() for g, _ in getters])
    return pivot_points(self, *a, **k)


A.Column.beam = _beam
A.Column.pivot_points = {"orig": pivot_orig_logged, "paired": pivot_paired}.get(os.environ.get("PIVOT"), pivot_points)


def run(microscope, sample, out_dir):
    return _sol.run(microscope, sample, out_dir)
