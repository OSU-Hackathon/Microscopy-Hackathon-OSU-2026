"""Goniometer and zone-axis geometry (no microscope calls).

Stage convention (double-tilt holder): specimen -> beam frame R = rot_y(beta) @ rot_x(alpha), the same as the scorer.
A zone axis seen in the beam frame as the unit vector v (v_z > 0) is described by its beam-frame tilt
t = (atan2(v_x, v_z), atan2(v_y, v_z)) in mrad: that is what the CNN predicts from a diffraction pattern.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def stage_R(alpha_deg, beta_deg):
    return rot_y(math.radians(beta_deg)) @ rot_x(math.radians(alpha_deg))


def tilts_aligning(a_spec):
    """(alpha, beta) in degrees that bring the specimen-frame direction a_spec onto the beam (+z), choosing the sign
    of a_spec that needs the smaller tilts. rot_x(al) zeroes y (al = atan2(a_y, a_z)), then rot_y(be) zeroes x."""
    best = None
    for sgn in (1, -1):
        a = sgn * np.asarray(a_spec, float)
        a = a / np.linalg.norm(a)
        al = math.atan2(a[1], a[2])
        r = math.hypot(a[1], a[2])
        be = math.atan2(-a[0], r)
        cand = (math.degrees(al), math.degrees(be))
        if best is None or abs(cand[0]) + abs(cand[1]) < abs(best[0]) + abs(best[1]):
            best = cand
    return best


def new_tilts_from_beam_tilt(alpha_deg, beta_deg, t_mrad):
    """Stage tilts that put the zone axis seen at beam-frame tilt t (mrad) onto the beam."""
    tx, ty = t_mrad[0] * 1e-3, t_mrad[1] * 1e-3
    v = np.array([math.tan(tx), math.tan(ty), 1.0])
    a_spec = stage_R(alpha_deg, beta_deg).T @ v
    return tilts_aligning(a_spec)


def axis_set(max_index):
    out = []
    for uvw in itertools.product(range(-max_index, max_index + 1), repeat=3):
        if not any(uvw) or math.gcd(*[abs(v) for v in uvw]) != 1:
            continue
        # one of each +/- pair
        first = next(v for v in uvw if v != 0)
        if first > 0:
            out.append(uvw)
    return np.array(out, float)


def nearest_axis(Rc, A, alpha_deg, beta_deg, axes):
    """Nearest zone axis among axes (rows uvw): (angle mrad, uvw, beam-frame tilt t (mrad, 2))."""
    D = axes @ np.asarray(A, float)                       # direct-space vectors (crystal Cartesian), rows
    V = (stage_R(alpha_deg, beta_deg) @ np.asarray(Rc, float) @ D.T).T
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V *= np.sign(V[:, 2:3] + 1e-12)
    k = int(np.argmax(V[:, 2]))
    v = V[k]
    ang = math.acos(min(1.0, v[2])) * 1e3
    t = np.array([math.atan2(v[0], v[2]), math.atan2(v[1], v[2])]) * 1e3
    return ang, axes[k].astype(int).tolist(), t
