"""
SEM specimens of the challenge harness: the SAME specimens as EDMORE's SEM twin (sem_twin/specimen.py), so the
harness and the twin show the same sample at the same stage position and seed.

Twin stubs (world coordinates of the twin: stub centres at stage x = 45, 65, 85, 105 mm, y = 65 mm):

``gold_on_carbon``    gold nanoparticles (5-60 nm, some clusters) on carbon: the resolution standard (S1)
``tin_balls``         tin balls (7 nm - 8 um) on carbon: 3-D, several micrometres of relief (S2-a, S2-b)
``paper``             handmade silk paper: a fibre network with about 60 um of relief and striations down to
                      ~10 nm (S2-c, S2-d); images like the SEM gallery of The Paper Project
                      (https://paperproject.org/semgallery/semgallery4c.html)
``calibration_grid``  Si squares of 10 um pitch with a 500 nm dot array

Height and material come from the twin's specimen model; the secondary-electron yield (incl. edge effect and
interaction range), the backscatter coefficient and the surface normals are computed as in the twin's imaging
(sem_twin/imaging.py). The harness then forms the image with its own probe (wave-optical, depth-resolved: every
pixel blurred by the probe at its own defocus), scan, drift and noise model.

``tin_balls_3d`` is the harness's earlier procedural specimen (tin spheres on a tilted, undulating silicon
surface), kept for comparison.

Maps returned by ``render``: ``se`` (secondary-electron yield), ``eta`` (backscatter coefficient), ``nx``, ``ny``,
``nz`` (surface normal), ``h`` (height above the stage plane, um) and ``material`` (0 substrate, 1 particle /
sphere / fibre, 2 gold).
"""
from __future__ import annotations

import math

import numpy as np

MATERIALS = {  # SE yield (relative), backscatter coefficient
    "carbon": (0.35, 0.06), "gold": (1.00, 0.48), "silicon": (0.30, 0.17), "tin": (0.90, 0.42),
    "silk": (0.45, 0.07)}
TWIN_STUBS = {"calibration_grid": (45.0, 65.0), "tin_balls": (65.0, 65.0), "gold_on_carbon": (85.0, 65.0),
              "paper": (105.0, 65.0),                    # stub centres (stage mm) on the twin's holder
              "spheres": (45.0, 45.0), "cubes": (65.0, 45.0), "fracture": (85.0, 45.0), "pollen": (105.0, 45.0)}
STUBS_3D = ("spheres", "cubes", "fracture", "pollen")    # fully 3-D (EDMORE sem_twin/scene3d.py)
KINDS = tuple(TWIN_STUBS) + ("tin_balls_3d", "gold_islands")
# twin material -> 0 substrate, 1 particle / fibre / grain, 2 gold (vacuum C Sn Au Si Al silk SiO2 PS Al2O3 ZrO2 AuPd MgO Cu2O)
TWIN_MATERIAL = np.array([0, 0, 1, 2, 0, 0, 1, 1, 1, 1, 1, 2, 1, 1], np.uint8)


def _hash(ix, iy, seed, salt):
    h = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ (seed * 83492791 + salt * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / float(0x1000000)


def value_noise(X, Y, scale, seed, salt):
    """Smooth noise in [-1, 1] with feature size ``scale`` (same units as X, Y)."""
    x, y = X / scale, Y / scale
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    v00, v10 = _hash(ix, iy, seed, salt), _hash(ix + 1, iy, seed, salt)
    v01, v11 = _hash(ix, iy + 1, seed, salt), _hash(ix + 1, iy + 1, seed, salt)
    return 2 * ((v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy) - 1


def _cells(x0, x1, y0, y1, cell):
    ix = np.arange(math.floor(x0 / cell), math.floor(x1 / cell) + 1)
    iy = np.arange(math.floor(y0 / cell), math.floor(y1 / cell) + 1)
    return np.meshgrid(ix, iy)


def islands(x0, x1, y0, y1, seed, density_um2, median_nm, sigma, rmin_nm, rmax_nm, salt=11):
    """Island centres (um), radii (um) and shape harmonics in a region, from a Poisson process on 0.25 um cells."""
    cell = 0.25
    IX, IY = _cells(x0, x1, y0, y1, cell)
    IX, IY = IX.ravel(), IY.ravel()
    lam = density_um2 * cell * cell
    u = _hash(IX, IY, seed, salt)
    n = np.zeros(IX.shape, int)                           # Poisson count by inversion (lam up to ~100)
    p = np.exp(-lam) * np.ones_like(u); c = p.copy()
    for k in range(1, int(lam + 6 * math.sqrt(lam) + 10)):
        n += (u > c)
        p = p * lam / k; c = c + p
    out = []
    for k in range(int(n.max(initial=0))):
        sel = n > k
        jx, jy = IX[sel], IY[sel]
        cx = (jx + _hash(jx, jy, seed, salt + 3 + 7 * k)) * cell
        cy = (jy + _hash(jx, jy, seed, salt + 5 + 7 * k)) * cell
        g = _hash(jx, jy, seed, salt + 11 + 7 * k)
        # lognormal radius from a uniform via a cheap inverse-normal
        z = math.sqrt(2) * _erfinv(2 * np.clip(g, 1e-6, 1 - 1e-6) - 1)
        r = np.clip(median_nm * np.exp(sigma * z), rmin_nm, rmax_nm) * 1e-3
        a = _hash(jx, jy, seed, salt + 13 + 7 * k) * 2 * np.pi
        out.append(np.stack([cx, cy, r, a], 1))
    if not out:
        return np.zeros((0, 4))
    A = np.vstack(out)
    m = (A[:, 0] > x0 - 0.1) & (A[:, 0] < x1 + 0.1) & (A[:, 1] > y0 - 0.1) & (A[:, 1] < y1 + 0.1)
    return A[m]


def _erfinv(y):
    a = 0.147
    ln = np.log(1 - y * y)
    t = 2 / (np.pi * a) + ln / 2
    return np.sign(y) * np.sqrt(np.sqrt(t * t - ln / a) - t)


def _rasterise_islands(cov, x, y, isl, dx):
    """Add island coverage (0..1, anti-aliased by the radius in pixels) to cov on the grid x (cols), y (rows)."""
    if len(isl) == 0:
        return
    ny, nx = cov.shape
    col = (isl[:, 0] - x[0]) / dx
    row = (y[0] - isl[:, 1]) / dx
    rp = isl[:, 2] / dx
    small = rp < 0.5                                   # below a pixel: area fraction into the nearest pixel
    ci, ri = np.round(col[small]).astype(int), np.round(row[small]).astype(int)
    ok = (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)
    np.add.at(cov, (ri[ok], ci[ok]), (np.pi * rp[small][ok] ** 2))
    big = ~small
    K = 4
    vec = big & (rp <= K)
    for j0 in range(-K - 1, K + 2):                    # vectorised over islands up to K pixels in radius
        for i0 in range(-K - 1, K + 2):
            ci = np.floor(col[vec]).astype(int) + i0
            ri = np.floor(row[vec]).astype(int) + j0
            ok = (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)
            ddx = (ci + 0.5 - col[vec]) * dx
            ddy = -(ri + 0.5 - row[vec]) * dx
            ph = np.arctan2(ddy, ddx)
            R = isl[vec, 2] * (1 + 0.15 * np.cos(2 * ph + isl[vec, 3]) + 0.1 * np.cos(3 * ph - isl[vec, 3]))
            v = np.clip((R - np.hypot(ddx, ddy)) / dx + 0.5, 0, 1)
            np.maximum.at(cov, (ri[ok], ci[ok]), v[ok])
    for k in np.nonzero(big & (rp > K))[0]:            # large islands one by one
        c0, r0, R0 = col[k], row[k], rp[k] * 1.3 + 2
        i0, i1 = max(0, int(c0 - R0)), min(nx, int(c0 + R0) + 1)
        j0, j1 = max(0, int(r0 - R0)), min(ny, int(r0 + R0) + 1)
        if i0 >= i1 or j0 >= j1:
            continue
        cc, rr = np.meshgrid(np.arange(i0, i1) + 0.5, np.arange(j0, j1) + 0.5)
        ddx, ddy = (cc - c0) * dx, -(rr - r0) * dx
        ph = np.arctan2(ddy, ddx)
        R = isl[k, 2] * (1 + 0.15 * np.cos(2 * ph + isl[k, 3]) + 0.1 * np.cos(3 * ph - isl[k, 3]))
        v = np.clip((R - np.hypot(ddx, ddy)) / dx + 0.5, 0, 1)
        cov[j0:j1, i0:i1] = np.maximum(cov[j0:j1, i0:i1], v)


class Specimen:
    def __init__(self, kind="gold_on_carbon", seed=1):
        if kind not in KINDS:
            raise ValueError("specimen: one of %s" % ", ".join(KINDS))
        self.kind, self.seed = kind, int(seed)
        self.kv = 15.0                                   # set by the microscope: the SE yield depends on it
        self.detail_nm = None                            # set by the microscope: image pixel size (nm)
        r = np.random.default_rng(self.seed * 7 + (1 if kind == "tin_balls_3d" else 0))
        tilt = math.radians(r.uniform(4, 10)); az = r.uniform(0, 2 * np.pi)
        self.slope = (math.tan(tilt) * math.cos(az), math.tan(tilt) * math.sin(az))
        self.wave = [(r.uniform(0.4, 1.2), r.uniform(25, 70), r.uniform(25, 70), r.uniform(0, 6.3), r.uniform(0, 6.3))
                     for _ in range(2)]

    # ---------------------------------------------------------------- tin balls: substrate and spheres
    def substrate(self, X, Y):
        if self.kind != "tin_balls_3d":
            return np.zeros_like(X)
        h = self.slope[0] * X + self.slope[1] * Y
        for A, L1, L2, p1, p2 in self.wave:
            h = h + A * np.sin(2 * np.pi * X / L1 + p1) * np.cos(2 * np.pi * Y / L2 + p2)
        return h

    def spheres(self, x0, x1, y0, y1):
        cell = 5.0
        IX, IY = _cells(x0 - 5, x1 + 5, y0 - 5, y1 + 5, cell)
        IX, IY = IX.ravel(), IY.ravel()
        out = []
        for k in range(3):                                  # up to 3 spheres per 5 um cell (mean 1.5)
            keep = _hash(IX, IY, self.seed, 201 + k) < (0.85, 0.45, 0.2)[k]
            jx, jy = IX[keep], IY[keep]
            cx = (jx + _hash(jx, jy, self.seed, 211 + k)) * cell
            cy = (jy + _hash(jx, jy, self.seed, 221 + k)) * cell
            g = _hash(jx, jy, self.seed, 231 + k)
            z = math.sqrt(2) * _erfinv(2 * np.clip(g, 1e-6, 1 - 1e-6) - 1)
            R = np.clip(0.6 * np.exp(0.8 * z), 0.05, 4.0)
            out.append(np.stack([cx, cy, R], 1))
        S = np.vstack(out)
        zc = self.substrate(S[:, 0], S[:, 1]) + 0.8 * S[:, 2]
        S = np.hstack([S, zc[:, None]])
        m = (S[:, 0] + S[:, 2] > x0) & (S[:, 0] - S[:, 2] < x1) & (S[:, 1] + S[:, 2] > y0) & (S[:, 1] - S[:, 2] < y1)
        return S[m]

    # ---------------------------------------------------------------- maps
    def render(self, xc, yc, dx, nx, ny, tilt_deg=0.0, rot_deg=0.0, scan_phi=0.0, force3d=False):
        """Maps on a grid of nx x ny points with spacing dx (um), centred on the beam; (xc, yc) is the specimen
        point under the beam at zero tilt and rotation; rows run towards -y. Under stage tilt / rotation (about the
        centre of the stub surface) and on the 3-D stubs, the beam is cast through the 3-D specimen
        (EDMORE sem_twin/scene3d.py) and ``h`` is the height towards the gun (um) of every point. ``scan_phi``
        (rad): the image axes turned against the stage axes (the calibrated scan rotation, as on the twin);
        ``force3d``: the 3-D path also for a flat view (the aBSD segments, as on the twin)."""
        if self.kind in STUBS_3D or (self.kind in TWIN_STUBS and (force3d or abs(tilt_deg) > 1e-6 or abs(rot_deg) > 1e-6)):
            return self._render_scene(xc, yc, dx, nx, ny, tilt_deg, rot_deg, scan_phi)
        x = xc + (np.arange(nx) - nx / 2 + 0.5) * dx
        y = yc - (np.arange(ny) - ny / 2 + 0.5) * dx
        X, Y = np.meshgrid(x, y)
        if scan_phi and self.kind in TWIN_STUBS:            # image axes turned against the stage axes
            c, s_ = math.cos(scan_phi), math.sin(scan_phi)
            U, V = X - xc, Y - yc
            X, Y = xc + c * U - s_ * V, yc + s_ * U + c * V
        x0, x1, y0, y1 = x[0], x[-1], y[-1], y[0]
        if self.kind in TWIN_STUBS:
            return self._render_twin(X, Y, x, y, dx)
        if self.kind == "gold_islands":
            cov = np.zeros((ny, nx))
            isl = islands(x0, x1, y0, y1, self.seed, 400.0, 7.0, 0.65, 1.5, 60.0)
            _rasterise_islands(cov, x, y, isl, dx)
            cov = np.clip(cov, 0, 1)
            tex = 0.12 * value_noise(X, Y, 0.006, self.seed, 1) + 0.06 * value_noise(X, Y, 0.025, self.seed, 2)
            h = 0.004 * cov
            gy, gx = np.gradient(cov, dx)
            edge = np.clip(np.hypot(gx, gy) * 0.0015, 0, 1)
            se = MATERIALS["carbon"][0] * (1 + tex) * (1 - cov) + MATERIALS["gold"][0] * cov + 0.4 * edge
            eta = MATERIALS["carbon"][1] * (1 - cov) + MATERIALS["gold"][1] * cov
            nxm, nym, nzm = np.zeros_like(X), np.zeros_like(X), np.ones_like(X)
            mat = np.where(cov > 0.5, 2, 0).astype(np.uint8)
            return dict(se=se, eta=eta, nx=nxm, ny=nym, nz=nzm, h=h, material=mat, x=x, y=y)
        # tin balls on silicon
        hs = self.substrate(X, Y)
        gy, gx = np.gradient(hs, -dx, dx) if ny > 1 and nx > 1 else (np.zeros_like(X), np.zeros_like(X))
        h = hs.copy()
        nxm, nym = -gx, -gy
        nzm = np.ones_like(X)
        mat = np.zeros(X.shape, np.uint8)
        for cx, cy, R, zc in self.spheres(x0, x1, y0, y1):
            i0 = max(0, int((cx - R - x[0]) / dx) - 1); i1 = min(nx, int((cx + R - x[0]) / dx) + 2)
            j0 = max(0, int((y[0] - (cy + R)) / dx) - 1); j1 = min(ny, int((y[0] - (cy - R)) / dx) + 2)
            if i0 >= i1 or j0 >= j1:
                continue
            ddx, ddy = X[j0:j1, i0:i1] - cx, Y[j0:j1, i0:i1] - cy
            q = R * R - ddx * ddx - ddy * ddy
            inside = q > 0
            zt = zc + np.sqrt(np.where(inside, q, 0))
            top = inside & (zt > h[j0:j1, i0:i1])
            if not top.any():
                continue
            hh = h[j0:j1, i0:i1]; hh[top] = zt[top]
            dz = np.maximum(zt - zc, 1e-6)
            nxm[j0:j1, i0:i1][top] = ddx[top] / dz[top]
            nym[j0:j1, i0:i1][top] = ddy[top] / dz[top]
            mat[j0:j1, i0:i1][top] = 1
        norm = np.sqrt(nxm ** 2 + nym ** 2 + 1)
        nxm, nym, nzm = nxm / norm, nym / norm, nzm / norm
        # gold decoration everywhere (sharp features for focus and resolution)
        cov = np.zeros((ny, nx))
        isl = islands(x0, x1, y0, y1, self.seed, 60.0, 8.0, 0.5, 2.0, 30.0, salt=31)
        _rasterise_islands(cov, x, y, isl, dx)
        cov = np.clip(cov, 0, 1)
        tex = np.where(mat == 1, 0.15 * value_noise(X, Y, 0.02, self.seed, 3), 0.05 * value_noise(X, Y, 0.05, self.seed, 4))
        # fine surface structure at every magnification (10 nm - 1 um): grains and oxide on the tin, roughness of
        # the silicon; lets an algorithm judge focus on the surface itself
        from sem_twin.paper import multiscale_noise
        fine = multiscale_noise(X, Y, dx, self.seed, 80, 0.01, 1.0, noise=value_noise)
        tex = tex + np.where(mat == 1, 0.18, 0.10) * fine
        h = h + np.where(mat == 1, 0.02, 0.005) * fine
        d_se = np.where(mat == 1, MATERIALS["tin"][0], MATERIALS["silicon"][0]) * (1 + tex)
        d_eta = np.where(mat == 1, MATERIALS["tin"][1], MATERIALS["silicon"][1])
        se = (d_se * (1 - cov) + MATERIALS["gold"][0] * cov) * np.clip(nzm, 0.15, 1) ** -0.8
        eta = d_eta * (1 - cov) + MATERIALS["gold"][1] * cov
        mat = np.where(cov > 0.5, 2, mat).astype(np.uint8)
        return dict(se=se, eta=eta, nx=nxm, ny=nym, nz=nzm, h=h, material=mat, x=x, y=y)

    # ---------------------------------------------------------------- the twin's specimens
    def world_nm(self, X, Y):
        """Twin world coordinates (nm) of specimen coordinates X, Y (um from the stub centre)."""
        cx, cy = TWIN_STUBS[self.kind]
        return (cx * 1e3 + X) * 1e3, (cy * 1e3 + Y) * 1e3

    def view(self, xc, yc, dx, nx, ny, tilt_deg=0.0, rot_deg=0.0, scan_phi=0.0):
        """The twin's scene3d.View of this field (the pivot is the centre of the stub surface)."""
        from .. import edmore
        edmore.setup()
        from sem_twin import scene3d
        cx, cy = TWIN_STUBS[self.kind]
        P = self.world_nm(np.float64(xc), np.float64(yc))
        return scene3d.View(stub=self.kind, centre=(cx * 1e6, cy * 1e6), stage=(float(P[0]), float(P[1])),
                            tilt_deg=float(tilt_deg), rot_deg=float(rot_deg), width=int(nx), height=int(ny),
                            pixel_nm=float(dx) * 1e3, seed=self.seed, detail_nm=float(self.detail_nm or 0.0),
                            A=np.array([[math.cos(scan_phi), -math.sin(scan_phi)], [math.sin(scan_phi), math.cos(scan_phi)]]))

    def _render_scene(self, xc, yc, dx, nx, ny, tilt_deg, rot_deg, scan_phi=0.0):
        from sem_twin import scene3d
        v = self.view(xc, yc, dx, nx, ny, tilt_deg, rot_deg, scan_phi)
        cx, cy = TWIN_STUBS[self.kind]
        gb = scene3d.render_gbuffer(v)
        sig = scene3d.signals(gb, self.kv, v.pixel_nm)
        tm = np.where((gb.coat > 0) & (gb.coat_t > 1.0), gb.coat, gb.body).astype(np.int64)
        x = xc + (np.arange(nx) - nx / 2 + 0.5) * dx
        y = yc - (np.arange(ny) - ny / 2 + 0.5) * dx
        return dict(se=np.asarray(sig["InLens"], float), se2=np.asarray(sig["SE2"], float),
                    bsd=[np.asarray(b, float) for b in sig["BSD"]], eta=np.asarray(sig["eta"], float),
                    nx=gb.n[..., 0], ny=gb.n[..., 1], nz=gb.n[..., 2], h=gb.w * 1e-3,
                    material=TWIN_MATERIAL[np.clip(tm, 0, len(TWIN_MATERIAL) - 1)], x=x, y=y,
                    world_um=gb.p * 1e-3 - np.array([cx * 1e3, cy * 1e3, 0.0]))     # specimen frame (um from the stub centre)

    def _render_twin(self, X, Y, x, y, dx):
        from .. import edmore
        edmore.setup()
        from sem_twin import specimen as tspec, imaging as timg
        xw, yw = self.world_nm(X, Y)
        # detail as at the image pixel (the twin's roughness starts at 2 pixels), on the finer render grid
        h_nm, tm = tspec.evaluate(xw, yw, max(dx * 1e3, self.detail_nm or 0.0), seed=self.seed)
        h_nm = np.asarray(h_nm, float); tm = np.asarray(tm).astype(np.int64)
        se, _ = timg.detector_signal("InLens", h_nm, tm, dx * 1e3, self.kv, 0.0)
        z = tspec.MAT_Z[tm]
        if h_nm.shape[0] > 1 and h_nm.shape[1] > 1:
            gy, gx = np.gradient(h_nm, -dx * 1e3, dx * 1e3)
        else:
            gy = gx = np.zeros_like(h_nm)
        gx, gy = np.clip(gx, -8, 8), np.clip(gy, -8, 8)
        norm = np.sqrt(gx ** 2 + gy ** 2 + 1)
        sec = np.minimum(norm, 4.0)
        eta = timg.reuter_eta(z) * (0.8 + 0.2 * np.sqrt(sec))
        return dict(se=np.asarray(se, float), eta=eta, nx=-gx / norm, ny=-gy / norm, nz=1 / norm, h=h_nm * 1e-3,
                    material=TWIN_MATERIAL[np.clip(tm, 0, len(TWIN_MATERIAL) - 1)], x=x, y=y)
