"""Image analysis: particle detection, sub-pixel cross-correlation."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi


def highpass(img, sigma_bg=25.0):
    a = np.asarray(img, float)
    return a - ndi.gaussian_filter(a, sigma_bg)


def xcorr_shift(a, b, upsample=True, window=True):
    """Shift (row, col) in pixels that moves b onto a (sub-pixel by a parabola through the peak)."""
    a = highpass(a, 20); b = highpass(b, 20)
    if window:
        w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
        a = a * w; b = b * w
    A = np.fft.fft2(a); B = np.fft.fft2(b)
    R = A * np.conj(B)
    R /= np.abs(R) ** 0.5 + 1e-9                          # partially whitened: sharper peak, robust to contrast
    c = np.real(np.fft.ifft2(R))
    c = ndi.gaussian_filter(c, 1.0, mode="wrap")
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = c.shape

    def para(m1, z, p1):
        d = m1 - 2 * z + p1
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d
    di = para(c[(i - 1) % n0, j], c[i, j], c[(i + 1) % n0, j]) if upsample else 0
    dj = para(c[i, (j - 1) % n1], c[i, j], c[i, (j + 1) % n1]) if upsample else 0
    si = (i + di + n0 // 2) % n0 - n0 // 2
    sj = (j + dj + n1 // 2) % n1 - n1 // 2
    peak = float(c[i, j] / (np.std(c) + 1e-12))
    return np.array([si, sj]), peak


def detect_particles(img, px_m, size_nm=(6.0, 40.0), thresh=6.0):
    """Compact particles in a defocused low-magnification image: blob (LoG) response at the particle scale, minus
    ridge-like responses (support strands). Returns a list of dicts (row, col, score, size_px) sorted by score."""
    a = highpass(img, 25)
    a = ndi.gaussian_filter(a, 0.8)
    noise = 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-9
    a = a / noise
    px_nm = px_m * 1e9
    found = []
    best = None
    for d_nm in np.geomspace(size_nm[0], size_nm[1], 5):
        s = max(1.0, d_nm / px_nm / 2.8)
        L = -s * s * ndi.gaussian_laplace(a, s)         # bright for dark-on-light or light blobs? use |.|
        R = np.abs(L)
        # ridge suppression: Hessian eigenvalue ratio (blobs ~ isotropic)
        Hrr = ndi.gaussian_filter(a, s, order=(2, 0)); Hcc = ndi.gaussian_filter(a, s, order=(0, 2))
        Hrc = ndi.gaussian_filter(a, s, order=(1, 1))
        tr = Hrr + Hcc; det = Hrr * Hcc - Hrc ** 2
        disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
        l1, l2 = tr / 2 + disc, tr / 2 - disc
        iso = np.minimum(np.abs(l1), np.abs(l2)) / (np.maximum(np.abs(l1), np.abs(l2)) + 1e-9)
        R = R * np.clip(iso / 0.35, 0, 1)
        best = R if best is None else np.maximum(best, R)
        mx = ndi.maximum_filter(R, size=int(2 * s + 3))
        pk = np.argwhere((R == mx) & (R > thresh))
        for i, j in pk:
            found.append((float(R[i, j]), int(i), int(j), float(2.8 * s)))
    # merge across scales
    found.sort(reverse=True)
    out = []
    for sc, i, j, sz in found:
        if all(math.hypot(i - o["row"], j - o["col"]) > max(4.0, 1.3 * max(sz, o["size_px"])) for o in out):
            out.append({"row": i, "col": j, "score": sc, "size_px": sz})
    return out


def isolation(parts, k):
    p = parts[k]
    d = [math.hypot(p["row"] - q["row"], p["col"] - q["col"]) for i, q in enumerate(parts) if i != k]
    return min(d) if d else 1e9
