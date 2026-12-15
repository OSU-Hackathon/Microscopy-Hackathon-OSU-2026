"""Image analysis: sub-pixel shifts between frames and particle detection. numpy/scipy only."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


def _hann2(shape):
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1]))


def flatten(a: np.ndarray, sigma_frac=1 / 16) -> np.ndarray:
    """Remove slow illumination and background variations (divide by a heavy blur), zero mean."""
    a = a.astype(np.float64)
    bg = ndi.gaussian_filter(a, sigma=max(2.0, sigma_frac * a.shape[0]))
    f = a / np.maximum(bg, 1e-9 * max(bg.max(), 1.0)) - 1.0
    return f - f.mean()


def shift(a: np.ndarray, b: np.ndarray, upsample_peak=True, max_frac=0.45) -> tuple[np.ndarray, float]:
    """Displacement (rows, cols) in pixels of the content of b relative to a (b(x) ~ a(x - d)), and a peak-quality
    score (peak height over the correlation's standard deviation). Phase correlation on flattened, windowed images
    with a parabolic sub-pixel peak."""
    fa, fb = flatten(a), flatten(b)
    w = _hann2(fa.shape)
    A = np.fft.fft2(fa * w)
    B = np.fft.fft2(fb * w)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-12
    # mild low-pass so noise does not dominate the phase correlation
    ky = np.fft.fftfreq(fa.shape[0])[:, None]
    kx = np.fft.fftfreq(fa.shape[1])[None, :]
    R *= np.exp(-(kx ** 2 + ky ** 2) / (2 * 0.15 ** 2))
    r = np.fft.ifft2(R).real
    n0, n1 = r.shape
    # ignore shifts beyond max_frac of the field (wrap-around)
    yy = np.fft.fftfreq(n0) * n0
    xx = np.fft.fftfreq(n1) * n1
    mask = (np.abs(yy)[:, None] <= max_frac * n0) & (np.abs(xx)[None, :] <= max_frac * n1)
    rr = np.where(mask, r, -np.inf)
    i, j = np.unravel_index(np.argmax(rr), r.shape)
    q = float((r[i, j] - r.mean()) / (r.std() + 1e-12))

    def sub(c, l, rgt):
        d = l - 2 * c + rgt
        return 0.0 if d == 0 else 0.5 * (l - rgt) / d

    di = sub(r[i, j], r[(i - 1) % n0, j], r[(i + 1) % n0, j]) if upsample_peak else 0.0
    dj = sub(r[i, j], r[i, (j - 1) % n1], r[i, (j + 1) % n1]) if upsample_peak else 0.0
    d = np.array([yy[i] + di, xx[j] + dj])
    return d, q


@dataclass
class Blob:
    row: float
    col: float
    size_px: float             # equivalent diameter
    contrast: float            # mean darkness in units of the noise
    compact: float             # area / bounding-box area (1 = square or disc-like filled box)
    aspect: float              # long / short axis
    isolation_px: float        # distance to the nearest other blob


def find_particles(a: np.ndarray, px_nm: float, dmin_nm=3.0, dmax_nm=80.0, k_sigma=3.5, dark=True,
                   bg_nm=80.0, mode="dark", size_nm=12.0) -> list[Blob]:
    """Compact dark (or bright) blobs of the expected size. Long features (carbon strands, film edges) are rejected
    by their aspect ratio. Returns blobs sorted by a quality score (contrast x compactness), best first.
    The background is flattened over max(1/12 of the field, bg_nm), so a particle is never part of its own
    background at high magnification. Tuned on labelled twin frames (class maps), MgO cubes at 46/94 kx:
    k_sigma 3.5 with pick_particle(dmin_nm=5) picked a real particle in 23/23 frames.

    mode="energy" (for 200 kx and up): at high magnification a small crystal shows mainly as an outline of Fresnel
    fringes around an interior close to the background, so the local power of the high-pass image is used: it is
    concentrated in a compact blob centred on the particle. size_nm: the expected particle size (the energy is
    averaged over about a third of it, so the outline merges into one blob)."""
    f = flatten(a, sigma_frac=max(1 / 12, bg_nm / px_nm / a.shape[0]))
    if mode == "energy":
        edge_px = max(1.0, 0.8 / px_nm)                        # Fresnel fringes ~1 nm wide
        hp = ndi.gaussian_filter(f, sigma=0.5 * edge_px) - ndi.gaussian_filter(f, sigma=2.5 * edge_px)
        s = np.sqrt(ndi.gaussian_filter(hp * hp, sigma=max(2.0, 0.35 * size_nm / px_nm)))
    else:
        s = ndi.gaussian_filter(f, sigma=max(0.8, 0.6 * dmin_nm / px_nm))
        if dark:
            s = -s
    # robust noise estimate of the smoothed image
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826 + 1e-12
    mask = s > med + k_sigma * mad
    mask = ndi.binary_opening(mask, iterations=1)
    lab, n = ndi.label(mask)
    if n == 0:
        return []
    objs = ndi.find_objects(lab)
    out = []
    amin = (dmin_nm / px_nm) ** 2 * math.pi / 4 * 0.5
    amax = (dmax_nm / px_nm) ** 2 * 1.5
    for k, sl in enumerate(objs, start=1):
        m = lab[sl] == k
        area = float(m.sum())
        if area < amin or area > amax:
            continue
        rows, cols = np.nonzero(m)
        cov = np.cov(np.vstack([rows, cols])) if area > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov + 1e-6 * np.eye(2)))
        aspect = float(math.sqrt(ev[1] / max(ev[0], 1e-6)))
        bbox = m.shape[0] * m.shape[1]
        compact = area / bbox
        if aspect > 2.5:
            continue
        w = s[sl][m]
        out.append(Blob(row=float(sl[0].start + rows.mean()), col=float(sl[1].start + cols.mean()),
                        size_px=2 * math.sqrt(area / math.pi), contrast=float((w.mean() - med) / mad),
                        compact=compact, aspect=aspect, isolation_px=np.inf))
    for b in out:
        d = [math.hypot(b.row - o.row, b.col - o.col) for o in out if o is not b]
        b.isolation_px = min(d) if d else np.inf
    out.sort(key=lambda b: -b.contrast * b.compact)
    return out


def lit_fraction(a: np.ndarray, thresh=0.25) -> float:
    """Fraction of the frame that is illuminated (counts above thresh x the 95th percentile)."""
    hi = np.percentile(a, 95)
    return float((a > thresh * hi).mean()) if hi > 0 else 0.0
