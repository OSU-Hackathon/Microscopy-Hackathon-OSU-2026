"""ZoneNet: nano-beam diffraction pattern -> beam-frame tilt of the nearest zone axis.

Input  1 x 128 x 128 log-scaled pattern (centred on the transmitted beam, 43.5 mrad across), plus 2 coordinate
       channels (CoordConv) so the network knows where each spot is relative to the transmitted beam.
Output 2 values s = asinh(|t| / T0) * t / |t|  (t: tilt in mrad, T0 = 10 mrad): linear near the zone axis where the
       score is decided, compressed for large tilts.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_PIX = 128
T0 = 10.0


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class ZoneNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), blocks=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 5, 1, 2, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(),
                                  nn.MaxPool2d(2))                                    # 128 -> 64
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            for b in range(blocks):
                layers.append(Block(cin, w, 2 if (b == 0 and i > 0) else 1))      # 64 -> 32 -> 16 -> 8
                cin = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(cin * 8 * 8, 256), nn.ReLU(),
                                  nn.Linear(256, 2))
        c = torch.linspace(-1, 1, N_PIX)
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        self.register_buffer("coords", torch.stack([xx, -yy])[None])

    def forward(self, x):
        x = torch.cat([x, self.coords.expand(x.shape[0], -1, -1, -1)], 1)
        return self.head(self.body(self.stem(x)))


def encode(t):
    """mrad tilt (..., 2) -> network target."""
    t = torch.as_tensor(t, dtype=torch.float32)
    r = torch.linalg.norm(t, dim=-1, keepdim=True).clamp_min(1e-6)
    return t / r * torch.asinh(r / T0)


def decode(s):
    s = torch.as_tensor(s, dtype=torch.float32)
    r = torch.linalg.norm(s, dim=-1, keepdim=True).clamp_min(1e-9)
    return s / r * torch.sinh(r) * T0


def preprocess(counts128, bg=None):
    """Counts on the 128 x 128 grid (already centred) -> network input (numpy or torch, any leading dims)."""
    is_np = isinstance(counts128, np.ndarray)
    c = torch.as_tensor(counts128, dtype=torch.float32)
    if bg is None:
        bg = c.flatten(-2).median(-1).values[..., None, None]
    c = (c - bg).clamp_min(0)
    tot = c.sum((-2, -1), keepdim=True).clamp_min(1.0)
    x = torch.log1p(c / tot * 1e6) / 10.0
    return x.numpy() if is_np else x


def bin_and_centre(frame, n_out=N_PIX, hint=None, win=40):
    """A camera frame (any n x n, n a multiple of n_out) -> n_out x n_out counts centred on the transmitted beam
    (integer roll on the full-resolution frame, zero fill)."""
    from scipy.ndimage import gaussian_filter
    f = np.asarray(frame, float)
    n = f.shape[0]
    k = n // n_out
    sm = gaussian_filter(f, max(1.0, k / 2))
    if hint is None:
        i, j = np.unravel_index(np.argmax(sm), sm.shape)
    else:                                             # near a zone axis Bragg spots rival the direct beam
        hi, hj = int(hint[0]), int(hint[1])
        r0, c0_ = max(0, hi - win), max(0, hj - win)
        sub = sm[r0:hi + win + 1, c0_:hj + win + 1]
        i, j = np.unravel_index(np.argmax(sub), sub.shape)
        i, j = i + r0, j + c0_
    c0 = (n_out // 2) * k + k // 2                    # centre of binned pixel n_out // 2 (where the engine puts it)
    di, dj = c0 - i, c0 - j
    out = np.zeros_like(f)
    src = f[max(0, -di):n - max(0, di), max(0, -dj):n - max(0, dj)]
    out[max(0, di):max(0, di) + src.shape[0], max(0, dj):max(0, dj) + src.shape[1]] = src
    b = out.reshape(n_out, k, n_out, k).sum((1, 3))
    return b, (int(i), int(j))


def describe(model):
    n_conv = sum(1 for m in model.modules() if isinstance(m, nn.Conv2d))
    n_lin = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
    n_par = sum(p.numel() for p in model.parameters())
    return {"conv_layers": n_conv, "linear_layers": n_lin, "parameters": n_par}
