"""Train ZoneNet on the generated patterns (GPU).

Augmentation on the fly: the 8 symmetries of the square (the label rotates / mirrors with the pattern), Poisson noise
at a random dose (log-uniform 3e7 - 6e8 electrons per pattern; the twin gives ~1.8e8 in 1 s), camera gain and
background, +-1 px centring jitter and occasional blank border bands (pattern partly off the camera).

  python train.py --data mgo --epochs 30
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import ZoneNet, decode, describe, encode

HERE = Path(__file__).resolve().parent
GAIN = 3.2            # counts per electron (twin)
BG = 3.0 * 64         # background counts per 128-px pixel (3 per native-binned 1024-px pixel x 8 x 8)


def load(tag):
    Xs, Ys, Ms = [], [], []
    for f in sorted(glob.glob(str(HERE / "data" / ("%s_*.npz" % tag)))):
        d = np.load(f)
        keep = d["META"][:, 0] > 0
        Xs.append(d["X"][keep]); Ys.append(d["Y"][keep]); Ms.append(d["META"][keep])
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ms)


def d4(x, t, k, flip):
    """Apply rot90^k (counter-clockwise in the image) and an optional left-right flip to patterns x (B,1,H,W) and the
    beam-frame tilt t (B,2) consistently. Image columns = +theta_x, rows downwards = -theta_y, so a CCW image
    rotation by 90 deg maps (tx, ty) -> (-ty, tx), and a left-right flip maps tx -> -tx."""
    # the transmitted beam is at pixel (64, 64), not at the array's geometric centre (63.5, 63.5): roll back by one
    # pixel after each operation so it stays at (64, 64)
    if flip:
        x = torch.roll(torch.flip(x, dims=[-1]), 1, dims=-1)
        t = torch.stack([-t[:, 0], t[:, 1]], 1)
    for _ in range(k):
        x = torch.roll(torch.rot90(x, 1, dims=[-2, -1]), 1, dims=-2)
        t = torch.stack([-t[:, 1], t[:, 0]], 1)
    return x, t


def augment(X, T, gen):
    """X: (B,128,128) noiseless fractions on the GPU; returns network input (B,1,128,128) and tilts."""
    B = X.shape[0]
    dev = X.device
    dose = torch.exp(torch.empty(B, 1, 1, device=dev).uniform_(math.log(3e7), math.log(6e8), generator=gen))
    lam = X.clamp_min(0) * dose
    c = torch.poisson(lam, generator=gen) * GAIN
    c = c + BG + torch.randn(c.shape, device=dev, generator=gen) * math.sqrt(BG)
    # centring jitter
    sh = torch.randint(-1, 2, (2,), device="cpu", generator=None)
    c = torch.roll(c, shifts=(int(sh[0]), int(sh[1])), dims=(1, 2))
    # blank border band on some patterns (pattern partly off the camera)
    if torch.rand(1).item() < 0.3:
        w = int(torch.randint(4, 20, (1,)).item())
        side = int(torch.randint(0, 4, (1,)).item())
        if side == 0: c[:, :w] = BG
        elif side == 1: c[:, -w:] = BG
        elif side == 2: c[:, :, :w] = BG
        else: c[:, :, -w:] = BG
    bg = c.flatten(1).median(1).values[:, None, None]
    c = (c - bg).clamp_min(0)
    x = torch.log1p(c / c.sum((1, 2), keepdim=True).clamp_min(1.0) * 1e6) / 10.0
    x = x[:, None]
    k = int(torch.randint(0, 4, (1,)).item()); flip = bool(torch.randint(0, 2, (1,)).item())
    return d4(x, T, k, flip)


def evaluate(model, X, T, gen, bs=512):
    model.eval()
    errs, mags = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x, t = augment(X[i:i + bs], T[i:i + bs], gen)
            p = decode(model(x))
            errs.append(torch.linalg.norm(p - t, dim=1).cpu()); mags.append(torch.linalg.norm(t, dim=1).cpu())
    e, m = torch.cat(errs).numpy(), torch.cat(mags).numpy()
    out = {}
    for lo, hi in ((0, 5), (5, 20), (20, 60), (60, 120), (120, 250)):
        k = (m >= lo) & (m < hi)
        if k.any():
            out["%d-%d" % (lo, hi)] = (float(np.median(e[k])), float(np.percentile(e[k], 90)), int(k.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mgo")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="zone_cnn.pt")
    a = ap.parse_args()
    dev = torch.device("cuda")
    X, Y, M = load(a.data)
    print("data", X.shape, "label |t| median %.1f mrad" % np.median(np.hypot(*Y.T)))
    pid = M[:, 5]
    rng = np.random.default_rng(0)
    ids = np.unique(pid); val_ids = set(rng.choice(ids, size=max(1, len(ids) // 10), replace=False).tolist())
    va = np.array([p in val_ids for p in pid])
    Xt = torch.tensor(X[~va], dtype=torch.float16, device=dev); Tt = torch.tensor(Y[~va], device=dev)
    Xv = torch.tensor(X[va], dtype=torch.float16, device=dev); Tv = torch.tensor(Y[va], device=dev)
    print("train %d  val %d (split by particle)" % (len(Xt), len(Xv)))
    model = ZoneNet().to(dev)
    print("model", describe(model))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(Xt) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    genv = torch.Generator(device=dev)
    scaler = torch.amp.GradScaler()
    best = 1e9
    log = []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        t0 = time.time(); tot = 0.0; nb = 0
        for i in range(0, len(Xt) - a.bs + 1, a.bs):
            idx = perm[i:i + a.bs]
            x, t = augment(Xt[idx].float(), Tt[idx], gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(x)
            loss = F.smooth_l1_loss(s.float(), encode(t).to(dev), beta=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            tot += loss.item(); nb += 1
        genv.manual_seed(123)
        ev = evaluate(model, Xv.float(), Tv, genv)
        key = ev.get("0-5", (9, 9, 0))[0] + 0.3 * ev.get("5-20", (9, 9, 0))[0]
        log.append({"epoch": ep, "loss": tot / nb, "val": ev})
        print("epoch %2d loss %.4f  %.0fs  val median/p90 error (mrad) by |t|: %s" % (
            ep, tot / nb, time.time() - t0, "  ".join("%s:%.2f/%.1f" % (k, v[0], v[1]) for k, v in ev.items())), flush=True)
        if key < best:
            best = key
            torch.save({"state": model.state_dict(), "epoch": ep, "val": ev}, HERE / "models" / a.out)
    json.dump(log, open(HERE / "models" / (a.out + ".log.json"), "w"), indent=1)
    print("saved", HERE / "models" / a.out)


if __name__ == "__main__":
    main()
