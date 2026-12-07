"""Probe fixer variants on the held-out views (original viewpoint): LPIPS / CLIP-KID vs the real frame. Writes a grid image of the first few outputs per variant."""
import glob
import sys
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_realism import clip_feats, kid  # noqa: E402
from fixer import Fixer  # noqa: E402

dev = "cuda"
files = sorted(glob.glob(sys.argv[1] + "/*.npz"))
D = [np.load(f) for f in files]
real = np.stack([d["real"] for d in D]); splat = np.stack([d["splat"] for d in D])
depth = [torch.from_numpy(d["depth"].astype(np.float32)).to(dev) for d in D]
alpha = [torch.from_numpy(d["alpha"].astype(np.float32)).to(dev) for d in D]
lp = lpips.LPIPS(net="alex").to(dev)
ref = clip_feats(real, dev)
fx = Fixer(dev)
tt = lambda x: torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1


def blur(x, s):
    k = int(s * 4) | 1
    g = torch.exp(-(torch.arange(k, device=dev) - k // 2) ** 2 / (2 * s * s)); g = g / g.sum()
    x = x.permute(2, 0, 1)[None]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)
    return x[0].permute(1, 2, 0)


def up2(r, d, a):
    return F.interpolate(r.permute(2, 0, 1)[None], scale_factor=2, mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1), F.interpolate(d[None, None], scale_factor=2, mode="bilinear")[0, 0], F.interpolate(a[None, None], scale_factor=2, mode="bilinear")[0, 0]


def variant(name, i, s):
    r = torch.from_numpy(splat[i]).to(dev).float() / 255
    if name == "taesd_roundtrip":
        return fx(r, depth[i], alpha[i], strength=0.02)
    if name == "plain":
        return fx(r, depth[i], alpha[i], strength=s)
    if name == "blend50":
        return 0.5 * fx(r, depth[i], alpha[i], strength=s) + 0.5 * r
    if name == "detail_hp":                                    # fixer's high-frequency detail on top of the render's own low frequencies
        o = fx(r, depth[i], alpha[i], strength=s)
        return (blur(r, 2.0) + (o - blur(o, 2.0))).clamp(0, 1)
    if name == "lowcol_hp":                                    # render colours (low-pass) + generated detail, detail gain 1
        o = fx(r, depth[i], alpha[i], strength=s)
        return (blur(r, 4.0) + (o - blur(o, 4.0))).clamp(0, 1)
    if name == "res2x":
        r2, d2, a2 = up2(r, depth[i], alpha[i])
        o = fx(r2, d2, a2, strength=s)
        return F.interpolate(o.permute(2, 0, 1)[None], size=(288, 512), mode="area")[0].permute(1, 2, 0)
    raise KeyError(name)


rows = {}
for name, s in [("taesd_roundtrip", 0), ("plain", 0.3), ("blend50", 0.4), ("detail_hp", 0.45), ("lowcol_hp", 0.45), ("lowcol_hp", 0.6), ("res2x", 0.3), ("res2x", 0.45)]:
    outs = []
    for i in range(len(splat)):
        with torch.no_grad():
            outs.append((variant(name, i, s).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
    outs = np.stack(outs)
    with torch.no_grad():
        l = np.concatenate([lp(tt(outs[i:i + 16]), tt(real[i:i + 16])).flatten().cpu().numpy() for i in range(0, len(outs), 16)])
    print(f"{name:16s} s={s:<4} LPIPS {l.mean():.3f}  KID {kid(ref, clip_feats(outs, dev)):.5f}", flush=True)
    rows[f"{name}_{s}"] = outs[3]
import json
rows = dict(real=real[3], splat=splat[3], **rows)
cv2.imwrite(sys.argv[2], cv2.cvtColor(np.vstack([np.hstack([rows[k] for k in list(rows)[i:i + 3]]) for i in range(0, 9, 3)]), cv2.COLOR_RGB2BGR))
