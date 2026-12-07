#!/usr/bin/env python
"""Realism + speed per fixer setting, on HELD-OUT views at the ORIGINAL camera viewpoint.

Input: <heldout dir>/*.npz written by run_proto.py: the scene memory (built only from other keyframes) rendered at the real camera pose of a frame that was NOT
integrated (odd 10-fps frames and withheld keyframes), plus the real frame. For each setting the fixer is run STATELESS (no previous-frame conditioning) on the
splat render, so the numbers show the single-frame generator.
Metrics vs the real frame: LPIPS (AlexNet, lower = closer) and KID with CLIP ViT-B/32 image features between the SET of real frames and the SET of renders
(lower = more photographic; unbiased MMD^2 with a cubic polynomial kernel, a small-sample-safe stand-in for FID). fps = 1 / mean time per fixer call
(TAESD encode + noise + UNet(+ControlNet) + TAESD decode) on this GPU at 288x512, after warm-up.
Usage: python eval_realism.py --heldout out/heldout --out out/realism.json
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixer import Fixer  # noqa: E402

CONFIGS = [dict(name="splat_only"),
           dict(name="up1_s0.3", strength=0.3, steps=1, up=1),
           dict(name="up1_s0.45", strength=0.45, steps=1, up=1),
           dict(name="up2_s0.2", strength=0.2, steps=1, up=2),
           dict(name="up2_s0.3", strength=0.3, steps=1, up=2),
           dict(name="up2_s0.45", strength=0.45, steps=1, up=2),
           dict(name="up2_s0.6", strength=0.6, steps=1, up=2),
           dict(name="up2_s0.45_2step", strength=0.45, steps=2, up=2),
           dict(name="up2_s0.3_cfg1.5", strength=0.3, steps=1, up=2, cfg=1.5),
           dict(name="up2_s0.3_nocontrol", strength=0.3, steps=1, up=2, control=False)]


def kid(f1, f2, n_sub=50, rounds=20, seed=0):
    rng = np.random.default_rng(seed)
    d = f1.shape[1]
    vals = []
    for _ in range(rounds):
        a = f1[rng.choice(len(f1), min(n_sub, len(f1)), replace=False)]
        b = f2[rng.choice(len(f2), min(n_sub, len(f2)), replace=False)]
        k = lambda x, y: (x @ y.T / d + 1) ** 3
        m, n = len(a), len(b)
        kaa, kbb, kab = k(a, a), k(b, b), k(a, b)
        vals.append((kaa.sum() - np.trace(kaa)) / (m * (m - 1)) + (kbb.sum() - np.trace(kbb)) / (n * (n - 1)) - 2 * kab.mean())
    return float(np.mean(vals))


@torch.no_grad()
def clip_feats(imgs, dev):
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval().half()
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    out = []
    for i in range(0, len(imgs), 32):
        x = p(images=list(imgs[i:i + 32]), return_tensors="pt")["pixel_values"].to(dev).half()
        f = m.get_image_features(pixel_values=x)
        f = f.pooler_output if hasattr(f, "pooler_output") else f
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=120)
    ap.add_argument("--orbit", default=None, help="dir with orbit-view renders (npz splat/depth/alpha) from run_proto.py: KID vs the real frames, no pairing")
    ap.add_argument("--only", nargs="*", help="run only these config names")
    a = ap.parse_args()
    dev = "cuda"
    files = sorted(glob.glob(str(Path(a.heldout) / "*.npz")))[::max(1, len(glob.glob(str(Path(a.heldout) / "*.npz"))) // a.max)][:a.max]
    D = [np.load(f) for f in files]
    real = np.stack([d["real"] for d in D])
    splat = np.stack([d["splat"] for d in D])
    depth = [torch.from_numpy(d["depth"].astype(np.float32)).to(dev) for d in D]
    alpha = [torch.from_numpy(d["alpha"].astype(np.float32)).to(dev) for d in D]
    print(f"[eval] {len(files)} held-out views", flush=True)
    import lpips
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    tt = lambda x: torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
    ref_feat = clip_feats(real, dev)
    (Path(a.out).parent / "realism_samples").mkdir(parents=True, exist_ok=True)
    res = dict(n_views=len(files), configs={})
    ofiles = sorted(glob.glob(str(Path(a.orbit) / "*.npz")))[:a.max] if a.orbit else []
    OD = [np.load(f) for f in ofiles]
    osplat = np.stack([d["splat"] for d in OD]) if OD else None
    odepth = [torch.from_numpy(d["depth"].astype(np.float32)).to(dev) for d in OD]
    oalpha = [torch.from_numpy(d["alpha"].astype(np.float32)).to(dev) for d in OD]
    res["n_orbit_views"] = len(OD)
    fx = {}
    for c in CONFIGS:
        name = c["name"]
        if a.only and name not in a.only:
            continue
        if name == "splat_only":
            outs, ms = splat, None
        else:
            ctl = c.get("control", True)
            if ctl not in fx:
                fx[ctl] = Fixer(dev, control=ctl)
            f = fx[ctl]
            for i in range(min(3, len(splat))):                                       # warm-up
                f(torch.from_numpy(splat[i]).to(dev).float() / 255, depth[i], alpha[i], strength=c["strength"], steps=c["steps"], cfg=c.get("cfg", 1.0), up=c.get("up", 2))
            ts, outs = [], []
            for i in range(len(splat)):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o = f(torch.from_numpy(splat[i]).to(dev).float() / 255, depth[i], alpha[i], strength=c["strength"], steps=c["steps"], cfg=c.get("cfg", 1.0), up=c.get("up", 2))
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
                outs.append((o.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
            outs, ms = np.stack(outs), float(np.mean(ts))
            Path(a.out).parent.joinpath("realism_samples").mkdir(exist_ok=True)
            np.save(Path(a.out).parent / "realism_samples" / f"{name}.npy", outs[:: max(1, len(outs) // 6)][:6])
        with torch.no_grad():
            l = np.concatenate([lp(tt(outs[i:i + 16]), tt(real[i:i + 16])).flatten().cpu().numpy() for i in range(0, len(outs), 16)])
        okid = None
        if OD:                                                                       # novel (orbit) views: no real frame exists -> compare the SET with real frames (KID)
            if name == "splat_only":
                oo = osplat
            else:
                oo = np.stack([(f(torch.from_numpy(osplat[i]).to(dev).float() / 255, odepth[i], oalpha[i], strength=c["strength"], steps=c["steps"], cfg=c.get("cfg", 1.0), up=c.get("up", 2)).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy() for i in range(len(osplat))])
                np.save(Path(a.out).parent / "realism_samples" / f"orbit_{name}.npy", oo[:: max(1, len(oo) // 6)][:6])
            okid = kid(ref_feat, clip_feats(oo, dev))
            if name == "splat_only":
                np.save(Path(a.out).parent / "realism_samples" / "orbit_splat_only.npy", oo[:: max(1, len(oo) // 6)][:6])
        res["configs"][name] = dict(orbit_kid_clip=okid, lpips_mean=float(l.mean()), lpips_std=float(l.std()), kid_clip=kid(ref_feat, clip_feats(outs, dev)), fixer_ms=ms, fixer_fps=1000 / ms if ms else None)
        print("[eval]", name, res["configs"][name], flush=True)
    np.save(Path(a.out).parent / "realism_samples" / "real.npy", real[:: max(1, len(real) // 6)][:6])
    np.save(Path(a.out).parent / "realism_samples" / "splat_only.npy", splat[:: max(1, len(splat) // 6)][:6])
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
