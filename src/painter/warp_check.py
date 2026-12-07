"""REAL-DATA CHECK of the panorama warp (temporal.py / paintcache.py): does warping the real panorama of keyframe k to keyframe k + L look like the real k + L?
    PYTHONPATH=. python -m painter.warp_check <the usual model-free flags: --arch sdturbo --canvas depth --cv-conf true --g2-ckpt G2 --pano-gen true --nusc-root ... --nusc-split ... --cache ... --pg-hw 32x256 [--occ-cond gt --occ-vis front-accum]> --drive-scene SI --out DIR [--wc-k 14] [--wc-len 1]
(no checkpoint needed; the TAESD codec of the run is used; --occ-cond gt adds the with-occupancy ranges next to the no-occupancy ones).
For every range source (no-occ = canvas depth / ground / far hypothesis; occ = layout first hit first) and every method it saves DIR/<range>_<method>_k<k>_L<L>.png (rows: real k+L | warped real k | |difference| x4) and prints a table:
masked pixel L1 (valid pixels only), LPIPS (alex, 512 px windows; invalid pixels replaced by the real ones), and SHARPNESS = mean gradient magnitude of the warped image / of the real k+L over valid pixels (1 = as sharp as the real frame, < 1 = blurred; L1 alone does not show blur).
Methods: none (no warp) | yaw (rotation only) | latent (bilinear on the latent grid, decode) | pixel (decode, warp RGB at pixel resolution, re-encode, decode: what enters the model) | rgb (the stitched real RGB warped directly: upper bound without the codec).
Pose chain: the dataset's previous-keyframe poses composed over the L steps (as paintcache.py)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import occ_cond as OC
from . import panogen as PG
from . import runtime as RT
from . import temporal as TM
from .config import parse


def _chain(bs):
    """list of consecutive batches [k+1 .. k+L] -> (R, t): P_src(frame k) = R P_dst(frame k+L) + t"""
    A, c = torch.eye(3), torch.zeros(3)
    for b in bs:
        Rp, op, oc, _ = TM.prev_pose(b)
        Rrel = Rp[0].T.cpu()
        c = A @ (Rrel @ (oc[0] - op[0]).cpu()) + c
        A = A @ Rrel
    return A[None], c[None]


def _grad(x):
    g = x.mean(1, keepdim=True)
    return ((g[..., 1:, :-1] - g[..., :-1, :-1]).abs() + (g[..., :-1, 1:] - g[..., :-1, :-1]).abs())


@torch.no_grad()
def lpips_win(lp, a, b, w=512):
    return float(np.mean([float(lp(a[..., s:s + w] * 2 - 1, b[..., s:s + w] * 2 - 1).mean()) for s in range(0, a.shape[-1] - w + 1, w)]))


@torch.no_grad()
def check(cfg, ds, si, k, L, vae, lp, device, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    up = lambda x: F.interpolate(x.float(), scale_factor=8, mode="nearest")  # noqa: E731
    bs = [D.to_device(torch.utils.data.default_collate([ds.get(si, j)]), device) for j in range(k, k + L + 1)]
    bk, bt = bs[0], bs[-1]
    R, t = _chain([b for b in bs[1:]])
    R, t = R.to(device), t.to(device)
    rgb = lambda b: b["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0                  # noqa: E731
    img_k, img_t = rgb(bk), rgb(bt)
    ph, pw = cfg.pano_lat_hw
    canvas = PG.pano_canvas(cfg, bt, ph, pw, codec=vae)
    ranges = {"noocc": TM.range_hypothesis(cfg, bt["Tcur"][:, 2, 3], canvas, None)}
    if cfg.occ_cond != "none":
        ranges["occ"] = TM.range_hypothesis(cfg, bt["Tcur"][:, 2, 3], canvas, OC.cond_from_batch(cfg, bt, "pano"))
    far = torch.full_like(next(iter(ranges.values()))[0], 1e4)
    mk, mt = bk["emask"][:, None].float(), bt["emask"][:, None].float()
    rows = []
    print(f"[warp_check] scene {si}, keyframes {k} -> {k + L}, translation {float(t.norm()):.2f} m, yaw {float(torch.rad2deg(torch.atan2(R[0, 1, 0], R[0, 0, 0]))):.2f} deg")
    for rn, (rho, src) in [("-", (far, None))] + list(ranges.items()):
        meths = ["none", "yaw"] if rn == "-" else ["latent", "pixel", "rgb"]
        for m in meths:
            if m == "none":
                w_img, vl = img_k, up(mk) * up(mt)
            elif m == "yaw":
                w_, ins = TM.warp_pano(torch.cat([img_k, up(mk)], 1), up(far), R, torch.zeros_like(t))
                w_img, vl = w_[:, :3], ins * (w_[:, 3:4] > 0.99).float() * up(mt)
            elif m == "rgb":
                w_, ins = TM.warp_pano(torch.cat([img_k, up(mk)], 1), TM.upsample_range(rho, src), R, t)
                w_img, vl = w_[:, :3], ins * (w_[:, 3:4] > 0.99).float() * up(mt)
            else:
                zw, vw = TM.warp_latent(type("Cf", (), {"warp_space": m})(), vae, bk["tgt"].float(), mk, rho, src, R, t)
                w_img, vl = TM.decode_circ(vae, zw).clamp(0, 1), up(vw) * up(mt)
            n = float(vl.sum()) * 3 + 1e-9
            l1 = float(((w_img - img_t).abs() * vl).sum() / n)
            comp = torch.where(vl > 0, w_img, img_t)
            lpv = lpips_win(lp, comp, img_t)
            vg = -F.max_pool2d(-vl, 3, 1, 1)[..., :-1, :-1]
            sh = float((_grad(w_img) * vg).sum() / (vg.sum() + 1e-9)) / max(float((_grad(img_t) * vg).sum() / (vg.sum() + 1e-9)), 1e-9)
            rows.append(dict(range=rn, method=m, valid_frac=float(vl.mean()), l1=l1, lpips=lpv, sharpness=sh))
            band = np.concatenate([(x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8) for x in (img_t, comp, ((w_img - img_t).abs() * vl * 4))], 0)
            cv2.imwrite(str(out / f"{rn}_{m}_k{k}_L{L}.png".replace("-_", "")), cv2.cvtColor(band, cv2.COLOR_RGB2BGR))
    print(f"{'range':7s} {'method':7s} {'valid':>6s} {'L1':>7s} {'LPIPS':>7s} {'sharp':>6s}")
    for r in rows:
        print(f"{r['range']:7s} {r['method']:7s} {r['valid_frac']:6.2f} {r['l1']:7.4f} {r['lpips']:7.4f} {r['sharpness']:6.2f}")
    (out / f"warp_check_k{k}_L{L}.json").write_text(json.dumps(dict(scene=si, k=k, L=L, translation_m=float(t.norm()), rows=rows), indent=1))
    return rows


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {"--wc-k": None, "--wc-len": "1"}
    for o in opts:
        if o in argv:
            i = argv.index(o); opts[o] = argv[i + 1]; del argv[i:i + 2]
    cfg, _ = parse(argv)
    if not cfg.pano_gen:
        raise SystemExit("FATAL: warp_check needs --pano-gen true")
    device = RT.pick_device()
    vae = RT.build_vae(cfg, device)
    ds = PG.build(cfg, "val")
    scenes = sorted({t[0] for t in ds.index}) if hasattr(ds, "index") else [0]
    si = cfg.drive_scene if cfg.drive_scene >= 0 else scenes[len(scenes) // 2]
    kfs = ds.scene_kfs(si)
    L = int(opts["--wc-len"])
    k = int(opts["--wc-k"]) if opts["--wc-k"] is not None else kfs[len(kfs) // 2]
    if k not in kfs or k + L not in kfs:
        raise SystemExit(f"FATAL: keyframes {k}..{k + L} not all in this scene's range {kfs[0]}..{kfs[-1]}")
    check(cfg, ds, si, k, L, vae, RT.build_lpips("alex", device, cfg.smoke), device, cfg.out or "warp_check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
