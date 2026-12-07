"""REAL-DATA CHECK of the pano canvas (latent splat vs pixel canvas) and of --keep-live:
    PYTHONPATH=. python -m painter.canvas_check <the usual flags: --arch sdturbo --canvas depth --cv-conf true --g2-ckpt G2 --pano-gen true --nusc-root ... --nusc-split ... --cache ... --pg-hw 32x256 [--occ-cond gt ...] [--ckpt CKPT --prompt-emb ...]> --drive-scene SI --out DIR [--cc-k 14] [--cc-n 3]
For --cc-n consecutive keyframes from --cc-k: decodes the canvas latent of the LATENT canvas and of the PIXEL canvas next to the real stitched panorama and the TAESD round trip of the real panorama (the floor), and reports for LIVE cells (age 0) and MEMORY cells (age > 0) separately:
masked pixel L1, LPIPS (alex, 512 px windows; other pixels replaced by the real ones), SHARPNESS (gradient magnitude ratio vs the real panorama, 1 = as sharp). With a checkpoint (or --smoke): the forward-crop LPIPS of the painted pano vs the real front frame with --keep-live none and with the configured --keep-live.
Saves DIR/canvas_k<k>.png (rows: real | latent canvas | pixel canvas (memory from z-buffer winners) | pixel canvas with --mem-check | TAESD round trip) and DIR/canvas_check.json. Target: the pixel canvas on live cells near the TAESD floor row."""
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import drive_video as DV
from . import model as M
from . import panogen as PG
from . import runtime as RT
from . import temporal as TM
from .config import parse
from .warp_check import _grad, lpips_win


@torch.no_grad()
def _stats(lp, img, real, mask_px):
    n = float(mask_px.sum()) * 3 + 1e-9
    l1 = float(((img - real).abs() * mask_px).sum() / n)
    lpv = lpips_win(lp, torch.where(mask_px > 0, img, real), real)
    vg = -F.max_pool2d(-mask_px, 3, 1, 1)[..., :-1, :-1]
    sh = float((_grad(img) * vg).sum() / (vg.sum() + 1e-9)) / max(float((_grad(real) * vg).sum() / (vg.sum() + 1e-9)), 1e-9)
    return dict(frac=float(mask_px.mean()), l1=l1, lpips=lpv, sharpness=sh)


@torch.no_grad()
def check(cfg, ds, si, ks, vae, lp, device, out, net=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cl, cp, cc = copy.copy(cfg), copy.copy(cfg), copy.copy(cfg)
    cl.canvas_space, cp.canvas_space, cc.canvas_space = "latent", "pixel", "pixel"
    cp.mem_check, cc.mem_check = False, True                                      # pixel = memory from the z-buffer winners (before); pixel_chk = per-pixel consistency-checked memory (after)
    up = lambda x: F.interpolate(x.float(), scale_factor=8, mode="nearest")  # noqa: E731
    ph, pw = cfg.pano_lat_hw
    res = []
    for k in ks:
        b = D.to_device(torch.utils.data.default_collate([ds.get(si, k)]), device)
        real = b["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0
        em = up(b["emask"][:, None])
        cvl = PG.pano_canvas(cl, b, ph, pw)
        cvp = PG.pano_canvas(cp, b, ph, pw, codec=vae)
        cvc = PG.pano_canvas(cc, b, ph, pw, codec=vae)
        dec = dict(latent=TM.decode_circ(vae, cvl[:, :4]).clamp(0, 1), pixel=TM.decode_circ(vae, cvp[:, :4]).clamp(0, 1), pixel_chk=TM.decode_circ(vae, cvc[:, :4]).clamp(0, 1), floor=TM.decode_circ(vae, b["tgt"]).clamp(0, 1))
        row = dict(kf=k)
        for name, cv in (("latent", cvl), ("pixel", cvp), ("pixel_chk", cvc)):
            valid = cv[:, 4:5] > 0
            for sname, cells in (("live", valid & (cv[:, 5:6] < 1e-6)), ("memory", valid & (cv[:, 5:6] >= 1e-6))):
                row[f"{name}_{sname}"] = _stats(lp, dec[name], real, up(cells.float()) * em)
        common = ((cvp[:, 4:5] > 0) & (cvp[:, 5:6] < 1e-6) & (cvc[:, 4:5] > 0) & (cvc[:, 5:6] < 1e-6)).float()           # live in BOTH: the fair comparison (with the check the live frame also claims cells where memory used to win)
        for name in ("pixel", "pixel_chk"):
            row[f"{name}_live_common"] = _stats(lp, dec[name], real, up(common) * em)
        v_ = cvc[:, 4:5] > 0
        row["coverage_checked"] = dict(live=float((v_ & (cvc[:, 5:6] < 1e-6)).float().mean()), checked_memory=float((v_ & (cvc[:, 5:6] >= 1e-6)).float().mean()), empty=float((~v_).float().mean()))
        row["coverage_unchecked"] = dict(live=float(((cvp[:, 4:5] > 0) & (cvp[:, 5:6] < 1e-6)).float().mean()), memory=float(((cvp[:, 4:5] > 0) & (cvp[:, 5:6] >= 1e-6)).float().mean()), empty=float((cvp[:, 4:5] <= 0).float().mean()))
        live_l = up(((cvp[:, 4:5] > 0) & (cvp[:, 5:6] < 1e-6)).float()) * em
        row["floor_live"] = _stats(lp, dec["floor"], real, live_l)
        if net is not None:
            fl = {}
            real_front = torch.from_numpy(ds.front_rgb(si, k)).permute(2, 0, 1)[None].float().to(device) / 255.0
            for kl in ("none", cfg.keep_live):
                c2 = copy.copy(cfg); c2.keep_live = kl
                img, z, cond, _ = PG.paint_pano(net, vae, c2, b, device)
                v = DV.front_view(c2, dict(img=img.clamp(0, 1), b=b))
                fl[kl] = float(lp(v * 2 - 1, real_front * 2 - 1).mean())
            row["forward_lpips_keep_live"] = fl
        res.append(row)
        band = np.concatenate([(x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for x in (real, dec["latent"], dec["pixel"], dec["pixel_chk"], dec["floor"])], 0)
        cv2.imwrite(str(out / f"canvas_k{k}.png"), cv2.cvtColor(band, cv2.COLOR_RGB2BGR))
        print(f"[canvas_check] kf {k}")
        print(f"  {'set':16s} {'cells':>6s} {'L1':>7s} {'LPIPS':>7s} {'sharp':>6s}")
        for key, st in row.items():
            if isinstance(st, dict) and "l1" in st:
                print(f"  {key:16s} {st['frac']:6.2f} {st['l1']:7.4f} {st['lpips']:7.4f} {st['sharpness']:6.2f}")
        print("  coverage (share of the pano) checked:", json.dumps({k: round(v, 3) for k, v in row["coverage_checked"].items()}), " unchecked:", json.dumps({k: round(v, 3) for k, v in row["coverage_unchecked"].items()}))
        if "forward_lpips_keep_live" in row:
            print("  forward-crop LPIPS vs the real front frame:", json.dumps(row["forward_lpips_keep_live"]))
    (out / "canvas_check.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {"--cc-k": None, "--cc-n": "3"}
    for o in opts:
        if o in argv:
            i = argv.index(o); opts[o] = argv[i + 1]; del argv[i:i + 2]
    cfg, extra = parse(argv)
    if not cfg.pano_gen:
        raise SystemExit("FATAL: canvas_check needs --pano-gen true")
    device = RT.pick_device()
    vae = RT.build_vae(cfg, device)
    ds = PG.build(cfg, "val")
    scenes = sorted({t[0] for t in ds.index}) if hasattr(ds, "index") else [0]
    si = cfg.drive_scene if cfg.drive_scene >= 0 else scenes[len(scenes) // 2]
    kfs = ds.scene_kfs(si)
    k0 = int(opts["--cc-k"]) if opts["--cc-k"] is not None else kfs[len(kfs) // 2]
    ks = [k for k in range(k0, k0 + int(opts["--cc-n"])) if k in kfs]
    net = None
    if extra["ckpt"] or cfg.smoke:
        net = M.build_net(cfg, device).to(device).eval()
        if extra["ckpt"]:
            ck = RT.load_ckpt(extra["ckpt"]); RT.load_into(net, ck["ema"] or ck["model"], ck.get("cfg"), cfg, extra["ckpt"])
    check(cfg, ds, si, ks, vae, RT.build_lpips("alex", device, cfg.smoke), device, cfg.out or "canvas_check", net)
    return 0


if __name__ == "__main__":
    sys.exit(main())
