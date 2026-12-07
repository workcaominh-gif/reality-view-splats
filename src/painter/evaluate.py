"""Evaluate one arm on HELD-OUT val scenes, per target camera and averaged, next to the three required baselines.
  python -m painter.evaluate --mem fov --arm fov --ckpt RUN/latest.pt --out DIR [--dino true]
Writes DIR/eval_<arm>.json, contact sheets (DIR/sheets_<arm>/sample_XX.jpg: front input, the K retrieved memory frames, generated vs true for all 6 cameras) and the yaw-sweep strips
(DIR/yaw_<arm>/yaw_XX.jpg: virtual camera with the FRONT intrinsics rotated 0..330 deg in 30 deg steps about its own centre).
Metrics: LPIPS (alex), L1, PSNR on 0..1 RGB at the painter resolution; DINOv2-small CLS cosine distance (optional); fraction of empty (non-finite) pixels, ASSERTED 0; one-step fps at batch 1.
Baselines (same metrics, real images, same samples): (a) copy the current front frame, (b) the best single retrieved memory frame (same FOV score, K = 1), (c) mean image of the target camera
over train samples, plus the TAESD round trip of the true target (the ceiling any latent painter can reach). Generation uses EMA weights, a fixed noise seed."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import geom as G
from . import meanflow as MF
from . import model as M
from . import runtime as RT
from .config import R3_HASH, parse


def metrics(img, gt, lp, dino=None):
    """img, gt [B,3,H,W] 0..1 -> dict of per-sample tensors"""
    img = img.clamp(0, 1)
    mse = (img - gt).pow(2).mean((1, 2, 3))
    out = dict(lpips=lp(img * 2 - 1, gt * 2 - 1).flatten(), l1=(img - gt).abs().mean((1, 2, 3)), psnr=10 * torch.log10(1.0 / mse.clamp(min=1e-10)))
    if dino is not None:
        out["dino"] = dino(img, gt)
    return out


def make_dino(device):
    try:
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
    except Exception as e:                                           # noqa: BLE001
        print(f"[eval] DINOv2 unavailable ({type(e).__name__}): skipped", flush=True)
        return None
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def dist(a, b):
        f = lambda x: torch.nn.functional.normalize(m(((torch.nn.functional.interpolate(x, size=(224, 392), mode="bilinear", align_corners=False)) - mean) / std), dim=-1)  # noqa: E731
        return 1 - (f(a) * f(b)).sum(-1)
    return dist


def rgb_t(arr, device):
    return torch.from_numpy(np.stack(arr)).to(device).permute(0, 3, 1, 2).float() / 255.0


def mean_images(cfg, device, n_per_cam=100):
    import dataclasses
    tr = D.build(dataclasses.replace(cfg, elev_p=0.0), "train")
    sums, cnt = np.zeros((6, *cfg.hw, 3)), np.zeros(6)
    rng = np.random.default_rng(0)
    for i in rng.permutation(len(tr)):
        if cnt.min() >= n_per_cam:
            break
        for cam in range(6):
            if cnt[cam] < n_per_cam:
                it = tr.item(*tr.index[i][:2], cam) if hasattr(tr, "scenes") else tr.item(0, int(i), cam)
                sums[cam] += it["tgt_rgb"]; cnt[cam] += 1
                break
    return torch.from_numpy((sums / np.maximum(cnt, 1)[:, None, None, None] / 255.0)).float().permute(0, 3, 1, 2).to(device)


def label(img, text):
    import cv2
    img = np.ascontiguousarray(img).copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 14), (0, 0, 0), -1)
    cv2.putText(img, text, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def thumb(a, h=144):
    import cv2
    return cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h), interpolation=cv2.INTER_AREA)


def to_u8(x):
    return (x.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)


@torch.no_grad()
def generate(net, vae, cfg, b, gen, device, mem_mode=None, ret_cond=False):
    cond, idx = net.prepare(b, mem_mode)
    z = MF.sample(net, cond, b["tgt"].shape, device, cfg, gen)
    return (vae.decode(z), idx, cond) if ret_cond else (vae.decode(z), idx)


@torch.no_grad()
def canvas_rgb(vae, cond):
    """decoded reprojection canvas [B,3,H,W] 0..1 (what the net was given); grey where nothing was valid. None when the canvas is off."""
    if "canvas" not in cond:
        return None
    c = cond["canvas"]
    img = vae.decode(c[:, :4]).clamp(0, 1)
    m = torch.nn.functional.interpolate(c[:, 4:5], size=img.shape[-2:], mode="nearest")
    return img * m + 0.5 * (1 - m)


@torch.no_grad()
def fps(net, vae, trunk, cfg, b1, device):
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
    gen = torch.Generator(device=device).manual_seed(0)
    res = {}
    for name in ("model_only", "with_taesd_decode", "full_with_trunk_and_cur_encode"):
        for i in range(35):
            if i == 5:
                sync(); t0 = time.time()
            if name == "full_with_trunk_and_cur_encode":
                if trunk is None:
                    break
                trunk(torch.rand(1, 16, 224, 224, 3, device=device) * 255)
            cond, _ = net.prepare(b1)
            z = MF.sample(net, cond, b1["tgt"].shape, device, cfg, gen)
            if name != "model_only":
                vae.decode(z)
        else:
            sync()
            res[name] = round(30 / (time.time() - t0), 2)
    res["device"] = torch.cuda.get_device_name(0) if device == "cuda" else device
    return res


def main(argv=None):
    cfg, extra = parse(argv)
    if cfg.smoke:
        cfg.workers = 0
        cfg.res = cfg.res if "--res" in (argv or sys.argv) else "96x160"
        cfg.width = cfg.width if "--width" in (argv or sys.argv) else "32,64,96"
    device = RT.pick_device()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    net = M.build_net(cfg, device).to(device).eval()
    if extra["ckpt"]:
        ck = RT.load_ckpt(extra["ckpt"])
        RT.load_into(net, ck["ema"] or ck["model"], ck.get("cfg"), cfg, extra["ckpt"])
        print(f"[eval] loaded {extra['ckpt']} (EMA) step {ck['step']}", flush=True)
        trained_steps = ck["step"]
    else:
        assert cfg.smoke, "--ckpt required"
        trained_steps = 0
    vae = RT.build_vae(cfg, device)
    object.__setattr__(net, "codec", vae)
    lp = RT.build_lpips("alex", device, cfg.smoke)
    dino = make_dino(device) if cfg.dino else None
    trunk = None
    if not cfg.smoke or Path(cfg.r3h).exists():
        trunk = M.FrozenTrunk(cfg.r3h, cfg.trunk_tpool).to(device).eval()
        print(f"[eval] trunk hash {trunk.assert_hash(R3_HASH)}", flush=True)
    ds = D.build(cfg, "val")
    if cfg.pano_gen:
        from . import panogen
        panogen.evaluate(cfg, net, vae, ds, device, out, trained_steps)
        return 0
    if not cfg.smoke:
        sp = json.load(open(cfg.nusc_split))
        D.assert_disjoint(sp["train"], sp["val"])
        assert {s["name"] for s in ds.scenes} <= set(sp["val"]), "evaluation scenes outside the val list"
    n = len(ds) if cfg.eval_n <= 0 else min(cfg.eval_n, len(ds))
    sub = torch.utils.data.Subset(ds, list(range(n)))
    loader = torch.utils.data.DataLoader(sub, batch_size=max(cfg.batch, 1), shuffle=False, num_workers=cfg.workers, drop_last=False)
    mean_im = mean_images(cfg, device)
    gen = torch.Generator(device=device).manual_seed(1234)
    names = ["model", "copy_front", "best_memory_frame", "mean_image", "taesd_roundtrip"]
    acc = {k: {} for k in names}                                     # name -> metric -> cam -> [values]
    acc_raw = {k: {} for k in names}                                 # same, against the ORIGINAL (not colour-matched) RGB; only with --colour-match true
    empty, total_px = 0, 0
    for bi, b in enumerate(loader):
        b = D.to_device(b, device)
        gt = b["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0
        img, _ = generate(net, vae, cfg, b, gen, device)
        empty += int((~torch.isfinite(img)).sum()); total_px += img.numel()
        sc = G.fov_overlap(b["Ktgt"], b["Ttgt"], b["bank_T"], b["Kf"], *cfg.hw)
        top1, _ = G.retrieve(sc, b["bank_valid"], 1, "fov")
        si, kf = b["si"].tolist(), b["kf"].tolist()
        front = rgb_t([ds.front_rgb(s, k) for s, k in zip(si, kf)], device)
        best = rgb_t([ds.front_rgb(s, k - 1 - int(j)) for s, k, j in zip(si, kf, top1[:, 0])], device)
        outs = dict(model=img, copy_front=front, best_memory_frame=best, mean_image=mean_im[b["cam"]], taesd_roundtrip=vae.decode(b["tgt"]))
        gt_raw = b["tgt_rgb_raw"].permute(0, 3, 1, 2).float() / 255.0 if "tgt_rgb_raw" in b else None
        for name, im in outs.items():
            for a_, g_ in ((acc, gt), (acc_raw, gt_raw)):
                if g_ is None:
                    continue
                for mk, v in metrics(im, g_, lp, dino).items():
                    for c, x in zip(b["cam"].tolist(), v.tolist()):
                        a_[name].setdefault(mk, {}).setdefault(c, []).append(x)
        if bi % 20 == 0:
            print(f"[eval] batch {bi + 1}/{len(loader)}", flush=True)
    assert empty == 0, f"{empty} non-finite (empty) output pixels"
    res = dict(arm=cfg.arm, mem=cfg.mem, obj=cfg.obj, steps_trained=trained_steps, n_pairs=n, empty_pixel_fraction=empty / max(total_px, 1), cams=G.CAMS, colour_match=cfg.colour_match, eval_nbr=cfg.eval_nbr,
               results={}, results_vs_original_rgb={} if cfg.colour_match else None)
    for dst, src in ((res["results"], acc), (res["results_vs_original_rgb"], acc_raw)):
        if dst is None:
            continue
        for name in names:
            r = {}
            for mk, per in src[name].items():
                r[mk] = {G.CAMS[c]: float(np.mean(v)) for c, v in sorted(per.items())}
                r[mk]["mean_over_cameras"] = float(np.mean([np.mean(v) for v in per.values()]))
                r[mk]["side_back_mean"] = float(np.mean([np.mean(per[c]) for c in (1, 2, 3, 4, 5) if c in per])) if any(c in per for c in (1, 2, 3, 4, 5)) else None
            dst[name] = r
    res["elevated"] = elev_metrics(net, vae, cfg, ds, device)
    b1 = D.to_device(torch.utils.data.default_collate([ds[0]]), device)
    res["fps_batch1"] = fps(net, vae, trunk, cfg, b1, device)
    json.dump(res, open(out / f"eval_{cfg.arm}.json", "w"), indent=1)
    print(json.dumps({k: res["results"][k].get("lpips", {}).get("mean_over_cameras") for k in names}), flush=True)
    if cfg.colour_match:
        print("[eval] vs ORIGINAL rgb:", json.dumps({k: res["results_vs_original_rgb"][k].get("lpips", {}).get("mean_over_cameras") for k in names}), flush=True)
    print("[eval] fps", res["fps_batch1"], flush=True)
    sheets(net, vae, cfg, ds, device, out, mean_im)
    elev_sheets(net, vae, cfg, ds, device, out)
    yaw_strips(net, vae, cfg, ds, device, out)
    return 0


def masked_px_metrics(img, ref, mask_lat):
    """img, ref [B,3,H,W] 0..1, mask_lat [B,h,w] (1 = valid latent cell) -> per-sample masked L1 and PSNR over the VALID pixels (mask upsampled 8x, nearest). Samples with no valid pixel give nan."""
    m = torch.nn.functional.interpolate(mask_lat[:, None].float(), size=img.shape[-2:], mode="nearest")
    n = (m.sum((1, 2, 3)) * img.shape[1]).clamp(min=1)
    err = (img.clamp(0, 1) - ref)
    l1 = (err.abs() * m).sum((1, 2, 3)) / n
    mse = (err.pow(2) * m).sum((1, 2, 3)) / n
    bad = m.sum((1, 2, 3)) == 0
    psnr = 10 * torch.log10(1.0 / mse.clamp(min=1e-10))
    nan = torch.full_like(l1, float("nan"))
    return torch.where(bad, nan, l1), torch.where(bad, nan, psnr)


@torch.no_grad()
def elev_metrics(net, vae, cfg, ds, device):
    """ELEVATED pseudo-targets, reported separately: masked L1 / PSNR in pixel space on the valid pixels, generated vs TAESD-decoded pseudo-target latent (the pseudo RGB itself is not stored; the decode
    carries the TAESD round-trip loss, same for any model), plus the same numbers for the decoded reprojection canvas (where it is valid) as a reference. None when there is no elevated cache."""
    if not (cfg.elev_eval and getattr(ds, "have_elev", False) and len(ds.elev_index)):
        return None
    idx = ds.elev_index if cfg.eval_n <= 0 else ds.elev_index[:cfg.eval_n]
    gen = torch.Generator(device=device).manual_seed(4321)
    l1s, ps, vf = [], [], []
    for i0 in range(0, len(idx), max(cfg.batch, 1)):
        b = D.to_device(torch.utils.data.default_collate([ds.item_elev(*t) for t in idx[i0:i0 + max(cfg.batch, 1)]]), device)
        img, _ = generate(net, vae, cfg, b, gen, device)
        ref = vae.decode(b["tgt"]).clamp(0, 1)
        l1, p = masked_px_metrics(img, ref, b["emask"])
        l1s += l1.tolist(); ps += p.tolist(); vf += b["emask"].mean((1, 2)).tolist()
    ok_ = [i for i, x in enumerate(l1s) if x == x]
    r = dict(n=len(idx), n_with_valid_pixels=len(ok_), mean_valid_cell_fraction=float(np.mean(vf)), masked_l1=float(np.mean([l1s[i] for i in ok_])) if ok_ else None, masked_psnr=float(np.mean([ps[i] for i in ok_])) if ok_ else None,
             reference="TAESD-decoded pseudo-target latent, valid latent cells upsampled 8x")
    print(f"[eval] elevated pseudo-targets: {r}", flush=True)
    return r


@torch.no_grad()
def elev_sheets(net, vae, cfg, ds, device, out, n=6):
    """chase tiles per sample: [canvas input | generated | pseudo-target (invalid cells grey)] for the elevated poses of a few val keyframes -> DIR/elev_sheets_<arm>/elev_XX.jpg"""
    import cv2
    if not (cfg.elev_eval and getattr(ds, "have_elev", False) and len(ds.elev_index)):
        return
    d = out / f"elev_sheets_{cfg.arm}"
    d.mkdir(exist_ok=True)
    keys = sorted({(si, kf) for (si, kf, _p) in ds.elev_index})
    gen = torch.Generator(device=device).manual_seed(88)
    for j, (si, kf) in enumerate(keys[::max(len(keys) // n, 1)][:n]):
        items = [t for t in ds.elev_index if t[:2] == (si, kf)][:4]
        b = D.to_device(torch.utils.data.default_collate([ds.item_elev(*t) for t in items]), device)
        img, _, cond = generate(net, vae, cfg, b, gen, device, ret_cond=True)
        cv_img = canvas_rgb(vae, cond)
        gen_u8 = to_u8(img)
        ps = vae.decode(b["tgt"]).clamp(0, 1)
        m = torch.nn.functional.interpolate(b["emask"][:, None].float(), size=ps.shape[-2:], mode="nearest")
        ps_u8 = to_u8(ps * m + 0.5 * (1 - m))
        rows = []
        for k in range(len(items)):
            tiles = ([label(thumb(to_u8(cv_img)[k]), "canvas (input)")] if cv_img is not None else []) + [label(thumb(gen_u8[k]), "generated"), label(thumb(ps_u8[k]), f"pseudo-target (grey = invalid) pose {items[k][2]}")]
            rows.append(np.concatenate(tiles, 1))
        cv2.imwrite(str(d / f"elev_{j:02d}.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


@torch.no_grad()
def sheets(net, vae, cfg, ds, device, out, mean_im):
    import cv2
    d = out / f"sheets_{cfg.arm}"
    d.mkdir(exist_ok=True)
    pairs, seen = [], set()
    for (si, kf, _c) in ds.index:
        if (si, kf) not in seen:
            seen.add((si, kf)); pairs.append((si, kf))
    step = max(len(pairs) // max(cfg.sheets, 1), 1)
    gen = torch.Generator(device=device).manual_seed(77)
    for j, (si, kf) in enumerate(pairs[::step][:cfg.sheets]):
        b = D.to_device(torch.utils.data.default_collate([ds.item(si, kf, c) for c in range(6)]), device)
        img, idx, cond = generate(net, vae, cfg, b, gen, device, ret_cond=True)
        cv_img = canvas_rgb(vae, cond)
        cv_u8 = None if cv_img is None else to_u8(cv_img)
        gt = to_u8(b["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0)
        gen_u8 = to_u8(img)
        K = idx.shape[1] if idx is not None else 0
        blank = np.zeros_like(thumb(ds.front_rgb(si, kf)))
        rows = [np.concatenate([label(thumb(ds.front_rgb(si, kf)), f"front input t (scene {si} kf {kf})")] + [blank] * (K + 1 + (1 if cfg.canvas != "none" else 0)), 1)]
        for c in range(6):
            tiles = [label(thumb(ds.front_rgb(si, kf - 1 - int(i))), f"mem age {0.5 * (int(i) + 1):.1f}s") for i in (idx[c] if idx is not None else [])]
            if cv_u8 is not None:
                tiles.append(label(thumb(cv_u8[c]), f"{G.CAMS[c]} canvas (input)"))
            tiles += [label(thumb(gen_u8[c]), f"{G.CAMS[c]} generated"), label(thumb(gt[c]), f"{G.CAMS[c]} true")]
            row = np.concatenate(tiles, 1)
            pad = rows[0].shape[1] - row.shape[1]
            rows.append(np.concatenate([row, np.zeros((row.shape[0], max(pad, 0), 3), np.uint8)], 1)[:, :rows[0].shape[1]])
        cv2.imwrite(str(d / f"sample_{j:02d}.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


@torch.no_grad()
def yaw_strips(net, vae, cfg, ds, device, out, n=4):
    import cv2
    d = out / f"yaw_{cfg.arm}"
    d.mkdir(exist_ok=True)
    gen = torch.Generator(device=device).manual_seed(5)
    pairs = sorted({(si, kf) for (si, kf, _c) in ds.index})
    for j, (si, kf) in enumerate(pairs[::max(len(pairs) // n, 1)][:n]):
        b = D.to_device(torch.utils.data.default_collate([ds.item(si, kf, 0)]), device)
        yaws = list(range(0, 360, 30))
        bb = {k: (v.expand(len(yaws), *v.shape[1:]).contiguous() if torch.is_tensor(v) and v.ndim else v) for k, v in b.items()}
        R = torch.from_numpy(np.stack([G.yaw_rotation(y) for y in yaws])).float().to(device)
        T = b["Ttgt"].expand(len(yaws), 4, 4).clone()
        T[:, :3, :3] = R @ T[:, :3, :3]                                  # spin about the camera's own centre, ego z axis
        bb["Ttgt"] = T
        img, _ = generate(net, vae, cfg, bb, gen, device)
        u8 = to_u8(img)
        tiles = [label(thumb(u8[i], 108), f"yaw {y}") for i, y in enumerate(yaws)]
        strip = np.concatenate([np.concatenate(tiles[:6], 1), np.concatenate(tiles[6:], 1)], 0)
        cv2.imwrite(str(d / f"yaw_{j:02d}.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    sys.exit(main())
