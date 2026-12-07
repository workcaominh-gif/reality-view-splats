"""(Elevated pass, `--only elev --elev-depth-model ID --elev-poses 4`: adds elev_*.npy to an EXISTING cache, see elev.py / README.)
(Colour pass, `--only colour`: adds lat_cm.npy + colour.npy to an EXISTING cache, see colour.py / colour_pass; originals kept.)
(Depth pass, `--only depth --g2-ckpt PATH`: adds depth.npy [n,gh,gw] fp16 (m) of the G2 head per front keyframe + depth_meta.json to an EXISTING cache; resumable per scene, latents / tokens untouched. See README.)
Cache, per scene, on LOCAL disk:  lat.npy [n,6,4,h,w] fp16 (RAW TAESD latents of the 6 cameras at each keyframe)  and  tok.npy [n,G,196,384] fp16 (frozen R3h trunk tokens of the front clip
ending at each keyframe, pooled over time groups). Then stats.json (per-channel mean / std of the TRAIN scenes' latents, used to normalise). Resumable (a scene with a `done` marker is skipped).
  python -m painter.precompute --nusc-root work/nusc6 --nusc-split work/nusc6/split.json --cache work/painter_cache --r3h .../AplusVN_probe_r3h.pt
Asserts the R3h hash (config.R3_HASH) before and after. The trunk clip is built exactly like e2e/data.py (16 frames at 8 fps, nearest AVAILABLE keyframe, so keyframe-only = a slideshow)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import geom as G
from . import model as M
from . import runtime as RT
from .config import R3_HASH, parse


@torch.no_grad()
def depth_pass(cfg, sp, device, predict=None, meta=None):
    """depth.npy [n,gh,gw] fp16 per scene (G2 forward depth in metres of the front camera at each keyframe, the clip = the one the token cache used) + depth_meta.json. Resumable: a scene with
    depth_done holding the same checkpoint sha1 is skipped; atomic writes. predict / meta can be injected (tests)."""
    from . import g2depth as GD
    H, W = cfg.hw
    cache = Path(cfg.cache)
    if predict is None:
        model, meta = GD.load_g2(cfg.g2_ckpt, cfg.r3h, device)
        predict = lambda v, s_, k: GD.predict_depth(model, v, s_, k)  # noqa: E731
    gh, gw = [int(x) for x in meta["grid"].split("x")]
    meta = dict(meta, grid_hw=[gh, gw], dtype="float16", unit="m, forward z-depth along the optical axis of the front camera",
                frame="224x384 hr frame = native 900x1600 resized to 224 rows (s=224/900), centre-cropped to 384 cols (x0=(398-384)//2=7), no vertical crop (eval/fcw/e2e/data.py NuscDS.load_img)",
                cell="grid cell (i,j) centre at hr pixel ((j+.5)*384/gw, (i+.5)*224/gh); painter latent cell -> hr pixel in geom.latent_to_g2 (geom.py, 'depth' section)",
                clip="16 keyframes nearest to t - k/8 s (data.trunk_indices), trunk video 224x224 squashed + last frame 224x384 + K=geom.g2_K4(native K)")
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "depth_meta.json").write_text(json.dumps(meta, indent=1))
    sha = meta["g2_ckpt_sha1"]
    for split in ("train", "val"):
        scenes = D.load_scenes(cfg.nusc_root, cfg.nusc_version, sp[split], H, W)
        print(f"[precompute depth] {split}: {len(scenes)} scenes", flush=True)
        for s in scenes:
            d = cache / s["name"]
            if not (d / "done").exists():
                raise SystemExit(f"FATAL: {d} has no latent / token cache (no `done`): run precompute without --only depth first")
            mark = d / "depth_done"
            if mark.exists() and mark.read_text().strip() == sha and (d / "depth.npy").exists():
                continue
            t0 = time.time()
            n = s["n"]
            hr = np.zeros((n, 224, 384, 3), np.uint8)
            for i in range(n):
                hr[i] = D.g2_frame(D.load_img(Path(cfg.nusc_root) / s["files"][i][0], H, W, native=True))
            tf = np.stack([D.cv2_squash(f) for f in hr])
            K4 = torch.from_numpy(G.g2_K4(s["Kn"][0]))[None]
            out = np.zeros((n, gh, gw), np.float16)
            for i0 in range(0, n, 8):
                ii = list(range(i0, min(i0 + 8, n)))
                v = torch.from_numpy(np.stack([tf[D.trunk_indices(s["ts"], i)] for i in ii])).float().to(device)
                src = torch.from_numpy(hr[ii]).permute(0, 3, 1, 2).float().to(device) / 255.0
                out[ii] = predict(v, src, K4.expand(len(ii), -1).to(device)).cpu().numpy().astype(np.float16)
            if not np.isfinite(out).all():
                raise SystemExit(f"FATAL: non-finite depth in scene {s['name']}")
            tmp = d / "depth.tmp.npy"
            np.save(tmp, out)
            tmp.replace(d / "depth.npy")
            mark.write_text(sha)
            print(f"[precompute depth] {s['name']} {n} keyframes in {time.time() - t0:.1f}s, depth m: min {out.min():.1f} median {np.median(out):.1f} max {out.max():.1f}", flush=True)
    print(f"[precompute depth] done, G2 checkpoint sha1 {sha[:12]} step {meta.get('step')}", flush=True)


def colour_scene(lat, load, encode):
    """lat [n,6,4,h,w] original latents (copied; camera 0 stays byte for byte), load(i, c) -> uint8 image of keyframe i camera c, encode(list of 5 uint8 images) -> [5,4,h,w] latents.
    -> lat_cm [n,6,4,h,w] fp16, params [n,6,2,3] float32 (g, o)"""
    from . import colour as CL
    lat = np.array(lat)
    n = lat.shape[0]
    par = np.zeros((n, 6, 2, 3), np.float32)
    par[:, :, 0] = 1.0
    for i in range(n):
        ref = load(i, 0)
        imgs = []
        for c in range(1, 6):
            im = load(i, c)
            g, o = CL.colour_params(im, ref)
            par[i, c, 0], par[i, c, 1] = g, o
            imgs.append(CL.apply_colour(im, g, o))
        lat[i, 1:] = np.asarray(encode(imgs)).astype(np.float16)
    return lat, par


@torch.no_grad()
def colour_pass(cfg, sp, device, vae=None):
    """`--only colour`: per scene lat_cm.npy [n,6,4,h,w] fp16 (RAW TAESD latents, same layout as lat.npy; camera 0 = the original front latent, byte for byte) where cameras 1..5 were encoded from the image after the per-image
    affine colour correction towards the FRONT image of the same keyframe (colour.py), + colour.npy [n,6,2,3] float32 (g, o per channel; front = 1, 0) + colour_done. Originals are kept. Resumable per scene, atomic writes.
    stats.json (normalisation) is NOT recomputed: the corrected latents use the original statistics. The same colour.npy is applied to the RGB that evaluate.py compares against (data.py)."""
    from . import colour as CL
    H, W = cfg.hw
    cache = Path(cfg.cache)
    vae = vae or M.Vae(cfg.taesd_id, None, stub=False).to(device)
    (cache / "colour_meta.json").write_text(json.dumps(dict(gamma=CL.GAMMA, rows=list(CL.ROWS), g_range=[CL.G_MIN, CL.G_MAX], o_max=CL.O_MAX, trim_percentiles=list(CL.TRIM), res=cfg.res,
                                                          model="lin' = g * lin + o per channel, lin = (u8/255)^2.2, g = sqrt(mean ratio * std ratio) over trimmed band statistics, reference = CAM_FRONT at the same keyframe"), indent=1))
    allg = []
    for split in ("train", "val"):
        scenes = D.load_scenes(cfg.nusc_root, cfg.nusc_version, sp[split], H, W)
        print(f"[precompute colour] {split}: {len(scenes)} scenes", flush=True)
        for s in scenes:
            d = cache / s["name"]
            if not (d / "done").exists():
                raise SystemExit(f"FATAL: {d} has no latent cache (no `done`): run precompute without --only colour first")
            if (d / "colour_done").exists() and (d / "lat_cm.npy").exists():
                allg.append(np.load(d / "colour.npy")[:, 1:, 0])
                continue
            t0 = time.time()
            n = s["n"]
            lat, par = colour_scene(np.array(np.load(d / "lat.npy", mmap_mode="r")), lambda i, c: D.load_img(Path(cfg.nusc_root) / s["files"][i][c], H, W),
                                    lambda imgs: vae.encode(torch.from_numpy(np.stack(imgs)).to(device).permute(0, 3, 1, 2).float() / 255.0).cpu().numpy())
            np.save(d / "lat_cm.tmp.npy", lat)
            (d / "lat_cm.tmp.npy").replace(d / "lat_cm.npy")
            np.save(d / "colour.tmp.npy", par)
            (d / "colour.tmp.npy").replace(d / "colour.npy")
            (d / "colour_done").write_text("ok")
            allg.append(par[:, 1:, 0])
            print(f"[precompute colour] {s['name']} {n} keyframes in {time.time() - t0:.1f}s, gain median per camera {np.median(par[:, 1:, 0].mean(-1), 0).round(3).tolist()}", flush=True)
    if allg:
        g = np.concatenate(allg, 0)
        print(f"[precompute colour] done: gain per channel (cams 1..5) mean {g.mean((0, 1)).round(3).tolist()}, fraction at the clip limits {float(((g <= CL.G_MIN + 1e-4) | (g >= CL.G_MAX - 1e-4)).mean()):.3f}", flush=True)


@torch.no_grad()
def main(argv=None):
    cfg, _ = parse(argv)
    device = RT.pick_device()
    H, W = cfg.hw
    sp = json.load(open(cfg.nusc_split))
    D.assert_disjoint(sp["train"], sp["val"])
    if cfg.only == "pano":
        from . import panogen
        return panogen.pano_pass(cfg, sp, device)
    if cfg.only == "occ":
        from . import occ_cond as OC
        return OC.occ_pass(cfg, sp, device)
    if cfg.only == "depth":
        return depth_pass(cfg, sp, device)
    if cfg.only == "colour":
        return colour_pass(cfg, sp, device)
    if cfg.only == "elev":
        from . import elev as EL
        return EL.elev_pass(cfg, sp, device)
    trunk = M.FrozenTrunk(cfg.r3h, cfg.trunk_tpool).to(device).eval()
    h0 = trunk.assert_hash(R3_HASH)
    print(f"[precompute] trunk hash ok {h0}", flush=True)
    vae = M.Vae(cfg.taesd_id, None, stub=False).to(device)          # raw latents: identity statistics
    cache = Path(cfg.cache)
    cache.mkdir(parents=True, exist_ok=True)
    s1 = s2 = 0.0
    n_el = 0
    for split in ("train", "val"):
        scenes = D.load_scenes(cfg.nusc_root, cfg.nusc_version, sp[split], H, W)
        print(f"[precompute] {split}: {len(scenes)} scenes with all 6 cameras", flush=True)
        for s in scenes:
            d = cache / s["name"]
            if (d / "done").exists():
                lat = np.load(d / "lat.npy", mmap_mode="r")
            else:
                d.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                n = s["n"]
                lat = np.zeros((n, 6, 4, H // 8, W // 8), np.float16)
                tf = np.zeros((n, 224, 224, 3), np.uint8)
                for i in range(n):
                    imgs = []
                    for c in range(6):
                        nat = D.load_img(Path(cfg.nusc_root) / s["files"][i][c], H, W, native=True)
                        if c == 0:
                            tf[i] = D.trunk_frame(nat)
                        imgs.append(D.load_img(Path(cfg.nusc_root) / s["files"][i][c], H, W))
                    x = torch.from_numpy(np.stack(imgs)).to(device).permute(0, 3, 1, 2).float() / 255.0
                    lat[i] = vae.encode(x).cpu().numpy().astype(np.float16)          # stub=False, stats identity: raw latents
                tok = np.zeros((n, 8 // cfg.trunk_tpool, 196, 384), np.float16)
                for i in range(n):
                    idx = D.trunk_indices(s["ts"], i)
                    v = torch.from_numpy(tf[idx]).float()[None].to(device)
                    tok[i] = trunk(v)[0].cpu().numpy().astype(np.float16)
                np.save(d / "lat.npy", lat)
                np.save(d / "tok.npy", tok)
                (d / "done").write_text("ok")
                print(f"[precompute] {s['name']} {n} keyframes in {time.time() - t0:.1f}s", flush=True)
            if split == "train":
                x = np.asarray(lat, np.float64)
                s1 = s1 + x.sum((0, 1, 3, 4))
                s2 = s2 + (x ** 2).sum((0, 1, 3, 4))
                n_el += x.shape[0] * x.shape[1] * x.shape[3] * x.shape[4]
    mean = s1 / n_el
    std = np.sqrt(np.maximum(s2 / n_el - mean ** 2, 1e-8))
    json.dump(dict(mean=mean.tolist(), std=std.tolist(), n_train_elements=int(n_el)), open(cache / "stats.json", "w"))
    h1 = trunk.hash()
    assert h1 == h0, "trunk hash changed during precompute"
    print(f"[precompute] stats {mean.round(3).tolist()} / {std.round(3).tolist()}; trunk hash unchanged", flush=True)
    if cfg.g2_ckpt and cfg.only != "latents":
        depth_pass(cfg, sp, device)


if __name__ == "__main__":
    sys.exit(main())
