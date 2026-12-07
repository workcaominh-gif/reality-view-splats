"""--pano-gen true: network, canvas, data, losses, evaluation and rendering of the SINGLE-PANORAMA painter (geometry / stitching: panoimg.py; read its docstring first).

* Canvas (pano_canvas): geom.depth_canvas / reproject_canvas with the panorama as target (panoimg.PanoTarget). Sources = the live front frame + ALL valid bank frames (the past front frames are the only view of what is now beside / behind the car;
  the FOV-overlap retrieval of the pinhole painter is meaningless for a 360 deg target). Channels as the pinhole painter (latent 4, valid, age, [depth], [confidence]); NO source-type channel (no neighbour in pano mode).
* Net (SDTurboPano): the SAME sdturbo generator; conditioning rays = 3 pano ray components + sin / cos yaw (5 channels, panoimg.ray_features); horizontal circular padding of `pg_pad` cells on both sides before the UNet, cropped after.
* Data: PanoDS (real: pano latent / mask / gains from `precompute --only pano`, target RGB re-stitched on the fly from the 6 JPEGs with the cached gains) and PanoSynth (smoke).
* Losses (pano_g_loss): masked latent L1 on the whole pano; decoded L1 + LPIPS + hinge GAN on `pg_ncrops` random wrap-around windows (pg_crop cells = 90 deg, 256 x 512 px) decoded with `pg_margin` extra cells per side that are cropped off before the losses.
  Cylindrical windows, not true pinhole re-projections (stretch at the window edges is < 10 %: tan-cylinder vs pinhole over +-45 deg). Training also rolls pano + canvas + rays by a random number of cells (the seam is never special)."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import gan as GAN
from . import geom as G
from . import meanflow as MF
from . import panoimg as PI
from .sdturbo import SDTurboNet
from . import temporal as TM


# ----------------------------------------------------------------------------- canvas
@torch.no_grad()
def pano_canvas(cfg, b, ph, pw, codec=None, want_rgb=False):
    """-> canvas [B, canvas_ch, ph, pw] (latent 4, valid, age/8, [depth/80], [confidence]) of the panorama centred on the front camera at t, from the live frame + the bank."""
    B = b["cur"].shape[0]
    dev = b["cur"].device
    tgt = PI.PanoTarget(ph, pw, b["Tcur"][:, :3, 3])
    M = b["bank"].shape[1]
    Kf = G.latent_K(b["Kf"].float())
    lat = torch.cat([b["cur"][:, None], b["bank"]], 1)
    pixel = cfg.canvas_space == "pixel" and codec is not None and "cur_rgb" in b
    if cfg.canvas_space == "pixel" and not pixel and not _WARNED[0]:
        _WARNED[0] = True
        print("[panogen] --canvas-space pixel but no codec / source RGB in this call: latent canvas used", flush=True)
    if pixel:                                                                    # one extra "latent" channel carries the index of the source that wins each cell (1-based), so the RGB canvas uses exactly the cell / source choice of the latent canvas
        ids = torch.arange(1, lat.shape[1] + 1, device=dev, dtype=lat.dtype).view(1, -1, 1, 1, 1).expand(B, -1, 1, *lat.shape[-2:])
        lat = torch.cat([lat, ids], 2)
    T = torch.cat([b["Tcur"][:, None], b["bank_T"]], 1)
    K = Kf[:, None].expand(-1, M + 1, -1, -1)
    age = torch.cat([torch.zeros(B, 1, device=dev), b["bank_age"]], 1)
    ok = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), b["bank_valid"].bool()], 1)
    cf = None
    if cfg.canvas == "depth":
        if "dcur" not in b:
            raise RuntimeError("--canvas depth: the batch has no depth (dcur / bank_depth)")
        dep = torch.cat([b["dcur"][:, None], b["bank_depth"]], 1).float()
        prefer = torch.zeros(M + 1, dtype=torch.bool, device=dev); prefer[0] = True
        far = torch.zeros(B, M + 1, dtype=torch.bool, device=dev); far[:, 0] = True
        cv = G.depth_canvas(tgt.K, tgt.T, lat, dep, torch.ones_like(ok), T, K, age, ok, prefer, far, ph, pw, cfg.ground_z, conf=cfg.cv_conf, tgt=tgt)
        if cfg.cv_conf:
            cv, cf = cv
    else:
        r = G.reproject_canvas(tgt.K, tgt.T, lat, T, K, age, ok, ph, pw, cfg.ground_z, conf=cfg.cv_conf, tgt=tgt)
        cv = torch.cat(list(r[:3]), 1)
        if cfg.cv_conf:
            cf = r[3] * G.conf_age(r[2] * 8.0) * r[1]
    sid = None
    if pixel:
        sid, cv = cv[:, 4:5], torch.cat([cv[:, :4], cv[:, 5:]], 1)
    out = torch.cat([cv] + ([cf] if cf is not None else []), 1)
    if pixel:
        out, rgb = _pixel_canvas(cfg, b, out, sid, codec)
        return (out, rgb) if want_rgb else out
    return (out, None) if want_rgb else out


_WARNED = [False]


def select_sources(cfg, P, R0, T, K, depth, ages, winner_px, Himg, Wimg, W8):
    """PER-PIXEL, CONSISTENCY-CHECKED SOURCE SELECTION (--mem-check). P [B,3,n] hypothesised 3-D points (ego_t), R0 [B,n] their range from the pano centre, T [B,N,4,4] source cameras (camera -> ego_t, index 0 = the live frame), K [B,3,3] image K,
    depth [B,N,h,w] each source's OWN depth (m, forward z, 0 = none; latent grid), ages [B,N] s, winner_px [B,n] index of the source the latent canvas z-buffer chose, image size, pano pixel width W8.
    A source is ACCEPTED for a pixel when (a) the point projects inside it with --mem-margin px, (b) its own depth at the projected pixel agrees with the point's depth: |z - z_src| <= --mem-tol-rel z + --mem-tol-abs (the live frame also passes when it was the
    z-buffer winner), (c) memory only: range <= --mem-max-dist, age <= --mem-max-age, source pixel footprint / pano pixel footprint <= --mem-max-footprint. Selection: the live frame if accepted, else the accepted memory frame with the smallest footprint (newest on ties);
    then a majority filter (--mem-smooth px window) makes the map piecewise constant; a pixel is valid only if its majority frame is accepted there and, for memory, >= --mem-min-views frames are accepted. Confidence = 1 - normalised depth error.
    -> sel [B,n] long (best accepted source per pixel, before smoothing), acc [B,N,n] bool, err [B,N,n], q [B,N,n], anyacc [B,n], grids [B,N,n,2] (grid_sample coordinates into the source images)"""
    B, N = T.shape[:2]
    n = P.shape[-1]
    dev = P.device
    acc = torch.zeros(B, N, n, dtype=torch.bool, device=dev)
    q = torch.full((B, N, n), 1e9, device=dev)
    err = torch.ones(B, N, n, device=dev)
    grids = []
    m = float(cfg.mem_margin)
    for k in range(N):
        Pc = T[:, k, :3, :3].transpose(1, 2) @ (P - T[:, k, :3, 3:4])
        z = Pc[:, 2]
        zs = z.clamp(min=1e-3)
        u = K[:, 0, 0, None] * Pc[:, 0] / zs + K[:, 0, 2, None]
        v = K[:, 1, 1, None] * Pc[:, 1] / zs + K[:, 1, 2, None]
        gr = G.safe_grid(torch.stack([2 * u / Wimg - 1, 2 * v / Himg - 1], -1))
        grids.append(gr)
        mk = 0.0 if k == 0 else m                                                  # the live frame shares the pano centre: no margin beyond the image itself (bilinear sampling uses border padding)
        inside = (z > 0.1) & (u >= mk) & (u <= Wimg - mk) & (v >= mk) & (v <= Himg - mk)
        zsrc = F.grid_sample(depth[:, k:k + 1].float(), gr[:, None], mode="nearest", padding_mode="border", align_corners=False)[:, 0, 0]
        tol = cfg.mem_tol_rel * z + cfg.mem_tol_abs
        cons = (zsrc > 0.5) & ((z - zsrc).abs() <= tol)
        err[:, k] = ((z - zsrc).abs() / tol.clamp(min=1e-6)).clamp(max=1.0)
        if k == 0:
            acc[:, k] = inside                                                       # live: accepted wherever it projects inside the image, no depth test (its ray from the pano centre is exact whatever the range)
            q[:, k] = 0.0
        else:
            foot = (z / K[:, 0, 0, None]) / (R0 * (2 * math.pi / W8)).clamp(min=1e-6)
            acc[:, k] = inside & cons & (R0 <= cfg.mem_max_dist) & (ages[:, k - 1, None] <= cfg.mem_max_age) & (foot <= cfg.mem_max_footprint)
            q[:, k] = foot + 1e-3 * k
    key = torch.where(acc, q, torch.full_like(q, float("inf")))
    sel = key.argmin(1)
    anyacc = acc.any(1)
    return sel, acc, err, q, anyacc, torch.stack(grids, 1)


def live_priority(maj, acc):
    """pixels the live frame accepts are never switched to a memory frame by the majority filter (maj [B,n] long, acc [B,N,n] bool)"""
    return torch.where(acc[:, 0], torch.zeros_like(maj), maj)


def _majority(sel, anyacc, H8, W8, ks, N):
    """majority filter of the per-pixel source map over a ks x ks window (circular in the columns) -> [B,n] long"""
    B = sel.shape[0]
    if ks <= 1:
        return sel
    oh = F.one_hot(sel.reshape(B, H8, W8), N).permute(0, 3, 1, 2).float() * anyacc.reshape(B, 1, H8, W8).float()
    p = ks // 2
    oh = F.pad(F.pad(oh, (p, p, 0, 0), mode="circular"), (0, 0, p, p), mode="replicate")
    return F.avg_pool2d(oh, ks, stride=1).argmax(1).reshape(B, -1)


def _pixel_canvas(cfg, b, cv, sid, codec):
    """PIXEL CANVAS (--canvas-space pixel). The latent canvas `cv` (splat of source latents) decides WHICH cells are covered and the range hypothesis of each (its z-buffer winner); the colour comes from the source RGB frames by the INVERSE route: every pano PIXEL's
    3-D point (range of its cell, temporal.upsample_range) is projected into a source frame and sampled bilinearly (no holes when magnifying; the live frame shares the pano centre, so its content is exact whatever the range).
    --mem-check on (default; needs --canvas depth): the source of each pixel is chosen per pixel among ALL frames with the consistency checks of `select_sources` (own-depth agreement, distance, footprint, >= --mem-min-views agreeing frames, majority-smoothed source map):
    pixels with no accepted frame stay INVALID (empty cells are painted by the model / the cache; better empty than wrong). off: the latent canvas z-buffer winner supplies the colour as before (patchwork of inconsistent frames on the sides).
    A cell is valid when >= --mem-cell-frac of its pixels are (check on) / all 64 are (off); invalid pixels of a valid cell are filled with the cell's mean valid colour. The RGB canvas is TAESD-encoded with circular padding -> canvas latent; valid / age / depth / confidence keep their latent-resolution meaning:
    age = of the cell's majority source, confidence = (1 - depth error) x age factor with the check, zeroed where invalid. -> (canvas [B,C,h,w], canvas RGB [B,3,8h,8w] 0..1). Extra I/O: the source frames' RGB (cur_rgb, bank_rgb), memory depth (dcur, bank_depth)."""
    from . import temporal as TMp
    B = cv.shape[0]
    dev = cv.device
    h, w = cv.shape[-2:]
    N = b["bank"].shape[1] + 1
    H8, W8 = 8 * h, 8 * w
    valid = cv[:, 4:5] > 0
    ident = (sid.round().long() - 1).clamp(min=0).float()
    rho, _ = TMp.range_hypothesis(cfg, b["Tcur"][:, 2, 3], cv, None)
    rho = torch.where(valid, rho, torch.ones_like(rho))
    rp = TMp.upsample_range(rho, torch.where(valid, ident, torch.full_like(ident, N)), ncls=N + 1)
    up = lambda x: F.interpolate(x.float(), scale_factor=8, mode="nearest")  # noqa: E731
    id_px, valid_px = up(ident), up(valid.float())
    d = PI.pano_dirs(H8, W8, dev).reshape(1, 3, -1)
    o = b["Tcur"][:, :3, 3].float()
    P = o[:, :, None] + d * rp.reshape(B, 1, -1)
    src = torch.cat([b["cur_rgb"][:, None], b["bank_rgb"]], 1)                           # uint8 [B,N,H,W,3]
    Himg, Wimg = src.shape[2:4]
    T = torch.cat([b["Tcur"][:, None], b["bank_T"]], 1).float()
    K = b["Kf"].float()
    ages = b["bank_age"].float()
    use_check = cfg.mem_check and "dcur" in b and "bank_depth" in b
    rgb = torch.full((B, 3, H8, W8), 0.5, device=dev)
    conf_px = torch.zeros(B, 1, H8, W8, device=dev)
    if use_check:
        depth = torch.cat([b["dcur"][:, None], b["bank_depth"]], 1)
        okb = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), b["bank_valid"].bool()], 1)
        depth = depth * okb[:, :, None, None].float()
        sel, acc, err, q, anyacc, grids = select_sources(cfg, P, rp.reshape(B, -1), T, K, depth, ages, id_px.reshape(B, -1).long(), Himg, Wimg, W8)
        maj = _majority(sel, anyacc & (valid_px.reshape(B, -1) > 0), H8, W8, cfg.mem_smooth, N)
        maj = live_priority(maj, acc)
        accm = acc.gather(1, maj[:, None])[:, 0]
        nview = acc.sum(1)
        vpx = (accm & (valid_px.reshape(B, -1) > 0) & ((maj == 0) | (nview >= cfg.mem_min_views))).float().reshape(B, 1, H8, W8)
        errm = err.gather(1, maj[:, None])[:, 0]
        conf_px = ((1 - errm) * (maj > 0).float() + (maj == 0).float()).reshape(B, 1, H8, W8) * vpx
        sel_px = maj.reshape(B, 1, H8, W8).float()
        for n_ in range(N):
            if not bool((sel_px == n_).any()):
                continue
            img = src[:, n_].permute(0, 3, 1, 2).float() / 255.0
            s_ = F.grid_sample(img, grids[:, n_].reshape(B, H8, W8, 2), mode="bilinear", padding_mode="border", align_corners=False)
            rgb = torch.where(sel_px == n_, s_, rgb)
    else:
        vpx = torch.zeros(B, 1, H8, W8, device=dev)
        sel_px = id_px
        for n_ in range(N):
            sel = (id_px == n_)
            if not bool(sel.any()):
                continue
            Pc = T[:, n_, :3, :3].transpose(1, 2) @ (P - T[:, n_, :3, 3:4])
            z = Pc[:, 2]
            zs = z.clamp(min=1e-3)
            u = (K[:, 0, 0, None] * Pc[:, 0] / zs + K[:, 0, 2, None]).reshape(B, H8, W8)
            v = (K[:, 1, 1, None] * Pc[:, 1] / zs + K[:, 1, 2, None]).reshape(B, H8, W8)
            inside = ((z.reshape(B, H8, W8) > 0.1) & (u >= 0) & (u <= Wimg) & (v >= 0) & (v <= Himg)).float()[:, None]
            grid = G.safe_grid(torch.stack([2 * u / Wimg - 1, 2 * v / Himg - 1], -1))
            img = src[:, n_].permute(0, 3, 1, 2).float() / 255.0
            s_ = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
            rgb = torch.where(sel, s_, rgb)
            vpx = torch.where(sel, inside, vpx)
        vpx = vpx * valid_px
        conf_px = None
    if use_check:
        frac = F.avg_pool2d(vpx, 8)
        live_src = (F.avg_pool2d((sel_px == 0).float() * vpx, 8) > 0.5 * frac.clamp(min=1e-6)).float()      # cells whose pixels mostly come from the live frame: strict (all 64 pixels), no mean fill
        vcell = torch.where(live_src > 0, (frac > 0.999).float(), (frac >= cfg.mem_cell_frac).float())
        mean_rgb = F.avg_pool2d(rgb * vpx, 8) / F.avg_pool2d(vpx, 8).clamp(min=1e-6)
        rgb = torch.where((vpx > 0) | (up(live_src) > 0), rgb, up(mean_rgb))
        rgb = torch.where(up(vcell) > 0, rgb, torch.full_like(rgb, 0.5)).clamp(0, 1)
        oh = F.one_hot(sel_px.long().reshape(B, H8, W8), N).permute(0, 3, 1, 2).float() * vpx
        cell_src = F.avg_pool2d(oh, 8).argmax(1, keepdim=True)
        age_cell = torch.cat([torch.zeros(B, 1, device=dev), ages], 1).gather(1, cell_src.reshape(B, -1)).reshape(B, 1, h, w)
        conf_cell = F.avg_pool2d(conf_px, 8) / frac.clamp(min=1e-6)
    else:
        vcell = -F.max_pool2d(-vpx, 8)                                                   # a cell is valid only if ALL its pixels are
        rgb = torch.where(up(vcell) > 0, rgb, torch.full_like(rgb, 0.5)).clamp(0, 1)
    lat = TMp.encode_circ(codec, rgb)
    live_px = ((sel_px == 0) & (vpx > 0)).float()
    live_cell = ((F.avg_pool2d(live_px, 8) > 0.999) & (vcell > 0)).float()
    if bool(live_cell.any()):                                                          # LIVE cells are encoded from the live camera ALONE (everything else filled from live neighbours): the latent of a live cell no longer depends on what memory happens to sit next to it, with the check on or off
        from .paintcache import fill_invalid
        lat_live = TMp.encode_circ(codec, fill_invalid(rgb, up(live_cell)).clamp(0, 1))
        lat = torch.where(live_cell > 0, lat_live, lat)
    out = cv.clone()
    out[:, :4] = lat * vcell
    out[:, 4:5] = vcell
    out[:, 5:] = cv[:, 5:] * vcell
    if use_check:
        out[:, 5:6] = age_cell / 8.0 * vcell
        if cfg.cv_conf:
            out[:, -1:] = conf_cell * G.conf_age(age_cell) * vcell
    return out, rgb


class SDTurboPano(SDTurboNet):
    ray_ch = 5

    def __init__(self, cfg, stats=None, device=None):
        super().__init__(cfg, stats, device)
        self.wrap_pad = cfg.pg_pad
        if cfg.prev_cond and cfg.prev_noise < 0:
            a, sg = TM.sigma_level(self.ab)
            print(f"[painter] --prev-noise < 0: previous latent noised at the model's own level, --sd-t-step {cfg.sd_t_step}: sqrt(ab) {a:.4f}, sqrt(1 - ab) {sg:.4f}", flush=True)

    def prepare(self, b, mem_mode=None, gen=None, cv_drop=False):
        ph, pw = self.cfg.pano_lat_hw
        cv, canvas_rgb = pano_canvas(self.cfg, b, ph, pw, codec=getattr(self, "codec", None), want_rgb=True)
        if cv_drop and self.cfg.cv_conf and self.cfg.cv_drop_p > 0:
            cv = GAN.canvas_dropout(cv, self.cfg, gen)
        ray = PI.ray_features(ph, pw, cv.device)[None].expand(cv.shape[0], -1, -1, -1)
        cond = dict(ctx=None, mask=None, ray=ray, canvas=cv)
        if canvas_rgb is not None:
            cond["canvas_rgb"] = canvas_rgb
        if self.cfg.occ_ch:
            from . import occ_cond as OC
            cond["occ"] = OC.cond_from_batch(self.cfg, b, "pano")
        pc = getattr(self, "pc", None)
        if pc is not None:                                                        # inference-time paint cache (paintcache.py): cached paint enters the canvas where reality has nothing
            cond["canvas"] = pc.compose(b, cv, cond.get("occ"), rgb=cond.get("canvas_rgb"))
            cv = cond["canvas"]
        if self.cfg.prev_cond or self.cfg.w_temporal > 0:                        # temporal.py: range hypothesis per cell (+ which source it came from), warped previous output
            rho, src = TM.range_hypothesis(self.cfg, b["Tcur"][:, 2, 3], cv, cond.get("occ"))
            cond["rho"], cond["rho_src"] = rho, src
            if self.cfg.prev_cond:
                cond["prev"], cond["prev_valid"], cond["prev_keep"] = TM.prev_channels(self.cfg, b, rho, cond.get("occ"), self.ab, self.training, codec=getattr(self, "codec", None), src=src)
        return cond, None


def roll_batch(b, cond, gen=None, ks=None):
    """random per-sample horizontal roll (cells) of the pano target, mask, RGB, canvas and ray channels (consistent: the whole scene yawed). -> new (b, cond)"""
    B, _, ph, pw = cond["canvas"].shape
    ks = torch.randint(0, pw, (B,), generator=gen).tolist() if ks is None else list(ks)
    b2, c2 = dict(b), dict(cond)
    b2["roll_k"] = torch.tensor(ks)
    for name, d_ in (("tgt", 1), ("emask", 1)):
        b2[name] = torch.stack([torch.roll(b[name][i], ks[i], dims=-1) for i in range(B)])
    if "tgt_rgb" in b:
        b2["tgt_rgb"] = torch.stack([torch.roll(b["tgt_rgb"][i], 8 * ks[i], dims=1) for i in range(B)])
    c2["canvas"] = torch.stack([torch.roll(cond["canvas"][i], ks[i], dims=-1) for i in range(B)])
    c2["ray"] = torch.stack([torch.roll(cond["ray"][i], ks[i], dims=-1) for i in range(B)])
    for name in ("occ", "prev", "prev_valid", "rho", "rho_src"):
        if name in cond:
            c2[name] = torch.stack([torch.roll(cond[name][i], ks[i], dims=-1) for i in range(B)])
    return b2, c2


def unroll(x, ks):
    """undo roll_batch on a [B,C,h,w] tensor (the rolled frame -> the un-rolled pano frame that the next frame's previous-output channels expect)"""
    return torch.stack([torch.roll(x[i], -int(ks[i]), dims=-1) for i in range(x.shape[0])])


# ----------------------------------------------------------------------------- losses
def windows(cfg, B, pw, gen=None):
    """random window starts [B,n] (cells); returns column index tensors latent [B,n,L] (incl. margin) and pixel [B,n,Lp] (window without margin)"""
    n, cw, m = cfg.pg_ncrops, cfg.pg_crop, cfg.pg_margin
    c0 = torch.randint(0, pw, (B, n), generator=gen)
    lat_idx = (c0[:, :, None] + torch.arange(-m, cw + m)[None, None]) % pw
    px = (c0[:, :, None, None] + torch.arange(cw)[None, None, :, None]) * 8 + torch.arange(8)[None, None, None]
    return lat_idx, px.reshape(B, n, cw * 8) % (pw * 8)


def pano_g_loss(net, Dn, cond, b, vae, lp, cfg, device, adv_on, reader=None, want_z=False):
    """-> (loss, logs, img_fake [B*n,3,H,L] with grad, gt_c [B*n,3,H,L]) (+ z0 [B,4,h,w] when want_z). reader: frozen layout reader of `--w-critic` (reader.py)."""
    z0 = MF.sample_one_step(net, cond, b["tgt"].shape, device)
    B, _, ph, pw = z0.shape
    m = GAN.lat_mask(b, z0)
    l_lat = GAN.masked_l1(z0, b["tgt"], m)
    if cfg.w_live > 0 and cfg.canvas_space == "pixel":                         # extra weight on what the model is SHOWN: live-camera canvas cells
        lm = live_cells(cfg, cond["canvas"]) * m
        if float(lm.sum()) > 0:
            l_lat = l_lat + cfg.w_live * GAN.masked_l1(z0, b["tgt"], lm)
    lat_idx, px_idx = windows(cfg, B, pw)
    lat_idx, px_idx = lat_idx.to(device), px_idx.to(device)
    n, mg = cfg.pg_ncrops, cfg.pg_margin
    zw = torch.stack([torch.stack([z0[i][:, :, lat_idx[i, j]] for j in range(n)]) for i in range(B)]).reshape(B * n, 4, ph, -1)   # [B*n,4,h,L]
    img = vae.decode(zw)[..., 8 * mg:zw.shape[-1] * 8 - 8 * mg]                      # margin cropped off
    gt = torch.stack([torch.stack([b["tgt_rgb"][i][:, px_idx[i, j]].permute(2, 0, 1) for j in range(n)]) for i in range(B)]).reshape(B * n, 3, ph * 8, -1).float() / 255.0
    cm = torch.stack([torch.stack([m[i][:, :, lat_idx[i, j, mg:-mg]] for j in range(n)]) for i in range(B)]).reshape(B * n, 1, ph, -1)
    mi = GAN.img_mask(cm, img.shape[-2:])
    img_raw = img
    gt_c = GAN.composite(gt, img, mi)
    img = GAN.composite(img, img, mi)
    l1 = GAN.masked_l1(img, gt_c, mi)
    lpv = lp(img * 2 - 1, gt_c * 2 - 1).mean()
    loss = cfg.w_lat_l1 * l_lat + cfg.w_l1 * l1 + cfg.w_lpips * lpv
    if cfg.w_layout > 0 and "occ" in cond:
        from . import occ_cond as OC
        ll = OC.layout_loss(z0, b["tgt"], m, cond["occ"], cfg)
        loss = loss + ll
    logs = dict(g_lat_l1=float(l_lat), aux_l1=float(l1), aux_lpips=float(lpv), valid_frac=float(m.mean()))
    if reader is not None and cfg.w_critic > 0:                                   # critic: our own perception reads the painted window; penalise disagreement with the conditioning layout
        from . import reader as RD
        occ_w = torch.stack([torch.stack([cond["occ"][i][:, :, lat_idx[i, j, mg:-mg]] for j in range(n)]) for i in range(B)]).reshape(B * n, cond["occ"].shape[1], ph, -1)
        lc, lg = RD.critic_loss(reader, img_raw, occ_w)
        loss = loss + cfg.w_critic * lc
        logs.update(critic=float(lc), **lg)
    if adv_on:
        Dn.requires_grad_(False)
        adv = GAN.g_hinge(Dn(img))
        Dn.requires_grad_(True)
        loss = loss + cfg.gan_weight * adv
        logs["g_adv"] = float(adv)
    if want_z:
        return loss, logs, img, gt_c, z0
    return loss, logs, img, gt_c


# ----------------------------------------------------------------------------- rollout training
def prev_real_p_at(cfg, step):
    if cfg.prev_real_p_end < 0:
        return cfg.prev_real_p
    return cfg.prev_real_p + (cfg.prev_real_p_end - cfg.prev_real_p) * min(step / max(cfg.steps, 1), 1.0)


def pano_seq_step(net, Dn, b, vae, lp, cfg, device, adv_on, step=0, reader=None, backward=True, gen=None):
    """ROLLOUT TRAINING ('learns from its own mistakes'), in the spirit of Self Forcing (Huang et al. 2025, arXiv 2506.08009: train an autoregressive video generator on its OWN previous outputs instead of ground-truth context, so the
    train-time context matches the test-time context and errors stop compounding). No number from that paper is used here.  b = a collated SeqDS batch [B, L, ...] (L = --seq-len consecutive keyframes, 0.5 s apart in nuScenes).
    Frame 1 is painted with NO previous output (channels zero, flag 0). For k = 2..L the model gets ITS OWN previous painted latent (detached unless --prev-grad), per sample replaced with probability --prev-real-p (schedule: --prev-real-p-end)
    by the REAL previous target (teacher forcing, stable early training). Losses at every frame against the real targets: masked latent L1 + windowed decoded L1 / LPIPS / GAN (+ layout / critic when on) and, from frame 2 on, the temporal-consistency
    loss --w-temporal (current output warped back to the previous pose vs the previous output, static valid cells). Each frame's loss / L is backpropagated immediately (graph freed; memory = one frame) unless --prev-grad: then the previous
    frame's graph is kept one more step (memory ~ 2 frames) so the loss of frame k also reaches frame k-1's parameters' contribution. backward=False returns the summed loss tensor instead (tests).
    -> (loss float | tensor, logs, img [sum B*n,3,H,L] detached, gt_c, [z0 per frame, un-rolled, detached])"""
    L = b["tgt"].shape[1]
    B = b["tgt"].shape[0]
    p_real = prev_real_p_at(cfg, step)
    object.__setattr__(net, "codec", vae)
    prev = None
    total, logs_all, imgs, gts, zs = 0.0, {}, [], [], []
    for k in range(L):
        bk = frame(b, k)
        n_real = 0
        if k > 0:
            tf = (torch.rand(B, generator=gen) < p_real).to(device).view(B, 1, 1, 1)
            n_real = int(tf.sum())
            own = prev["z"]
            bk["prev_lat"] = torch.where(tf, bk["prev_tgt"], own)
            bk["prev_valid"] = torch.where(tf[:, 0], bk["prev_emask"], torch.ones_like(bk["prev_emask"]))
            bk["prev_ok"] = torch.ones(B, dtype=torch.bool, device=device)
        cond, _ = net.prepare(bk, cv_drop=True)
        if cfg.pg_roll:
            bk, cond_r = roll_batch(bk, cond, gen)
        else:
            bk, cond_r = dict(bk, roll_k=torch.zeros(B, dtype=torch.long)), cond
        loss, logs, img, gt_c, z0 = pano_g_loss(net, Dn, cond_r, bk, vae, lp, cfg, device, adv_on, reader=reader, want_z=True)
        zu = unroll(z0, bk["roll_k"])
        if k > 0 and cfg.w_temporal > 0:
            mob_c = OC_mobile(cond) if "occ" in cond else torch.zeros_like(zu[:, :1])
            lt, frac = TM.temporal_loss(cfg, bk, zu, prev["z"], prev["rho"], mob_c, prev["mob"], cond.get("prev_keep") if "prev_keep" in cond else None, codec=vae)
            loss = loss + lt
            logs.update(temporal=float(lt), temporal_cells=frac)
        loss = loss / L
        if backward:
            loss.backward(retain_graph=bool(cfg.prev_grad and k < L - 1))
            total += float(loss)
        else:
            total = total + loss
        logs.update(prev_real_frac=n_real / B if k > 0 else 0.0)
        for kk, v in logs.items():
            logs_all.setdefault(kk, []).append(v)
        imgs.append(img.detach()); gts.append(gt_c.detach()); zs.append(zu.detach())
        prev = dict(z=zu if cfg.prev_grad else zu.detach(), rho=cond["rho"] if "rho" in cond else None, mob=OC_mobile(cond) if "occ" in cond else torch.zeros_like(zu[:, :1]))
    logs_m = {kk: sum(v) / len(v) for kk, v in logs_all.items()}
    return total, logs_m, torch.cat(imgs), torch.cat(gts), zs


def OC_mobile(cond):
    from . import occ_cond as OC
    return OC.mobile_mask(cond["occ"])


# ----------------------------------------------------------------------------- data
def _pano_files(cache, name):
    d = Path(cache) / name
    return d / "pano_lat.npy", d / "pano_mask.npy", d / "pano_gain.npy", d / "pano_done"


class PanoDS(D.PainterDS):
    """one sample per (scene, keyframe): the pinhole painter's front history + depth (canvas sources) and the panorama target from the pano cache"""

    def __init__(self, scenes, cache, cfg, train=True, load_rgb=False):
        super().__init__(scenes, cache, cfg, train, load_rgb)
        miss = [s["name"] for s in scenes if not _pano_files(cache, s["name"])[3].exists()]
        if miss:
            raise SystemExit(f"FATAL: --pano-gen true: {len(miss)} scenes have no pano cache in {cache} (e.g. {miss[:3]}): run `precompute --only pano`")
        base = [(si, kf) for si, s in enumerate(scenes) for kf in range(cfg.min_kf, s["n"])]
        self.index = base if train else base[::max(cfg.val_stride, 1)]
        self._plru = {}
        self.ph, self.pw = cfg.pano_lat_hw
        self.bottom = [float(x) for x in cfg.elev_mask_bottom.split(",")]

    def _pano(self, si):
        if si not in self._plru:
            a, b_, c, _ = _pano_files(self.cache, self.scenes[si]["name"])
            self._plru[si] = (np.load(a, mmap_mode="r"), np.load(b_, mmap_mode="r"), np.load(c))
            while len(self._plru) > 8:
                self._plru.pop(next(iter(self._plru)))
        return self._plru[si]

    def stitch(self, si, kf, gains):
        s = self.scenes[si]
        Einv = np.linalg.inv(s["ego"][kf])
        Ts = [Einv @ s["c2g"][kf, c] for c in range(6)]
        imgs = [torch.from_numpy(D.load_img(Path(self.cfg.nusc_root) / s["files"][kf][c], self.H, self.W)).permute(2, 0, 1).float() / 255.0 for c in range(6)]
        img, valid, _, _ = PI.stitch_rgb(imgs, s["K"], Ts, Ts[0][:3, 3], self.ph * 8, self.pw * 8, gains=gains, feather_deg=self.cfg.pg_feather_deg, bottom=self.bottom, join=self.cfg.pg_join, join_margin_deg=self.cfg.pg_join_margin_deg)
        return (img.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)

    def __getitem__(self, i):
        return self.get(*self.index[i])

    def scene_kfs(self, si):
        return list(range(self.cfg.min_kf, self.scenes[si]["n"]))

    def kf_time(self, si, kf):
        return float(self.scenes[si]["ts"][kf] - self.scenes[si]["ts"][self.cfg.min_kf])

    def get(self, si, kf):
        d = self.item(si, kf, 0, 0, _load_rgb=False)
        lat, mask, gain = self._pano(si)
        d["tgt"] = self.nlat(lat[kf])
        d["prev_tgt"] = self.nlat(lat[kf - 1])                               # the REAL previous keyframe's panorama (teacher forcing); kf >= min_kf >= 1
        d["prev_emask"] = np.array(mask[kf - 1], np.float32)
        d["emask"] = np.array(mask[kf], np.float32)
        d["cam"] = 0
        if self.cfg.canvas_space == "pixel":                                 # source RGB of the canvas (live front frame + bank): extra I/O, M + 1 JPEG decodes per sample
            s = self.scenes[si]
            d["cur_rgb"] = D.load_img(Path(self.cfg.nusc_root) / s["files"][kf][0], self.H, self.W)
            d["bank_rgb"] = np.zeros((self.cfg.mem_frames, self.H, self.W, 3), np.uint8)
            for m_ in range(self.cfg.mem_frames):
                if kf - 1 - m_ < 0:
                    break
                d["bank_rgb"][m_] = D.load_img(Path(self.cfg.nusc_root) / s["files"][kf - 1 - m_][0], self.H, self.W)
        if self.load_rgb:
            d["tgt_rgb"] = self.stitch(si, kf, torch.from_numpy(np.array(gain[kf], np.float32)))
        return d


class PanoSynth(D.SyntheticDS):
    """smoke: pinhole synthetic history + panorama target stitched from 6 synthetic camera images of a known texture (same code path as the real data)"""

    def __init__(self, cfg, n=32, train=True):
        super().__init__(cfg, n, train)
        self.ph, self.pw = cfg.pano_lat_hw
        self.index = [(0, k) for k in range(max(n // 6, 1))]
        self.ms = []

    def __getitem__(self, i):
        return self.get(0, i)                                                  # smoke: i is the seed / keyframe id, as before

    def scene_kfs(self, si):
        return [k for _, k in self.index]

    def kf_time(self, si, kf):
        return 0.5 * kf

    def get(self, si, i):
        t0 = time.time()
        d = self.item(0, i, 0, 0)
        d["prev_tgt"] = np.random.default_rng(i - 1 if i > 0 else 99991).standard_normal((4, self.ph, self.pw)).astype(np.float32)
        d["prev_emask"] = np.ones((self.ph, self.pw), np.float32)
        rig = self.rig
        imgs, Ks = synth_cameras(rig, self.Kp, self.H, self.W, seed=i)
        img, valid, g, _ = PI.stitch_rgb(imgs, Ks, rig, rig[0][:3, 3], self.ph * 8, self.pw * 8, feather_deg=self.cfg.pg_feather_deg, join=self.cfg.pg_join, join_margin_deg=self.cfg.pg_join_margin_deg)
        d["tgt"] = np.random.default_rng(i).standard_normal((4, self.ph, self.pw)).astype(np.float32)
        d["cur_rgb"] = (imgs[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)          # the front camera image (the synthetic scene is at infinity and the ego does not rotate: the bank frames show the same picture)
        d["bank_rgb"] = np.repeat(d["cur_rgb"][None], self.cfg.mem_frames, 0)
        d["emask"] = PI.latent_mask(valid, 0.999 if self.cfg.pg_join == "mask" else 0.75).numpy()
        d["tgt_rgb"] = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        d["cam"] = 0
        self.ms.append(1000 * (time.time() - t0))
        return d


class SeqDS(torch.utils.data.Dataset):
    """L consecutive keyframes (0.5 s apart in nuScenes) of one scene as ONE sample: every array of `base.get(si, kf)` stacked along a new leading axis (collated: [B, L, ...]). Starts = base.index entries whose L - 1 successors are all in base.index."""

    def __init__(self, base, L):
        self.base, self.L = base, L
        have = set(base.index)
        self.starts = [(si, kf) for si, kf in base.index if all((si, kf + j) in have for j in range(L))]
        if not self.starts:
            raise SystemExit(f"FATAL: --seq-len {L}: no scene has {L} consecutive keyframes in this split")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        si, kf = self.starts[i]
        items = [self.base.get(si, kf + j) for j in range(self.L)]
        return {k: np.stack([np.asarray(it[k]) for it in items]) for k in items[0]}


def frame(b, k):
    """frame k of a collated sequence batch [B, L, ...] -> the single-frame batch dict"""
    return {n: v[:, k] for n, v in b.items()}


def texture(th, te, seed=0):
    """known smooth colour texture of (yaw, tan elevation): RGB in 0.15 .. 0.85 (a function of direction only: valid for cameras at any position, as a scene at infinity)"""
    r = np.random.default_rng(seed)
    a = r.uniform(0.5, 1.5, 3)
    return torch.stack([0.5 + 0.35 * torch.sin(2 * th * (k + 1) / 2 + a[k] * 3 * te + k) * torch.cos(k + 2 * te) for k in range(3)])


def synth_cameras(rig, K, H, W, seed=0, gains=None, Kw=None):
    """6 camera images (0..1) of `texture` seen by the rig (pure direction lookup), optional per-camera per-channel LINEAR gains [6,3] injected as exposure. Kw: dict cam -> own K (e.g. a wider back camera)."""
    imgs, Ks = [], []
    v_, u_ = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    for c in range(6):
        Kc = torch.as_tensor(Kw[c] if Kw and c in Kw else K, dtype=torch.float32)
        d = torch.as_tensor(rig[c][:3, :3], dtype=torch.float32) @ torch.linalg.solve(Kc, torch.stack([u_, v_, torch.ones_like(u_)], 0).reshape(3, -1))
        th = torch.atan2(d[1], d[0])
        te = d[2] / torch.sqrt(d[0] ** 2 + d[1] ** 2)
        im = texture(th, te, seed).reshape(3, H, W)
        if gains is not None:
            im = (im.clamp(0, 1).pow(PI.GAMMA) * torch.as_tensor(gains[c], dtype=torch.float32).view(3, 1, 1)).clamp(0, 1).pow(1 / PI.GAMMA)
        imgs.append(im); Ks.append(Kc.numpy())
    return imgs, np.stack(Ks)


def build(cfg, split):
    if cfg.smoke and not cfg.cache:
        ds = PanoSynth(cfg, 32 if split == "train" else 18, train=split == "train")
        return SeqDS(ds, cfg.seq_len) if (cfg.seq_len > 1 and split == "train") else ds
    sp = json.load(open(cfg.nusc_split))
    D.assert_disjoint(sp["train"], sp["val"])
    scenes = D.load_scenes(cfg.nusc_root, cfg.nusc_version, sp[split], *cfg.hw)
    if not scenes:
        raise SystemExit(f"no {split} scenes with all 6 cameras under {cfg.nusc_root}")
    ds = PanoDS(scenes, cfg.cache, cfg, train=split == "train", load_rgb=True)
    return SeqDS(ds, cfg.seq_len) if (cfg.seq_len > 1 and split == "train") else ds


# ----------------------------------------------------------------------------- precompute --only pano
@torch.no_grad()
def pano_pass(cfg, sp, device, vae=None):
    """pano_lat.npy [n,4,ph,pw] fp16 (RAW TAESD latent of the stitched panorama), pano_mask.npy [n,ph,pw] uint8 (>= 75 % rule), pano_gain.npy [n,6,3] f32, pano_info.json per scene (overlap pixels, fallbacks), pano_done. Resumable per scene, atomic."""
    from . import model as M
    H, W = cfg.hw
    ph, pw = cfg.pano_lat_hw
    cache = Path(cfg.cache)
    vae = vae or M.Vae(cfg.taesd_id, None, stub=False).to(device)
    bottom = [float(x) for x in cfg.elev_mask_bottom.split(",")]
    for split in ("train", "val"):
        scenes = D.load_scenes(cfg.nusc_root, cfg.nusc_version, sp[split], H, W)
        print(f"[precompute pano] {split}: {len(scenes)} scenes", flush=True)
        for s in scenes:
            d = cache / s["name"]
            lf, mf, gf, done = _pano_files(cache, s["name"])
            if done.exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            n = s["n"]
            lat = np.zeros((n, 4, ph, pw), np.float16)
            mask = np.zeros((n, ph, pw), np.uint8)
            gains = np.ones((n, 6, 3), np.float32)
            infos = []
            for i in range(n):
                Einv = np.linalg.inv(s["ego"][i])
                Ts = [Einv @ s["c2g"][i, c] for c in range(6)]
                imgs = [torch.from_numpy(D.load_img(Path(cfg.nusc_root) / s["files"][i][c], H, W)).permute(2, 0, 1).float() / 255.0 for c in range(6)]
                img, valid, g, info = PI.stitch_rgb(imgs, s["K"], Ts, Ts[0][:3, 3], ph * 8, pw * 8, feather_deg=cfg.pg_feather_deg, bottom=bottom, lim=(cfg.pg_gain_lo, cfg.pg_gain_hi), min_px=cfg.pg_min_px, join=cfg.pg_join, join_margin_deg=cfg.pg_join_margin_deg)
                lat[i] = vae.encode(img[None].to(device))[0].cpu().numpy().astype(np.float16)             # stats identity (stats=None) -> RAW latent, the cache convention of precompute.py
                mask[i] = PI.latent_mask(valid, 0.999 if cfg.pg_join == "mask" else 0.75).numpy().astype(np.uint8)
                gains[i] = g.numpy()
                infos.append(dict(fallback=info["fallback"], pairs=info["pairs"]) if i % 10 == 0 or info["fallback"] else None)
            for arr, p in ((lat, lf), (mask, mf), (gains, gf)):
                tmp = p.with_name(p.name + ".tmp.npy")
                np.save(tmp, arr)
                tmp.replace(p)
            (d / "pano_info.json").write_text(json.dumps([x for x in infos if x]))
            done.write_text("ok")
            print(f"[precompute pano] {s['name']} {n} keyframes in {time.time() - t0:.1f}s ({1000 * (time.time() - t0) / n:.0f} ms / keyframe), mean valid cells {mask.mean():.3f}", flush=True)
    return 0


# ----------------------------------------------------------------------------- inference / evaluation
def live_cells(cfg, cv):
    """[B,1,h,w] float: canvas cells observed by the live camera (age channel exactly 0; with --keep-live-age also memory cells younger than that many seconds)"""
    lim = max(cfg.keep_live_age, 0.0) / 8.0 + 1e-6
    return ((cv[:, 4:5] > 0) & (cv[:, 5:6] < lim)).float()


def keep_live_weight(cfg, cond):
    """pixel weight [B,1,8h,8w] of the canvas RGB in the final image (--keep-live hard | blend): 1 inside live cells; blend: eroded and box-blurred over --keep-live-feather pixels so the real pixels fade into the painted surround. None without a pixel canvas."""
    if "canvas_rgb" not in cond:
        return None
    m = F.interpolate(live_cells(cfg, cond["canvas"]), scale_factor=8, mode="nearest")
    k = cfg.keep_live_feather
    if cfg.keep_live == "blend" and k > 0:
        x = F.pad(F.pad(m, (k, k, 0, 0), mode="circular"), (0, 0, k, k), mode="replicate")
        e = -F.max_pool2d(-x, 2 * k + 1, stride=1)                                  # erode by k px
        e = F.pad(e, (k, k, k, k), mode="replicate")
        m = F.avg_pool2d(e, 2 * k + 1, stride=1) * m                                 # blur: 1 deep inside, ~0.5 at the eroded border, 0 outside the live cells
    return m


@torch.no_grad()
def paint_pano(net, vae, cfg, b, device, seed=5):
    """ONE forward pass -> (decoded pano image [B,3,8h,8w] 0..1, latent, canvas cond, seconds for generator + decode)"""
    t0 = time.time()
    object.__setattr__(net, "codec", vae)                                         # the TAESD codec for --canvas-space / --warp-space pixel (set BEFORE prepare)
    cond, _ = net.prepare(b)
    gen = torch.Generator(device=device).manual_seed(seed)
    pc = getattr(net, "pc", None)
    z = MF.sample_one_step(net, cond, b["tgt"].shape, device, gen, z1=pc.noise(b["tgt"].shape, device) if pc is not None else None)
    w_live = keep_live_weight(cfg, cond) if cfg.keep_live != "none" else None
    comp = None
    if w_live is not None:                                                        # --keep-live: the final image in live cells is the canvas RGB; re-encode the composite once so the cache / --prev-cond see it
        from . import temporal as TMp
        comp = (w_live * cond["canvas_rgb"] + (1 - w_live) * vae.decode(z).clamp(0, 1)).clamp(0, 1)
        z = TMp.encode_circ(vae, comp)
    if pc is not None:
        z = pc.finish(z)                                                          # hard / blend keep of cache-filled cells, then the painted panorama is stored
    img = vae.decode(z) if (comp is None or pc is not None) else comp
    if w_live is not None and pc is not None:
        img = w_live * cond["canvas_rgb"] + (1 - w_live) * img
    if device == "cuda":
        torch.cuda.synchronize()
    return img, z, cond, time.time() - t0


@torch.no_grad()
def evaluate(cfg, net, vae, ds, device, out, trained_steps):
    """masked pano metrics on held-out val keyframes: generated pano vs stitched target (valid pixels), 90 deg windows through LPIPS, next to (a) the decoded canvas where valid (what the net was given) and (b) the TAESD round trip of the target.
    Also saves strips: [canvas | generated | target] PNG per sample."""
    import cv2
    from . import evaluate as E
    from . import runtime as RT
    lp = RT.build_lpips("alex", device, cfg.smoke)
    n = len(ds) if cfg.eval_n <= 0 else min(cfg.eval_n, len(ds))
    acc = {k: [] for k in ("l1", "psnr", "lpips", "canvas_l1", "canvas_psnr", "rt_l1")}
    sd = Path(out) / f"pano_strips_{cfg.arm}"
    sd.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        b = D.to_device(torch.utils.data.default_collate([ds[i]]), device)
        img, z, cond, _ = paint_pano(net, vae, cfg, b, device)
        gt = b["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0
        m = torch.nn.functional.interpolate(b["emask"][:, None].float(), size=img.shape[-2:], mode="nearest")
        cv = vae.decode(cond["canvas"][:, :4]).clamp(0, 1)
        cm = F.interpolate(cond["canvas"][:, 4:5], size=img.shape[-2:], mode="nearest") * m
        for name, a, mm in (("", img.clamp(0, 1), m), ("canvas_", cv, cm)):
            e = (a - gt)
            den = (mm.sum() * 3).clamp(min=1)
            acc[name + "l1"].append(float((e.abs() * mm).sum() / den))
            acc[name + "psnr"].append(float(10 * torch.log10(1.0 / ((e ** 2 * mm).sum() / den).clamp(min=1e-10))))
        acc["rt_l1"].append(float(((vae.decode(b["tgt"]).clamp(0, 1) - gt).abs() * m).sum() / (m.sum() * 3).clamp(min=1)))
        wc = cfg.pg_crop * 8
        L = [float(lp((img.clamp(0, 1)[..., s:s + wc]) * 2 - 1, gt[..., s:s + wc] * 2 - 1).mean()) for s in range(0, img.shape[-1] - wc + 1, wc)]
        acc["lpips"].append(float(np.mean(L)))
        if i < cfg.sheets:
            strip = np.concatenate([E.to_u8(cv * cm + 0.5 * (1 - cm))[0], E.to_u8(img)[0], E.to_u8(gt * m + 0.5 * (1 - m))[0]], 0)
            cv2.imwrite(str(sd / f"pano_{i:02d}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    res = dict(arm=cfg.arm, pano_gen=True, steps_trained=trained_steps, n=n, pano_lat_hw=list(cfg.pano_lat_hw), metrics={k: float(np.mean(v)) for k, v in acc.items()},
               note="masked to valid pano pixels; lpips = alex on 90 deg windows (generated vs stitched target); rt_l1 = TAESD round trip of the target (floor)")
    json.dump(res, open(Path(out) / f"eval_{cfg.arm}.json", "w"), indent=1)
    print("[eval pano]", json.dumps(res["metrics"]), flush=True)
    return res


def pano_cameras_log(Ks, Ts, H, W):
    """horizontal coverage of every camera (deg) and the overlap of ring neighbours, from the real calibration (logged by the pano pass user; UNVERIFIED numbers in the docs are replaced by this)"""
    cov = []
    for K, T in zip(Ks, Ts):
        yaw = float(np.degrees(np.arctan2(T[1, 2], T[0, 2])))
        half = float(np.degrees(np.arctan(W / 2 / K[0, 0])))
        cov.append((yaw, half))
    return cov
