"""Temporal conditioning / consistency helpers of the panorama painter (`--prev-cond`, `--w-temporal`).  Smoke: smoke_temporal.py.

POSE.  The batch of a keyframe has `Tcur` (front camera -> ego_t, ego_t = ego frame of the CAM_FRONT sample at t) and `bank_T[:, 0]` (the PREVIOUS keyframe's front camera in the same ego_t; consecutive keyframes are 0.5 s apart in nuScenes).
The panorama of a frame is centred on its front camera centre with the axes of ITS ego frame. So the previous panorama has origin o_p = bank_T[0][:3, 3] and axes R_p = (bank_T[0] @ inv(Tcur))[:3, :3] expressed in the current ego_t,
the current one origin o_c = Tcur[:3, 3] and axes I.  A point at range rho along the unit ray d of a destination cell: P_src = R P_dst + t with
    previous -> current (conditioning):  R = R_p^T,  t = R_p^T (o_c - o_p)         (P_dst = rho d, current pano centred)
    current -> previous (temporal loss): R = R_p,    t = o_p - o_c                  (P_dst = rho d, previous pano centred)
then (u, v) = panoimg.pano_uv(P_src) and the source is sampled bilinearly (horizontal wrap).

WARP (`warp_pano`) = BACKWARD warp (gather): for every destination cell, a 3-D point is hypothesised along its ray and looked up in the source panorama.  APPROXIMATION (documented, not hidden):
  * The range rho along the DESTINATION ray is used (not the source's): for a static scene this is exact where rho is right (yaw: always exact, translation: exact on the ground and where the layout / depth is right).
  * rho comes from, in this priority: occupancy layout first hit (`--occ-cond`, valid cells with a hit) > canvas depth channel (`--canvas depth`, valid cells) > ground plane z = ground_z (rays below the horizon, within GROUND_MAX) > FAR (rotation-only). `range_hypothesis` also returns which source each cell used (codes SRC_*).
  * Moving objects are not modelled: cells whose layout class is a movable object (occ_cond.MOBILE) are marked INVALID in the previous-output validity channel and in the temporal loss. Disocclusions are not modelled (no hole filling: such cells are filled by whatever the previous pano shows along the hypothesised ray).
  * The same machinery as the canvas (geom.canvas_points ground / far hypothesis, PanoTarget rays) for the ground / far part; the canvas itself is a FORWARD splat of pinhole sources (geom.splat_canvas), which cannot take a panorama as a source, hence this separate backward warp.
"""
import math

import torch
import torch.nn.functional as F

from . import geom as G
from . import occ_cond as OC
from . import panoimg as PI

SRC_FAR, SRC_GROUND, SRC_CANVAS, SRC_OCC = 0, 1, 2, 3
SRC_NAMES = ["far", "ground", "canvas", "occ"]


def range_hypothesis(cfg, o_z, canvas, occ):
    """range (m, along the unit pano ray) per cell [B,1,h,w] + source code [B,1,h,w] long. o_z [B] height of the pano centre (ego_t); canvas [B,C,h,w] (channel 4 valid, 6 depth / 80 for --canvas depth) or None; occ [B,6,h,w] or None."""
    B = o_z.shape[0]
    h, w = cfg.pano_lat_hw
    dev = o_z.device
    dz = PI.pano_dirs(h, w, dev)[2][None]
    s = (cfg.ground_z - o_z.view(B, 1, 1)) / torch.where(dz.abs() < 1e-9, torch.full_like(dz, -1e-9), dz)
    hit = (dz < 0) & (s > 0) & (s <= G.GROUND_MAX)
    rho = torch.where(hit, s, torch.full_like(s, G.FAR_DIST))
    src = torch.where(hit, torch.full_like(s, SRC_GROUND), torch.full_like(s, SRC_FAR))
    if canvas is not None and cfg.canvas == "depth":
        cd = canvas[:, 6] * 80.0
        okc = (canvas[:, 4] > 0) & (cd > 0.5)
        rho = torch.where(okc, cd, rho)
        src = torch.where(okc, torch.full_like(src, SRC_CANVAS), src)
    if occ is not None:
        ok = (occ[:, 5] > 0.5) & (occ[:, 4] < 0.9999)
        r = torch.expm1(occ[:, 4] * math.log1p(cfg.occ_range))
        rho = torch.where(ok, r, rho)
        src = torch.where(ok, torch.full_like(src, SRC_OCC), src)
    return rho[:, None], src[:, None].long()


def prev_pose(b):
    """-> R_p [B,3,3] (previous ego axes in the current ego_t), o_p [B,3], o_c [B,3], ok [B] bool (a previous keyframe exists)"""
    Tc = b["Tcur"].float()
    Tp = b["bank_T"][:, 0].float()
    Rp = (Tp @ torch.linalg.inv(Tc))[:, :3, :3]
    return Rp, Tp[:, :3, 3], Tc[:, :3, 3], b["bank_valid"][:, 0].bool()


def warp_pano(src, rho, R, t, mode="bilinear"):
    """src [B,C,h,w]; rho [B,1,h,w] range along each DESTINATION cell's unit ray (destination pano centred); P_src = R P_dst + t. -> warped [B,C,h,w], inside [B,1,h,w] (the source ray is within the pano's vertical range). mode = grid_sample mode ('nearest' for noise fields: keeps unit variance)"""
    B, C, h, w = src.shape
    d = PI.pano_dirs(h, w, src.device).reshape(1, 3, -1)
    P = d * rho.reshape(B, 1, -1).float()
    Ps = R.float() @ P + t.float()[:, :, None]
    u, v, _ = PI.pano_uv(Ps.permute(0, 2, 1), h, w)
    pad = 2
    sp = F.pad(src.float(), (pad, pad, 0, 0), mode="circular")
    grid = torch.stack([2 * (u + pad) / (w + 2 * pad) - 1, 2 * v / h - 1], -1).reshape(B, h, w, 2)
    out = F.grid_sample(sp, grid, mode=mode, padding_mode="border", align_corners=False)
    return out, ((v >= 0) & (v <= h)).reshape(B, 1, h, w).float()


def decode_circ(codec, z, pad=4):
    """latent [B,4,h,w] (normalised) -> image [B,3,8h,8w] (not clamped); circular padding of `pad` cells at the pano wrap before the decoder, cropped after (no seam at the back)"""
    img = codec.decode(F.pad(z.float(), (pad, pad, 0, 0), mode="circular"))
    return img[..., 8 * pad:img.shape[-1] - 8 * pad]


def encode_circ(codec, img, pad=4):
    """image [B,3,8h,8w] 0..1 -> normalised latent [B,4,h,w]; circular padding before the encoder, cropped after"""
    z = codec.encode(F.pad(img.float(), (8 * pad, 8 * pad, 0, 0), mode="circular"))
    return z[..., pad:z.shape[-1] - pad]


def upsample_range(rho, src=None, s=8, ncls=None):
    """per-latent-cell range [B,1,h,w] -> per-pixel range [B,1,s h,s w]: bilinear in LOG range among cells of the SAME range source (far / ground / canvas / occ) as the pixel's own cell (normalised convolution), nearest across region borders
    so source borders stay sharp. src None: plain bilinear in log range. NOT edge-aware inside the canvas / occ regions (a depth edge between two canvas cells is smoothed over one cell)."""
    lr = torch.log(rho.float().clamp(min=1e-3))
    if src is None:
        return torch.exp(F.interpolate(lr, scale_factor=s, mode="bilinear", align_corners=False))
    code = F.interpolate(src.float(), scale_factor=s, mode="nearest")
    out = F.interpolate(lr, scale_factor=s, mode="nearest")
    for c in range(ncls or len(SRC_NAMES)):
        m = (src == c).float()
        if float(m.sum()) == 0:
            continue
        val = F.interpolate(lr * m, scale_factor=s, mode="bilinear", align_corners=False) / F.interpolate(m, scale_factor=s, mode="bilinear", align_corners=False).clamp(min=1e-6)
        out = torch.where(code == c, val, out)
    return torch.exp(out)


def warp_latent(cfg, codec, z, valid, rho, src, R, t):
    """warp a painted panorama latent z [B,4,h,w] (normalised) with source-cell validity [B,1,h,w] into the destination pano: P_src = R P_dst + t, range rho [B,1,h,w] (+ source codes src or None). -> (z_warped [B,4,h,w], valid [B,1,h,w] float)
    --warp-space latent (or no codec): bilinear on the latent grid, valid = inside & warped validity > 0.99.  pixel: decode (circular pad), warp the RGB at full pixel resolution with the upsampled range, re-encode; validity warped at pixel resolution and
    reduced to a cell conservatively (a cell is valid only if ALL its 64 pixels are inside and source-valid). No gradient (conditioning path)."""
    if cfg.warp_space != "pixel" or codec is None:
        w_, inside = warp_pano(torch.cat([z.float(), valid.float()], 1), rho, R, t)
        return w_[:, :4], inside * (w_[:, 4:5] > 0.99).float()
    with torch.no_grad():
        img = decode_circ(codec, z)
        w_, inside = warp_pano(torch.cat([img, F.interpolate(valid.float(), scale_factor=8, mode="nearest")], 1), upsample_range(rho, src), R, t)
        vpx = inside * (w_[:, 3:4] > 0.99).float()
        return encode_circ(codec, w_[:, :3].clamp(0, 1)), -F.max_pool2d(-vpx, 8)


def prev_to_cur_rt(b):
    Rp, op, oc, _ = prev_pose(b)
    return Rp.transpose(1, 2), (Rp.transpose(1, 2) @ (oc - op)[:, :, None])[:, :, 0]


def warp_prev_to_cur(b, src, rho):
    Rp, op, oc, _ = prev_pose(b)
    return warp_pano(src, rho, Rp.transpose(1, 2), (Rp.transpose(1, 2) @ (oc - op)[:, :, None])[:, :, 0])


def warp_cur_to_prev(b, src, rho_prev):
    Rp, op, oc, _ = prev_pose(b)
    return warp_pano(src, rho_prev, Rp, op - oc)


def sigma_level(ab):
    """-1 mode: variance-preserving noise level of the model's own working timestep: x = sqrt(ab) x0 + sqrt(1 - ab) eps"""
    return math.sqrt(ab), math.sqrt(1 - ab)


def prev_channels(cfg, b, rho, occ, ab=None, training=False, gen=None, codec=None, src=None):
    """-> (cond['prev'] [B,6,h,w] = [noisy warped previous latent (4), validity (1), has-previous flag (1)], validity [B,1,h,w], keep [B] (0 = channels dropped by --prev-drop-p)).
    b['prev_lat'] [B,4,h,w] normalised, b['prev_valid'] [B,h,w] (1 = the previous latent is real / painted there), b['prev_ok'] [B] bool. Missing -> all zeros incl. the flag (first frame of a sequence).
    Validity = previous frame exists * source ray inside the pano * previous cell valid * NOT a movable object in the current layout. Noise: sigma = cfg.prev_noise (training: sigma ~ U[0, 2 sigma] per sample;
    cfg.prev_noise_infer at inference; cfg.prev_noise < 0 = the VP level of the configured --sd-t-step). Training: with probability cfg.prev_drop_p per sample all 6 channels are zero (lost previous frame / scene cut)."""
    h, w = cfg.pano_lat_hw
    if "prev_lat" not in b:
        dev = rho.device
        B = rho.shape[0]
        return torch.zeros(B, 6, h, w, device=dev), torch.zeros(B, 1, h, w, device=dev), torch.zeros(B, device=dev)
    B = b["prev_lat"].shape[0]
    pv = b["prev_valid"].float().reshape(B, 1, h, w)
    R_, t_ = prev_to_cur_rt(b)
    zw, vw = warp_latent(cfg, codec, b["prev_lat"], pv, rho, src, R_, t_)
    wp = torch.cat([zw, vw], 1)
    ok = b["prev_ok"].float().view(B, 1, 1, 1) if "prev_ok" in b else torch.ones(B, 1, 1, 1, device=rho.device)
    valid = vw * ok
    if occ is not None:
        valid = valid * (1 - OC.mobile_mask(occ))
    if cfg.prev_noise < 0:
        a, s = sigma_level(ab)
        sig = None
    else:
        a, s = 1.0, 1.0
        sig = cfg.prev_noise if training else cfg.prev_noise_infer
    eps = torch.randn(wp[:, :4].shape, device=wp.device, generator=gen) if gen is not None else torch.randn_like(wp[:, :4])
    if sig is None:
        noisy = a * wp[:, :4] + s * eps
    else:
        sg = torch.rand(B, 1, 1, 1, device=wp.device) * 2 * sig if training else torch.full((B, 1, 1, 1), sig, device=wp.device)
        noisy = wp[:, :4] + sg * eps
    flag = ok.expand(B, 1, h, w)
    out = torch.cat([noisy * valid, valid, flag], 1)
    keep = torch.ones(B, device=wp.device)
    if training and cfg.prev_drop_p > 0:
        keep = (torch.rand(B, device=wp.device) >= cfg.prev_drop_p).float()
        out = out * keep.view(B, 1, 1, 1)
        valid = valid * keep.view(B, 1, 1, 1)
    return out, valid, keep


def temporal_loss(cfg, b, z_cur, z_prev, rho_prev, mob_cur, mob_prev, used=None, codec=None):
    """latent L1 between z_prev (the previous output, frame k-1 pano coordinates) and the CURRENT output warped back to the previous pose, on cells that are inside the pano, static (no movable object in the previous layout nor in the
    warped current layout; without --occ-cond: all) and, when `used` [B] is given, only for samples whose previous-output channels were not dropped. z_* normalised latents [B,4,h,w] (un-rolled frames). The previous output is detached unless --prev-grad."""
    from . import gan as GAN
    _, _, _, ok = prev_pose(b)
    if cfg.warp_space == "pixel" and codec is not None:                        # pixel route: decode the current output WITH grad, warp the RGB back at pixel resolution (differentiable grid_sample), L1 in pixel space on static valid pixels
        up = lambda x: F.interpolate(x.float(), scale_factor=8, mode="nearest")  # noqa: E731
        ic = decode_circ(codec, z_cur)
        ip = decode_circ(codec, z_prev if cfg.prev_grad else z_prev.detach())
        wc, inside = warp_cur_to_prev(b, torch.cat([ic, up(mob_cur)], 1), upsample_range(rho_prev.detach()))
        m = inside * (wc[:, 3:4] < 0.05).float() * (1 - up(mob_prev)) * ok.float().view(-1, 1, 1, 1)
        if used is not None:
            m = m * used.float().view(-1, 1, 1, 1)
        return cfg.w_temporal * GAN.masked_l1(wc[:, :3], ip, m), float(m.mean())
    ext = torch.cat([z_cur, mob_cur], 1)
    wc, inside = warp_cur_to_prev(b, ext, rho_prev)
    m = inside * (wc[:, 4:5] < 0.05).float() * (1 - mob_prev) * ok.float().view(-1, 1, 1, 1)
    if used is not None:
        m = m * used.float().view(-1, 1, 1, 1)
    zp = z_prev if cfg.prev_grad else z_prev.detach()
    return cfg.w_temporal * GAN.masked_l1(wc[:, :4], zp, m), float(m.mean())
