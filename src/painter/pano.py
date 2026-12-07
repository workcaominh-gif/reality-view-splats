"""Same-centre panorama ("generated panorama cache") for the 360 sweep: the ring is built ONCE per sample, any yaw / small pitch is then rendered from it without calling the generator.

RING (build_ring): N = 8 anchors, yaw 0, 45, ..., 315 about the front camera's own centre (front intrinsics), generated in the order 0, +45, -45, +90, -90, +135, -135, 180, so every anchor has an already generated, overlapping
neighbour. Each new anchor's canvas = observed sources (current frame / memory: priority) + the already generated anchors re-projected by PURE ROTATION (same centre -> exact homography, geom.rot_canvas(exact=True)),
nearest anchor first, only where no observed source filled the cell; source-type channel 2 marks them. Needs a model trained with --nbr-p > 0 (type channel); the same noise seed for every anchor.
NOTE: an anchor 45 deg from the front sees the front frame only in its first ~19 deg (the front camera FOV is ~64 deg), and that part is already filled by the observed canvas, so the type-2 area of anchors +-45 is small
(ground-hypothesis vs far-point differences); from +-90 on the generated neighbour supplies the overlap strip.

RENDER (render_ring): target camera = same centre, yaw / pitch about it, front intrinsics. Per anchor a weight a_i = clamp(1 - (d_i - d_min) / fade, 0, 1) (d = angle between the requested optical axis and the anchor axis; nearest wins, a short
cross-fade in yaw when two anchors are within `fade` degrees of each other; at an anchor's own yaw every other weight is 0 -> the render IS that anchor), times a seam feather f_i (valid area eroded by `feather` cells, only at the boundary of
the anchor's image inside the target view). Cells left uncovered by the weights are filled from the remaining anchors (nearest first, feathered), and any residue from the nearest anchor with border clamping: no empty cell, ever."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import geom as G
from . import meanflow as MF

ORDER = [0, 45, -45, 90, -90, 135, -135, 180]


def yaw_T(T0, yaw, pitch=0.0):
    """T0 [4,4] camera -> ego_t (front). Same centre, rotated by yaw degrees about ego z (CCW from above = turn left) and then pitch degrees about the camera x axis (positive = look up)."""
    T = T0.clone().float()
    a = np.radians(pitch)
    Rp = torch.tensor([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], dtype=torch.float32, device=T.device)
    T[:3, :3] = torch.from_numpy(G.yaw_rotation(yaw)).float().to(T.device) @ T0[:3, :3].float() @ Rp
    return T


def ang_dist(Ta, Tb):
    """angle (deg) between the optical axes of two cameras [4,4]"""
    c = float((Ta[:3, 2] * Tb[:3, 2]).sum().clamp(-1, 1))
    return float(np.degrees(np.arccos(c)))


@torch.no_grad()
def build_ring(net, vae, cfg, b0, device, seed=5, order=ORDER):
    """b0: collated batch of ONE sample (target = front camera, any nbr entries ignored). -> dict(lat [N,4,h,w] normalised latents, T [N,4,4], yaws, Kl [3,3] latent K, K [3,3] image K, info, seconds)"""
    if not cfg.type_ch:
        raise SystemExit("FATAL: the panorama ring needs a model trained with --nbr-p > 0 (source-type canvas channel) and --canvas flat|depth")
    t0 = time.time()
    T0 = b0["Ttgt"][0].float()
    K = b0["Ktgt"][0].float()
    h, w = cfg.lat_hw
    lats, Ts, yaws, info = [], [], [], []
    for y in order:
        Ta = yaw_T(T0, y)
        bb = {k: v for k, v in b0.items() if not k.startswith("nbr")}
        bb["Ttgt"] = Ta[None]
        if lats:
            idx = sorted(range(len(lats)), key=lambda i: ang_dist(Ts[i], Ta))          # nearest generated anchor first = highest priority
            bb["nbr"] = torch.stack([lats[i] for i in idx])[None]
            bb["nbr_T"] = torch.stack([Ts[i] for i in idx])[None]
            bb["nbr_K"] = K[None, None].expand(1, len(idx), 3, 3).contiguous()
            bb["nbr_ok"] = torch.ones(1, len(idx), dtype=torch.bool, device=device)
        cond, _ = net.prepare(bb)
        gen = torch.Generator(device=device).manual_seed(seed)
        z = MF.sample(net, cond, bb["tgt"].shape, device, cfg, gen)
        ty = cond["canvas"][:, -1]
        info.append(dict(yaw=y, frac_observed=float((ty == 0.5).float().mean()), frac_neighbour=float((ty == 1.0).float().mean()), frac_empty=float((ty == 0.0).float().mean())))
        lats.append(z[0]); Ts.append(Ta); yaws.append(y)
    if device == "cuda":
        torch.cuda.synchronize()
    return dict(lat=torch.stack(lats), T=torch.stack(Ts), yaws=yaws, Kl=G.latent_K(K[None])[0], K=K, info=info, seconds=time.time() - t0)


def _feather(valid, m):
    if m <= 0:
        return valid
    avg = F.avg_pool2d(F.pad(valid, (m, m, m, m), mode="replicate"), 2 * m + 1, stride=1)
    return (2 * avg - 1).clamp(0, 1) * valid


@torch.no_grad()
def render_ring(ring, yaw, pitch=0.0, fade_deg=15.0, feather=3):
    """-> latent [1,4,h,w] (normalised, decode with vae.decode), coverage [1,1,h,w] (1 where at least one anchor sees the cell; the others, e.g. image corners between two anchors, come from the border-clamped nearest anchor)"""
    lat, T, Kl = ring["lat"], ring["T"], ring["Kl"]
    N, C, h, w = lat.shape
    Tt = yaw_T(T[ring["yaws"].index(0)], yaw, pitch)
    d = torch.tensor([ang_dist(Tt, T[i]) for i in range(N)])
    a = (1 - (d - d.min()) / max(fade_deg, 1e-6)).clamp(0, 1)
    sm, vm = G.rot_canvas(Kl[None], Tt[None], lat[None], T[None], Kl[None, None].expand(1, N, 3, 3), torch.ones(1, N, dtype=torch.bool, device=lat.device), h, w, exact=True)
    f = torch.stack([_feather(vm[0, i], feather) for i in range(N)])                      # [N,1,h,w]
    W = f * a.to(f.device).view(N, 1, 1, 1)
    S = W.sum(0, keepdim=True)
    out = (W * sm[0]).sum(0, keepdim=True)
    scale = 1.0 / S.clamp(min=1.0)
    out = out * scale
    rem = (1 - S * scale).clamp(0, 1)
    for i in torch.argsort(d).tolist():                                                  # leftover weight: nearest anchors first, feathered
        w_i = rem * f[i:i + 1]
        out = out + w_i * sm[0, i:i + 1]
        rem = rem - w_i
    cover = (vm[0].sum(0, keepdim=True) > 0).float()[None]                                 # cells seen by at least one anchor (the rest = image corners at large yaw offsets: border-clamp)
    if float(rem.max()) > 1e-6:                                                          # last resort: nearest anchor, border-clamped sample (never an empty cell)
        i = int(torch.argmin(d))
        P = (T[i, :3, 3:4] + G.plucker_map(Kl[None], Tt[None], h, w)[0, :3].reshape(3, -1))[None]
        R, o = T[i, :3, :3], T[i, :3, 3:4]
        pc = R.T @ (P[0] - o)
        zc = pc[2].clamp(min=1e-6)
        u = (Kl[0, 0] * pc[0] / zc + Kl[0, 2]).clamp(0.5, w - 0.5)
        v = (Kl[1, 1] * pc[1] / zc + Kl[1, 2]).clamp(0.5, h - 0.5)
        grid = torch.stack([2 * u / w - 1, 2 * v / h - 1], -1)[None, None]
        s_ = F.grid_sample(lat[i][None], G.safe_grid(grid), mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0].reshape(1, C, h, w)
        out = out + rem * s_
    return out, cover
