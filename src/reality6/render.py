"""gsplat renderer for the scene memory (isotropic Gaussians), plus depth-conditioned warping used by the fixer."""
import numpy as np
import torch


def sky_gradient(h, w, dev):
    """plain vertical gradient background: light blue at the top to pale grey at 40% of the height and below"""
    t = (torch.arange(h, device=dev, dtype=torch.float32) / (0.4 * h)).clamp(0, 1)[:, None, None]
    top = torch.tensor([0.52, 0.68, 0.88], device=dev)
    low = torch.tensor([0.86, 0.88, 0.90], device=dev)
    return (top * (1 - t) + low * t).expand(h, w, 3)


def render_gs(mem, which, K, T_c2w, h, w, bg=None, rad_mul=1.0, near=0.3):
    """which = 'raw' | 'fix'. Returns rgb [h,w,3] float 0..1 (background composited), depth [h,w] expected depth (m, 0 where empty), alpha [h,w]."""
    from gsplat import rasterization
    dev = mem.dev
    n = len(mem)
    bgt = sky_gradient(h, w, dev) if bg is None else torch.tensor(bg, device=dev).expand(h, w, 3)
    if n == 0:
        z = torch.zeros(h, w, device=dev)
        return bgt.clone(), z, z
    col = mem.raw if which == "raw" else mem.fix
    quats = torch.zeros(n, 4, device=dev)
    quats[:, 0] = 1.0
    scales = (mem.rad * rad_mul)[:, None].repeat(1, 3)
    opac = torch.full((n,), 0.9, device=dev)
    Tw = torch.as_tensor(np.linalg.inv(T_c2w), dtype=torch.float32, device=dev)[None]
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)[None]
    out, alpha, _ = rasterization(mem.pos, quats, scales, opac, col.clamp(0, 1), Tw, Kt, w, h, near_plane=near, far_plane=300.0, render_mode="RGB+ED")
    rgb, ed = out[0, ..., :3], out[0, ..., 3]
    a = alpha[0, ..., 0]
    rgb = rgb + (1 - a[..., None]) * bgt
    return rgb.clamp(0, 1), ed, a


def warp_prev(prev_rgb, prev_T_c2w, cur_T_c2w, K, depth_cur, alpha_cur):
    """Reproject the previous OUTPUT frame into the current view using the current render's depth (per-pixel back-projection, then sample).
    prev_rgb [h,w,3] float. Returns warped [h,w,3], valid mask [h,w] (bool: inside the old image and the current pixel is covered by splats)."""
    dev = prev_rgb.device
    h, w = depth_cur.shape
    vs, us = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32) + 0.5, torch.arange(w, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    z = depth_cur
    P = torch.stack([(us - cx) * z / f, (vs - cy) * z / f, z, torch.ones_like(z)], -1)               # camera coords of the new view
    Tc = torch.as_tensor(cur_T_c2w, dtype=torch.float32, device=dev)
    Tp = torch.as_tensor(np.linalg.inv(prev_T_c2w), dtype=torch.float32, device=dev)
    pp = P.view(-1, 4) @ (Tp @ Tc).T
    zz = pp[:, 2].clamp(min=1e-3)
    u = pp[:, 0] / zz * f + cx
    v = pp[:, 1] / zz * f + cy
    gx, gy = (u / w) * 2 - 1, (v / h) * 2 - 1
    grid = torch.stack([gx, gy], -1).view(1, h, w, 2)
    wr = torch.nn.functional.grid_sample(prev_rgb.permute(2, 0, 1)[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0)
    valid = (gx.abs() < 1) & (gy.abs() < 1) & (pp[:, 2] > 0.3)
    valid = valid.view(h, w) & (alpha_cur > 0.5) & (z > 0)
    return wr, valid
