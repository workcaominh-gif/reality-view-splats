"""Feed-forward Gaussian splatting helpers for the world model (pixelSplat / DepthSplat / STORM style, rasteriser = gsplat).

One Gaussian per cell of a 56x96 grid on the LAST frame of the clip (the source frame). Everything is expressed in the source camera frame in the
OpenCV convention (x right, y down, z forward) of the ORIGINAL (un-augmented, un-flipped) frame: `rinv` [B,3,3] maps an augmented-image pixel back to
the original pixel (flip + affine of gt_data.augment), K_full [B,4] = fu,fv,cu,cv of the original 224x384 crop. The render targets are original frames,
so the augmentation never has to be applied to them.
"""
import os

import torch
import torch.nn.functional as F

# v7b finer grid: GS_UP=2 -> 112x192 Gaussians (one per 2x2 px of the 224x384 frame); GS_UP=1 = the old 56x96 grid. Default 2 in v7 (WORLD_V7=1), 1 otherwise.
GS_UP = int(os.environ.get("GS_UP", "2" if os.environ.get("WORLD_V7") == "1" else "1"))
GS_H, GS_W = 56 * GS_UP, 96 * GS_UP
GS_CH = 15          # 0 d(log depth) residual | 1-3 offset | 4 opacity | 5-7 log-scale | 8-11 quaternion | 12-14 colour logit residual
R_H, R_W = (224, 384) if os.environ.get("SPLAT_RES", "1") == "2" else (112, 192)   # render resolution: half of the 224x384 crop; v7c SPLAT_RES=2 = the full crop (4x the pixels)
RS = R_W / 384.0     # render scale vs the 224x384 crop (callers pass K at 224x384)
RT_OFFS = tuple(int(v) for v in os.environ.get("SPLAT_OFFS", "0,-6,6").split(","))  # same list as gt_data.RT_OFFS (target frames vs the source)
BEHIND = -10         # targets at or before this offset (1 s earlier: camera ~10 m behind at city speed) only score pixels the splats cover (alpha > 0.5)
CLIP_OUT = float(os.environ.get("ZOOM_MIN", "1")) < 1.0   # v7c zoom-out: Gaussians from the black frame outside the original picture get zero opacity
PITCH = 4.0 / GS_UP  # pixels between neighbouring Gaussians at 224x384


def build_gaussians(raw, logd28, src, rinv, K):
    """raw [B,15,GS_H,GS_W], logd28 [B,28,48] (predicted log depth, grad flows into the depth head), src [B,3,GS_H,GS_W] in 0..1, rinv [B,3,3], K [B,4]
    -> dict means [B,N,3] quats [B,N,4] scales [B,N,3] opac [B,N] colors [B,N,3] depth [B,GS_H,GS_W]   (all float32)"""
    B = raw.shape[0]
    raw, logd28, src = raw.float(), logd28.float(), src.float()
    ld = F.interpolate(logd28[:, None], size=(GS_H, GS_W), mode="bilinear", align_corners=False)[:, 0] + 0.15 * torch.tanh(raw[:, 0])
    d = ld.clamp(-1.0, 5.0).exp().reshape(B, -1)                                   # 0.37 m .. 148 m, forward depth
    ys = (torch.arange(GS_H, device=raw.device).float() * PITCH + PITCH / 2 - 0.5)[:, None].expand(GS_H, GS_W)   # integer-centre pixel coords (cv2 convention)
    xs = (torch.arange(GS_W, device=raw.device).float() * PITCH + PITCH / 2 - 0.5)[None, :].expand(GS_H, GS_W)
    pts = torch.stack([xs.reshape(-1), ys.reshape(-1), torch.ones(GS_H * GS_W, device=raw.device)], 0)   # 3 x N
    po = rinv.float() @ pts                                                          # B x 3 x N original pixel coords
    fu, fv, cu, cv = [K[:, i:i + 1].float() for i in range(4)]
    u, v = po[:, 0] + 0.5, po[:, 1] + 0.5
    ray = torch.stack([(u - cu) / fu, (v - cv) / fv, torch.ones_like(u)], -1)       # B x N x 3 (z = 1)
    flip = (rinv[:, 0, 0] * rinv[:, 1, 1] - rinv[:, 0, 1] * rinv[:, 1, 0]) < 0
    sgn = torch.where(flip, -1.0, 1.0).to(raw.dtype)
    off = torch.tanh(raw[:, 1:4].reshape(B, 3, -1).transpose(1, 2)) * 0.05 * (PITCH / 4.0) * d[..., None]
    off = off * torch.stack([sgn, torch.ones_like(sgn), torch.ones_like(sgn)], -1)[:, None]
    means = ray * d[..., None] + off
    ls = 1.5 * torch.tanh(raw[:, 5:8].reshape(B, 3, -1).transpose(1, 2))
    scales = (d * 2.4 * (PITCH / 4.0) / fu)[..., None] * ls.exp()                                    # ~0.6 grid pitch footprint at init
    q = raw[:, 8:12].reshape(B, 4, -1).transpose(1, 2) + torch.tensor([1.0, 0, 0, 0], device=raw.device)
    q = F.normalize(q, dim=-1)
    mir = torch.where(flip[:, None, None], torch.tensor([1.0, 1, -1, -1], device=raw.device), torch.ones(4, device=raw.device))
    quats = q * mir                                                                  # reflection x -> -x conjugates a rotation to (w, x, -y, -z)
    opac = torch.sigmoid(raw[:, 4].reshape(B, -1) + 1.0)
    if CLIP_OUT:
        inside = (po[:, 0] > -0.5) & (po[:, 0] < 383.5) & (po[:, 1] > -0.5) & (po[:, 1] < 223.5)
        opac = opac * inside.to(opac.dtype)
    s = src.clamp(0.02, 0.98)
    colors = torch.sigmoid(torch.log(s / (1 - s)) + raw[:, 12:15]).reshape(B, 3, -1).transpose(1, 2)
    return dict(means=means, quats=quats, scales=scales, opac=opac, colors=colors, depth=d.reshape(B, GS_H, GS_W))


def intrinsics(K, scale=0.5):
    """K [..,4] (fu,fv,cu,cv at 224x384) -> [..,3,3] at the render resolution"""
    fu, fv, cu, cv = [K[..., i] * scale for i in range(4)]
    Z = torch.zeros_like(fu)
    return torch.stack([torch.stack([fu, Z, cu], -1), torch.stack([Z, fv, cv], -1), torch.stack([Z, Z, torch.ones_like(fu)], -1)], -2)


def rasterize(means, quats, scales, opac, colors, viewmats, K_full, H=R_H, W=R_W, scale=RS):
    """one Gaussian set (N) into C cameras: viewmats [C,4,4] (source camera -> target camera, both OpenCV axes), K_full [4] -> rgb [C,H,W,3], alpha [C,H,W,1]"""
    from gsplat import rasterization
    Ks = intrinsics(K_full[None].expand(viewmats.shape[0], 4), scale)
    rgb, alpha, _ = rasterization(means.float(), quats.float(), scales.float(), opac.float(), colors.float(), viewmats.float(), Ks.float(), W, H,
                                  near_plane=0.1, far_plane=400.0, render_mode="RGB", packed=False)
    return rgb, alpha


def ssim_map(a, b, k=7):
    """a, b [N,3,H,W] in 0..1 -> per-pixel SSIM [N,H,W] (box window)"""
    p = k // 2
    mu_a, mu_b = F.avg_pool2d(a, k, 1, p), F.avg_pool2d(b, k, 1, p)
    saa = F.avg_pool2d(a * a, k, 1, p) - mu_a ** 2
    sbb = F.avg_pool2d(b * b, k, 1, p) - mu_b ** 2
    sab = F.avg_pool2d(a * b, k, 1, p) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return m.mean(1)


XCAM_RES = 1.0   # cross-camera render scale vs the 224x384 canvas (1 -> 224x384 targets, area-downsampled from the 448x768 HR sidecar when it exists)
SWITCH_DYN = os.environ.get("SPLAT_DYN", "1") == "1"      # move Gaussians that sit in a LiDAR box with the box (else static render + masks only)
SWITCH_XCAM = os.environ.get("SPLAT_XCAM", "1") == "1"    # render the front-camera Gaussians into FRONT_LEFT / FRONT_RIGHT at the same timestamp


def qmul(a, b):
    """Hamilton product, [..,4] (w,x,y,z)"""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def assign_boxes(means, dinv, dhalf, margin=1.08):
    """Gaussians -> box index. means [N,3] (source camera, OpenCV), dinv [D,4,4] camera -> box-local, dhalf [D,3] half extents (<= 0 = empty slot).
    -> idx [N] long (0 where none), inside [N] bool. Smallest box wins when boxes overlap."""
    loc = torch.einsum("dij,nj->dni", dinv[:, :3, :3], means) + dinv[:, None, :3, 3]            # D N 3
    ins = (loc.abs() <= dhalf[:, None, :] * margin).all(-1) & (dhalf[:, 0:1] > 0)               # D N
    vol = torch.where(dhalf[:, 0] > 0, dhalf.prod(-1), torch.full_like(dhalf[:, 0], 1e9))
    score = torch.where(ins, -vol[:, None], torch.full_like(loc[..., 0], -1e12))
    idx = score.argmax(0)
    return idx, ins.any(0)


def move_dyn(means, quats, asg, dD, dq, dvalid):
    """Move the Gaussians assigned to a box into the pose it has in the target frame. asg = (idx, inside); dD [D,4,4] source-camera -> 'virtual source camera that
    makes the STATIC viewmat show the object where it is at the target time', dq [D,4] its rotation as a quaternion, dvalid [D] bool (box exists in both frames)."""
    idx, ins = asg
    use = ins & dvalid[idx]
    D = dD[idx]
    m2 = torch.einsum("nij,nj->ni", D[:, :3, :3], means) + D[:, :3, 3]
    q2 = qmul(dq[idx], quats)
    return torch.where(use[:, None], m2, means), torch.where(use[:, None], q2, quats), use


def _loss_px(pr, tg, m, ssim_w=0.5):
    """pr, tg [N,3,H,W], m [N,H,W] float -> (L1 + ssim_w (1-SSIM), L1, mse) masked means; None when the mask is empty"""
    den = m.sum()
    if den < 16:
        return None
    l1 = ((pr - tg).abs().mean(1) * m).sum() / den
    ss = (ssim_map(pr, tg) * m).sum() / den
    mse = (((pr - tg) ** 2).mean(1) * m).sum() / den
    return l1 + ssim_w * (1 - ss), l1, mse, ss


def _psnr(mse):
    return float(-10 * torch.log10(mse.detach() + 1e-8))


def _has(bt, k):
    return k in bt and bt[k] is not None


def render_all(g, bt, max_samples=6, train=True):
    """One pass over (a random subset of) the Waymo FRONT samples. -> dict of losses (tensors) and stats (floats).
    losses: render (static + moved-object pixels outside the dynamic regions), render_dyn (pixels of moving objects that have a LiDAR box in both frames, Gaussians moved
    with the box), render_xcam (front Gaussians into FRONT_LEFT / FRONT_RIGHT at the same time, true K / extrinsics, pixels with rendered alpha > 0.5 only).
    stats: psnr_same / ssim_same (target offset 0, mask = static), psnr_temporal (offsets +-6), psnr_dyn, psnr_xcam, xcam_cover (share of side-camera pixels the splats cover)."""
    out, st = {}, {}
    idx = bt["rok"].nonzero(as_tuple=True)[0]
    if len(idx) > max_samples:
        idx = idx[torch.randperm(len(idx), device=idx.device)[:max_samples]]
    Ls, Ld, Lx = [], [], []
    S = {k: [] for k in ("psnr_same", "ssim_same", "psnr_temporal", "psnr_behind", "behind_cover", "psnr_dyn", "psnr_xcam", "xcam_cover")}
    dyn_on = SWITCH_DYN and _has(bt, "dok")
    for b in idx.tolist():
        gb = {k: v[b] for k, v in g.items() if k != "depth"}
        asg = None
        if dyn_on and bool(bt["dok"][b]):
            with torch.no_grad():
                asg = assign_boxes(gb["means"].detach(), bt["dinv"][b], bt["dhalf"][b])
        NT = bt["rrel"].shape[1]
        for k in range(NT):
            mu, qu = gb["means"], gb["quats"]
            if asg is not None:
                mu, qu, _ = move_dyn(mu, qu, asg, bt["dD"][b, k], bt["dq"][b, k], bt["dvalid"][b, k])
            rgb, al = rasterize(mu, qu, gb["scales"], gb["opac"], gb["colors"], bt["rrel"][b, k:k + 1], bt["rK"][b] * 2.0)
            pr = rgb.permute(0, 3, 1, 2)
            tg = bt["rtgt"][b, k:k + 1].permute(0, 3, 1, 2).float() / 255.0
            m = bt["rmask"][b, k:k + 1].float()
            behind = k < len(RT_OFFS) and RT_OFFS[k] <= BEHIND
            if behind:                                   # the earlier camera sees things the current frame never saw: score only what the splats cover
                cov = (al[..., 0] > 0.5).float().detach()
                S["behind_cover"].append(float(cov.mean()))
                m = m * cov
            dm = bt["rdyn"][b, k:k + 1].float() if dyn_on else torch.zeros_like(m)
            r = _loss_px(pr, tg, m * (1 - dm))
            if r is not None:
                Ls.append(r[0])
                if k == 0:
                    S["psnr_same"].append(_psnr(r[2])); S["ssim_same"].append(float(r[3].detach()))
                elif behind:
                    S["psnr_behind"].append(_psnr(r[2]))
                else:
                    S["psnr_temporal"].append(_psnr(r[2]))
            rd = _loss_px(pr, tg, m * dm) if dm.sum() > 0 else None
            if rd is not None:
                Ld.append(rd[0]); S["psnr_dyn"].append(_psnr(rd[2]))
        if SWITCH_XCAM and _has(bt, "xok"):
            for c in range(bt["xok"].shape[1]):
                if not bool(bt["xok"][b, c]):
                    continue
                sc = XCAM_RES
                rgb, al = rasterize(gb["means"], gb["quats"], gb["scales"], gb["opac"], gb["colors"], bt["xrel"][b, c:c + 1], bt["xK"][b, c], H=int(224 * sc), W=int(384 * sc), scale=sc)
                pr = rgb.permute(0, 3, 1, 2)
                tg = bt["xtgt"][b, c:c + 1].permute(0, 3, 1, 2).float() / 255.0
                if tg.shape[-2:] != pr.shape[-2:]:
                    tg = F.interpolate(tg, size=pr.shape[-2:], mode="area")
                m = (al[..., 0] > 0.5).float().detach()
                S["xcam_cover"].append(float(m.mean()))
                r = _loss_px(pr, tg, m)
                if r is not None:
                    Lx.append(r[0]); S["psnr_xcam"].append(_psnr(r[2]))
    if Ls:
        out["render"] = torch.stack(Ls).mean()
    if Ld:
        out["render_dyn"] = torch.stack(Ld).mean()
    if Lx:
        out["render_xcam"] = torch.stack(Lx).mean()
    for k, v in S.items():
        if v:
            st[k] = sum(v) / len(v)
    return out, st


@torch.no_grad()
def depth_absrel(g, bt):
    """AbsRel of the Gaussian grid's expected forward depth (pooled to the 28x48 LiDAR grid) vs the LiDAR min-depth, over cells with LiDAR (front samples)"""
    dg = bt["depth"].float()
    ok = torch.isfinite(dg) & (dg > 0.5)
    if not ok.any():
        return None
    gd = F.adaptive_avg_pool2d(torch.log(g["depth"].float().clamp(min=0.3))[:, None], (28, 48))[:, 0].exp()
    return float(((gd[ok] - dg[ok]).abs() / dg[ok]).mean())


def render_loss(g, bt, max_samples=6, return_stats=False):
    """g: build_gaussians output for the whole batch; bt: batch with rok [B], rrel [B,NT,4,4], rK [B,4] (render-res K), rtgt [B,NT,112,192,3] uint8,
    rmask [B,NT,112,192] (1 = static pixel). Loss = masked L1 + 0.5 (1 - SSIM) over the Waymo samples (random subset of max_samples)."""
    idx = bt["rok"].nonzero(as_tuple=True)[0]
    if len(idx) == 0:
        return None
    if len(idx) > max_samples:
        idx = idx[torch.randperm(len(idx), device=idx.device)[:max_samples]]
    l1s, ss, ps = [], [], []
    for b in idx.tolist():
        rgb, _ = rasterize(g["means"][b], g["quats"][b], g["scales"][b], g["opac"][b], g["colors"][b], bt["rrel"][b], bt["rK"][b] * 2.0)
        pr = rgb.permute(0, 3, 1, 2)
        tg = bt["rtgt"][b].permute(0, 3, 1, 2).float() / 255.0
        m = bt["rmask"][b].float()
        den = m.sum().clamp(min=1.0)
        l1 = ((pr - tg).abs().mean(1) * m).sum() / den
        ssim = (ssim_map(pr, tg) * m).sum() / den
        l1s.append(l1)
        ss.append(1 - ssim)
        if return_stats:
            ps.append((((pr - tg) ** 2).mean(1) * m).sum() / den)
    L = torch.stack(l1s).mean() + 0.5 * torch.stack(ss).mean()
    if return_stats:
        return L, float(-10 * torch.log10(torch.stack(ps).mean() + 1e-8))
    return L


@torch.no_grad()
def eval_val(model, ds, dev, n_windows=16, batch=2, stride=15, seed=0, max_segs=6):
    """Per-epoch splat metrics on held-out val drives (front windows, ground-truth only): same-view PSNR / SSIM, temporal (+-0.6 s, dynamic objects moved with their boxes),
    cross-camera PSNR on the overlap (alpha > 0.5), dynamic-object PSNR, depth AbsRel of the rendered depth vs LiDAR. -> dict of means (+ counts)"""
    import numpy as np
    import world as W
    model.eval()
    ok_segs = [i for i, sg in enumerate(ds.segs) if sg.waymo and sg.full][:max_segs]
    idx = [i for i, (si, t, c) in enumerate(ds.index) if c == 0 and si in ok_segs and t % stride == 0]
    rng = np.random.default_rng(seed)
    idx = list(rng.choice(idx, min(n_windows, len(idx)), replace=False)) if idx else []
    acc, n = {}, 0
    for k in range(0, len(idx) - batch + 1, batch):
        bt = W.to_device(torch.utils.data.default_collate([ds[int(i)] for i in idx[k:k + batch]]), dev)
        x = W.prep_video(bt["video"], train=False)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out = model(x, src=bt["video"][:, -1], gcam=(bt["rinv"], bt["rK"] * 2.0), cam=bt["cam_id"])
        _, st = render_all(out["gs"], bt, max_samples=batch)
        ar = depth_absrel(out["gs"], bt)
        if ar is not None:
            st["depth_absrel"] = ar
        for kk, v in st.items():
            acc.setdefault(kk, []).append(v)
        n += batch
    return dict(n_windows=n, grid=[GS_H, GS_W], **{k: round(float(sum(v) / len(v)), 4) for k, v in acc.items()})
