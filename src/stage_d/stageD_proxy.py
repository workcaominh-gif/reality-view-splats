"""Stage D movers that the cameras barely saw (e.g. the car right behind the ego: Waymo has no rear camera) come out of the per-drive fit as
dark blobs. Such tracks are drawn as a clean car-shaped proxy instead (body, cabin with dark windows, wheels; pedestrians / cyclists as a slim
upright body) so Difix-ref redraws them as vehicles / people. dashsplat's viewer does the same with stand-in models.

visibility = mean projected box area (pixels at 224x384, summed over the 5 cameras) over the frames where the track exists; only tracks that
spend >= half their frames within 20 m of the ego get a proxy (far cars are small anyway and their fitted look is fine).
"""
import numpy as np
import torch
import torch.nn.functional as F

import stageD_fit as S


def track_visibility(D, M, near_m=20.0):
    """(mean box px per frame over the 5 cameras, fraction of the track's frames within near_m of the ego)"""
    vis, near = np.zeros(len(M.tids)), np.zeros(len(M.tids))
    for k, tid in enumerate(M.tids):
        L, W, H = M.dims[k]
        fs = [f for f in range(D.N) if M.present[f, k]]
        tot = 0.0
        for f in fs:
            cor = S.box_corners_v(*M.box[(f, k)][[0, 1, 2]], L, W, H, M.box[(f, k)][6])
            Pw = cor @ D.Pw[f][:3, :3].T + D.Pw[f][:3, 3]
            for c in range(5):
                fu, fv, cu, cv_ = D.Kc[c]
                Km = np.array([[fu, 0, cu], [0, fv, cv_], [0, 0, 1]], np.float32)
                uv, z = S.project(Pw, D.V[c, f], Km)
                if (z < 0.5).any() or not np.isfinite(uv).all():
                    continue
                x0, y0 = np.clip(uv.min(0), [0, 0], [384, 224])
                x1, y1 = np.clip(uv.max(0), [0, 0], [384, 224])
                tot += max(0.0, x1 - x0) * max(0.0, y1 - y0)
        vis[k] = tot / max(1, len(fs))
        near[k] = np.mean([np.hypot(*M.box[(f, k)][:2]) < near_m for f in fs]) if fs else 0.0
    return vis, near


def _face_grid(x0, x1, y0, y1, z0, z1, step):
    """points on the 6 faces of an axis-aligned box"""
    xs, ys, zs = np.arange(x0, x1 + 1e-6, step), np.arange(y0, y1 + 1e-6, step), np.arange(z0, z1 + 1e-6, step)
    P = []
    for x in (x0, x1):
        yy, zz = np.meshgrid(ys, zs)
        P.append(np.stack([np.full(yy.size, x), yy.ravel(), zz.ravel()], -1))
    for y in (y0, y1):
        xx, zz = np.meshgrid(xs, zs)
        P.append(np.stack([xx.ravel(), np.full(xx.size, y), zz.ravel()], -1))
    for z in (z0, z1):
        xx, yy = np.meshgrid(xs, ys)
        P.append(np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, z)], -1))
    return np.concatenate(P)


def proxy_shape(L, W, H, cls, step=0.09):
    """box-local points + colours (0..1); box centre at the origin, z up"""
    b = -H / 2
    if cls in (2, 4):                                                  # pedestrian / cyclist: slim upright body + head
        body = _face_grid(-L * 0.3, L * 0.3, -W * 0.3, W * 0.3, b, b + H * 0.85, step * 0.5)
        head = _face_grid(-0.1, 0.1, -0.1, 0.1, b + H * 0.85, b + H, step * 0.4)
        P = np.concatenate([body, head])
        C = np.concatenate([np.tile([0.30, 0.32, 0.38], (len(body), 1)), np.tile([0.55, 0.45, 0.40], (len(head), 1))])
        return P, C
    silver, glass, tyre = np.array([0.55, 0.56, 0.58]), np.array([0.10, 0.12, 0.15]), np.array([0.06, 0.06, 0.06])
    lower = _face_grid(-L / 2, L / 2, -W / 2, W / 2, b + 0.28, b + 0.58 * H, step)
    cab = _face_grid(-0.30 * L, 0.22 * L, -0.43 * W, 0.43 * W, b + 0.58 * H, b + H, step)
    cab_col = np.tile(glass, (len(cab), 1))
    cab_col[cab[:, 2] > b + H - 1e-3] = silver                         # roof
    wheels = []
    for sx in (-0.32 * L, 0.32 * L):
        for sy in (-W / 2, W / 2):
            a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            for r in (0.12, 0.22, 0.32):
                wheels.append(np.stack([sx + r * np.cos(a), np.full(a.size, sy), b + 0.33 + r * np.sin(a)], -1))
    wheels = np.concatenate(wheels)
    P = np.concatenate([lower, cab, wheels])
    C = np.concatenate([np.tile(silver, (len(lower), 1)), cab_col, np.tile(tyre, (len(wheels), 1))])
    return P, C


def proxy_movers(D, M, ks, dev):
    """a Movers object (same poses as M) whose Gaussians are proxies for the tracks ks; None if ks is empty"""
    if not len(ks):
        return None
    mu, col, tidx = [], [], []
    for k in ks:
        L, W, H = M.dims[k]
        cls = int(D.tracks[M.tids[k]][0, 2])
        P, C = proxy_shape(L, W, H, cls)
        mu.append(P)
        col.append(C)
        tidx.append(np.full(len(P), k))
    mu, col, tidx = map(np.concatenate, (mu, col, tidx))
    Mp = S.Movers(D, dev)
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    Mp.P = dict(mu=T(mu), ls=torch.log(torch.full((len(mu), 3), 0.07, device=dev)), q=F.normalize(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(len(mu), 1), dim=-1),
                lo=torch.full((len(mu),), 0.95, device=dev).logit(), sh0=S.rgb_to_sh0(T(col))[:, None, :])
    Mp.tidx = torch.as_tensor(tidx, dtype=torch.long, device=dev)
    return Mp
