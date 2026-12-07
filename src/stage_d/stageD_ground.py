"""Stage D road layer: the ground seen by the chase camera, textured directly from the real photos (dashsplat 'groundtex' idea, LiDAR-checked).

For every chase pixel whose ray hits the ground (height = LiDAR ground under the ego trajectory) before the rendered surface, sample the colour from the
real HR photo that sees that ground point from closest (cameras FRONT / FRONT_LEFT / FRONT_RIGHT, frames around now). A photo pixel is rejected when
its LiDAR cell (grown by one cell) says something stands in front of the ground there (car, pedestrian, pole: depth shorter than the ground
point by > 1 m). One photo per pixel (no blending of detail), so paint stays sharp and exactly where it is.
"""
import numpy as np
import torch
import torch.nn.functional as F

import stageD_fit as S


class GroundLayer:
    def __init__(self, D, pos_s, cams=(0, 1, 2), back_f=25, fwd_f=25, step=1, min_d=3.5, max_d=30.0, dev="cuda", img_cache=180, movers=None, shadow_m=1.5, res=1):
        self.D, self.dev = D, dev
        self.cams, self.back_f, self.fwd_f, self.step = cams, back_f, fwd_f, step
        self.min_d, self.max_d = min_d, max_d
        self.pos = torch.as_tensor(pos_s, dtype=torch.float32, device=dev)
        self.dz = self._ground_offset()
        self.cache, self.cache_n = {}, img_cache
        self.V = torch.as_tensor(D.V, dtype=torch.float32, device=dev)              # [5,N,4,4] world -> cv cam
        self.C = torch.linalg.inv(self.V)[..., :3, 3]
        self.M, self.shadow_m = movers, shadow_m                                    # moving cars cast shadows on the road in the photos
        self.res = res                                                              # 1 = full resolution (half resolution aliased thin lane lines)

    def mover_zone(self, X, g):
        """True where ground point X lies in the footprint (+ shadow margin) of a moving track at photo frame g"""
        M = self.M
        if M is None or not M.present.shape[1]:
            return torch.zeros(len(X), dtype=torch.bool, device=X.device)
        ks = np.nonzero(M.present[g])[0]
        if not len(ks):
            return torch.zeros(len(X), dtype=torch.bool, device=X.device)
        t = M.tt[g][ks][:, :2]
        R = M.Rt[g][ks][:, :2, :2]
        hd = torch.as_tensor(M.dims[ks][:, :2] / 2 + self.shadow_m, dtype=torch.float32, device=X.device)
        d = X[:, None, :2] - t[None]                                                # [P,K,2]
        loc = torch.einsum("pkj,kji->pki", d, R)                                    # world -> box axes
        return ((loc.abs() < hd[None]).all(-1)).any(1)

    def _ground_offset(self):
        """median vehicle-frame z of FRONT LiDAR cells on the road just ahead (5-20 m, |y| < 2 m): the ground height below the pose origin"""
        D, zs = self.D, []
        for f in range(0, D.N, 5):
            ii, jj, dd, P = D.cell_points(0, f)
            m = (P[:, 0] > 5) & (P[:, 0] < 20) & (np.abs(P[:, 1]) < 2.0)
            if m.sum():
                zs.append(np.percentile(P[m, 2], 20))
        dz = float(np.median(zs)) if zs else 0.0
        print(f"ground offset below pose origin: {dz:+.2f} m", flush=True)
        return dz

    def image(self, c, g):
        k = (c, g)
        if k not in self.cache:
            if len(self.cache) >= self.cache_n:
                self.cache.pop(next(iter(self.cache)))
            im = torch.as_tensor(self.D.image(c, g), device=self.dev).permute(2, 0, 1).float()[None] / 255
            self.cache[k] = (im, self.occluders(c, g))
        return self.cache[k]

    def occluders(self, c, g):
        """[28,48] min LiDAR cell depth of this photo over a 3x3 cell neighbourhood (inf = no return)"""
        D = self.D
        d = D.depth[g, c].copy()
        d[~np.isfinite(d)] = np.inf
        dmin = torch.as_tensor(-F.max_pool2d(-torch.as_tensor(d)[None, None], 3, 1, 1)[0, 0].numpy(), device=self.dev)  # grow by one cell
        return dmin

    def ground_z(self, X):
        """ground height at world xy: ego trajectory z (nearest point) + LiDAR offset"""
        d = torch.cdist(X[:, :2], self.pos[:, :2])
        return self.pos[d.argmin(1), 2] + self.dz

    def layer(self, Vinv, K, W, H, fr, depth):
        """returns rgb [H,W,3] float 0..255, mask [H,W] float 0..1 (1 = observed ground), ground depth [H,W]"""
        dev = self.dev
        Vi = torch.as_tensor(Vinv, dtype=torch.float32, device=dev)
        s = self.res
        h, w = H // s, W // s
        v, u = torch.meshgrid(torch.arange(h, device=dev) * s + s / 2, torch.arange(w, device=dev) * s + s / 2, indexing="ij")
        ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1).reshape(-1, 3) @ Vi[:3, :3].T
        C = Vi[:3, 3]
        zg = torch.full((ray.shape[0],), float(self.pos[fr, 2]) + self.dz, device=dev)
        for _ in range(2):                                                          # plane at the local trajectory height, refined once
            t = (zg - C[2]) / torch.where(ray[:, 2].abs() < 1e-6, torch.full_like(ray[:, 2], -1e-6), ray[:, 2])
            X = C + ray * t[:, None]
            zg = self.ground_z(X)
        t = (zg - C[2]) / torch.where(ray[:, 2].abs() < 1e-6, torch.full_like(ray[:, 2], -1e-6), ray[:, 2])
        X = C + ray * t[:, None]
        rd = torch.as_tensor(depth[s // 2::s, s // 2::s][:h, :w], dtype=torch.float32, device=dev).reshape(-1)
        z_r = C[2] + ray[:, 2] * torch.where(torch.isfinite(rd), rd, t)              # height of the rendered surface on this ray
        # the ground is the first surface along the ray, or the rendered surface lies flat on it (< 0.3 m up: baked shadows / ego trail)
        ok = (t > 0.5) & (t < 80) & ((rd > t - 0.5) | (z_r - zg < 0.3))
        best_d = torch.full((X.shape[0],), 1e9, device=dev)
        col = torch.zeros((X.shape[0], 3), device=dev)
        self._sample(X, ok, fr, best_d, col)
        pred = torch.zeros_like(ok)
        # ground never photographed (e.g. behind the ego at the start of the drive): continue the road texture from further ahead
        # along the direction of travel (lane paint is translation invariant along the road); labelled predicted
        D = self.D
        hd = self.pos[min(fr + 5, D.N - 1), :2] - self.pos[max(fr - 5, 0), :2]
        if float(hd.norm()) > 0.5:
            hd = hd / hd.norm()
            for L in (8.0, 16.0, 24.0, 32.0):
                miss = ok & (best_d > 1e8)
                if not miss.any():
                    break
                Xs = X.clone()
                Xs[:, :2] += hd * L
                Xs[:, 2] = self.ground_z(Xs)
                before = best_d > 1e8
                self._sample(Xs, miss, fr, best_d, col)
                pred |= before & (best_d < 1e8)
        self.pred_frac = float(pred.float().sum() / ok.float().sum().clamp(min=1))
        got = (best_d < 1e8).float()
        rgb = F.interpolate(col.T.reshape(1, 3, h, w), size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        m = F.interpolate(got.reshape(1, 1, h, w), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        k = 7                                                                       # feathered mask edge: no hard seam against the splats
        g1 = torch.exp(-((torch.arange(k, device=dev) - k // 2) ** 2) / (2 * 1.5 ** 2)); g1 = g1 / g1.sum()
        m = F.conv2d(F.conv2d(m[None, None], g1.view(1, 1, 1, k), padding=(0, k // 2)), g1.view(1, 1, k, 1), padding=(k // 2, 0))[0, 0] * m.clamp(max=1)
        gd = F.interpolate(torch.where(ok, t, torch.zeros_like(t)).reshape(1, 1, h, w), size=(H, W), mode="nearest")[0, 0]
        return rgb.cpu().numpy(), m.cpu().numpy(), gd.cpu().numpy()

    def _sample(self, X, ok, fr, best_d, col):
        """for the ground points X (rows where ok), keep the colour of the photo that sees them from closest (updates best_d, col in place)"""
        D = self.D
        for c in self.cams:
            Hc, Wc = D.hw[c]
            Kc = D.Kmat[c]
            g0 = max(0, (fr - self.back_f) // self.step * self.step)          # fixed global frame grid: a sliding grid made the author photo
            for g in range(g0, min(D.N, fr + self.fwd_f + 1), self.step):       # alternate between even and odd frames (flicker)
                Vc = self.V[c, g]
                P = X @ Vc[:3, :3].T + Vc[:3, 3]
                z = P[:, 2]
                pu = Kc[0, 0] * P[:, 0] / z.clamp(min=1e-3) + Kc[0, 2]
                pv = Kc[1, 1] * P[:, 1] / z.clamp(min=1e-3) + Kc[1, 2]
                dist = (X - self.C[c, g]).norm(dim=1)
                cand = ok & (z > 1) & (pu >= 1) & (pu < Wc - 1) & (pv >= 1) & (pv < Hc - 1) & (dist > self.min_d) & (dist < self.max_d) & (dist < best_d)
                pr = int(-D.row0[c]) * D.sc[c] if D.row0[c] < 0 else 0             # replicate-padded top rows of side cameras
                cand &= pv > pr + 2
                if not cand.any():
                    continue
                im, dmin = self.image(c, g)
                ci = (pv / (8 * D.sc[c])).long().clamp(0, 27)
                cj = (pu / (8 * D.sc[c])).long().clamp(0, 47)
                cand &= ~(dmin[ci, cj] < z - 1.0)                                      # LiDAR: something stands in front of the ground here
                if cand.any():
                    ii_ = cand.nonzero()[:, 0]
                    cand[ii_[self.mover_zone(X[ii_], g)]] = False                       # moving car (and its shadow) in this photo
                if not cand.any():
                    continue
                idx = cand.nonzero()[:, 0]
                grid = torch.stack([pu[idx] / Wc * 2 - 1, pv[idx] / Hc * 2 - 1], -1)[None, None]
                smp = F.grid_sample(im, grid, mode="bilinear", align_corners=False)[0, :, 0].T
                col[idx] = smp * 255
                best_d[idx] = dist[idx]
