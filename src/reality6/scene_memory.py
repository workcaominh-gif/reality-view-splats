"""Persistent world-frame Gaussian map ("scene memory") for the Phase 6 prototype.

One Gaussian per occupied voxel (isotropic, so the .splat export and the viewer stay simple). Per Gaussian: position, RAW colour (camera back-projection,
EMA-blended across keyframes), FIXED colour (the photoreal generator's output written back; starts equal to raw), radius, last-seen keyframe.

update(): voxel dedup + refresh
  - a new point that lands in an existing voxel with a SIMILAR colour is blended in (raw colour EMA, position average, refresh last_seen);
  - with a clearly DIFFERENT colour the region changed (moving car, new sign): raw and fixed colour are replaced;
  - points in empty voxels are added (fixed colour = raw colour).
  - refresh / carving: an old Gaussian that projects into the new view (valid depth) at or IN FRONT of the new depth surface (z < refresh_k * depth + 0.3 m) is
    replaced by the fresh observation: this removes ghosts (a car that drove away) and avoids stacking old coarse far-away splats on top of the new sharp ones
    (diag_single_kf.py: stacking many keyframes gave LPIPS 0.65 at the original view vs 0.23-0.26 for one keyframe). Gaussians behind the new surface
    (occluded) and everything outside the current view (behind / beside the ego) are kept.
  - age out: Gaussians not refreshed for `max_age` keyframes, or farther than `max_dist` from the ego, are dropped.
All of it is a few torch ops on the GPU.
"""
import numpy as np
import torch

OFF = 1 << 19
MUL = 1 << 21


class GaussianMemory:
    def __init__(self, dev, voxel=0.08, rmin=0.04, max_age=40, max_dist=80.0, blend=0.4, change_thr=0.28, carve=True, refresh_k=1.25):
        self.dev, self.voxel, self.max_age, self.max_dist, self.rmin = dev, voxel, max_age, max_dist, rmin
        self.blend, self.change_thr, self.carve, self.refresh_k = blend, change_thr, carve, refresh_k
        z3 = torch.zeros(0, 3, device=dev)
        self.pos, self.raw, self.fix = z3.clone(), z3.clone(), z3.clone()
        self.rad = torch.zeros(0, device=dev)
        self.seen = torch.zeros(0, dtype=torch.int32, device=dev)
        self.key = torch.zeros(0, dtype=torch.int64, device=dev)
        self.last_stats = {}

    def __len__(self):
        return self.pos.shape[0]

    def _keys(self, P):
        i = torch.floor(P / self.voxel).long() + OFF
        return (i[:, 0] * MUL + i[:, 1]) * MUL + i[:, 2]

    def _reorder(self, keep=None):
        if keep is not None:
            self.pos, self.raw, self.fix, self.rad, self.seen, self.key = (t[keep] for t in (self.pos, self.raw, self.fix, self.rad, self.seen, self.key))
        o = torch.argsort(self.key)
        self.pos, self.raw, self.fix, self.rad, self.seen, self.key = (t[o] for t in (self.pos, self.raw, self.fix, self.rad, self.seen, self.key))

    @torch.no_grad()
    def update(self, P, col, rad, kf, ego_xy, cam=None):
        """P [n,3] world, col [n,3] 0..1, rad [n] m (numpy or torch); kf = keyframe counter; ego_xy = (x, y); cam = dict(K, T_c2w, depth[H,W]) for carving."""
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=self.dev)
        P, col, rad = t(P), t(col), t(rad)
        st = dict(new_pts=int(P.shape[0]))
        # 1) collapse the new points per voxel (mean)
        nk = self._keys(P)
        uk, inv = torch.unique(nk, return_inverse=True)
        cnt = torch.zeros(len(uk), device=self.dev).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
        avg = lambda x: torch.zeros(len(uk), x.shape[1] if x.dim() > 1 else 1, device=self.dev).index_add_(0, inv, x.view(len(x), -1)) / cnt[:, None]
        Pn, Cn, Rn = avg(P), avg(col), avg(rad[:, None])[:, 0]
        # 2) match with the existing map
        touched = torch.zeros(len(self), dtype=torch.bool, device=self.dev)
        if len(self):
            idx = torch.searchsorted(self.key, uk).clamp(max=len(self) - 1)
            hit = self.key[idx] == uk
            hi, ni = idx[hit], hit.nonzero()[:, 0]
            d = (self.raw[hi] - Cn[ni]).abs().mean(1)
            same = d < self.change_thr
            s_i, s_n = hi[same], ni[same]
            self.raw[s_i] = (1 - self.blend) * self.raw[s_i] + self.blend * Cn[s_n]
            self.pos[s_i] = (1 - self.blend) * self.pos[s_i] + self.blend * Pn[s_n]
            c_i, c_n = hi[~same], ni[~same]
            self.raw[c_i] = Cn[c_n]
            self.fix[c_i] = Cn[c_n]                                                 # changed region: the old fixed colour is stale
            self.pos[c_i] = Pn[c_n]
            self.rad[hi] = Rn[ni].clamp(min=self.rmin)
            self.seen[hi] = kf
            touched[hi] = True
            st.update(blended=int(same.sum()), replaced=int((~same).sum()))
            add = ~hit
        else:
            add = torch.ones(len(uk), dtype=torch.bool, device=self.dev)
        a = add.nonzero()[:, 0]
        st["added"] = int(a.numel())
        # 3) free-space carving against the new depth surface
        if self.carve and cam is not None and len(self):
            K, T = cam["K"], cam["T_c2w"]
            Tw = torch.as_tensor(np.linalg.inv(T), dtype=torch.float32, device=self.dev)
            pc = self.pos @ Tw[:3, :3].T + Tw[:3, 3]
            z = pc[:, 2]
            u = (pc[:, 0] / z.clamp(min=1e-3) * float(K[0, 0]) + float(K[0, 2]))
            v = (pc[:, 1] / z.clamp(min=1e-3) * float(K[1, 1]) + float(K[1, 2]))
            D = t(cam["depth"])
            h, w = D.shape
            inb = (z > 0.5) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
            dz = torch.full_like(z, float("nan"))
            dz[inb] = D[v[inb].long(), u[inb].long()]
            stale = inb & ~touched & (self.seen < kf) & torch.isfinite(dz) & (z < self.refresh_k * dz + 0.3)
            st["carved"] = int(stale.sum())
        else:
            stale = torch.zeros(len(self), dtype=torch.bool, device=self.dev)
        # 4) append, age out, resort
        if a.numel():
            self.pos = torch.cat([self.pos, Pn[a]])
            self.raw = torch.cat([self.raw, Cn[a]])
            self.fix = torch.cat([self.fix, Cn[a]])
            self.rad = torch.cat([self.rad, Rn[a].clamp(min=self.rmin)])
            self.seen = torch.cat([self.seen, torch.full((a.numel(),), kf, dtype=torch.int32, device=self.dev)])
            self.key = torch.cat([self.key, uk[a]])
            stale = torch.cat([stale, torch.zeros(a.numel(), dtype=torch.bool, device=self.dev)])
        ex, ey = ego_xy
        far = (self.pos[:, 0] - ex) ** 2 + (self.pos[:, 1] - ey) ** 2 > self.max_dist ** 2
        old = (kf - self.seen) > self.max_age
        keep = ~(stale | far | old)
        st["aged_out"] = int((far | old).sum())
        self._reorder(keep)
        st["total"] = len(self)
        self.last_stats = st
        return st

    @torch.no_grad()
    def project_visible(self, K, T_c2w, depth, alpha, h, w, tol=0.08):
        """which Gaussians are the visible front surface in a rendered view (depth/alpha from the same renderer) -> (mask, u, v) in pixels."""
        Tw = torch.as_tensor(np.linalg.inv(T_c2w), dtype=torch.float32, device=self.dev)
        pc = self.pos @ Tw[:3, :3].T + Tw[:3, 3]
        z = pc[:, 2]
        u = pc[:, 0] / z.clamp(min=1e-3) * float(K[0, 0]) + float(K[0, 2])
        v = pc[:, 1] / z.clamp(min=1e-3) * float(K[1, 1]) + float(K[1, 2])
        inb = (z > 0.5) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        ui, vi = u.clamp(0, w - 1).long(), v.clamp(0, h - 1).long()
        D, A = depth[vi, ui], alpha[vi, ui]
        vis = inb & (A > 0.5) & ((z - D).abs() < tol * D + 0.1)
        return vis, u, v

    @torch.no_grad()
    def export_arrays(self, max_n=90000):
        """positions / radius / raw / fixed colours as numpy, re-voxelised coarser (mean) until <= max_n Gaussians."""
        P, R, C0, C1, rad = self.pos, self.raw, self.raw, self.fix, self.rad
        vox = self.voxel
        while P.shape[0] > max_n:
            vox *= 1.25
            i = torch.floor(P / vox).long() + OFF
            k = (i[:, 0] * MUL + i[:, 1]) * MUL + i[:, 2]
            uk, inv = torch.unique(k, return_inverse=True)
            cnt = torch.zeros(len(uk), device=self.dev).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))[:, None]
            m = lambda x: torch.zeros(len(uk), x.shape[1], device=self.dev).index_add_(0, inv, x) / cnt
            P, C0, C1, rad = m(P), m(C0), m(C1), m(rad[:, None])[:, 0].clamp(min=vox * 0.5)
        return tuple(x.detach().cpu().numpy() for x in (P, rad, C0, C1))


def write_splat(path, P, rad, rgb, opacity=0.9):
    """antimatter15 .splat: 32 bytes per Gaussian = pos f32x3 | scale f32x3 | rgba u8x4 | rot u8x4 (identity quaternion)."""
    n = len(P)
    buf = np.zeros(n, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    buf["p"] = P
    buf["s"] = np.repeat(rad[:, None], 3, 1)
    buf["c"][:, :3] = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
    buf["c"][:, 3] = int(opacity * 255)
    buf["r"] = [255, 128, 128, 128]                         # w=1, x=y=z=0  (value*128+128)
    buf.tofile(path)
    return n * 32
