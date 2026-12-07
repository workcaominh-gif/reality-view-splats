"""Stage D part 1: per-drive fitted Gaussian-splat scene (dashsplat-style) from Waymo v2 inputs.

  PYTHONPATH=work/hydra7c python stageD_fit.py --stem work/stageD/data/<seg stem> --out work/stageD/work [--smoke]

1. static scene: Gaussians initialised from LiDAR min-depth cells (back-projected with cam_K/cam_ext/pose, colour from the photo), fitted with gsplat
   (L1 + 0.2 SSIM + LiDAR depth loss, default densify/prune) to all 5 cameras x all frames (HR 448x768 for FRONT/FL/FR, 224x384 for the side cams).
   Pixels inside projected boxes of moving tracks (|v| > 0.5 m/s), the sky, and the replicate-padded side-camera rows are masked out.
   Every 10th FRONT frame is held out (all of its pixels; the other 4 cameras at that frame are still used).
2. movers: every ground-truth track with |v| > 0.5 m/s becomes a rigid Gaussian set in its box-local frame, fitted against the real photos (static scene
   rendered behind it, loss only inside the exact box silhouette), placed along the box track at render time.
Outputs: static.pt, movers.pt, fit_report.json. Rendering: stageD_render.py (imports the helpers below).
"""
import argparse, glob, json, math, os, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

CAMF = ["", ".c2", ".c3", ".c4", ".c5"]
HRF = [".hr", ".hr.c2", ".hr.c3"]
HRK = ["jpg_off_hr", "c2_jpg_off_hr", "c3_jpg_off_hr"]
M_CV = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], np.float64)       # Waymo camera axes (x fwd, y left, z up) -> OpenCV (x right, y down, z fwd)
DYN_V = 0.5
CELL = 8


# ----------------------------------------------------------------------------- geometry helpers
def rot_to_quat(R):
    """[...,3,3] numpy -> [...,4] wxyz"""
    R = np.asarray(R, np.float64)
    q = np.zeros(R.shape[:-2] + (4,))
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    for idx in np.ndindex(R.shape[:-2]):
        m = R[idx]
        t = tr[idx]
        if t > 0:
            s = math.sqrt(t + 1) * 2
            w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
        q[idx] = (w, x, y, z)
    return q


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def rz(h):
    c, s = np.cos(h), np.sin(h)
    R = np.zeros(np.shape(h) + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1
    return R


def box_corners_v(x, y, z, L, W, H, h, pad=0.0):
    sx = np.array([1, 1, -1, -1, 1, 1, -1, -1.0]) * (L / 2 + pad)
    sy = np.array([1, -1, -1, 1, 1, -1, -1, 1.0]) * (W / 2 + pad)
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1.0]) * (H / 2 + pad * 0.7)
    R = rz(h)
    return (R @ np.stack([sx, sy, sz]))[:3].T + np.array([x, y, z])


def project(P, V, K):
    """P [n,3] world, V [4,4] world->cv cam, K [3,3] -> uv [n,2], z [n]"""
    pc = P @ V[:3, :3].T + V[:3, 3]
    z = pc[:, 2]
    zc = np.maximum(z, 0.3)
    return np.stack([K[0, 0] * pc[:, 0] / zc + K[0, 2], K[1, 1] * pc[:, 1] / zc + K[1, 2]], -1), z


# ----------------------------------------------------------------------------- data
class Drive:
    def __init__(self, stem, dev="cuda", use_hr=True):
        self.stem, self.dev = stem, dev
        z = np.load(stem + ".ann.npz", allow_pickle=False)
        self.N = int(len(z["pose"]))
        self.pose = z["pose"].astype(np.float64)
        self.A = np.linalg.inv(self.pose[0])
        self.Pw = np.einsum("ij,njk->nik", self.A, self.pose)          # vehicle -> anchored world
        self.ext, self.Kc = z["cam_ext"].astype(np.float64), z["cam_K"].astype(np.float64)
        self.row0 = z["cam_row0"]
        self.depth = z["depth_all"].astype(np.float32)               # [N,5,28,48] nan = none
        self.objx, self.objx_off = z["objx"], z["objx_off"]
        self.joff = [z["jpg_off"]] + [z[f"c{c}_jpg_off"] for c in (2, 3, 4, 5)]
        self.hr = {}
        if use_hr and os.path.exists(stem + ".hr.npz"):
            h = np.load(stem + ".hr.npz", allow_pickle=False)
            for c in range(3):
                if HRK[c] in h.files and os.path.exists(stem + HRF[c] + ".jpg"):
                    self.hr[c] = (stem + HRF[c] + ".jpg", h[HRK[c]])
        self.sc = [2 if c in self.hr else 1 for c in range(5)]
        self.hw = [(224 * s, 384 * s) for s in self.sc]
        self.K = [self.Kc[c] * self.sc[c] for c in range(5)]       # fu fv cu cv in image px
        # world->cv-camera view matrices [5][N]
        self.V = np.zeros((5, self.N, 4, 4))
        for c in range(5):
            Tcv = np.eye(4)
            Tcv[:3, :3] = M_CV
            Te = np.linalg.inv(self.ext[c])
            for f in range(self.N):
                self.V[c, f] = Tcv @ Te @ np.linalg.inv(self.Pw[f])
        self.V = self.V.astype(np.float32)
        self.Kmat = [np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]], np.float32) for k in self.K]
        self.tracks = self._tracks()

    def rows(self, f):
        return self.objx[self.objx_off[f]:self.objx_off[f + 1]]

    def _tracks(self):
        ox = self.objx
        sp = np.hypot(ox[:, 11], ox[:, 12])
        out = {}
        for tid in np.unique(ox[:, 1]):
            m = ox[:, 1] == tid
            if int(ox[m][0, 2]) not in (1, 2, 4):
                continue
            if (sp[m] > DYN_V).sum() >= 3:
                out[int(tid)] = ox[m]
        return out

    def image(self, c, f):
        if c in self.hr:
            path, off = self.hr[c]
        else:
            path, off = self.stem + CAMF[c] + ".jpg", self.joff[c]
        with open(path, "rb") as fh:
            fh.seek(int(off[f]))
            buf = fh.read(int(off[f + 1]) - int(off[f]))
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        H, W = self.hw[c]
        if im.shape[0] != H or im.shape[1] != W:                      # some shards store a few side-camera frames 1 row short (223x384)
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)
        return im

    def horizon_row(self, c):
        """canvas row of the horizon for the camera's optical axis direction (level world)"""
        d = self.ext[c][:3, :3] @ np.array([1.0, 0, 0])
        d[2] = 0
        d /= np.linalg.norm(d) + 1e-9
        p = M_CV @ self.ext[c][:3, :3].T @ d
        fu, fv, cu, cv_ = self.Kc[c]
        return cv_ + fv * p[1] / max(p[2], 1e-3)

    def cell_points(self, c, f):
        """valid LiDAR cells of camera c, frame f -> (ii, jj, depth, P_vehicle [n,3])"""
        d = self.depth[f, c]
        ii, jj = np.nonzero(np.isfinite(d))
        dd = d[ii, jj].astype(np.float64)
        fu, fv, cu, cv_ = self.Kc[c]
        u, v = jj * CELL + CELL / 2, ii * CELL + CELL / 2
        P = np.stack([dd, -(u - cu) / fu * dd, -(v - cv_) / fv * dd], -1)
        return ii, jj, dd, P @ self.ext[c][:3, :3].T + self.ext[c][:3, 3]


def held_out(c, f):
    return c == 0 and f % 10 == 0 and f > 0


# ----------------------------------------------------------------------------- masks (bit0 valid rgb, bit1 sky, bit2 inside exact mover box silhouette)
def build_masks(D):
    code = [[None] * D.N for _ in range(5)]
    mov = {}                                                         # (c,f) -> list of tid with a visible box
    for c in range(5):
        H, W = D.hw[c]
        s = D.sc[c]
        hor = D.horizon_row(c)
        valid_rows = np.ones(224, bool)
        if D.row0[c] < 0:
            valid_rows[:] = False
            valid_rows[-D.row0[c]:224 - 1 - 0] = True
            valid_rows[200:] = False
        vr = np.repeat(valid_rows, s)[:H]
        for f in range(D.N):
            sky_cell = (~np.isfinite(D.depth[f, c])) & ((np.arange(28)[:, None] * CELL + CELL) < hor - 6)
            sky = np.kron(sky_cell, np.ones((CELL * s, CELL * s), bool))[:H, :W]
            pad = np.zeros((H, W), np.uint8)
            tight = np.zeros((H, W), np.uint8)
            for r in D.rows(f):
                tid = int(r[1])
                if tid not in D.tracks:
                    continue
                for pad_m, img in ((0.35, pad), (0.0, tight)):
                    cor = box_corners_v(r[4], r[5], r[6], r[7], r[8], r[9], r[10], pad_m)
                    Pw = cor @ D.Pw[f][:3, :3].T + D.Pw[f][:3, 3]
                    uv, z = project(Pw, D.V[c, f], D.Kmat[c])
                    if (z < 0.3).all() or not np.isfinite(uv).all():
                        continue
                    uv = np.clip(uv, -4000, 4000)
                    cv2.fillConvexPoly(img, cv2.convexHull(uv.astype(np.int32)), 1)
                    if pad_m == 0.0:
                        mov.setdefault((c, f), []).append(tid)
            ok = vr[:, None] & ~sky & (pad == 0)
            code[c][f] = (ok.astype(np.uint8) | (sky & vr[:, None]).astype(np.uint8) << 1 | (tight.astype(np.uint8) << 2))
    return code, mov


# ----------------------------------------------------------------------------- SSIM
def _gauss(n=11, s=1.5):
    g = torch.exp(-((torch.arange(n) - n // 2) ** 2) / (2 * s * s))
    g = g / g.sum()
    return (g[:, None] * g[None]).float()


class SSIM:
    def __init__(self, dev):
        self.w = _gauss()[None, None].repeat(3, 1, 1, 1).to(dev)

    def __call__(self, a, b):                                         # [1,3,H,W]
        w = self.w
        mu_a, mu_b = F.conv2d(a, w, padding=5, groups=3), F.conv2d(b, w, padding=5, groups=3)
        saa = F.conv2d(a * a, w, padding=5, groups=3) - mu_a ** 2
        sbb = F.conv2d(b * b, w, padding=5, groups=3) - mu_b ** 2
        sab = F.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        return (((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))).mean()


# ----------------------------------------------------------------------------- gaussian containers / render
SH0 = 0.28209479177387814


def rgb_to_sh0(rgb):
    return (rgb - 0.5) / SH0


def render(G, V, K, W, H, mode="RGB+ED"):
    """G dict means [n,3], quats [n,4], scales(linear) [n,3], opac(0..1) [n], sh0 [n,1,3]; V [4,4], K [3,3] torch -> rgb [H,W,3], alpha [H,W], depth [H,W], info"""
    from gsplat import rasterization
    out, al, info = rasterization(G["means"], G["quats"], G["scales"], G["opac"], G["sh0"], V[None], K[None], W, H, sh_degree=0, render_mode=mode,
                                  packed=False, near_plane=0.2, far_plane=300.0)
    out = out[0]
    return out[..., :3], al[0, ..., 0], (out[..., 3] if mode == "RGB+ED" else None), info


def static_gauss(P):
    return dict(means=P["means"], quats=F.normalize(P["quats"], dim=-1), scales=torch.exp(P["scales"]), opac=torch.sigmoid(P["opacities"]), sh0=P["sh0"])


def psnr(a, b, m=None):
    d = (a - b) ** 2
    if m is not None:
        if m.sum() < 100:
            return float("nan")
        mse = (d * m[..., None]).sum() / (m.sum() * 3)
    else:
        mse = d.mean()
    return float(-10 * torch.log10(mse + 1e-10))


class Movers:
    """rigid Gaussian sets in box-local frames, one per moving track, posed by the ground-truth box track"""

    def __init__(self, D, dev):
        self.D, self.dev = D, dev
        self.tids = sorted(D.tracks)
        K, N = len(self.tids), D.N
        self.present = np.zeros((N, K), bool)
        self.R = np.tile(np.eye(3), (N, K, 1, 1))
        self.t = np.zeros((N, K, 3))
        self.dims = np.zeros((K, 3))
        self.box = {}                                                  # (f,k) -> vehicle-frame x y z h
        for k, tid in enumerate(self.tids):
            rows = D.tracks[tid]
            self.dims[k] = np.median(rows[:, 7:10], 0)
            for r in rows:
                f = int(r[0])
                Rv = rz(r[10])
                self.R[f, k] = D.Pw[f][:3, :3] @ Rv
                self.t[f, k] = D.Pw[f][:3, :3] @ r[4:7] + D.Pw[f][:3, 3]
                self.present[f, k] = True
                self.box[(f, k)] = r[4:11]
        self.q = rot_to_quat(self.R)
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)       # noqa: E731
        self.Rt, self.tt, self.qt, self.pt = T(self.R), T(self.t), T(self.q), torch.as_tensor(self.present, device=dev)
        self.P = None

    def init_params(self, D, imgs_small, rng):
        """local-frame Gaussians from the LiDAR cells that fall inside each box (all frames, all cams) + grey box-surface fill for sparse tracks"""
        mu, col, sc, tidx = [], [], [], []
        for k, tid in enumerate(self.tids):
            L, W, H = self.dims[k]
            pts, cols, scs = [], [], []
            for f in sorted(int(r[0]) for r in D.tracks[tid]):
                if (f, k) not in self.box:
                    continue
                x, y, z, h = self.box[(f, k)][[0, 1, 2, 6]]
                for c in range(5):
                    if held_out(c, f):
                        continue
                    ii, jj, dd, P = D.cell_points(c, f)
                    if len(dd) == 0:
                        continue
                    loc = (P - np.array([x, y, z])) @ rz(h)            # = Rz(-h)(P - c) for row vectors
                    ins = (np.abs(loc[:, 0]) < L / 2 + 0.15) & (np.abs(loc[:, 1]) < W / 2 + 0.15) & (np.abs(loc[:, 2]) < H / 2 + 0.15)
                    if not ins.any():
                        continue
                    im = imgs_small[c][f]
                    pts.append(np.clip(loc[ins], -np.array([L / 2, W / 2, H / 2]), np.array([L / 2, W / 2, H / 2])))
                    cols.append(im[ii[ins], jj[ins]])
                    scs.append(dd[ins] * CELL / D.Kc[c][0] * 0.5)
            if pts:
                pts, cols, scs = np.concatenate(pts), np.concatenate(cols), np.concatenate(scs)
                key = np.floor(pts / 0.08).astype(np.int64)
                _, u = np.unique(key, axis=0, return_index=True)
                if len(u) > 15000:
                    u = rng.choice(u, 15000, replace=False)
                pts, cols, scs = pts[u], cols[u], scs[u]
            else:
                pts, cols, scs = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
            nfill = max(0, 500 - len(pts))
            if nfill:                                                   # box-surface fill so a far / sparse track still has a body
                n = rng.integers(0, 5, nfill)
                p = rng.uniform(-0.5, 0.5, (nfill, 3)) * [L, W, H]
                p[n == 0, 2] = H / 2
                p[n == 1, 0] = L / 2
                p[n == 2, 0] = -L / 2
                p[n == 3, 1] = W / 2
                p[n == 4, 1] = -W / 2
                g = cols.mean(0) if len(cols) else np.array([0.45, 0.45, 0.45])
                pts = np.concatenate([pts, p])
                cols = np.concatenate([cols, np.tile(g, (nfill, 1))])
                scs = np.concatenate([scs, np.full(nfill, 0.12)])
            mu.append(pts)
            col.append(cols)
            sc.append(np.clip(scs, 0.03, 0.3))
            tidx.append(np.full(len(pts), k))
        if not mu:                                                     # drive without moving tracks (e.g. night): an empty mover set
            mu, col, sc, tidx = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros(0)], [np.zeros(0, np.int64)]
        mu, col, sc, tidx = map(np.concatenate, (mu, col, sc, tidx))
        dev = self.dev
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)       # noqa: E731
        q = torch.randn(len(mu), 4, device=dev)
        self.P = dict(mu=torch.nn.Parameter(T(mu)), ls=torch.nn.Parameter(torch.log(T(sc))[:, None].repeat(1, 3)), q=torch.nn.Parameter(F.normalize(q, dim=-1)),
                      lo=torch.nn.Parameter(torch.full((len(mu),), 0.5, device=dev).logit()), sh0=torch.nn.Parameter(rgb_to_sh0(T(col / 255.0))[:, None, :]))
        self.tidx = torch.as_tensor(tidx, dtype=torch.long, device=dev)

    def gauss(self, f, vis=None):
        """world-frame Gaussians of the movers present at frame f (restricted to the track indices in vis if given)"""
        P = self.P
        sel = self.pt[f][self.tidx]
        if vis is not None:
            m = torch.zeros(len(self.tids), dtype=torch.bool, device=self.dev)
            m[list(vis)] = True
            sel = sel & m[self.tidx]
        idx = sel.nonzero()[:, 0]
        if len(idx) == 0:
            return None
        k = self.tidx[idx]
        mean = (self.Rt[f][k] @ P["mu"][idx][..., None])[..., 0] + self.tt[f][k]
        return dict(means=mean, quats=qmul(self.qt[f][k], F.normalize(P["q"][idx], dim=-1)), scales=torch.exp(P["ls"][idx]), opac=torch.sigmoid(P["lo"][idx]), sh0=P["sh0"][idx])


def cat_gauss(a, b):
    if b is None:
        return a
    return {k: torch.cat([a[k], b[k]]) for k in a}


def load_movers(path, D, dev):
    d = torch.load(path, map_location=dev)
    M = Movers(D, dev)
    M.P = {k: torch.nn.Parameter(v) for k, v in d["P"].items()}
    M.tidx = d["tidx"]
    return M


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=14000)
    ap.add_argument("--fit-secs", type=float, default=1500)
    ap.add_argument("--mover-iters", type=int, default=3500)
    ap.add_argument("--mover-secs", type=float, default=420)
    ap.add_argument("--scene-scale", type=float, default=30.0)
    ap.add_argument("--max-gauss", type=int, default=1500000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--movers-only", action="store_true", help="keep OUT/static.pt, refit only the movers (e.g. with more --mover-iters)")
    a = ap.parse_args()
    if a.smoke:
        a.iters, a.fit_secs, a.mover_iters, a.mover_secs = 400, 120, 150, 60
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    t_all = time.time()
    log = lambda *x: print(f"[{time.time() - t_all:6.0f}s]", *x, flush=True)          # noqa: E731
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    D = Drive(a.stem, dev)
    log("drive", D.N, "frames; HR cams", list(D.hr), "; mover tracks", len(D.tracks))
    code, mov = build_masks(D)
    log("masks built")
    imgs, small = [[None] * D.N for _ in range(5)], [[None] * D.N for _ in range(5)]
    for c in range(5):
        for f in range(D.N):
            im = D.image(c, f)
            imgs[c][f] = torch.from_numpy(im).to(dev)
            small[c][f] = cv2.resize(im, (48, 28), interpolation=cv2.INTER_AREA) if c in D.hr else cv2.resize(im, (48, 28), interpolation=cv2.INTER_AREA)
    codeT = [[torch.from_numpy(code[c][f]).to(dev) for f in range(D.N)] for c in range(5)]
    log("images on gpu", torch.cuda.memory_allocated() / 1e9, "GB")

    # ---- init from LiDAR cells
    pts, cols, scs = [], [], []
    for f in range(0, D.N, 2):
        for c in range(5):
            if held_out(c, f):
                continue
            ii, jj, dd, P = D.cell_points(c, f)
            if len(dd) == 0:
                continue
            cd = codeT[c][f]
            ok = (dd < 70)
            # drop cells inside moving boxes: sample the (tight) mover bit at the cell centre
            s = D.sc[c]
            cell_mov = ((codeT[c][f][torch.as_tensor((ii * CELL + CELL // 2) * s, device=dev), torch.as_tensor((jj * CELL + CELL // 2) * s, device=dev)] >> 2) & 1).cpu().numpy().astype(bool)
            ok &= ~cell_mov
            Pw = P[ok] @ D.Pw[f][:3, :3].T + D.Pw[f][:3, 3]
            pts.append(Pw)
            cols.append(small[c][f][ii[ok], jj[ok]])
            scs.append(dd[ok] * CELL / D.Kc[c][0] * 0.5)
    pts, cols, scs = np.concatenate(pts), np.concatenate(cols), np.concatenate(scs)
    key = np.floor(pts / 0.2).astype(np.int64)
    _, u = np.unique(key, axis=0, return_index=True)
    pts, cols, scs = pts[u], cols[u], scs[u]
    log("init gaussians", len(pts))
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)           # noqa: E731
    P = dict(means=torch.nn.Parameter(T(pts)), scales=torch.nn.Parameter(torch.log(T(np.clip(scs, 0.03, 1.5)))[:, None].repeat(1, 3)),
             quats=torch.nn.Parameter(F.normalize(torch.randn(len(pts), 4, device=dev), dim=-1)),
             opacities=torch.nn.Parameter(torch.full((len(pts),), 0.3, device=dev).logit()), sh0=torch.nn.Parameter(rgb_to_sh0(T(cols / 255.0))[:, None, :]))
    from gsplat.strategy import DefaultStrategy
    params = torch.nn.ParameterDict(P)
    if a.movers_only:                                                   # reuse the fitted static scene; the static loop below is skipped
        sp = torch.load(os.path.join(a.out, "static.pt"), map_location=dev)
        params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev)) for k, v in sp.items()})
        a.iters = 0
        log("movers only: loaded static.pt with", len(params["means"]), "gaussians")
    lr = dict(means=1.6e-4 * a.scene_scale, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3)
    opts = {k: torch.optim.Adam([params[k]], lr=lr[k], eps=1e-15) for k in lr}
    strat = DefaultStrategy(verbose=True, refine_start_iter=500, refine_stop_iter=10 ** 9, refine_every=100, reset_every=3000, grow_grad2d=0.0002)
    strat.check_sanity(params, opts)
    state = strat.initialize_state(scene_scale=a.scene_scale)
    ssim = SSIM(dev)
    train = [(c, f) for c in range(5) for f in range(D.N) if not held_out(c, f)]
    heldout = [(0, f) for f in range(D.N) if held_out(0, f)]
    Vt = [[T(D.V[c, f]) for f in range(D.N)] for c in range(5)]
    Kt = [T(D.Kmat[c]) for c in range(5)]

    def eval_static(G):
        ps = []
        with torch.no_grad():
            for c, f in heldout:
                H, W = D.hw[c]
                rgb, al, _, _ = render(G, Vt[c][f], Kt[c], W, H, "RGB")
                m = (codeT[c][f] & 1).float()
                ps.append(psnr(rgb.clamp(0, 1), imgs[c][f].float() / 255, m))
        return float(np.nanmean(ps))

    # ---- static fit
    t0 = time.time()
    stop_growth_at = None
    for step in range(a.iters):
        frac = max(step / a.iters, (time.time() - t0) / a.fit_secs)
        if frac >= 1:
            break
        if frac > 0.7 and stop_growth_at is None:
            stop_growth_at = step
            strat.refine_stop_iter = step
        if len(params["means"]) > a.max_gauss and stop_growth_at is None:
            stop_growth_at = step
            strat.refine_stop_iter = step
            log("gaussian cap reached", len(params["means"]))
        for g in opts["means"].param_groups:
            g["lr"] = lr["means"] * (0.01 ** frac)
        c, f = train[int(rng.integers(len(train)))]
        H, W = D.hw[c]
        gt = imgs[c][f].float() / 255
        cd = codeT[c][f]
        valid = (cd & 1).float()[..., None]
        sky = ((cd >> 1) & 1).float()
        G = static_gauss(params)
        rgb, al, dep, info = render(G, Vt[c][f], Kt[c], W, H)
        strat.step_pre_backward(params, opts, state, step, info)
        l1 = ((rgb - gt).abs() * valid).sum() / (valid.sum() * 3 + 1)
        pm, gm = (rgb * valid).permute(2, 0, 1)[None], (gt * valid).permute(2, 0, 1)[None]
        l_ssim = 1 - ssim(pm, gm)
        l_alpha = (al * sky).sum() / (sky.sum() + 1)
        # lidar depth: min-pooled rendered depth vs LiDAR min depth per 8x8 cell
        s = D.sc[c]
        dl = torch.from_numpy(np.nan_to_num(D.depth[f, c], nan=0.0)).to(dev)
        dm = torch.where(al > 0.5, dep, torch.full_like(dep, 1e3))
        dp = -F.max_pool2d(-dm[None, None], CELL * s)[0, 0]
        movc = F.avg_pool2d(((cd >> 2) & 1).float()[None, None], CELL * s)[0, 0] < 0.05
        okc = (dl > 0) & movc & (dp < 500) & (F.avg_pool2d(valid.permute(2, 0, 1)[None], CELL * s)[0, 0] > 0.9)
        l_depth = ((dp - dl).abs() / (dl + 1.0) * okc).sum() / (okc.sum() + 1) if okc.any() else rgb.sum() * 0
        loss = 0.8 * l1 + 0.2 * l_ssim + 0.1 * l_depth + 0.1 * l_alpha
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        strat.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 500 == 0 or step == a.iters - 1:
            log(f"static step {step} frac {frac:.2f} loss {loss.item():.4f} l1 {l1.item():.4f} depth {float(l_depth):.4f} n {len(params['means'])} {(step + 1) / (time.time() - t0):.1f} it/s")
        if step % 3000 == 2999:
            log("heldout PSNR (static, masked)", round(eval_static(static_gauss(params)), 2))
    fit_s = time.time() - t0
    Gs = {k: v.detach() for k, v in static_gauss(params).items()}
    ps_static = eval_static(Gs)
    log("static done", round(fit_s), "s, gaussians", len(Gs["means"]), "heldout PSNR static-masked", round(ps_static, 2))
    torch.save({k: v.detach().cpu() for k, v in params.items()}, os.path.join(a.out, "static.pt"))

    # ---- movers
    t1 = time.time()
    M = Movers(D, dev)
    M.init_params(D, small, rng)
    log("mover gaussians", len(M.P["mu"]), "tracks", len(M.tids))
    items = [(c, f, [M.tids.index(t) for t in set(v)]) for (c, f), v in mov.items() if not held_out(c, f) and (codeT[c][f] >> 2 & 1).sum() > 300]
    log("mover training images", len(items))
    mlr = dict(mu=1e-3, ls=5e-3, q=1e-3, lo=5e-2, sh0=2.5e-3)
    mopt = {k: torch.optim.Adam([M.P[k]], lr=mlr[k], eps=1e-15) for k in mlr}
    for step in range(a.mover_iters):
        frac = max(step / a.mover_iters, (time.time() - t1) / a.mover_secs)
        if frac >= 1 or not items:
            break
        for g in mopt["mu"].param_groups:
            g["lr"] = mlr["mu"] * (0.05 ** frac)
        c, f, ks = items[int(rng.integers(len(items)))]
        H, W = D.hw[c]
        gt = imgs[c][f].float() / 255
        tight = ((codeT[c][f] >> 2) & 1).float()[..., None]
        G = cat_gauss(Gs, M.gauss(f))
        rgb, al, _, _ = render(G, Vt[c][f], Kt[c], W, H, "RGB")
        l1 = ((rgb - gt).abs() * tight).sum() / (tight.sum() * 3 + 1)
        pm = (rgb * tight + gt * (1 - tight)).permute(2, 0, 1)[None]
        l_ssim = 1 - ssim(pm, gt.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * l_ssim
        loss.backward()
        for o in mopt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        if step % 500 == 0:
            log(f"mover step {step} frac {frac:.2f} loss {loss.item():.4f} l1 {l1.item():.4f}")
    mover_s = time.time() - t1
    torch.save(dict(P={k: v.detach().cpu() for k, v in M.P.items()}, tidx=M.tidx.cpu(), tids=M.tids), os.path.join(a.out, "movers.pt"))

    # ---- held-out PSNR with movers composited (non-sky pixels, whole image incl. movers)
    ps_full, ps_mov = [], []
    with torch.no_grad():
        for c, f in heldout:
            H, W = D.hw[c]
            G = cat_gauss(Gs, M.gauss(f))
            rgb, al, _, _ = render(G, Vt[c][f], Kt[c], W, H, "RGB")
            cd = codeT[c][f]
            nonsky = (((cd >> 1) & 1) == 0).float()
            gt = imgs[c][f].float() / 255
            ps_full.append(psnr(rgb.clamp(0, 1), gt, nonsky))
            tm = ((cd >> 2) & 1).float()
            ps_mov.append(psnr(rgb.clamp(0, 1), gt, tm))
    rep = dict(frames=D.N, gaussians_static=int(len(Gs["means"])), gaussians_movers=int(len(M.P["mu"])), mover_tracks=len(M.tids), static_fit_s=round(fit_s, 1),
               mover_fit_s=round(mover_s, 1), total_s=round(time.time() - t_all, 1), heldout_front_frames=len(heldout),
               psnr_heldout_static_masked=round(ps_static, 2), psnr_heldout_with_movers_nonsky=round(float(np.nanmean(ps_full)), 2),
               psnr_heldout_mover_boxes=round(float(np.nanmean(ps_mov)), 2))
    json.dump(rep, open(os.path.join(a.out, "fit_report.json"), "w"), indent=1)
    log(json.dumps(rep))


if __name__ == "__main__":
    main()
