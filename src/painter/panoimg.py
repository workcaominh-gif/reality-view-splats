"""SINGLE-PANORAMA mode (`--pano-gen true`): the generator paints the whole 360 deg surround in ONE forward pass as ONE cylindrical panorama (no anchors, no seams); any view is a re-projection of it.
(Not to be confused with pano.py = the old 8-anchor ring.)

GEOMETRY (all conventions fixed here, tested in smoke_pano.py)
* Origin = the FRONT camera centre at t (translation of `Tcur`), axes = ego_t (x forward, y left, z up).
* Cylinder, h x w cells (latent cells; the same functions work at pixel resolution with h, w x 8). Column j centre: yaw theta = pi - 2 pi (j + .5) / w  (yaw CCW from above, as geom.yaw_rotation), so the FRONT (yaw 0) is the CENTRE
  column w/2, image-right = ego right (yaw decreasing), the seam (left / right edge) is the BACK (yaw +-180). Row i centre: tan(elev) = (h/2 - (i + .5)) / f with f = w / (2 pi) cells per radian (equidistant in yaw, tan in elevation:
  the usual cylindrical projection; the horizon is the middle row, the cameras' principal points are at the image centre, nuScenes cameras are ~level).
* SIZE (default latent 32 x 256 = image 256 x 2048): f = 325.9 px / rad at the horizon vs the front camera's ~405 px / rad at 288 x 512 (fx = 1266 * 0.32; UNVERIFIED for the real calibration, check the log of the pano pass)
  -> 0.80 x the per-camera scale (a cell of the pano is 25 % bigger than a camera cell); 360 deg = 256 cells. Vertical: +-128 px / 325.9 = tan 0.393 = +-21.4 deg at every column; the camera (+-19.6 deg at the image centre column,
  tan 0.356 / sqrt(1 + x^2) = 0.30 at its side edges) is fully inside. 24 x 192 is the smaller option (--pg-hw 24x192; 0.6 x scale).
* View from a pano: pinhole (K, R) -> rays d = R K^-1 (u, v, 1) -> (theta, tan elev) -> bilinear sample with horizontal wrap (`sample_pano`). EXACT only for a view whose centre is the pano centre (rotation-only). A view translated by t sees
  a point at distance r displaced by ~ |t| / r rad (1 m at 10 m = 5.7 deg): usable for small translations / the in-place yaw sweep, wrong for a chase camera 7 m away (not supported here).

TARGET (stitch_rgb): the 6 real camera images -> pano pixels by ROTATION-ONLY re-projection (pano ray -> R_c^T d -> camera c's K), real extrinsics / intrinsics. PARALLAX: the cameras are 0.3 - 1.9 m from the pano centre (nuScenes front at x ~ 1.7 m,
back cameras ~ 1 m behind the ego origin, side cameras ~ 0.5 m lateral) so a point at range r is displaced by ~ baseline / r rad between a camera and the pano centre: 1.5 m at 10 m = 8.5 deg, at 30 m = 2.9 deg, at 100 m = 0.9 deg.
Each pano pixel is blended from the cameras that see it with weights relu(score_c - score_best + delta) (score = 1 - normalised Chebyshev distance to the image centre); delta is set so the blend zone is `feather_deg` wide (default 4 deg;
the nuScenes overlaps are 7 - 10 deg: UNVERIFIED, computed from the real calibration by the pano pass and logged). Pixels no camera sees (top / bottom bands, the car's rear edge in the back camera) are INVALID (mask).
EXPOSURE: one gain per camera and colour channel from the overlaps, in linear light (x ** 2.2, applied back with 1 / 2.2: an sRGB approximation), median of log ratios per camera pair (robust to parallax outliers), least squares over the pairs,
front fixed at 1, clamp [lo, hi] = [0.7, 1.4]. A camera with no overlap path to the front (< min_px shared pixels) gets 1 and is reported in the log dict ('fallback').
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

GAMMA = 2.2


def cell_f(w):
    """cells per radian at the horizon of a pano w cells wide"""
    return w / (2 * math.pi)


def pano_dirs(h, w, device="cpu"):
    """unit ray of every pano cell centre, ego_t axes -> [3,h,w]"""
    j = torch.arange(w, device=device, dtype=torch.float32) + 0.5
    i = torch.arange(h, device=device, dtype=torch.float32) + 0.5
    th = math.pi - 2 * math.pi * j / w
    te = (h / 2 - i) / cell_f(w)
    cp = 1.0 / torch.sqrt(1 + te ** 2)
    sp = te * cp
    return torch.stack([cp[:, None] * th.cos()[None], cp[:, None] * th.sin()[None], sp[:, None].expand(h, w)], 0)


def pano_uv(V, h, w):
    """vectors from the pano centre [...,3] (ego_t axes) -> (u, v) continuous pano coordinates (cell centre of column j = j + .5; u in [0, w)), range r"""
    x, y, z = V[..., 0], V[..., 1], V[..., 2]
    rho = torch.sqrt(x * x + y * y).clamp(min=1e-9)
    u = torch.remainder((math.pi - torch.atan2(y, x)) / (2 * math.pi) * w, w)
    v = h / 2 - cell_f(w) * z / rho
    return u, v, torch.sqrt(x * x + y * y + z * z)


def ray_features(h, w, device="cpu"):
    """conditioning channels of the pano generator [5,h,w]: ray direction (3) + sin / cos of the yaw (2) (replace the 6 Plucker channels of the pinhole painter: one common origin, so no moment)"""
    d = pano_dirs(h, w, device)
    th = torch.atan2(d[1], d[0])
    return torch.cat([d, th.sin()[None], th.cos()[None]], 0)


class PanoTarget:
    """the panorama as a 'target camera' for geom.splat_canvas / reproject_canvas / depth_canvas. o [B,3] centre in ego_t. Attributes K, T (dummy pinhole K, camera-to-ego T with R = I, t = o: only its translation is used), wrap."""
    wrap = True

    def __init__(self, h, w, o):
        self.h, self.w, self.o = h, w, o.float()
        B = o.shape[0]
        self.K = torch.eye(3, device=o.device).expand(B, 3, 3).contiguous()
        self.T = torch.eye(4, device=o.device).expand(B, 4, 4).clone()
        self.T[:, :3, 3] = self.o

    def rays(self):
        d = pano_dirs(self.h, self.w, self.o.device).reshape(1, 3, -1).expand(self.o.shape[0], -1, -1)
        return d, self.o[:, :, None]

    def project(self, Pe):
        """Pe [B,N,3,n] ego_t points -> ut, vt [B,N,n] (cells), range [B,N,n], ks = cells per metre of an object at that range (f / r) [B,N,n]"""
        V = (Pe - self.o[:, None, :, None]).permute(0, 1, 3, 2)
        u, v, r = pano_uv(V, self.h, self.w)
        return u, v, r, cell_f(self.w) / r.clamp(min=1e-6)


# ----------------------------------------------------------------------------- views out of a pano
def sample_pano(pano, K, R, H, W, pad=2):
    """pano [B,C,h,w] (latent or image), pinhole view K [B,3,3] (px of the H x W view), R [B,3,3] camera -> ego_t (rotation about the pano centre). -> view [B,C,H,W], inside [B,1,H,W] (rows inside the pano's vertical range)."""
    B, C, h, w = pano.shape
    dev = pano.device
    v_, u_ = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32) + 0.5, torch.arange(W, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
    pix = torch.stack([u_, v_, torch.ones_like(u_)], 0).reshape(1, 3, -1).expand(B, -1, -1)
    d = R.float() @ torch.linalg.solve(K.float(), pix)
    u, v, _ = pano_uv(d.permute(0, 2, 1), h, w)
    pp = F.pad(pano, (pad, pad, 0, 0), mode="circular")
    grid = torch.stack([2 * (u + pad) / (w + 2 * pad) - 1, 2 * v / h - 1], -1).reshape(B, H, W, 2)
    out = F.grid_sample(pp, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out, ((v >= 0) & (v <= h)).reshape(B, 1, H, W).float()


def roll_cells(x, k):
    """rotate a pano-shaped tensor [..., h, w] by k cells to the right (the seam moves; yaw decreases by 2 pi k / w)"""
    return torch.roll(x, int(k), dims=-1)


# ----------------------------------------------------------------------------- stitching the 6 cameras into a pano image
def warp_cams(imgs, Ks, Ts, o, ph, pw, bottom=None):
    """imgs: list of 6 float tensors [3,H,W] (0..1; cameras may differ in size), Ks [6,3,3] px, Ts [6,4,4] camera -> ego_t, o [3] pano centre (rotation-only: the camera translations are ignored), pano pixel size ph x pw.
    bottom [6] fraction of the bottom image rows treated as invalid. -> samples [6,3,ph,pw], score [6,ph,pw] (1 - normalised Chebyshev distance to the image centre; -1 where the camera does not see the pixel)"""
    d = pano_dirs(ph, pw).reshape(3, -1)
    S, SC = [], []
    for c, im in enumerate(imgs):
        _, H, W = im.shape
        R = torch.as_tensor(Ts[c][:3, :3], dtype=torch.float32)
        K = torch.as_tensor(Ks[c], dtype=torch.float32)
        pc = R.T @ d
        z = pc[2]
        zs = z.clamp(min=1e-6)
        u = K[0, 0] * pc[0] / zs + K[0, 2]
        v = K[1, 1] * pc[1] / zs + K[1, 2]
        inside = (z > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if bottom is not None and bottom[c] > 0:
            inside = inside & (v < H * (1 - bottom[c]))
        m = torch.maximum((u - W / 2).abs() / (W / 2), (v - H / 2).abs() / (H / 2))
        grid = torch.stack([2 * u / W - 1, 2 * v / H - 1], -1).reshape(1, ph, pw, 2).clamp(-2, 2)
        S.append(F.grid_sample(im[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0])
        SC.append(torch.where(inside, 1 - m, torch.full_like(m, -1.0)).reshape(ph, pw))
    return torch.stack(S), torch.stack(SC)


def estimate_gains(S, SC, lim=(0.7, 1.4), min_px=400, margin=0.1, stride=2):
    """S [n,3,ph,pw] samples, SC [n,ph,pw] scores (camera 0 = front is the reference, gain 1). -> gains [n,3] (linear-light factors), info dict.
    Overlap pixel of cameras (a, b): both scores > margin (= away from the image borders where vignetting / edge blur dominate) and both channels in (.04, .96). Per pair and channel: median of log(lin_b / lin_a);
    least squares for log g (x_a - x_b = median), pairs weighted by sqrt(count), x_0 = 0 hard. Cameras not connected to camera 0 through pairs with >= min_px pixels keep gain 1 ('fallback')."""
    n = S.shape[0]
    lin = S[:, :, ::stride, ::stride].clamp(1e-4, 1).pow(GAMMA)
    sc = SC[:, ::stride, ::stride]
    ok = (S[:, :, ::stride, ::stride] > 0.04).all(1) & (S[:, :, ::stride, ::stride] < 0.96).all(1)
    pairs, rows, rhs, wts = {}, [], [], []
    for a in range(n):
        for b in range(a + 1, n):
            m = (sc[a] > margin) & (sc[b] > margin) & ok[a] & ok[b]
            cnt = int(m.sum()) * stride * stride
            if cnt >= min_px:
                pairs[(a, b)] = cnt
                rows.append((a, b)); rhs.append(torch.log(lin[b][:, m]) - torch.log(lin[a][:, m])); wts.append(math.sqrt(cnt))
    rhs = [r.median(dim=1).values for r in rhs]
    seen, stack = {0}, [0]
    while stack:                                                                       # connectivity to the front camera
        x = stack.pop()
        for (a, b) in pairs:
            for p, q in ((a, b), (b, a)):
                if p == x and q not in seen:
                    seen.add(q); stack.append(q)
    gains = torch.ones(n, 3)
    conn = sorted(seen)
    if len(conn) > 1:
        idx = {c: i for i, c in enumerate(conn)}
        A = torch.zeros(len(rows) + 1, len(conn), dtype=torch.float64)
        y = torch.zeros(len(rows) + 1, 3, dtype=torch.float64)
        wv = torch.zeros(len(rows) + 1, dtype=torch.float64)
        for k, ((a, b), r, wt) in enumerate(zip(rows, rhs, wts)):
            if a in idx and b in idx:
                A[k, idx[a]], A[k, idx[b]] = 1.0, -1.0                                    # x_a - x_b = log I_b - log I_a
                y[k] = r.double(); wv[k] = wt
        A[-1, 0], wv[-1] = 1.0, 1e4
        sol = torch.linalg.lstsq(A * wv[:, None], y * wv[:, None]).solution
        for c in conn:
            gains[c] = sol[idx[c]].exp().float().clamp(lim[0], lim[1])
    fallback = [c for c in range(1, n) if c not in seen]
    info = dict(pairs={f"{a}-{b}": v for (a, b), v in pairs.items()}, fallback=fallback, gains=[[round(float(x), 4) for x in g] for g in gains])
    return gains, info


def feather_delta(Ks, feather_deg):
    """score-difference half width of the blend zone: |score_a - score_b| < delta  <=>  zone of feather_deg degrees (score changes by 2 f_c * (pi / 180) / (W / 2) per degree)"""
    f = float(np.mean([Ks[c][0][0] for c in range(len(Ks))]))
    return feather_deg * math.pi / 180 * f / 256.0


def join_band(SC, margin_px):
    """pixels that more than one camera sees (the whole overlap zone), widened by margin_px columns on each side (circular in the panorama width) -> bool [ph,pw]"""
    multi = ((SC >= 0).sum(0) >= 2).float()
    if margin_px > 0:
        k = 2 * int(margin_px) + 1
        x = torch.cat([multi[:, -int(margin_px):], multi, multi[:, :int(margin_px)]], 1)[None]
        multi = F.max_pool2d(x, (1, k), stride=1)[0][:, :]
    return multi > 0


def blend(S, SC, gains, delta, mode="blend", margin_px=0):
    """-> image [3,ph,pw] 0..1 and valid mask [ph,pw] (bool). Gains in linear light.
    mode 'blend' = feathered cross-fade of the cameras that see the pixel (old behaviour); 'hard' = every pixel from exactly ONE camera (the best score), no feather;
    'mask' = hard + every pixel that more than one camera sees (the whole overlap zone) plus margin_px columns each side is INVALID (no ghost content is ever a target)."""
    g = gains.view(-1, 3, 1, 1)
    corr = (S.clamp(0, 1).pow(GAMMA) * g).clamp(0, 1).pow(1 / GAMMA)
    best = SC.max(0).values
    if mode == "blend":
        wgt = torch.where(SC >= 0, ((SC - best[None] + delta) / delta).clamp(0, 1), torch.zeros_like(SC))
    else:
        one = torch.zeros_like(SC)
        one.scatter_(0, SC.argmax(0, keepdim=True), 1.0)
        wgt = one * (SC >= 0).float()
    tot = wgt.sum(0)
    img = (corr * wgt[:, None]).sum(0) / tot.clamp(min=1e-6)
    valid = tot > 0
    if mode == "mask":
        valid = valid & ~join_band(SC, margin_px)
    return img, valid


def stitch_rgb(imgs, Ks, Ts, o, ph, pw, gains=None, feather_deg=4.0, bottom=None, lim=(0.7, 1.4), min_px=400, join="blend", join_margin_deg=0.5):
    """full pipeline. gains None = estimate them (precompute); given = reuse (training-time re-stitch, no estimation). -> img uint8-range float [3,ph,pw] 0..1, valid [ph,pw] bool, gains [6,3], info"""
    S, SC = warp_cams(imgs, Ks, Ts, o, ph, pw, bottom)
    info = {}
    if gains is None:
        gains, info = estimate_gains(S, SC, lim, min_px)
        if info["fallback"]:
            print(f"[pano] cameras {info['fallback']} have no usable overlap path to the front camera: gain 1 (fallback)", flush=True)
    img, valid = blend(S, SC, torch.as_tensor(gains, dtype=torch.float32), feather_delta(Ks, feather_deg), join, int(round(join_margin_deg / 360.0 * pw)))
    return img, valid, gains, info


def latent_mask(valid_px, frac=0.75):
    """pixel validity [ph,pw] bool -> latent cell mask [h,w] float: a cell is valid when >= frac of its 8 x 8 pixels are valid"""
    return (F.avg_pool2d(valid_px.float()[None, None], 8)[0, 0] >= frac).float()
