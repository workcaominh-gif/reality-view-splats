"""Stage D v2: chase render of the per-drive fit + Difix-ref redraw with the best real photo of ANY camera, depth-warped temporal blend, path ribbon.

  cd work/hydra7c && python stageD_gen.py --stem work/stageD/data/<stem> --work work/stageD/work_<tag> --out work/stageD/gen_<tag> \
      [--ref any|front] [--temporal 1] [--first 15] [--max_frames 200]
Needs stageD_fit.py outputs (static.pt, movers.pt), work/difix/pipeline_difix.py (nv-tlabs/Difix3D src) and HF nvidia/difix_ref.

Per frame (dashsplat genfill recipe, pipeline/genfill/clip.py):
1. render the fit (static + GT-track movers) from the chase camera (12 m back, 6.5 m up, 22 deg down) with depth and alpha.
2. reference = the real photo (5 cameras, frames -14 s..+3 s) that best sees the rendered surface:
   score = mean over 1500 rendered points of in_view * cos^4(angle between chase ray and camera ray) * min(d1,d2)/max(d1,d2);
   hold rule: keep the reference unless its score < 0.12, or (>= 2 s since the last switch and the best is 1.25x better and not older).
3. temporal: warp the previous OUTPUT into this frame with the render depth (sky at infinity), keep pixels whose depth agrees
   (|dz| < 0.05 z + 0.15) and whose warped previous RENDER agrees with this render (blurred diff < 18); blend 0.5 into Difix input and
   0.5 into its output (holes 1.0 in / 0.8 out, sky output only 0.7).
4. Difix-ref, one step, t=199, "remove degradation"; then the blue path ribbon (#3D8BFF, 45%) from the ego's next 3 s of poses.
Writes OUT/final/rgb_%04d.png, OUT/splat/rgb_%04d.png (render + ribbon), OUT/real/rgb_%04d.png (real front camera), OUT/gen_report.json.
"""
import argparse
import importlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stageD_fit as S  # noqa: E402
from stageD_render import background, look_at, smooth  # noqa: E402

RIBBON_RGB = np.array([0x3D, 0x8B, 0xFF], np.float32)


def load_difix():
    sys.path.insert(0, "work/difix")
    import peft.import_utils as _PI; _PI.is_torchao_available = lambda: False; import peft.tuners.lora.torchao as _PT; _PT.is_torchao_available = lambda: False  # an old torchao (gt7) makes peft refuse to import
    import diffusers.loaders as _L
    from diffusers.loaders import PeftAdapterMixin

    class _VAEShim(_L.FromOriginalModelMixin, PeftAdapterMixin):
        pass
    if not hasattr(_L, "FromOriginalVAEMixin"):
        _L.FromOriginalVAEMixin = _VAEShim
    if not hasattr(_L, "FromOriginalControlnetMixin"):
        _L.FromOriginalControlnetMixin = _L.FromOriginalModelMixin
    if not hasattr(_L, "LoraLoaderMixin"):
        setattr(_L, "LoraLoaderMixin", _L.StableDiffusionLoraLoaderMixin)
    import diffusers.models.embeddings as _E
    if not hasattr(_E, "PositionNet"):
        _E.PositionNet = _E.GLIGENTextBoundingboxProjection
    sys.modules["diffusers.models.unet_2d_blocks"] = importlib.import_module("diffusers.models.unets.unet_2d_blocks")
    from pipeline_difix import DifixPipeline
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True)
    pipe.to("cuda", torch.float16)
    pipe.set_progress_bar_config(disable=True)
    return pipe


class RefPicker:
    """nearest-real-photo choice with dashsplat's hold rule"""

    def __init__(self, D, cams, back_f=140, fwd_f=30, step=3, n_pts=1500, floor=0.12, hold_f=20, gain=1.25):
        self.D, self.cams = D, cams
        self.back_f, self.fwd_f, self.step, self.n_pts = back_f, fwd_f, step, n_pts
        self.floor, self.hold_f, self.gain = floor, hold_f, gain
        self.cur, self.last_switch, self.switches = None, -10 ** 9, 0
        self.Vinv = np.linalg.inv(D.V.astype(np.float64))                # [5,N,4,4] cv camera -> world
        self.C = self.Vinv[..., :3, 3]                                   # camera centres

    def score(self, X, Cc, c, g):
        D = self.D
        V = D.V[c, g].astype(np.float64)
        P = X @ V[:3, :3].T + V[:3, 3]
        z = P[:, 2]
        K = D.Kmat[c]
        H, W = D.hw[c]
        u = K[0, 0] * P[:, 0] / np.maximum(z, 1e-3) + K[0, 2]
        v = K[1, 1] * P[:, 1] / np.maximum(z, 1e-3) + K[1, 2]
        inv = (z > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        r1 = X - Cc
        r2 = X - self.C[c, g]
        d1, d2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
        cos = np.clip((r1 * r2).sum(1) / np.maximum(d1 * d2, 1e-6), 0, 1)
        return float(np.mean(inv * cos ** 4 * np.minimum(d1, d2) / np.maximum(np.maximum(d1, d2), 1e-6)))

    def pick(self, fr, X, Cc):
        if len(X) > self.n_pts:
            X = X[np.random.default_rng(fr).choice(len(X), self.n_pts, replace=False)]
        g0 = max(0, (fr - self.back_f) // self.step * self.step)                 # fixed global grid of candidate frames
        cands = [(c, g) for c in self.cams for g in range(g0, min(self.D.N, fr + self.fwd_f + 1), self.step)]
        if self.cur is not None and self.cur not in cands:
            cands.append(self.cur)
        sc = {k: self.score(X, Cc, *k) for k in cands}
        best = max(sc, key=sc.get)
        if self.cur is None or sc[self.cur] < self.floor:
            sw = True
        else:
            sw = (fr - self.last_switch >= self.hold_f and sc[best] > self.gain * sc[self.cur] and best[1] >= self.cur[1])
        if sw and best != self.cur:
            self.cur, self.last_switch = best, fr
            self.switches += 1
        return self.cur, sc[self.cur]


def ghost_free(Gs, M, D, margin=0.3, above=0.25):
    """drop static Gaussians inside the swept boxes of moving tracks (the fit baked moving cars into the static scene as trails)"""
    mu = Gs["means"]
    bad = torch.zeros(len(mu), dtype=torch.bool, device=mu.device)
    for f in range(D.N):
        ks = np.nonzero(M.present[f])[0]
        if not len(ks):
            continue
        R, t = M.Rt[f][ks], M.tt[f][ks]                                     # box-local -> world
        dm = torch.as_tensor(M.dims[ks], dtype=torch.float32, device=mu.device)  # L W H
        for j in range(len(ks)):
            loc = (mu - t[j]) @ R[j]
            bad |= ((loc[:, 0].abs() < dm[j, 0] / 2 + margin) & (loc[:, 1].abs() < dm[j, 1] / 2 + margin)
                    & (loc[:, 2] > -dm[j, 2] / 2 + above) & (loc[:, 2] < dm[j, 2] / 2 + margin))
    nm = int(bad.sum())
    # the ego car's own body (low rows of the side cameras) is baked along the whole driven path as a dark trail 0.3-2.5 m above the road
    for f in range(D.N):
        T = torch.as_tensor(np.linalg.inv(D.Pw[f]), dtype=torch.float32, device=mu.device)
        loc = mu @ T[:3, :3].T + T[:3, 3]
        bad |= (loc[:, 0] > -1.8) & (loc[:, 0] < 4.8) & (loc[:, 1].abs() < 1.35) & (loc[:, 2] > 0.25) & (loc[:, 2] < 2.6)
    print(f"ghost-free: dropped {nm} static Gaussians in moving-track sweeps and {int(bad.sum()) - nm} in the ego sweep, of {len(mu)}", flush=True)
    return {k: v[~bad] for k, v in Gs.items()}


def ego_clear(G, Pw_f, cam_pos, near=6.0):
    """drop Gaussians in the ego car's own volume (and the space it hides) and within `near` m of the chase camera"""
    mu = G["means"]
    T = torch.as_tensor(np.linalg.inv(Pw_f), dtype=torch.float32, device=mu.device)
    loc = mu @ T[:3, :3].T + T[:3, 3]
    ego = (loc[:, 0] > -6.0) & (loc[:, 0] < 4.5) & (loc[:, 1].abs() < 1.4) & (loc[:, 2] > -0.3) & (loc[:, 2] < 2.3)
    cam = (mu - torch.as_tensor(cam_pos, dtype=torch.float32, device=mu.device)).norm(dim=1) < near
    keep = ~(ego | cam)
    return {k: v[keep] for k, v in G.items()}


def unproject(depth, Vinv, K, sky, Cc):
    """[H,W] depth (cv camera z) -> world points [H,W,3]; sky pixels pushed to 1 km along the ray"""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    d = np.where(sky, 1000.0, depth)
    Pc = np.stack([x * d, y * d, d], -1)
    return Pc @ Vinv[:3, :3].T + Vinv[:3, 3]


def warp_prev(Xw, Vp, K, prev_img, prev_depth, prev_render, cur_render, sky):
    """backward warp of the previous frame into the current one; returns warped output, warped render, validity [H,W]"""
    H, W = Xw.shape[:2]
    P = Xw.reshape(-1, 3) @ Vp[:3, :3].T + Vp[:3, 3]
    z = P[:, 2]
    u = (K[0, 0] * P[:, 0] / np.maximum(z, 1e-3) + K[0, 2] - 0.5).reshape(H, W).astype(np.float32)
    v = (K[1, 1] * P[:, 1] / np.maximum(z, 1e-3) + K[1, 2] - 0.5).reshape(H, W).astype(np.float32)
    z = z.reshape(H, W)
    inb = (z > 0.3) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    wo = cv2.remap(prev_img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wr = cv2.remap(prev_render, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    zd = cv2.remap(prev_depth, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    occ_ok = sky | (np.abs(z - zd) < 0.05 * z + 0.15)
    diff = cv2.GaussianBlur(np.abs(wr.astype(np.float32) - cur_render.astype(np.float32)).mean(-1), (0, 0), 3)
    valid = inb & occ_ok & (diff < 18)
    return wo, valid


def ribbon_mask(pos_s, yaw_s, fr, N, V, K, W, H, horizon_s=3.0, width=1.7, fps=10, start=1.5):
    """ego's next 3 s of smoothed poses -> ribbon polygon on the ground (vehicle-frame z=0.03)"""
    e = min(N - 1, fr + int(horizon_s * fps))
    if e - fr < 2:
        return np.zeros((H, W), np.uint8)
    c = pos_s[fr:e + 1].copy()
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1))]
    if d[-1] < 1.0:
        return np.zeros((H, W), np.uint8)
    s = np.linspace(min(start, d[-1] * 0.3), d[-1], 40)
    cx, cy, cz = np.interp(s, d, c[:, 0]), np.interp(s, d, c[:, 1]), np.interp(s, d, c[:, 2])
    yw = np.interp(s, d, yaw_s[fr:e + 1])
    nx, ny = -np.sin(yw) * width / 2, np.cos(yw) * width / 2
    layer = np.zeros((H, W), np.float32)
    for i in range(len(s) - 1):
        q = np.array([[cx[i] + nx[i], cy[i] + ny[i], cz[i] + 0.03], [cx[i + 1] + nx[i + 1], cy[i + 1] + ny[i + 1], cz[i + 1] + 0.03],
                      [cx[i + 1] - nx[i + 1], cy[i + 1] - ny[i + 1], cz[i + 1] + 0.03], [cx[i] - nx[i], cy[i] - ny[i], cz[i] + 0.03]])
        P = q @ V[:3, :3].T + V[:3, 3]
        if (P[:, 2] < 0.5).any():
            continue
        uv = np.stack([K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]], -1)
        val = 1.0 - 0.6 * i / len(s)                                       # fades toward the far end
        tmp = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(tmp, np.round(uv * 4).astype(np.int32), 255, cv2.LINE_AA, shift=2)
        layer = np.maximum(layer, tmp.astype(np.float32) / 255 * val)
    return layer


def put_ribbon(img, layer, a=0.45):
    al = cv2.GaussianBlur(layer, (0, 0), 1.2)[..., None] * a
    return (img.astype(np.float32) * (1 - al) + RIBBON_RGB * al).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True); ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=0); ap.add_argument("--max_frames", type=int, default=200)
    ap.add_argument("--back", type=float, default=12.0); ap.add_argument("--up", type=float, default=6.5); ap.add_argument("--pitch", type=float, default=22.0)
    ap.add_argument("--f_frac", type=float, default=0.5)
    ap.add_argument("--ref", default="any", choices=["any", "front"]); ap.add_argument("--ref_prev", type=int, default=0, help="1: Difix reference = previous output (temporal); the real photo only for the first frame"); ap.add_argument("--temporal", type=int, default=1)
    ap.add_argument("--dW", type=int, default=1024); ap.add_argument("--dH", type=int, default=576)
    ap.add_argument("--ground", type=int, default=1, help="1: photographic road layer from the real photos (stageD_ground.py)")
    ap.add_argument("--paste_d", type=float, default=25.0, help="observed road is pasted back exactly up to this distance (m)")
    ap.add_argument("--sky", type=int, default=1, help="1: real-photo sky panorama behind the scene, pasted back after Difix")
    ap.add_argument("--sky_paste", type=float, default=0.9)
    ap.add_argument("--w_in", type=float, default=0.5, help="weight of the warped previous output in the Difix input (consistent pixels)")
    ap.add_argument("--w_out", type=float, default=0.5, help="weight of the warped previous output in the final frame (consistent pixels)")
    ap.add_argument("--proxy_px", type=float, default=800, help="movers seen less than this (mean box px per frame at 224x384, 5 cams) drawn as proxies; 0 = off")
    ap.add_argument("--clean", type=int, default=1, help="1: drop static splats in moving-track sweeps, the ego volume and near the camera")
    ap.add_argument("--prompt", default="remove degradation"); ap.add_argument("--t", type=int, default=199)
    a = ap.parse_args()
    dev = "cuda"
    D = S.Drive(a.stem, dev, use_hr=True)
    sp = torch.load(os.path.join(a.work, "static.pt"), map_location=dev)
    Gs = {k: v.detach() for k, v in S.static_gauss(sp).items()}
    M = S.load_movers(os.path.join(a.work, "movers.pt"), D, dev)
    if a.clean:
        with torch.no_grad():
            Gs = ghost_free(Gs, M, D)
    good, Mp = None, None
    if a.proxy_px > 0 and len(M.tids):                                         # barely-seen movers -> clean car / person proxies
        from stageD_proxy import proxy_movers, track_visibility
        tv, tn = track_visibility(D, M)
        badm = (tv < a.proxy_px) & (tn >= 0.5)
        bad = np.nonzero(badm)[0]
        good = set(np.nonzero(~badm)[0].tolist())
        Mp = proxy_movers(D, M, bad, dev)
        print(f"proxies for {len(bad)} of {len(tv)} tracks (visibility < {a.proxy_px} px/frame, mostly within 20 m): " + ", ".join(f"{M.tids[k]}:{tv[k]:.0f}" for k in bad[:20]), flush=True)
    W, H = 1280, 720
    f = a.f_frac * W
    Kn = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float64)
    K = torch.tensor(Kn, dtype=torch.float32, device=dev)
    p = np.deg2rad(a.pitch)
    pos_l = np.array([-a.back, 0.0, a.up])
    V_l = look_at(pos_l, pos_l + 30 * np.array([np.cos(p), 0.0, -np.sin(p)]))
    frames = list(range(a.first, min(D.N, a.first + a.max_frames)))
    yaw_s = smooth(np.unwrap(np.arctan2(D.Pw[:, 1, 0], D.Pw[:, 0, 0])), 2.0)
    pos_s = smooth(D.Pw[:, :3, 3], 1.0)
    bg = background(W, H, f, a.pitch)
    for sub in ("final", "splat", "real"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    pipe = load_difix()
    skyp = None
    if a.sky:
        from stageD_sky import SkyPano
        skyp = SkyPano(D)
    ground = None
    if a.ground:
        from stageD_ground import GroundLayer
        ground = GroundLayer(D, pos_s, dev=dev, movers=M)
    picker = RefPicker(D, [0, 1, 2, 3, 4] if a.ref == "any" else [0])
    prev = None
    log, t0 = [], time.time()
    for i, fr in enumerate(frames):
        Ty = np.eye(4)
        Ty[:3, :3], Ty[:3, 3] = S.rz(yaw_s[fr]), pos_s[fr]
        Vn = V_l @ np.linalg.inv(Ty)
        Vinv = np.linalg.inv(Vn)
        with torch.no_grad():
            G = S.cat_gauss(Gs, M.gauss(fr) if good is None else M.gauss(fr, vis=good))
            if Mp is not None:
                G = S.cat_gauss(G, Mp.gauss(fr))
            if a.clean:
                G = ego_clear(G, D.Pw[fr], Vinv[:3, 3])
            rgb, al, dep, _ = S.render(G, torch.as_tensor(Vn, dtype=torch.float32, device=dev), K, W, H, "RGB+ED")
        alpha = al.clamp(0, 1).cpu().numpy()
        depth = dep.cpu().numpy().astype(np.float32)
        bgp = bg
        if skyp is not None:                                                        # real-photo sky panorama behind everything above the horizon
            sky_col, sky_el = skyp.lookup(Vinv, Kn, W, H)
            bgp = np.where((sky_el > -0.5)[..., None], sky_col, bg)
        render = (rgb.clamp(0, 1).cpu().numpy() * 255 * alpha[..., None] + bgp * (1 - alpha[..., None])).clip(0, 255).astype(np.uint8)
        # holes below the horizon get the depth of the ground plane at the ego's height, rays that miss the ground are sky
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
        dz = (Vinv[2, 0] * (uu - Kn[0, 2]) / Kn[0, 0] + Vinv[2, 1] * (vv - Kn[1, 2]) / Kn[1, 1] + Vinv[2, 2])
        tg = (pos_s[fr][2] - Vinv[2, 3]) / np.where(np.abs(dz) < 1e-6, -1e-6, dz)
        ground_ok = (tg > 0.5) & (tg < 150)
        empty = alpha < 0.5
        if ground is not None:                                                     # photographic road layer (stageD_ground.py)
            g_rgb, g_m, g_d = ground.layer(Vinv, Kn, W, H, fr, np.where(empty, np.inf, depth))
            g_w = g_m * np.clip((a.paste_d + 5 - g_d) / 10.0, 0, 1) * (g_d > 0)   # feather out between paste_d-5 and paste_d+5 m
            render = (render.astype(np.float32) * (1 - g_m[..., None]) + g_rgb * g_m[..., None]).clip(0, 255).astype(np.uint8)
            alpha = np.maximum(alpha, g_m)
            depth = np.where(g_m > 0.5, g_d, depth).astype(np.float32)
            empty = alpha < 0.5
        sky = empty & ~ground_ok
        hole = empty & ground_ok
        depth = np.where(hole, tg, depth).astype(np.float32)
        # reference photo
        surf = (alpha > 0.7) & (depth < 80)
        Xw = unproject(depth, Vinv, Kn, sky, Vinv[:3, 3])
        (rc, rg), rscore = picker.pick(fr, Xw[surf].reshape(-1, 3).astype(np.float64), Vinv[:3, 3])
        if a.ref_prev and prev is not None:
            ref = cv2.resize(prev["out"], (a.dW, a.dH), interpolation=cv2.INTER_AREA)
        else:
            ref = cv2.resize(D.image(rc, rg), (a.dW, a.dH), interpolation=cv2.INTER_CUBIC)
        # temporal blend in
        x_in = render.astype(np.float32)
        wo, valid = None, None
        if a.temporal and prev is not None:
            wo, valid = warp_prev(Xw, prev["V"], Kn, prev["out"], prev["depth"], prev["render"], render, sky)
            win = np.where(hole, 1.0, np.where(sky, 0.0, a.w_in)) * valid
            x_in = x_in * (1 - win[..., None]) + wo.astype(np.float32) * win[..., None]
        xi = cv2.resize(x_in.clip(0, 255).astype(np.uint8), (a.dW, a.dH), interpolation=cv2.INTER_AREA)
        o = pipe(a.prompt, image=Image.fromarray(xi), ref_image=Image.fromarray(ref), num_inference_steps=1, timesteps=[a.t], guidance_scale=0.0).images[0]
        o = cv2.resize(np.array(o), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        if ground is not None:                                                     # observed road paint goes back exactly
            o = o * (1 - g_w[..., None]) + g_rgb * g_w[..., None]
        if wo is not None:
            wout = np.where(hole, 0.8, np.where(sky, 0.7, a.w_out)) * valid
            o = o * (1 - wout[..., None]) + wo.astype(np.float32) * wout[..., None]
        if skyp is not None:                                                        # the sky goes back exactly (dashsplat env_sky)
            ws = (cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 2) * (1 - alpha) * a.sky_paste)[..., None]
            o = o * (1 - ws) + sky_col * ws
        out = o.clip(0, 255).astype(np.uint8)
        prev = dict(V=Vn, out=out, depth=np.where(sky, 1000.0, depth).astype(np.float32), render=render)
        rib = ribbon_mask(pos_s, yaw_s, fr, D.N, Vn, Kn, W, H)
        cv2.imwrite(os.path.join(a.out, "final", f"rgb_{i:04d}.png"), cv2.cvtColor(put_ribbon(out, rib), cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(a.out, "splat", f"rgb_{i:04d}.png"), cv2.cvtColor(put_ribbon(render, rib), cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(a.out, "real", f"rgb_{i:04d}.png"), cv2.cvtColor(D.image(0, fr), cv2.COLOR_RGB2BGR))
        log.append(dict(i=i, fr=fr, ref_cam=int(rc), ref_frame=int(rg), ref_score=round(rscore, 3),
                        valid=round(float(valid.mean()), 3) if valid is not None else None, cover=round(float(alpha.mean()), 3),
                        ground_pred=round(ground.pred_frac, 3) if ground is not None else None))
        if i % 20 == 0:
            print(f"[{time.time() - t0:6.0f}s] {i}/{len(frames)} ref cam{rc} f{rg} score {rscore:.2f} switches {picker.switches}", flush=True)
    rep = dict(frames=len(frames), first=a.first, sec=round(time.time() - t0, 1), ref=a.ref, temporal=a.temporal, ground=a.ground, clean=a.clean, proxy_px=a.proxy_px, sky=a.sky, ref_prev=a.ref_prev, w_in=a.w_in, w_out=a.w_out, t=a.t, ref_switches=picker.switches,
               ref_cams=np.bincount([r["ref_cam"] for r in log], minlength=5).tolist(), mean_cover=round(float(np.mean([r["cover"] for r in log])), 3))
    json.dump(dict(summary=rep, frames=log), open(os.path.join(a.out, "gen_report.json"), "w"))
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
