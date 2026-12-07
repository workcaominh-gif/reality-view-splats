"""Elevated pseudo-targets: coloured 3-D points from the 6 real cameras (monocular METRIC depth), rendered from Tesla-style chase poses (z-buffer point splat). Used by precompute.py --only elev.

WHY: every real training target is a car-height level camera, so the painter has never seen an elevated view (chase view = mush). Here a target for an elevated pose is built from the points of the
6 cameras of the keyframes within +-cfg.elev_win s of t (limits ghosts of moving objects; the FUTURE keyframes are allowed on purpose: this is only a training target, the conditioning stays front history).
Training uses it with a loss MASKED to the valid latent cells (a cell is valid when >= 75 % of its 8 x 8 pixels were rendered); everything the points never saw is left to the prior learned from real cameras.

CONVENTIONS: geom.py (camera OpenCV axes, ego x forward / y left / z up, origin on the ground; pose T = camera -> ego_t, ego_t = ego frame of the CAM_FRONT sample at t). Points are stored in global coordinates MINUS
the first ego translation of the scene (float32 safe). Source images are used at cfg.elev_res (default 180 x 320 = native / 5, K scaled by 0.2 with the same pixel-centre rule as geom.scale_K).
Depth = forward z (m) along the optical axis. UNVERIFIED: that Depth Anything V2 metric outputs z-depth in metres (not ray length); the sanity check in DepthAnythingMetric only tests the median range.
EGO BODY: (1) points inside an inflated ego box are dropped (box from cfg.car_*, UNVERIFIED Zoe numbers), (2) cfg.elev_mask_bottom drops the bottom fraction of rows per camera (default CAM_BACK 0.10: author saw the rear edge of the car in the
bottom 8-10 % of CAM_BACK in a contact sheet; the other five cameras showed none).
GROUND-SCALE CALIBRATION (cfg.elev_ground_scale, author's request): per image the depth is multiplied by one factor so that its road points land on the ground plane: s = median over candidate pixels of
h / (h - z_ego) with h = camera height above the ground from the extrinsics; candidates = rays pointing down, depth < 25 m, z_ego in [-1.0, 0.7]; >= 500 candidates else no rescale; factor clamped to [0.7, 1.4].
LiDAR is not used (the 6-camera subset has none)."""
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from . import chase as CH
from . import geom as G

DEPTH_MIN, DEPTH_MAX_USE = 1.0, 80.0         # points with a depth outside this range are dropped (sky / noise)
GS_BAND, GS_DIST, GS_MIN_PTS, GS_CLAMP = (-1.0, 0.7), 25.0, 500, (0.7, 1.4)
BOX_MARGIN = 0.3                             # m, inflation of the ego box used to drop body points
R_MAX = 3                                    # max footprint half-size in cells
VALID_FRAC = 0.75                            # latent cell valid when >= this fraction of its pixels is
GREY = 127
DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"   # UNVERIFIED id (flag --elev-depth-model)


def parse_res(s):
    h, w = s.split("x")
    return int(h), int(w)


def bottom_fracs(cfg):
    f = [float(x) for x in cfg.elev_mask_bottom.split(",")]
    if len(f) != 6:
        raise SystemExit("FATAL: --elev-mask-bottom needs 6 comma-separated fractions in geom.CAMS order")
    return f


# ----------------------------------------------------------------------------- depth providers  fn(imgs u8 [N,h,w,3], K [N,3,3] (reduced res), keys list[(kf,cam)]) -> [N,h,w] float32 metres
class DepthAnythingMetric:
    """Hugging Face transformers depth model; the id is a flag and the loader fails LOUDLY (SystemExit) when it cannot load or the output does not look metric."""

    def __init__(self, model_id, device):
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            self.proc = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
        except Exception as e:                                       # noqa: BLE001
            raise SystemExit(f"FATAL: cannot load depth model {model_id!r} ({type(e).__name__}: {e}). Check the id (UNVERIFIED default) / network / `pip install transformers`.")
        self.device, self.id, self.checked = device, model_id, False

    @torch.no_grad()
    def __call__(self, imgs, K, keys):
        from PIL import Image
        h, w = imgs.shape[1:3]
        inp = self.proc(images=[Image.fromarray(i) for i in imgs], return_tensors="pt")
        inp = {k: v.to(self.device) for k, v in inp.items()}
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else torch.autocast("cpu", enabled=False)
        with ctx:
            d = self.model(**inp).predicted_depth
        d = torch.nn.functional.interpolate(d.float()[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        if not np.isfinite(d).all():
            raise SystemExit(f"FATAL: {self.id} produced non-finite depth")
        if not self.checked:
            med = float(np.median(d))
            if not (1.0 < med < 120.0):
                raise SystemExit(f"FATAL: {self.id} median depth {med:.3f} is not a plausible metric outdoor depth (m): is this a relative-depth / disparity model?")
            self.checked = True
        return d.astype(np.float32)


def stub_ground_depth(imgs, K, keys):
    """STUB (tests / dry runs): flat road seen from a level camera 1.5 m high, everything above the horizon 200 m. NOT a real depth."""
    N, h, w = imgs.shape[:3]
    out = np.full((N, h, w), 200.0, np.float32)
    v = np.arange(h, dtype=np.float32)[:, None] + 0.5
    for n in range(N):
        dv = (v - K[n, 1, 2]) / K[n, 1, 1]
        out[n] = np.where(dv > 0.02, 1.5 / np.maximum(dv, 0.02), 200.0).repeat(w, 1)
    return out


def make_depth_fn(model_id, device):
    if model_id == "stub:ground":
        return stub_ground_depth
    return DepthAnythingMetric(model_id, device)


# ----------------------------------------------------------------------------- points
def ground_scale(depth, K, T_ego, cfg_gs=True):
    """depth [h,w], K [3,3] (this resolution), T_ego [4,4] camera -> ego_j (z up, ground z = 0). -> factor, n candidates (factor 1.0 when skipped)"""
    h, w = depth.shape
    v, u = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    R, o = T_ego[:3, :3], T_ego[:3, 3]
    hc = float(o[2])
    pz = (ray @ R.T)[..., 2] * depth + hc                       # ego z of every point
    cand = (depth > DEPTH_MIN) & (depth < GS_DIST) & (pz > GS_BAND[0]) & (pz < GS_BAND[1]) & ((ray @ R.T)[..., 2] < -0.02) & np.isfinite(depth)
    n = int(cand.sum())
    if not cfg_gs or n < GS_MIN_PTS or hc <= 0.2:
        return 1.0, n
    s = hc / np.maximum(hc - pz[cand], 1e-3)
    return float(np.clip(np.median(s), *GS_CLAMP)), n


def ego_box(cfg):
    L, W, Hh, r = cfg.car_len, cfg.car_wid, cfg.car_hgt, cfg.car_rear
    m = BOX_MARGIN
    return np.array([-r - m, L - r + m, -W / 2 - m, W / 2 + m, -0.3, Hh + m])


def build_points(depth, rgb, K, c2g, Ej, origin, fracs, cfg):
    """one keyframe: depth [6,h,w], rgb [6,h,w,3] u8, K [6,3,3] (reduced res), c2g [6,4,4] float64 camera -> global, Ej [4,4] ego pose of the front sample -> dict P [N,3] (global - origin), rgb u8 [N,3], size [N] (m per source pixel), stats"""
    h, w = depth.shape[1:3]
    Einv = np.linalg.inv(Ej)
    box = ego_box(cfg)
    Ps, Cs, Ss, facs = [], [], [], []
    v, u = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    for c in range(6):
        d = depth[c].astype(np.float64)
        T_ego = Einv @ c2g[c]
        f, nc = ground_scale(d, K[c], T_ego, cfg.elev_ground_scale)
        facs.append((f, nc))
        d = d * f
        keep = np.isfinite(d) & (d >= DEPTH_MIN) & (d <= DEPTH_MAX_USE)
        keep[int(round(h * (1 - fracs[c]))):] = False
        pc = np.stack([(u - K[c, 0, 2]) / K[c, 0, 0] * d, (v - K[c, 1, 2]) / K[c, 1, 1] * d, d], -1).reshape(-1, 3)
        pg = pc @ c2g[c][:3, :3].T + c2g[c][:3, 3]
        pe = pg @ Einv[:3, :3].T + Einv[:3, 3]
        inbox = (pe[:, 0] > box[0]) & (pe[:, 0] < box[1]) & (pe[:, 1] > box[2]) & (pe[:, 1] < box[3]) & (pe[:, 2] > box[4]) & (pe[:, 2] < box[5])
        k = keep.reshape(-1) & ~inbox
        Ps.append((pg[k] - origin).astype(np.float32))
        Cs.append(rgb[c].reshape(-1, 3)[k])
        Ss.append((d.reshape(-1)[k] / K[c, 0, 0]).astype(np.float32))
    return dict(P=np.concatenate(Ps), rgb=np.concatenate(Cs), size=np.concatenate(Ss)), facs


# ----------------------------------------------------------------------------- splat renderer
def render_points(P, rgb, size, T, K, H, W, fill_min=6, zmin=0.5):
    """P [N,3] float32 torch (ego_t frame), rgb [N,3] float (0..255), size [N] (m per source pixel), T [4,4] camera -> ego_t, K [3,3] image K at H x W (numpy / torch).
    One z-buffer. A point covers the square of side size * fx / z (>= 1 cell) centred on its projection: every cell whose centre lies inside it is a candidate (<= (2 R_MAX + 1)^2 cells), nearest wins (ties -> lowest id).
    Empty cells with >= fill_min of 8 neighbours filled get the FARTHEST neighbour (pinhole fill). -> rgb u8 [H,W,3] (grey where invalid), valid bool [H,W], z float [H,W] (0 where invalid)"""
    dev = P.device
    T = torch.as_tensor(np.asarray(T), dtype=torch.float32, device=dev)
    K = torch.as_tensor(np.asarray(K), dtype=torch.float32, device=dev)
    pc = (P - T[:3, 3]) @ T[:3, :3]
    z = pc[:, 2]
    zs = z.clamp(min=1e-6)
    u = K[0, 0] * pc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * pc[:, 1] / zs + K[1, 2]
    hw = (0.5 * size * K[0, 0] / zs).clamp(min=0.5)
    good = torch.isfinite(u) & torch.isfinite(v) & torch.isfinite(hw) & (z > zmin) & (u >= -R_MAX) & (u < W + R_MAX) & (v >= -R_MAX) & (v < H + R_MAX)
    idx = torch.nonzero(good).flatten()
    u, v, z, hw = u[idx], v[idx], z[idx], hw[idx]
    j0, i0 = torch.floor(u), torch.floor(v)
    pid = torch.arange(len(idx), device=dev)
    big = len(idx)
    lins, keys, pids = [], [], []
    for di in range(-R_MAX, R_MAX + 1):
        for dj in range(-R_MAX, R_MAX + 1):
            ci, cj = i0 + di, j0 + dj
            ok = (ci >= 0) & (ci < H) & (cj >= 0) & (cj < W) & ((cj + 0.5 - u).abs() <= hw) & ((ci + 0.5 - v).abs() <= hw)
            if di == 0 and dj == 0:
                ok = ok | ((ci >= 0) & (ci < H) & (cj >= 0) & (cj < W))
            sel = torch.nonzero(ok).flatten()
            if len(sel):
                lins.append(ci[sel].long() * W + cj[sel].long()); keys.append(z[sel]); pids.append(pid[sel])
    if not lins:
        return np.full((H, W, 3), GREY, np.uint8), np.zeros((H, W), bool), np.zeros((H, W), np.float32)
    lin, key, pd = torch.cat(lins), torch.cat(keys), torch.cat(pids)
    zb = torch.full((H * W,), float("inf"), device=dev)
    zb.scatter_reduce_(0, lin, key, "amin", include_self=True)
    win = key == zb[lin]
    pb = torch.full((H * W,), big, device=dev, dtype=torch.long)
    pb.scatter_reduce_(0, lin[win], pd[win], "amin", include_self=True)
    filled = pb < big
    src = idx[pb.clamp(max=max(big - 1, 0))]
    col = rgb[src].float() * filled[:, None]
    zz = z[pb.clamp(max=max(big - 1, 0))] * filled
    col, zz, filled = col.reshape(H, W, 3), zz.reshape(1, 1, H, W), filled.reshape(H, W)
    if fill_min > 0:
        F = torch.nn.functional
        feat = torch.cat([col.permute(2, 0, 1)[None], zz, filled[None, None].float()], 1)
        nb = F.unfold(feat, 3, padding=1).reshape(1, 5, 9, H * W)
        nv = nb[:, 4]
        nz = torch.where(nv > 0, nb[:, 3], torch.full_like(nb[:, 3], -1.0))
        k = nz.argmax(1)
        pick = torch.gather(nb, 2, k[:, None, None, :].expand(-1, 5, 1, -1))[:, :, 0]
        hole = (~filled.reshape(1, -1)) & (nv.sum(1) >= fill_min)
        col = torch.where(hole.reshape(1, 1, H, W), pick[:, :3].reshape(1, 3, H, W), col.permute(2, 0, 1)[None])[0].permute(1, 2, 0)
        zz = torch.where(hole.reshape(1, 1, H, W), pick[:, 3:4].reshape(1, 1, H, W), zz)
        filled = filled | hole.reshape(H, W)
    out = torch.where(filled[..., None], col, torch.full_like(col, GREY)).round().clamp(0, 255).to(torch.uint8)
    return out.cpu().numpy(), filled.cpu().numpy(), (zz[0, 0] * filled).cpu().numpy()


def latent_mask(valid, frac=VALID_FRAC):
    """valid bool [...,H,W] -> bool [...,H/8,W/8]: a latent cell is valid when >= frac of its 8 x 8 pixels are"""
    v = np.asarray(valid, np.float32)
    H, W = v.shape[-2:]
    m = v.reshape(*v.shape[:-2], H // 8, 8, W // 8, 8).mean((-3, -1))
    return m >= frac - 1e-6


# ----------------------------------------------------------------------------- poses
def sample_poses(cfg, name, kf, K_front, Tlevel_list):
    """K elevated chase poses (seeded by scene name + keyframe: reproducible) + ONE level pose = a real camera (cam = kf % 6). -> list of dict(T [4,4], K [3,3], cam int (-1 = elevated))"""
    rng = np.random.default_rng([cfg.elev_seed, zlib.crc32(name.encode()), kf])
    out = []
    px = CH.pivot_x(cfg)
    for _ in range(cfg.elev_poses):
        yaw, hgt, dist, look = rng.uniform(0, 360), rng.uniform(2.4, 4.5), rng.uniform(5.0, 9.0), rng.uniform(8.0, 16.0)
        out.append(dict(T=CH.chase_pose(yaw, dist, hgt, look, px), K=CH.chase_K(K_front, cfg.chase_fov), cam=-1))
    c = kf % 6
    Tl, Kl = Tlevel_list(c)
    out.append(dict(T=Tl, K=Kl, cam=c))
    return out


# ----------------------------------------------------------------------------- one scene
def elev_scene(s, cfg, depth_fn, load_small, load_full, encode, device, log=print):
    """s = data.load_scenes entry. load_small(kf, cam) -> u8 [h,w,3] at cfg.elev_res; load_full(kf, cam) -> u8 [H,W,3] painter resolution; encode(u8 [B,H,W,3]) -> np [B,4,h,w] RAW latents.
    -> dict of arrays (see README) + stats dict"""
    H, W = cfg.hw
    h, w = parse_res(cfg.elev_res)
    n, P_ = s["n"], cfg.elev_poses + 1
    fr = bottom_fracs(cfg)
    sc = 0.2 if (h, w) == (180, 320) else h / G.SRC_H
    Ks = np.array(s["Kn"], np.float64).copy()
    Ks[:, :2] *= sc                                                      # native -> reduced (no crop: same aspect), pixel-centre rule of geom.scale_K
    origin = s["ego"][0][:3, 3].copy()
    out = dict(lat=np.zeros((n, P_, 4, H // 8, W // 8), np.float16), mask=np.zeros((n, P_, H // 8, W // 8), np.uint8), T=np.tile(np.eye(4, dtype=np.float32), (n, P_, 1, 1)),
               K=np.tile(np.eye(3, dtype=np.float32), (n, P_, 1, 1)), cam=np.full((n, P_), -2, np.int8))
    pts, facs_all, psnrs, valid_fracs, lvl_valid = {}, [], [], [], []
    t0 = time.time()

    def points_of(j):
        if j not in pts:
            imgs = np.stack([load_small(j, c) for c in range(6)])
            dep = depth_fn(imgs, Ks.astype(np.float32), [(j, c) for c in range(6)])
            p, facs = build_points(dep, imgs, Ks, s["c2g"][j], s["ego"][j], origin, fr, cfg)
            pts[j] = {k: torch.from_numpy(v).to(device) for k, v in p.items()}
            facs_all.extend(facs)
        return pts[j]

    for kf in range(cfg.min_kf, n):
        win = [j for j in range(n) if abs(s["ts"][j] - s["ts"][kf]) <= cfg.elev_win + 1e-6]
        for j in list(pts):
            if j < win[0]:
                del pts[j]
        pp = [points_of(j) for j in win]
        Pg = torch.cat([p["P"] for p in pp])
        col = torch.cat([p["rgb"] for p in pp])
        sz = torch.cat([p["size"] for p in pp])
        Et = s["ego"][kf].copy()
        Et[:3, 3] -= origin
        Einv = np.linalg.inv(Et)
        Pe = Pg @ torch.from_numpy(Einv[:3, :3].T).float().to(device) + torch.from_numpy(Einv[:3, 3]).float().to(device)
        Ef = np.linalg.inv(s["ego"][kf])
        poses = sample_poses(cfg, s["name"], kf, s["K"][0].astype(np.float64), lambda c: ((Ef @ s["c2g"][kf, c]), s["K"][c].astype(np.float64)))
        rgbs, valids = [], []
        for pi, ps in enumerate(poses):
            im, va, _z = render_points(Pe, col, sz, ps["T"], ps["K"], H, W)
            rgbs.append(im); valids.append(va)
            out["T"][kf, pi], out["K"][kf, pi], out["cam"][kf, pi] = ps["T"], ps["K"], ps["cam"]
            if ps["cam"] >= 0:                                           # level pose: compare with the REAL image of that camera
                real = load_full(kf, ps["cam"]).astype(np.float64) / 255.0
                m = va
                if m.any():
                    mse = float((((im.astype(np.float64) / 255.0) - real) ** 2)[m].mean())
                    psnrs.append(10 * np.log10(1.0 / max(mse, 1e-10)))
                lvl_valid.append(float(m.mean()))
        lat = encode(np.stack(rgbs))
        out["lat"][kf] = lat.astype(np.float16)
        out["mask"][kf] = latent_mask(np.stack(valids)).astype(np.uint8)
        valid_fracs.extend([float(out["mask"][kf, pi].mean()) for pi in range(P_) if out["cam"][kf, pi] < 0])
    fa = np.array([f for f, _ in facs_all]) if facs_all else np.ones(1)
    per_cam = {G.CAMS[c]: dict(median=float(np.median(fa[c::6])), p10=float(np.percentile(fa[c::6], 10)), p90=float(np.percentile(fa[c::6], 90)), n_skipped=int(np.sum(fa[c::6] == 1.0)))
               for c in range(6)} if len(fa) >= 6 else {}
    stats = dict(scene=s["name"], keyframes=n - cfg.min_kf, seconds=round(time.time() - t0, 1), level_psnr_valid_px=float(np.mean(psnrs)) if psnrs else None, level_valid_pixel_frac=float(np.mean(lvl_valid)) if lvl_valid else None,
                 elevated_valid_latent_frac=float(np.mean(valid_fracs)) if valid_fracs else None, depth_scale_factor_per_cam=per_cam)
    return out, stats


def meta_sig(cfg):
    return json.dumps(dict(model=cfg.elev_depth_model, poses=cfg.elev_poses, win=cfg.elev_win, res=cfg.elev_res, mask_bottom=cfg.elev_mask_bottom, seed=cfg.elev_seed, gs=cfg.elev_ground_scale, hw=cfg.res, min_kf=cfg.min_kf,
                        chase_fov=cfg.chase_fov, car=[cfg.car_len, cfg.car_wid, cfg.car_hgt, cfg.car_rear]), sort_keys=True)


FILES = ("elev_lat.npy", "elev_mask.npy", "elev_T.npy", "elev_K.npy", "elev_cam.npy")


def elev_pass(cfg, sp, device, depth_fn=None, vae=None):
    """`--only elev`: per scene elev_*.npy + elev_done (= the config signature; a scene with the same signature is skipped) in the EXISTING cache; elev_meta.json, elev_log.jsonl (one line per scene). Resumable, atomic writes.
    depth_fn / vae can be injected (tests)."""
    import cv2
    from . import data as D
    from . import model as M
    H, W = cfg.hw
    h, w = parse_res(cfg.elev_res)
    cache = Path(cfg.cache)
    sig = meta_sig(cfg)
    depth_fn = depth_fn or make_depth_fn(cfg.elev_depth_model, device)
    if vae is None:
        try:
            vae = M.Vae(cfg.taesd_id, None, stub=False).to(device)          # RAW latents (identity statistics), like precompute.py
        except Exception as e:                                           # noqa: BLE001
            if not cfg.smoke:
                raise
            print(f"[smoke] TAESD unavailable ({type(e).__name__}); conv stand-in", flush=True)
            vae = M.Vae(cfg.taesd_id, None, stub=True).to(device)
    (cache / "elev_meta.json").write_text(json.dumps(dict(sig=json.loads(sig), note="elev_lat [n,P,4,h,w] fp16 RAW TAESD latents of the rendered pseudo-targets (P = poses + 1; last = level pose = a real camera, elev_cam >= 0; elevated: -1; keyframes < min_kf: -2 = not computed); "
                                                                                   "elev_mask [n,P,h,w] uint8 (latent cell valid); elev_T [n,P,4,4] camera -> ego_t; elev_K [n,P,3,3] image K at the painter resolution"), indent=1))

    @torch.no_grad()
    def encode(u8):
        x = torch.from_numpy(u8).to(device).permute(0, 3, 1, 2).float() / 255.0
        return vae.encode(x).cpu().numpy()

    logf = open(cache / "elev_log.jsonl", "a")
    allst = []
    for split in ("train", "val"):
        scenes = D.load_scenes(cfg.nusc_root, cfg.nusc_version, sp[split], H, W)
        print(f"[precompute elev] {split}: {len(scenes)} scenes", flush=True)
        for s in scenes:
            d = cache / s["name"]
            if not (d / "done").exists():
                raise SystemExit(f"FATAL: {d} has no latent / token cache (no `done`): run precompute without --only elev first")
            mark = d / "elev_done"
            if mark.exists() and mark.read_text() == sig and all((d / f).exists() for f in FILES):
                continue

            def load_small(kf, cam, s=s):
                im = D.load_img(Path(cfg.nusc_root) / s["files"][kf][cam], H, W, native=True)
                return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)

            def load_full(kf, cam, s=s):
                return D.load_img(Path(cfg.nusc_root) / s["files"][kf][cam], H, W)

            arr, st = elev_scene(s, cfg, depth_fn, load_small, load_full, encode, device)
            if not np.isfinite(arr["lat"].astype(np.float32)).all():
                raise SystemExit(f"FATAL: non-finite elevated latent in scene {s['name']}")
            for k, f in zip(("lat", "mask", "T", "K", "cam"), FILES):
                np.save(d / (f + ".tmp.npy"), arr[k])
                (d / (f + ".tmp.npy")).replace(d / f)
            mark.write_text(sig)
            logf.write(json.dumps(dict(st, split=split)) + "\n"); logf.flush()
            allst.append(st)
            print(f"[precompute elev] {s['name']} {st['keyframes']} keyframes in {st['seconds']}s, level-pose PSNR {st['level_psnr_valid_px']} dB on {st['level_valid_pixel_frac']} valid px, elevated valid latent cells {st['elevated_valid_latent_frac']}", flush=True)
    if allst:
        ps = [x["level_psnr_valid_px"] for x in allst if x["level_psnr_valid_px"] is not None]
        print(f"[precompute elev] done: {len(allst)} scenes, level-pose PSNR mean {np.mean(ps) if ps else float('nan'):.2f} dB, "
              f"elevated valid latent cells mean {np.mean([x['elevated_valid_latent_frac'] for x in allst if x['elevated_valid_latent_frac'] is not None]):.3f}", flush=True)
