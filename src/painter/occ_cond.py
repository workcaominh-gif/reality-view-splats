"""3-D semantic occupancy as a LAYOUT condition of the painter (`--occ-cond gt|pred|none`).

GRID (SurroundOcc labels as used by worldmodel_v0; see docs/painter_occ_condition_2026-12-02.md):
  X x Y x Z = 200 x 200 x 16 voxels of 0.5 m, range x, y in [-50, 50], z in [-5, 3] m, in the nuScenes LIDAR_TOP frame at the lidar timestamp of the keyframe (lidar x right, y forward, z up).
  Voxel (i, j, k) has its centre at PC_MIN + (i, j, k + 0.5) * VOX. Classes: 0 noise (ignored = free), 1 barrier, 2 bicycle, 3 bus, 4 car, 5 construction vehicle, 6 motorcycle, 7 pedestrian, 8 traffic cone,
  9 trailer, 10 truck, 11 drivable surface, 12 other flat, 13 sidewalk, 14 terrain, 15 manmade, 16 vegetation, 17 empty. HERE additionally 255 = NOT OBSERVED (unknown), never produced by the labels.
  T_g2e [4,4] maps grid-frame metres to the painter's ego_t frame (ego frame of the CAM_FRONT sample_data at t): T_g2e = inv(E_cam_front(t)) @ E_lidar(t) @ C_lidar  (E = ego -> global, C = LIDAR_TOP calibrated_sensor).

RENDER (render_rays): ray marching with a fixed step (default 0.1 m = 1/5 voxel, so no voxel crossed by a chord > 0.1 m is skipped); the first sample that lies in an OCCUPIED voxel (class 1..16) gives (class, distance).
  A ray whose samples reach an UNOBSERVED voxel (255) or leave the grid before any hit is INVALID (nothing is known beyond that point); a ray that stays in observed free space up to `max_range` is a valid 'sky / none' ray.
OUTPUT CHANNELS (OCC_CH = 6) at the resolution of the target latent grid (one ray through every cell centre):
  0-3  PALETTE[class]: fixed 4-D class embedding (axes: ground-ness, man-made structure, vegetation, mobile / vulnerability; table below; all zeros = no hit / free)
  4    log(1 + r) / log(1 + max_range) of the first hit (1.0 for no hit / invalid)
  5    valid flag (1 = the ray ended in a hit or in known free space; 0 = it ran into the unknown / left the grid)
Precompute (`precompute --only occ`) writes per scene: occ_gt.npy (full GT, [n,200,200,16] u8) and occ_acc.npy (GT restricted to what a FRONT-camera wedge would have seen over the last occ_hist_s seconds, accumulated in the
world frame: the thing the `pred` source can provide on the phone). `--occ-vis full|front-accum` picks which one training uses; `pred` reads occ_pred.npy built from the world model's per-frame predictions by the same `accumulate`."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

PC_MIN = (-50.0, -50.0, -5.0)
VOX = 0.5
GRID = (200, 200, 16)
EMPTY, NOISE, UNK = 17, 0, 255
OCC_CH = 6
CLASS_NAMES = ["noise", "barrier", "bicycle", "bus", "car", "constr. veh.", "motorcycle", "pedestrian", "traffic cone", "trailer", "truck", "drivable surf.", "other flat", "sidewalk", "terrain", "manmade", "vegetation", "empty"]

# fixed class embedding [18 + the 'none' row], axes (ground, structure, vegetation, mobile). Distinct rows, row 0 / 17 / none = zeros
_PAL = {1: (0, .6, 0, .2), 2: (0, 0, 0, -.6), 3: (0, 0, 0, .9), 4: (0, 0, 0, .4), 5: (0, .3, 0, .8), 6: (0, 0, 0, -.4), 7: (0, 0, 0, -1.), 8: (0, .2, 0, -.2), 9: (0, 0, 0, .7), 10: (0, 0, 0, .6),
        11: (1., 0, 0, 0), 12: (.7, 0, 0, 0), 13: (.4, 0, 0, 0), 14: (.15, 0, .5, 0), 15: (0, 1., 0, 0), 16: (0, 0, 1., 0)}
PALETTE = torch.zeros(256, 4)
for _k, _v in _PAL.items():
    PALETTE[_k] = torch.tensor(_v, dtype=torch.float32)


def grid_centres(device="cpu"):
    """[X,Y,Z,3] voxel centres in the grid frame (m)"""
    ax = [(torch.arange(n, device=device, dtype=torch.float32) + 0.5) * VOX + PC_MIN[i] for i, n in enumerate(GRID)]
    return torch.stack(torch.meshgrid(*ax, indexing="ij"), -1)


def _inv_rt(T):
    """inverse of rigid transforms [...,4,4]"""
    R, t = T[..., :3, :3], T[..., :3, 3]
    Ri = R.transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = Ri
    out[..., :3, 3] = -(Ri @ t[..., None])[..., 0]
    out[..., 3, 3] = 1
    return out


def _lookup(grid, p):
    """grid [B,X,Y,Z] u8, p [B,...,3] grid-frame metres -> class [B,...] (UNK outside the grid)"""
    B = grid.shape[0]
    idx = torch.floor((p - torch.tensor(PC_MIN, device=p.device)) / VOX).long()
    inside = ((idx >= 0) & (idx < torch.tensor(GRID, device=p.device))).all(-1)
    idc = torch.minimum(idx.clamp(min=0), torch.tensor(GRID, device=p.device) - 1)
    flat = (idc[..., 0] * GRID[1] + idc[..., 1]) * GRID[2] + idc[..., 2]
    g = grid.reshape(B, -1)
    q = torch.gather(g, 1, flat.reshape(B, -1)).reshape(flat.shape)
    return torch.where(inside, q, torch.full_like(q, UNK))


@torch.no_grad()
def render_rays(grid, T_g2e, o, d, max_range=60.0, step=0.1, t0=0.3, block=96):
    """grid [B,X,Y,Z] u8, T_g2e [B,4,4], o [B,3] ray origin in ego_t, d [B,3,N] unit directions in ego_t axes. -> cls [B,N] long (0 = none), dist [B,N] m, valid [B,N] bool"""
    B, _, N = d.shape
    dev = d.device
    Ti = _inv_rt(T_g2e.float())
    Ri, ti = Ti[:, :3, :3], Ti[:, :3, 3]
    og = (Ri @ o.float()[:, :, None])[:, :, 0] + ti                                  # [B,3] origin in the grid frame
    dg = (Ri @ d.float()).permute(0, 2, 1)                                            # [B,N,3]
    cls = torch.zeros(B, N, dtype=torch.long, device=dev)
    dist = torch.full((B, N), float(max_range), device=dev)
    valid = torch.ones(B, N, dtype=torch.bool, device=dev)
    todo = torch.ones(B, N, dtype=torch.bool, device=dev)
    ts = torch.arange(t0, max_range, step, device=dev, dtype=torch.float32)
    big = block + 1
    for s in range(0, len(ts), block):
        if not bool(todo.any()):
            break
        tb = ts[s:s + block]
        p = og[:, None, None, :] + dg[:, :, None, :] * tb[None, None, :, None]       # [B,N,S,3]
        q = _lookup(grid.to(dev), p)                                                  # [B,N,S]
        occ = (q >= 1) & (q <= 16)
        ev = occ | (q == UNK)
        first = torch.where(ev, torch.arange(len(tb), device=dev).view(1, 1, -1), torch.full_like(q, big, dtype=torch.long)).min(-1).values    # [B,N]
        hit = (first < big) & todo
        fi = first.clamp(max=len(tb) - 1)
        qh = torch.gather(q, 2, fi[..., None])[..., 0].long()
        is_occ = hit & (qh >= 1) & (qh <= 16)
        is_unk = hit & (qh == UNK)
        cls = torch.where(is_occ, qh, cls)
        dist = torch.where(is_occ, tb[fi], dist)
        valid = torch.where(is_unk, torch.zeros_like(valid), valid)
        todo = todo & ~hit
    return cls, dist, valid


def encode(cls, dist, valid, max_range):
    """-> [B,6,N]"""
    emb = PALETTE.to(cls.device)[cls].permute(0, 2, 1)
    dn = torch.log1p(dist) / math.log1p(max_range)
    dn = torch.where(valid & (cls > 0), dn, torch.ones_like(dn))
    return torch.cat([emb, dn[:, None], valid[:, None].float()], 1)


def cond_from_batch(cfg, b, mode):
    """the OCC_CH conditioning channels of a batch. mode 'pinhole' (target camera b['Ktgt'], b['Ttgt']) | 'pano' (cylinder around the front camera centre b['Tcur']). Needs b['occ'] [B,X,Y,Z] u8 and b['occ_T'] [B,4,4] (grid -> ego_t)."""
    if "occ" not in b:
        raise RuntimeError("--occ-cond: the batch has no 'occ' / 'occ_T' (data.py adds them when cfg.occ_cond != none)")
    dev = b["occ"].device
    if mode == "pano":
        from . import panoimg as PI
        h, w = cfg.pano_lat_hw
        B = b["occ"].shape[0]
        d = PI.pano_dirs(h, w, dev).reshape(1, 3, -1).expand(B, -1, -1)
        o = b["Tcur"][:, :3, 3]
    else:
        from . import geom as G
        h, w = cfg.lat_hw
        pm = G.plucker_map(G.latent_K(b["Ktgt"].float()), b["Ttgt"].float(), h, w)
        d = pm[:, :3].reshape(pm.shape[0], 3, -1)
        o = b["Ttgt"][:, :3, 3]
    cls, dist, valid = render_rays(b["occ"], b["occ_T"].to(dev), o, d, cfg.occ_range, cfg.occ_step)
    return encode(cls, dist, valid, cfg.occ_range).reshape(d.shape[0], OCC_CH, h, w)


def layout_loss(z0, tgt, m, occ, cfg):
    """--w-layout: extra latent L1 in the cells where the 3-D layout is KNOWN (valid flag = 1), so the painter is penalised for departing from the real picture exactly where the layout pins it. 0 when off."""
    from . import gan as GAN
    if cfg.w_layout <= 0 or occ is None:
        return z0.new_zeros(())
    v = occ[:, 5:6].to(z0.dtype)
    return cfg.w_layout * GAN.masked_l1(z0, tgt, v if m is None else v * m)


# ----------------------------------------------------------------------------- synthetic worlds (tests / smoke)
def voxelise_world(boxes, ground_z, T_g2w, device="cpu"):
    """grid [X,Y,Z] u8 of a world described in a frame W: ground = every voxel centre with z_W < ground_z (class 11), boxes = list of (cls, centre_xyz, half_xyz) axis-aligned in W (later boxes win). T_g2w [4,4] grid -> W. Empty = 17."""
    c = grid_centres(device).reshape(-1, 3)
    T = torch.as_tensor(T_g2w, dtype=torch.float32, device=device)
    p = c @ T[:3, :3].T + T[:3, 3]
    g = torch.full((p.shape[0],), EMPTY, dtype=torch.uint8, device=device)
    g[p[:, 2] < ground_z] = 11
    for cl, ctr, half in boxes:
        inb = ((p - torch.tensor(ctr, device=device, dtype=torch.float32)).abs() <= torch.tensor(half, device=device, dtype=torch.float32)).all(-1)
        g[inb] = cl
    return g.reshape(GRID).cpu()


def ray_box(o, d, ctr, half):
    """analytic slab test: first entry distance of rays o + t d [N,3] into an axis-aligned box (inf = miss), numpy"""
    lo, hi = np.array(ctr) - np.array(half), np.array(ctr) + np.array(half)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    tn = np.nanmax(np.minimum(t1, t2), axis=1)
    tf = np.nanmin(np.maximum(t1, t2), axis=1)
    return np.where((tn <= tf) & (tf > 0), np.maximum(tn, 0), np.inf)


# ----------------------------------------------------------------------------- visibility: front wedge + accumulation over time (the memory)
def front_wedge_mask(T_g2e, T_cam_ego, hfov_deg=64.0, rmax=50.0, device="cpu"):
    """bool [X,Y,Z]: voxels inside the horizontal view cone of the FRONT camera (proxy for the real frustum mask of worldmodel_v0 front_lib.frustum_mask; the real mask keeps ~14.95 % of the grid, this cone with 64 deg: ~14 %).
    T_g2e grid -> ego_t, T_cam_ego camera -> ego_t (both 4x4, numpy or torch)."""
    c = grid_centres(device).reshape(-1, 3)
    Tg = torch.as_tensor(np.asarray(T_g2e), dtype=torch.float32, device=device)
    Tc = torch.as_tensor(np.asarray(T_cam_ego), dtype=torch.float32, device=device)
    pe = c @ Tg[:3, :3].T + Tg[:3, 3]
    pc = (pe - Tc[:3, 3]) @ Tc[:3, :3]                                                # R^T (p - o): camera frame, z forward, x right
    ang = torch.atan2(pc[:, 0].abs(), pc[:, 2])
    m = (pc[:, 2] > 0) & (ang <= math.radians(hfov_deg / 2)) & (pc.norm(dim=1) <= rmax)
    return m.reshape(GRID).cpu()


def accumulate(frames, T_cur, t_cur, hist_s=12.0, max_dist=None, device="cpu"):
    """OBSERVED voxels of past + current frames -> ONE grid in the CURRENT grid frame. Newest observation wins (frames are applied oldest -> newest).
    frames: list of dict(grid [X,Y,Z] u8 with UNK where the frame did not observe, g2w [4,4] grid -> world (global), t seconds). T_cur [4,4]: current grid -> world. Frames older than hist_s are ignored.
    max_dist: keep only voxels within this many metres (xy) of the current grid origin (None = the whole grid). Backward warp (every current voxel looks up its own place in the old grid): no holes.
    -> grid [X,Y,Z] u8 (UNK = never observed), age [X,Y,Z] f32 seconds (-1 = never observed)"""
    c = grid_centres(device).reshape(-1, 3)
    Tc = torch.as_tensor(np.asarray(T_cur), dtype=torch.float64, device=device)
    pw = c.double() @ Tc[:3, :3].T + Tc[:3, 3]                                        # centres of the current grid in the world
    out = torch.full((c.shape[0],), UNK, dtype=torch.uint8, device=device)
    age = torch.full((c.shape[0],), -1.0, device=device)
    for f in sorted([f for f in frames if 0 <= t_cur - f["t"] <= hist_s + 1e-6], key=lambda f: f["t"]):
        Tj = torch.as_tensor(np.asarray(f["g2w"]), dtype=torch.float64, device=device)
        Ti = _inv_rt(Tj)
        pj = (pw @ Ti[:3, :3].T + Ti[:3, 3]).float()
        q = _lookup(torch.as_tensor(f["grid"]).to(device)[None], pj[None])[0]
        obs = q != UNK
        out = torch.where(obs, q, out)
        age = torch.where(obs, torch.full_like(age, float(t_cur - f["t"])), age)
    if max_dist is not None:
        far = c[:, :2].norm(dim=1) > max_dist
        out[far] = UNK
        age[far] = -1.0
    return out.reshape(GRID).cpu(), age.reshape(GRID).cpu()


def accumulate_scene(grids, g2w, ts, wedges, hist_s=12.0, max_dist=None, device="cpu"):
    """every keyframe of a scene: grids [n] list/array of [X,Y,Z] u8 (UNK where missing), g2w [n,4,4], ts [n] s, wedges [n] bool [X,Y,Z] or None (None = the grid is used as is, e.g. a prediction that already is wedge-masked).
    -> [n,X,Y,Z] u8 accumulated in each keyframe's own grid frame"""
    n = len(grids)
    obs = []
    for j in range(n):
        g = torch.as_tensor(np.asarray(grids[j]))
        if wedges is not None and wedges[j] is not None:
            g = torch.where(wedges[j], g, torch.full_like(g, UNK))
        obs.append(dict(grid=g, g2w=g2w[j], t=float(ts[j])))
    out = np.zeros((n,) + GRID, np.uint8)
    for k in range(n):
        lo = [f for f in obs[:k + 1] if float(ts[k]) - f["t"] <= hist_s + 1e-6]
        out[k] = accumulate(lo, g2w[k], float(ts[k]), hist_s, max_dist, device)[0].numpy()
    return out


def dense_label(path):
    """SurroundOcc sparse .npy [n,4] (x, y, z index, class) -> dense [X,Y,Z] u8, empty = 17"""
    a = np.load(path)
    v = np.full(GRID, EMPTY, np.uint8)
    v[a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int)] = a[:, 3].astype(np.uint8)
    return v


def extract_shards(shard_dir, names, out_dir):
    """stream the *.tar.zst label shards (UNOFFICIAL HF mirror layout of colab_setup.sh), keep only the needed .npy names. Needs `zstandard`. -> number extracted"""
    import tarfile
    import zstandard
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    want, n = set(names), 0
    for sh in sorted(Path(shard_dir).glob("*.tar.zst")):
        with open(sh, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as rd, tarfile.open(fileobj=rd, mode="r|") as tf:
            for m in tf:
                nm = Path(m.name).name
                if m.isfile() and nm in want and not (out_dir / nm).exists():
                    (out_dir / nm).write_bytes(tf.extractfile(m).read())
                    n += 1
    return n


def occ_pass(cfg, sp, device):
    """precompute --only occ. gt (cfg.occ_cond != 'pred'): occ_gt.npy + occ_acc.npy per scene from the SurroundOcc labels in --occ-labels (extracted .npy dir) or --occ-shards (*.tar.zst dir, extracted to <cache>/_occ_labels first).
    pred: occ_pred.npy from --occ-pred-dir/<scene>.npy ([n,200,200,16] u8 per-frame predictions, UNK = outside the model's front wedge, produced on the box by the world model, see the doc) accumulated by the same function.
    Prints a coverage report (keyframes with a label file per split) and exits non-zero when coverage < --occ-min-cov."""
    from . import data as D
    cache = Path(cfg.cache)
    pred = cfg.occ_cond == "pred"
    tag = "occ_pred" if pred else "occ"
    H, W = cfg.hw
    scs = {split: D.load_scenes(cfg.nusc_root, cfg.nusc_version, sp[split], H, W) for split in ("train", "val")}
    for split, ss in scs.items():
        if any(s["lid"] is None for s in ss):
            raise SystemExit(f"FATAL: --only occ: {split} scenes without a LIDAR_TOP keyframe in the metadata (sample_data.json)")
    if not pred:
        if not cfg.occ_labels and not cfg.occ_shards:
            raise SystemExit("FATAL: --only occ needs --occ-labels DIR (extracted <lidar>.pcd.bin.npy files) or --occ-shards DIR (*.tar.zst of the SurroundOcc mirror)")
        if cfg.occ_shards:
            need = {nm for ss in scs.values() for s in ss for nm in s["lid_name"]}
            ld = cache / "_occ_labels"
            print(f"[precompute occ] extracted {extract_shards(cfg.occ_shards, need, ld)} label files from the shards -> {ld}", flush=True)
            cfg.occ_labels = str(ld)
    elif not cfg.occ_pred_dir:
        raise SystemExit("FATAL: --occ-cond pred: --only occ needs --occ-pred-dir DIR with <scene>.npy per-frame predictions (see docs/painter_occ_condition_2026-12-02.md; checkpoint --occ-pred-ckpt is only needed on the box that makes them)")
    report, tot = {}, 0
    for split, ss in scs.items():
        have = n = 0
        for s in ss:
            d = cache / s["name"]
            d.mkdir(parents=True, exist_ok=True)
            n += s["n"]
            if (d / f"{tag}_done").exists():
                have += int(json.load(open(d / f"{tag}_info.json"))["labelled"])
                continue
            t0 = time.time()
            g2w = np.asarray(s["lid"], np.float64)
            wed = []
            for j in range(s["n"]):
                Tg2e = np.linalg.inv(s["ego"][j]) @ g2w[j]
                Tc = np.linalg.inv(s["ego"][j]) @ s["c2g"][j, 0]
                wed.append(front_wedge_mask(Tg2e, Tc, hfov_deg=2 * math.degrees(math.atan(1600 / 2 / s["Kn"][0][0, 0])), device=device))
            if pred:
                pa = np.load(Path(cfg.occ_pred_dir) / f"{s['name']}.npy")
                if pa.shape != (s["n"],) + GRID:
                    raise SystemExit(f"FATAL: {cfg.occ_pred_dir}/{s['name']}.npy has shape {pa.shape}, expected {(s['n'],) + GRID}")
                grids, lab = list(pa), s["n"]
                wedges = None
            else:
                grids, lab = [], 0
                for j in range(s["n"]):
                    p = Path(cfg.occ_labels) / s["lid_name"][j]
                    if p.exists():
                        grids.append(dense_label(p)); lab += 1
                    else:
                        grids.append(np.full(GRID, UNK, np.uint8))
                wedges = wed
            acc = accumulate_scene(grids, g2w, s["ts"], wedges, cfg.occ_hist_s, cfg.occ_max_dist, device)
            outs = {f"{tag}_acc.npy": acc} if not pred else {"occ_pred.npy": acc}
            if not pred:
                outs["occ_gt.npy"] = np.stack(grids)
            for nm, arr in outs.items():
                np.save(d / (nm + ".tmp.npy"), arr)
                (d / (nm + ".tmp.npy")).replace(d / nm)
            (d / f"{tag}_info.json").write_text(json.dumps(dict(labelled=lab, n=s["n"])))
            (d / f"{tag}_done").write_text("ok")
            have += lab
            print(f"[precompute occ] {s['name']}: {lab}/{s['n']} labelled, accumulated visible fraction mean {float((acc != UNK).mean()):.3f}, {time.time() - t0:.1f}s", flush=True)
        report[split] = dict(keyframes=n, labelled=have, coverage=have / max(n, 1))
        tot += n
    print("[precompute occ] COVERAGE", json.dumps(report), flush=True)
    (cache / f"{tag}_coverage.json").write_text(json.dumps(report, indent=1))
    bad = [k for k, v in report.items() if v["coverage"] < cfg.occ_min_cov]
    if bad:
        raise SystemExit(f"FATAL: label coverage below --occ-min-cov {cfg.occ_min_cov} for {bad}: {report}")
    return 0


# the synthetic world shared by the smoke tests and data.SyntheticDS: ego_t frame, ground at z = 0, boxes (cls, centre, half size); all faces on voxel boundaries of the grid frame below
SYNTH_BOXES = [(4, (12.0, 1.0, 0.75), (2.0, 1.0, 0.75)), (10, (-9.0, 4.0, 1.5), (3.0, 1.0, 1.5)), (16, (5.0, -8.0, 2.0), (1.0, 1.0, 2.0))]


def synth_T_g2e(yaw90=True, t=(1.0, 0.0, 2.0)):
    """a lidar-like grid frame: lidar x = ego -y, lidar y = ego x (nuScenes: lidar y forward), offset t; rotations by multiples of 90 deg and offsets in multiples of the voxel keep voxel faces aligned (exact analytic checks)"""
    T = np.eye(4)
    if yaw90:
        T[:3, :3] = np.array([[0.0, 1.0, 0], [-1.0, 0.0, 0], [0, 0, 1.0]])         # grid x -> ego -y, grid y -> ego +x ... (rotation by -90 deg about z)
    T[:3, 3] = t
    return T


# ----------------------------------------------------------------------------- classes back out of the conditioning channels (reader labels, mobile masks)
MOBILE = (2, 3, 4, 5, 6, 7, 9, 10)          # bicycle, bus, car, construction vehicle, motorcycle, pedestrian, trailer, truck: things that move between two moments


def class_from_cond(occ):
    """occ [B,6,h,w] (encode() output) -> class index [B,h,w] long: 0 = no hit / free (palette row of zeros), 1..16 = class of the first hit (nearest PALETTE row: the rows are distinct, so this is exact for encoded cells)"""
    pal = PALETTE[:17].to(occ.device)                                           # [17,4]
    d = ((occ[:, None, :4] - pal[None, :, :, None, None]) ** 2).sum(2)           # [B,17,h,w]
    return d.argmin(1)


def mobile_mask(occ):
    """[B,1,h,w] float: 1 where the first hit of the ray is a movable object class"""
    c = class_from_cond(occ)
    m = torch.zeros_like(c, dtype=torch.bool)
    for k in MOBILE:
        m = m | (c == k)
    return (m & (occ[:, 5] > 0.5))[:, None].float()
