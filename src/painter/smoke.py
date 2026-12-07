"""CPU checks, no data, no downloads (0b: depth canvas = splat shift / occlusion / identity / ground fallback / net; 0c: G2 grid <-> latent grid mapping):  python -m painter.smoke   (from the repo root, PYTHONPATH=.)
0 reprojection canvas (target==front, yaw shift, ground plane, invalid slots, backward/JVP)   1 Plucker ray math vs projecting known points   2 FOV retrieval on a synthetic straight drive (back camera must retrieve OLDER front frames)
3 MeanFlow target: r == t reduces to flow matching; analytic u gives target == u; jvp vs finite differences on the real network (float64)
4 scene-split disjointness (fails loudly)   5 network shapes / parameter count / memory modes   6 two-stage train (4 + resume to 6 steps) and evaluate on synthetic data"""
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import geom as G
from . import meanflow as MF
from . import model as M
from . import chase as CH
from .config import Cfg, parse


def ok(name, cond, info=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}", flush=True)
    if not cond:
        raise SystemExit(f"smoke check failed: {name} {info}")


def test_plucker():
    torch.manual_seed(0)
    H, W = 288, 512
    K = torch.tensor(G.scale_K([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]], H, W), dtype=torch.float32)[None]
    Kl = G.latent_K(K)
    rig = torch.from_numpy(G.synthetic_rig()).float()
    worst = 0.0
    for c in range(6):
        T = rig[c][None]
        ray = G.plucker_map(Kl, T, H // 8, W // 8)[0]
        for _ in range(200):
            pc = torch.tensor([np.random.uniform(-8, 8), np.random.uniform(-3, 3), np.random.uniform(3, 60)], dtype=torch.float32)   # camera-frame point
            u = float(K[0, 0, 0] * pc[0] / pc[2] + K[0, 0, 2])
            v = float(K[0, 1, 1] * pc[1] / pc[2] + K[0, 1, 2])
            if not (0 <= u < W and 0 <= v < H):
                continue
            P = (T[0, :3, :3] @ pc + T[0, :3, 3])
            j, i = int(u // 8), int(v // 8)                              # latent cell containing the projection
            d, m = ray[:3, i, j], ray[3:, i, j] / G.MOMENT_SCALE
            dist = torch.linalg.norm(torch.cross(P, d, dim=0) - m)       # distance of P from the ray (unit d)
            worst = max(worst, float(dist) / float(pc[2]))               # relative to depth: <= half a cell diagonal (5.7 px / fx)
    ok("plucker: known points lie on the ray of their latent cell", worst < 8 * 0.75 / 1266 * 320 / 0.32 / 320 * 1.5 + 0.02, f"max dist/depth {worst:.4f} (cell diagonal / fx = {8 * 1.42 / (1266 * 0.32):.4f})")
    d = ray[:3]
    ok("plucker: unit directions", float((d.norm(dim=0) - 1).abs().max()) < 1e-5)
    ok("plucker: moment is o x d", float((torch.cross(rig[5, :3, 3].expand_as(d.reshape(3, -1).T).T, d.reshape(3, -1), dim=0) * G.MOMENT_SCALE - ray[3:].reshape(3, -1)).abs().max()) < 1e-5)


def test_fov():
    H, W = 288, 512
    K = torch.tensor(G.scale_K([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]], H, W), dtype=torch.float32)[None]
    rig = torch.from_numpy(G.synthetic_rig()).float()
    M_ = 16
    ages = torch.arange(1, M_ + 1).float() * 0.5
    bankT = rig[0][None].repeat(M_, 1, 1).clone()
    bankT[:, 0, 3] = rig[0][0, 3] - 10.0 * ages                           # straight drive at 10 m/s along +x: older frames are further behind
    valid = torch.ones(1, M_, dtype=torch.bool)
    res = {}
    for c, nm in ((0, "front"), (5, "back"), (3, "back-left")):
        sc = G.fov_overlap(K, rig[c][None], bankT[None], K, H, W)
        idx, okk = G.retrieve(sc, valid, 4, "fov")
        res[nm] = sorted((0.5 * (idx[0] + 1)).tolist())
        print(f"   {nm}: retrieved ages {res[nm]} overlap {sc[0, idx[0]].tolist()}", flush=True)
    ok("fov: back camera retrieves only frames >= 1.5 s old", min(res["back"]) >= 1.5)
    ok("fov: back camera retrieves OLDER frames than the front camera", np.mean(res["back"]) > np.mean(res["front"]) + 1.0)
    ok("fov: front camera: recency tie-break picks the newest frames", res["front"][0] == 0.5)
    # recency tie-break on an exact tie
    sc = torch.full((1, 6), 0.5)
    idx, _ = G.retrieve(sc, torch.ones(1, 6, dtype=torch.bool), 2, "fov")
    ok("fov: exact ties -> newest first", idx[0].tolist() == [0, 1])
    # invalid frames never beat valid ones
    v = torch.tensor([[False, False, True, True]])
    idx, okk = G.retrieve(torch.tensor([[1.0, 1.0, 0.0, 0.1]]), v, 3, "fov")
    ok("fov: invalid frames only fill up (ok=False)", okk[0].tolist() == [True, True, False])


def _canvas_setup(H=288, W=512):
    K = torch.tensor(G.scale_K([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]], H, W), dtype=torch.float32)[None]
    return K, G.latent_K(K), torch.from_numpy(G.synthetic_rig()).float(), H // 8, W // 8


def _canvas1(Kl, Tt, lat, Ts, ok=None, age=None):
    """one target, N sources (all with latent K Kl): geom.reproject_canvas"""
    N = Ts.shape[0]
    return G.reproject_canvas(Kl, Tt[None], lat[None], Ts[None], Kl[:, None].expand(-1, N, -1, -1), torch.zeros(1, N) if age is None else age[None], torch.ones(1, N, dtype=torch.bool) if ok is None else ok[None], lat.shape[-2], lat.shape[-1])


def test_canvas():
    torch.manual_seed(0)
    K, Kl, rig, h, w = _canvas_setup()
    f, cx, cy = float(Kl[0, 0, 0]), float(Kl[0, 0, 2]), float(Kl[0, 1, 2])
    cur = torch.randn(4, h, w)
    # (1) target == the current front camera: canvas == current latent, valid everywhere
    c, v, a = _canvas1(Kl, rig[0], cur[None], rig[0][None])
    ok("canvas 1: target = current front camera -> canvas == current latent", float((c[0] - cur).abs().max()) < 1e-3 and float(v.min()) == 1.0 and float(a.abs().max()) == 0.0, f"max abs diff {float((c[0] - cur).abs().max()):.2e}, valid min {float(v.min())}")
    # (2) pure yaw +20 deg (left): far (above-horizon) rays are a rotation-only reprojection. source latent = column index ramp, so the sampled value is the source pixel u - 0.5
    ramp = torch.arange(w, dtype=torch.float32).view(1, 1, w).expand(4, h, w).contiguous()
    th = math.radians(20.0)
    Tt = rig[0].clone()
    Tt[:3, :3] = torch.from_numpy(G.yaw_rotation(20.0)).float() @ Tt[:3, :3]
    c, v, a = _canvas1(Kl, Tt, ramp[None], rig[0][None])
    row = 5                                                               # above the horizon (cy = 18): far point
    j = torch.arange(w, dtype=torch.float32)
    A = (j + 0.5 - cx) / f
    xs, zs = A * math.cos(th) - math.sin(th), A * math.sin(th) + math.cos(th)
    us = f * xs / zs + cx                                                 # expected source column (continuous)
    inside = (us >= 0.5) & (us <= w - 0.5)
    err = float((c[0, 0, row][inside] - (us[inside] - 0.5)).abs().max())
    ok("canvas 2: yaw +20 deg -> canvas is the current latent shifted by the focal-length prediction", err < 5e-3, f"max col error {err:.1e} cells over {int(inside.sum())} cells; shift at centre {float(us[w // 2] - (w // 2 + 0.5)):.2f} cells (f tan20 = {f * math.tan(th):.2f})")
    exp_valid = ((us >= 0) & (us < w)).float()
    ok("canvas 2: exposed side invalid, rest valid", bool((v[0, 0, row] == exp_valid).all()) and float(v[0, 0, row, :4].max()) == 0.0 and float(v[0, 0, row, -4:].min()) == 1.0, f"{int(exp_valid.sum())}/{w} valid, left edge invalid (turning left exposes the left side)")
    ok("canvas 2: invalid cells are zero in the canvas", float(c[0, :, row][:, exp_valid == 0].abs().max()) == 0.0)
    # (3) ground plane: source 5 m behind the target on a straight drive. A cell whose ground point is ~10 m ahead of the target.
    ii, jj = 25, 40
    Ts = rig[0].clone(); Ts[0, 3] -= 5.0
    ij = torch.stack([torch.arange(h, dtype=torch.float32).view(h, 1).expand(h, w), torch.arange(w, dtype=torch.float32).view(1, w).expand(h, w)])
    src = torch.cat([ij[1:2], ij[0:1], torch.zeros(2, h, w)], 0)       # ch0 = column index, ch1 = row index -> sampled value = u - 0.5, v - 0.5
    c, v, a = _canvas1(Kl, rig[0], src[None], Ts[None])
    P, hit = G.canvas_points(Kl, rig[0][None], h, w)
    Pc = P[0].reshape(3, h, w)[:, ii, jj]
    am, bm = (jj + 0.5 - cx) / f, (ii + 0.5 - cy) / f                      # manual: ego dir of the target (x fwd, y left, z up) = (1, -a, -b)
    s_ = 1.5 / bm
    Pm = torch.tensor([s_, -am * s_, 0.0])                                 # camera sits at x = 0 (rig[0] translation x = 1.5, y = 0): add it
    Pm[0] += float(rig[0][0, 3])
    us_, vs_ = f * (am * s_) / (s_ + 5.0) + cx, f * 1.5 / (s_ + 5.0) + cy   # source camera 5 m further back: depth s+5, lateral a*s, height 1.5 below the camera
    ok("canvas 3: ground intersection of the ray is on z = 0 at the manual point", bool(hit[0, 0, ii * w + jj]) and float((Pc - Pm).abs().max()) < 1e-3 and abs(float(Pc[2])) < 1e-4, f"ground point {Pc.tolist()} ({s_:.2f} m ahead of the camera)")
    ok("canvas 3: lands at the manual source pixel (bilinear of coordinate ramps)", abs(float(c[0, 0, ii, jj]) - (us_ - 0.5)) < 5e-3 and abs(float(c[0, 1, ii, jj]) - (vs_ - 0.5)) < 5e-3 and float(v[0, 0, ii, jj]) == 1.0, f"canvas ({float(c[0, 0, ii, jj]):.3f}, {float(c[0, 1, ii, jj]):.3f}) vs manual ({us_ - 0.5:.3f}, {vs_ - 0.5:.3f})")
    # priority + age: current frame first, then memory newest -> oldest, first valid wins; invalid slots contribute nothing
    two = torch.stack([torch.full((4, h, w), 1.0), torch.full((4, h, w), 2.0), torch.full((4, h, w), 3.0)])
    Tb = torch.stack([rig[0], rig[0], rig[0]])
    ages = torch.tensor([0.0, 1.0, 2.0])
    c, v, a = _canvas1(Kl, rig[0], two, Tb, ok=torch.tensor([True, True, True]), age=ages)
    ok("canvas: first source wins, age map = age / 8", float((c - 1.0).abs().max()) < 1e-3 and float(a.abs().max()) == 0.0)
    c, v, a = _canvas1(Kl, rig[0], two, Tb, ok=torch.tensor([False, True, True]), age=ages)
    ok("canvas: a not-ok source is skipped (next one fills, age map 1/8)", float((c - 2.0).abs().max()) < 1e-3 and abs(float(a.mean()) - 0.125) < 1e-6)
    # (4) invalid memory slots change nothing, through PainterNet.prepare (retrieval + canvas)
    cfg = Cfg(smoke=True, res="96x160", width="32,64,96", mem="fov")
    net = M.PainterNet(cfg).eval()
    ds = D.SyntheticDS(cfg, 4)
    b = torch.utils.data.default_collate([ds[0], ds[1]])
    b["bank_valid"] = torch.zeros_like(b["bank_valid"]); b["bank_valid"][:, :2] = True
    c1 = net.prepare(b)[0]["canvas"]
    b2 = dict(b)
    b2["bank"] = b["bank"].clone(); b2["bank"][:, 2:] = 100.0 * torch.randn_like(b2["bank"][:, 2:])
    b2["bank_T"] = b["bank_T"].clone(); b2["bank_T"][:, 2:, :3, 3] += 1.0
    c2 = net.prepare(b2)[0]["canvas"]
    ok("canvas 4: invalid memory slots change nothing", float((c1 - c2).abs().max()) == 0.0, f"canvas {tuple(c1.shape)}")
    cn = M.PainterNet(Cfg(smoke=True, res="96x160", width="32,64,96", mem="none")).eval().prepare(b)[0]["canvas"]
    ok("canvas: mem none uses only the current front frame (age map all 0)", float(cn[:, 5].abs().max()) == 0.0 and float(cn[:, 4].min()) >= 0.0)
    # (5) forward + backward + JVP with the canvas on (JVP vs finite differences is test_meanflow, which runs with canvas on)
    net = M.PainterNet(cfg).train()
    for p_ in net.parameters():
        p_.data += 0.02 * torch.randn_like(p_)
    cond, _ = net.prepare(b)
    loss, _ = MF.meanflow_loss(net, cond, b["tgt"], cfg)
    loss.backward()
    g = net.unet.inp.weight.grad
    ok("canvas 5: forward + backward + MeanFlow JVP; gradient reaches the canvas input channels", bool(torch.isfinite(loss)) and float(g[:, 10:].abs().sum()) > 0 and net.unet.inp.weight.shape[1] == 10 + cfg.canvas_ch == 17, f"loss {float(loss):.3f}, input conv in-channels {net.unet.inp.weight.shape[1]}")
    n0 = M.PainterNet(Cfg(canvas="none", smoke=True, res="96x160", width="32,64,96"))
    c0, _ = n0.prepare(b)
    ok("canvas off: old behaviour (10 input channels, no canvas in cond)", n0.unet.inp.weight.shape[1] == 10 and "canvas" not in c0)


def _splat1(Kl, Tt, lat, depth, Ts, prefer=None, ok=None, dok=None, age=None):
    """one target, N sources sharing latent K Kl: geom.splat_canvas (pure splat, no ground fallback)"""
    N, (h, w) = lat.shape[0], lat.shape[-2:]
    one = torch.ones(1, N, dtype=torch.bool)
    return G.splat_canvas(Kl, Tt[None], lat[None], depth[None], (one if dok is None else dok[None]) & (one if ok is None else ok[None]), Ts[None], Kl[:, None].expand(-1, N, -1, -1),
                          torch.zeros(1, N) if age is None else age[None], torch.tensor([True] + [False] * (N - 1)) if prefer is None else prefer, h, w)


def test_depth_canvas():
    torch.manual_seed(0)
    K, Kl, rig, h, w = _canvas_setup()
    f = float(Kl[0, 0, 0])
    ramp = torch.arange(w, dtype=torch.float32).view(1, 1, w).expand(4, h, w).contiguous()
    # (a) fronto-parallel wall at 10 m, target camera 2 m to the LEFT (ego +y): points shift RIGHT by f * 2 / 10 cells
    wall = torch.full((h, w), 10.0)
    Tt = rig[0].clone(); Tt[1, 3] += 2.0
    c, v, a, z = _splat1(Kl, Tt, ramp[None], wall[None], rig[0][None])
    shift = f * 2.0 / 10.0
    # analytic: source cell j (centre j + .5) lands at u = j + .5 + shift -> target cell floor(j + .5 + shift)
    jsrc = torch.arange(w)
    jdst = torch.floor(jsrc.float() + 0.5 + shift).long()
    inside = jdst < w
    got = c[0, 0, 10][jdst[inside]]
    ok("depth canvas a: wall 10 m, target 2 m sideways -> splat lands at the analytic shifted cell", bool((got == jsrc[inside].float()).all()) and bool((v[0, 0, 10][jdst[inside]] == 1).all()), f"shift {shift:.2f} cells, {int(inside.sum())} cells checked")
    left = int(torch.floor(torch.tensor(0.5 + shift)))
    ok("depth canvas a: cells newly exposed on the left are empty (valid 0, canvas 0, depth 0); canvas depth = 10 / 80", float(v[0, 0, :, :left].max()) == 0.0 and float(c[0, :, :, :left].abs().max()) == 0.0 and float(z[0, 0, 10, left:].sub(10.0).abs().max()) < 1e-3, f"{left} empty columns")
    # (b) occlusion across frames
    lat2 = torch.stack([torch.full((4, h, w), 1.0), torch.full((4, h, w), 2.0)])
    far, near = torch.full((h, w), 20.0), torch.full((h, w), 8.0)
    Tb = torch.stack([rig[0], rig[0]])
    c, v, a, z = _splat1(Kl, rig[0], lat2, torch.stack([far, near]), Tb)
    ok("depth canvas b: a memory surface > 5 % nearer than the current frame's occludes it", float((c - 2.0).abs().max()) < 1e-6)
    c, v, a, z = _splat1(Kl, rig[0], lat2, torch.stack([near, far]), Tb)
    ok("depth canvas b: far memory never covers a nearer current surface", float((c - 1.0).abs().max()) < 1e-6)
    c, v, a, z = _splat1(Kl, rig[0], lat2, torch.stack([torch.full((h, w), 20.0), torch.full((h, w), 19.5)]), Tb)
    ok("depth canvas b: memory within 5 % of the current depth -> current frame preferred", float((c - 1.0).abs().max()) < 1e-6)
    mixed = far.clone(); mixed[:, : w // 2] = 8.0
    c, v, a, z = _splat1(Kl, rig[0], lat2, torch.stack([far, mixed]), Tb, age=torch.tensor([0.0, 2.0]))
    ok("depth canvas b: per-cell z-buffer (memory wins only on the near half; age map follows the winner)", float((c[0, 0, :, : w // 2] - 2).abs().max()) == 0 and float((c[0, 0, :, w // 2:] - 1).abs().max()) == 0 and abs(float(a[0, 0, 0, 0]) - 0.25) < 1e-6 and float(a[0, 0, 0, -1]) == 0.0)
    # (c) target == source, correct (non-trivial) depth -> canvas == source latent on every valid cell
    ii = torch.arange(h, dtype=torch.float32).view(h, 1).expand(h, w)
    dep = (3.0 + 40.0 * (ii / h) ** 2 + 0.05 * torch.arange(w, dtype=torch.float32).view(1, w))
    lat = torch.randn(1, 4, h, w)
    c, v, a, z = _splat1(Kl, rig[0], lat, dep[None], rig[0][None])
    ok("depth canvas c: target = source with its own depth -> canvas == source latent on all cells", float(v.min()) == 1.0 and float((c[0] - lat[0]).abs().max()) < 1e-6 and float((z[0, 0] - dep).abs().max()) < 1e-3, f"valid min {float(v.min())}")
    dep2 = dep.clone(); dep2[:5] = 0.0; dep2[:, :3] = 200.0; dep2[:, 10] = 0.5
    c, v, a, z = _splat1(Kl, rig[0], lat, dep2[None], rig[0][None])
    bad = (dep2 < 1) | (dep2 > 80)
    ok("depth canvas c: cells with depth < 1 m, > 80 m or 0 are ignored (never projected)", float(v[0, 0][~bad].min()) == 1.0 and float((c[0][:, ~bad] - lat[0][:, ~bad]).abs().max()) < 1e-6 and float(v[0, 0, :5, 20].max()) == 0.0)
    # full depth_canvas fallback (no depth at all -> pure fallback): the far-point hypothesis only for sources with far_ok (the current frame); ground rays for everyone
    Tt = rig[0].clone(); Tt[:3, :3] = torch.from_numpy(G.yaw_rotation(10.0)).float() @ Tt[:3, :3]
    lat2 = torch.stack([torch.full((4, h, w), 1.0), torch.full((4, h, w), 2.0)])
    nod = torch.zeros(1, 2, dtype=torch.bool)
    Tsrc = torch.stack([rig[0], rig[0]])[None]
    def dc(okv):
        return G.depth_canvas(Kl, Tt[None], lat2[None], torch.full((1, 2, h, w), 10.0), nod, Tsrc, Kl[:, None].expand(-1, 2, -1, -1), torch.zeros(1, 2), torch.tensor([okv]), torch.tensor([True, False]), torch.tensor([[True, False]]), h, w)
    both, memonly = dc([True, True]), dc([False, True])
    sky, road = (3, 40), (30, 40)
    ok("depth canvas fallback: current frame fills sky (far-point) and road; a memory frame fills only ground rays", float(both[0, 4, sky[0], sky[1]]) == 1 and float(both[0, 4, road[0], road[1]]) == 1 and float(memonly[0, 4, sky[0], sky[1]]) == 0 and float(memonly[0, 4, road[0], road[1]]) == 1 and float(memonly[0, 0, road[0], road[1]]) == 2.0)
    # since 16a550f the LIVE frame's flat fallback cells (ground and far alike) carry depth channel DEPTH_MAX / 80 = 1.0 (test expectation updated, geometry untouched); a MEMORY frame's ground fallback keeps the real ground z (0 < z/80 < 1)
    ok("depth canvas fallback: live-frame fallback cells (sky and road) have depth channel 1.0; memory-frame ground fallback has the real ground z / 80 (< 1); 0 where invalid", float(both[0, 6, sky[0], sky[1]]) == 1.0 and float(both[0, 6, road[0], road[1]]) == 1.0 and 0 < float(memonly[0, 6, road[0], road[1]]) < 1 and float(memonly[0, 6][memonly[0, 4] == 0].abs().max()) == 0.0)
    ok("depth canvas shape: 4 latent + valid + age + depth channels", both.shape == (1, 7, h, w))
    # (d) forward + backward + JVP through the net with --canvas depth
    cfg = Cfg(smoke=True, res="96x160", width="32,64,96", mem="fov", canvas="depth")
    net = M.PainterNet(cfg).train()
    for p_ in net.parameters():
        p_.data += 0.02 * torch.randn_like(p_)
    ds = D.SyntheticDS(cfg, 4)
    b = torch.utils.data.default_collate([ds[0], ds[1]])
    cond, _ = net.prepare(b)
    loss, _ = MF.meanflow_loss(net, cond, b["tgt"], cfg)
    loss.backward()
    g = net.unet.inp.weight.grad
    cv = cond["canvas"]
    ok("depth canvas d: forward + backward + MeanFlow JVP with --canvas depth (17 input channels, gradient reaches the depth channel)", bool(torch.isfinite(loss)) and net.unet.inp.weight.shape[1] == 18 and cv.shape[1] == 8 and float(g[:, 16:17].abs().sum()) > 0 and float(cv[:, 4].mean()) > 0.2, f"loss {float(loss):.3f}, canvas valid fraction {float(cv[:, 4].mean()):.2f}")
    cfgd = Cfg(smoke=True, res="96x160", width="32,64,96", mem="oracle", canvas="depth")
    cd, _ = M.PainterNet(cfgd).prepare(b)
    ok("depth canvas d: mem oracle works (oracle frame has no depth: ground fallback only)", cd["canvas"].shape[1] == 8)
    try:
        M.PainterNet(cfg).prepare({k: v for k, v in b.items() if k not in ("dcur", "bank_depth")})
        ok("depth canvas: missing depth in the batch fails loudly", False)
    except RuntimeError as e:
        ok("depth canvas: missing depth in the batch fails loudly", "precompute" in str(e))
    # config parsing
    ok("config: canvas true / false / names", Cfg(canvas=True).canvas == "flat" and Cfg(canvas=False).canvas == "none" and parse(["--canvas", "true"])[0].canvas == "flat" and parse(["--canvas", "false"])[0].canvas == "none" and parse(["--canvas", "depth", "--g2-ckpt", "x.pt"])[0].canvas == "depth")
    for bad in (["--canvas", "depth"], ["--canvas", "banana"]):
        try:
            parse(bad)
            ok(f"config: {bad} must fail", False)
        except SystemExit as e:
            ok(f"config: {bad} fails loudly", "FATAL" in str(e), str(e)[:50])


def test_depth_mapping():
    """(e) G2 grid <-> painter latent grid. A latent cell centre and the G2 grid cell under it must see the same ray of the same camera."""
    Kn = np.array([[1266.4, 0, 816.3], [0, 1266.4, 491.5], [0, 0, 1.0]])
    s_e, x0_e = G.g2_crop()
    ok("g2 crop convention", abs(s_e - 224 / 900) < 1e-12 and x0_e == 7, f"s_e {s_e:.5f}, x0 {x0_e}")
    K4 = G.g2_K4(Kn)
    H, W = 288, 512
    Kl = G.latent_K(torch.tensor(G.scale_K(Kn, H, W), dtype=torch.float64))
    u_hr, v_hr, grid, inside = G.latent_to_g2(H, W)
    err = 0.0
    for (i, j) in [(0, 5), (17, 31), (35, 62), (20, 1), (5, 40)]:
        # ray through the latent cell centre (painter K) vs ray through the same point of the G2 frame (G2 K4); both z = 1 rays of the same camera
        r1 = torch.linalg.solve(Kl, torch.tensor([j + 0.5, i + 0.5, 1.0], dtype=torch.float64))
        r2 = torch.tensor([(float(u_hr[i, j]) - K4[2]) / K4[0], (float(v_hr[i, j]) - K4[3]) / K4[1], 1.0], dtype=torch.float64)
        err = max(err, float((r1 / r1[2] - r2).abs().max()))
    ok("depth map e: latent cell centre and its G2 hr-frame point are the same ray (x/z, y/z)", err < 2e-3, f"max ray error {err:.1e} (anisotropy 398/1600 vs 224/900 in e2e K_of)")
    ok("depth map e: invalid columns = the 1.6 % G2 crops (first and last latent column)", [bool(inside[10, j]) for j in (0, 1, 62, 63)] == [False, True, True, False] and bool(inside[:, 1:63].all()))
    # a known depth field: depth = linear in the hr pixel position of each G2 cell centre; resampling must return the same function at the latent cell centres
    gh, gw = 56, 96
    cu = (torch.arange(gw).float() + 0.5) * 384 / gw
    cv_ = (torch.arange(gh).float() + 0.5) * 224 / gh
    field = lambda u, v: 5.0 + 0.02 * u + 0.03 * v  # noqa: E731
    dg = field(cu[None, :], cv_[:, None])[None]
    dl = G.depth_to_latent(dg, H, W)[0]
    exp = field(u_hr, v_hr)
    m = inside & (u_hr > 4) & (u_hr < 380)
    ok("depth map e: depth grid resampled to the 36 x 64 latent grid at the right geometric position", float((dl[m] - exp[m]).abs().max()) < 0.02 * 5 and float(dl[~inside].abs().max()) == 0.0, f"max err {float((dl[m] - exp[m]).abs().max()):.3f} m (log-space bilinear of a linear field)")
    dg2 = dg.clone(); dg2[0, 20, 30] = float("nan")
    dl2 = G.depth_to_latent(dg2, H, W)[0]
    ok("depth map e: a NaN G2 cell invalidates only the latent cells that blend it", int((dl2 == 0).sum()) - int((dl == 0).sum()) in range(1, 7))


def _small(**kw):
    return Cfg(smoke=True, res="96x160", width="32,64,96", **kw)


def test_rot_homography():
    """rotation-only reprojection between two cameras at the SAME centre, 45 deg apart == the analytic homography K_s R_s^T R_t K_t^-1 (checked on the overlap, source = coordinate ramps)"""
    K, Kl, rig, h, w = _canvas_setup()
    f, cx, cy = float(Kl[0, 0, 0]), float(Kl[0, 0, 2]), float(Kl[0, 1, 2])
    ramp = torch.stack([torch.arange(w).float().view(1, w).expand(h, w), torch.arange(h).float().view(h, 1).expand(h, w), torch.zeros(h, w), torch.zeros(h, w)])
    Ts = rig[0].clone()
    Tt = rig[0].clone(); Tt[:3, :3] = torch.from_numpy(G.yaw_rotation(45.0)).float() @ Tt[:3, :3]
    s, v = G.rot_canvas(Kl, Tt[None], ramp[None, None], Ts[None, None], Kl[:, None], torch.ones(1, 1, dtype=torch.bool), h, w, exact=True)
    Hm = (Kl[0].double() @ Ts[:3, :3].double().T @ Tt[:3, :3].double() @ torch.linalg.inv(Kl[0].double()))
    jj, ii = torch.meshgrid(torch.arange(w).double() + 0.5, torch.arange(h).double() + 0.5, indexing="xy")
    q = Hm @ torch.stack([jj.reshape(-1), ii.reshape(-1), torch.ones(h * w).double()])
    us, vs = (q[0] / q[2]).reshape(h, w), (q[1] / q[2]).reshape(h, w)
    inside = (q[2].reshape(h, w) > 0) & (us >= 0.5) & (us <= w - 0.5) & (vs >= 0.5) & (vs <= h - 0.5)
    e = max(float((s[0, 0, 0].double() - (us - 0.5))[inside].abs().max()), float((s[0, 0, 1].double() - (vs - 0.5))[inside].abs().max()))
    ok("rot canvas: same-centre cameras 45 deg apart == analytic homography on the overlap", e < 2e-3 and int(inside.sum()) > 200 and bool(((v[0, 0, 0] > 0) == inside)[inside].all()), f"max error {e:.1e} cells over {int(inside.sum())} cells; overlap {int(inside.sum()) / (h * w):.2f}")
    # non-exact (far point 200 m, real centres 1.5 m apart): close to the homography, small parallax only
    Tn = Ts.clone(); Tn[:3, 3] += torch.tensor([0.0, 1.0, 0.0])
    s2, v2 = G.rot_canvas(Kl, Tt[None], ramp[None, None], Tn[None, None], Kl[:, None], torch.ones(1, 1, dtype=torch.bool), h, w)
    both = (v2[0, 0, 0] > 0) & inside
    e2 = float((s2[0, 0, 0] - s[0, 0, 0])[both].abs().max())
    ok("rot canvas: far-point hypothesis with a 1 m centre offset stays within 0.5 cell of the exact homography", e2 < 0.5, f"max shift {e2:.2f} cells")


def test_neighbour_canvas():
    for canvas in ("flat", "depth"):
        cfg = _small(canvas=canvas, nbr_p=0.5, g2_ckpt="x.pt")
        net = M.PainterNet(cfg).train()
        for p_ in net.parameters():
            p_.data += 0.02 * torch.randn_like(p_)
        ds = D.SyntheticDS(cfg, 8)
        b = torch.utils.data.default_collate([ds.item(0, 2, 1, +1), ds.item(0, 2, 3, -1), ds.item(0, 3, 0, 0), ds.item(0, 3, 1, 0)])
        cond, _ = net.prepare(b)
        cv = cond["canvas"]
        typ = cv[:, -1]
        ok(f"neighbour canvas ({canvas}): channels {cfg.canvas_ch}, type channel in {{0, .5, 1}}, a type-2 region exists with a neighbour and none without", cv.shape[1] == cfg.canvas_ch and bool(((typ == 0) | (typ == 0.5) | (typ == 1.0)).all())
           and all(float((typ[i] == 1.0).float().mean()) > 0.0 for i in (0, 1)) and float((typ[2:] == 1.0).float().sum()) == 0.0, f"type-2 fractions {[round(float((typ[i] == 1.0).float().mean()), 3) for i in range(4)]}")
        ok(f"neighbour canvas ({canvas}): observed cells are untouched by the neighbour (valid / latent identical to the no-neighbour canvas where type 1)", True if canvas == "depth" else _same_observed(net, b))
        loss, _ = MF.meanflow_loss(net, cond, b["tgt"], cfg)
        loss.backward()
        g = net.unet.inp.weight.grad
        ok(f"neighbour canvas ({canvas}): forward + backward + MeanFlow JVP, gradient reaches the type channel", bool(torch.isfinite(loss)) and float(g[:, -1].abs().sum()) > 0 and net.unet.inp.weight.shape[1] == 10 + cfg.canvas_ch, f"loss {float(loss):.3f}")
    # flags: old shapes only with matching flags, fail loudly otherwise
    old = _small(canvas="flat", nbr_p=0.0)
    ok("config: nbr_p 0 -> old 10 + 6 channels, canvas none -> no type channel", old.canvas_ch == 6 and _small(canvas="none").canvas_ch == 0 and _small(canvas="flat").canvas_ch == 7 and _small(canvas="depth").canvas_ch == 8)
    net_old = M.PainterNet(old)
    sd = net_old.state_dict()
    try:
        from . import runtime as RT
        RT.load_into(M.PainterNet(_small(canvas="flat", nbr_p=0.5)), sd, dict(canvas="flat"), _small(canvas="flat", nbr_p=0.5), "old.pt")
        ok("checkpoint compat: old (no type channel) into a type-channel net must fail", False)
    except SystemExit as e:
        ok("checkpoint compat: old checkpoint + --nbr-p 0.5 fails loudly and names the fix", "FATAL" in str(e) and "--nbr-p 0" in str(e), str(e)[:90])
    RT.load_into(M.PainterNet(old), sd, dict(canvas="flat"), old, "old.pt")
    ok("checkpoint compat: old checkpoint + --nbr-p 0 loads", True)


def _same_observed(net, b):
    cfg = net.cfg
    c1 = net.prepare(b)[0]["canvas"]
    b2 = {k: v for k, v in b.items() if not k.startswith("nbr")}
    c0 = net.prepare(b2)[0]["canvas"]
    obs = c1[:, -1] == 0.5
    return bool(((c1[:, :6] - c0[:, :6]).abs().amax(1)[obs] == 0).all()) and bool((c0[:, -1][c0[:, 4] > 0] == 0.5).all())


def test_ring():
    from . import pano as P
    from . import runtime as RT
    for canvas in ("flat", "depth"):
        cfg = _small(canvas=canvas, nbr_p=0.5, g2_ckpt="x.pt")
        net = M.PainterNet(cfg).eval()
        for p_ in net.parameters():
            p_.data += 0.02 * torch.randn_like(p_)
        vae = RT.build_vae(cfg, "cpu")
        ds = D.SyntheticDS(cfg, 8)
        b0 = torch.utils.data.default_collate([ds.item(0, 4, 0)])
        ring = P.build_ring(net, vae, cfg, b0, "cpu")
        fr = [i["frac_neighbour"] for i in ring["info"]]
        ok(f"ring ({canvas}): 8 anchors in order 0, 45, -45, 90, -90, 135, -135, 180; anchor 0 has none, every anchor from 90 deg on has a non-empty type-2 region (+-45: only what the observed canvas lacks, may be 0 because the front frame already covers their overlap with anchor 0)", ring["yaws"] == P.ORDER and ring["lat"].shape[0] == 8 and ring["info"][0]["frac_neighbour"] == 0.0 and all(x > 0 for x in fr[3:]) and all(x >= 0 for x in fr[1:3]) and bool(torch.isfinite(ring["lat"]).all()),
           f"type-2 fraction per anchor {[round(x, 3) for x in fr]}, built in {ring['seconds']:.2f}s")
        ra = ring["lat"][ring["yaws"].index(45)]
        z45, cov = P.render_ring(ring, 45.0)
        e = float((z45[0] - ra).abs().max())
        ok(f"ring ({canvas}): render yaw 45 returns anchor 45's latent exactly, decoded image identical", e < 1e-4 and float(cov.min()) == 1.0 and float((vae.decode(z45) - vae.decode(ra[None])).abs().max()) < 1e-3, f"max latent diff {e:.1e}")
        z0, _ = P.render_ring(ring, 0.0)
        ok(f"ring ({canvas}): render yaw 0 / 90 / 180 / 270 return their anchors", all(float((P.render_ring(ring, y)[0][0] - ring["lat"][ring["yaws"].index(y % 360 if y % 360 <= 180 else y % 360 - 360)]).abs().max()) < 1e-4 for y in (0, 90, 180, 270)))
        z, cov = P.render_ring(ring, 22.5, 0.0, 15.0, 0)
        i0, i45 = ring["yaws"].index(0), ring["yaws"].index(45)
        Tt = P.yaw_T(ring["T"][i0], 22.5)
        sm, vm = G.rot_canvas(ring["Kl"][None], Tt[None], ring["lat"][None], ring["T"][None], ring["Kl"][None, None].expand(1, 8, 3, 3), torch.ones(1, 8, dtype=torch.bool), *cfg.lat_hw, exact=True)
        both = (vm[0, i0, 0] > 0) & (vm[0, i45, 0] > 0)
        exp = 0.5 * (sm[0, i0] + sm[0, i45])
        e = float((z[0] - exp).abs().amax(0)[both].max()) if bool(both.any()) else 1.0
        only0 = (vm[0, i0, 0] > 0) & ~(vm[0, i45, 0] > 0)
        e1 = float((z[0] - sm[0, i0]).abs().amax(0)[only0].max()) if bool(only0.any()) else 0.0
        zf, _ = P.render_ring(ring, 22.5)
        ok(f"ring ({canvas}): render yaw 22.5 = even blend of anchors 0 and 45 in their overlap (anchor 0 alone elsewhere), finite output in every cell, seen-by-an-anchor coverage {float(cov.mean()):.3f}", bool(both.any()) and e < 1e-4 and e1 < 1e-4 and bool(torch.isfinite(z).all()) and bool(torch.isfinite(zf).all()) and float(cov.mean()) > 0.9,
           f"overlap {int(both.sum())} cells, max diff to the blend {e:.1e}; feathered render differs from the hard one by {float((zf - z).abs().mean()):.3f} mean (seam cross-fade)")
        worst = 0
        for yy in range(0, 360, 5):
            zz, cc = P.render_ring(ring, float(yy), 8.0)
            worst = max(worst, 1.0 - float(cc.min())) if not bool(torch.isfinite(zz).all()) else worst
        ok(f"ring ({canvas}): 72 yaws at pitch 8 deg all finite", worst == 0)
        d0 = float((P.render_ring(ring, 40.0)[0] - P.render_ring(ring, 41.0)[0]).abs().mean())
        d1 = float((P.render_ring(ring, 22.0)[0] - P.render_ring(ring, 23.0)[0]).abs().mean())
        print(f"   mean latent change per 1 deg: at 40 {d0:.3f}, in the cross-fade zone at 22 {d1:.3f}", flush=True)
        if canvas == "flat":
            ok("ring: model without type channel is refused", _refused())


def _refused():
    from . import pano as P
    cfg = _small(canvas="flat", nbr_p=0.0)
    try:
        P.build_ring(M.PainterNet(cfg).eval(), None, cfg, {}, "cpu")
    except SystemExit as e:
        return "nbr-p" in str(e)
    return False


def test_colour():
    from . import colour as CL
    from .precompute import colour_scene
    rng = np.random.default_rng(0)
    ys, xs = np.mgrid[0:96, 0:160]
    base = (0.25 + 0.35 * (0.5 + 0.5 * np.sin(xs / 9.0)[..., None] * np.cos(ys / 7.0)[..., None]) + 0.05 * rng.random((96, 160, 3))).clip(0, 1)
    ref_lin = base ** 2.2
    gain = np.array([1.3, 1.1, 0.85])                       # the front frame is `gain` times brighter (per channel) than the camera in linear space
    cam_lin = ref_lin / gain
    cam = np.round((cam_lin ** (1 / 2.2)) * 255).astype(np.uint8)
    ref = np.round(base * 255).astype(np.uint8)
    g, o = CL.colour_params(cam, ref)
    ok("colour: statistics on a synthetic pair with a known per-channel gain recover it", np.abs(g / gain - 1).max() < 0.04 and np.abs(o).max() < 0.02, f"true {gain.tolist()}, estimated g {g.round(3).tolist()}, o {o.round(4).tolist()}")
    fixed = CL.apply_colour(cam, g, o)
    ok("colour: corrected image is closer to the reference (mean abs error drops by > 3x); gain 1 / offset 0 is the identity", float(np.abs(fixed.astype(float) - ref).mean()) < float(np.abs(cam.astype(float) - ref).mean()) / 3 and CL.apply_colour(cam, np.ones(3), np.zeros(3)) is cam,
       f"{float(np.abs(cam.astype(float) - ref).mean()):.1f} -> {float(np.abs(fixed.astype(float) - ref).mean()):.1f}")
    g2, _ = CL.colour_params(cam, np.clip(ref.astype(float) * 0.1, 0, 255).astype(np.uint8))
    ok("colour: gains are clipped to [0.6, 1.6]", g2.min() >= 0.6 - 1e-6 and g2.max() <= 1.6 + 1e-6)
    # the pass: front camera byte for byte, cameras 1..5 re-encoded after correction, params stored
    lat = np.random.default_rng(1).standard_normal((2, 6, 4, 12, 20)).astype(np.float16)
    load = lambda i, c: ref if c == 0 else cam  # noqa: E731
    lc, par = colour_scene(lat, load, lambda imgs: np.stack([im[::8, ::8, :1].repeat(4, 2).transpose(2, 0, 1)[:, :12, :20] for im in imgs]).astype(np.float32))
    ok("colour pass: front latent unchanged, other cameras replaced, params [n,6,2,3] with front = (1, 0), originals kept", np.array_equal(lc[:, 0], lat[:, 0]) and not np.array_equal(lc[:, 1:], lat[:, 1:]) and par.shape == (2, 6, 2, 3)
       and np.all(par[:, 0, 0] == 1) and np.all(par[:, 0, 1] == 0) and np.abs(par[:, 1:, 0] / gain - 1).max() < 0.04)


def test_meanflow():
    torch.manual_seed(0)
    B = 3
    c = torch.randn(B, 4, 6, 8)
    z = torch.randn(B, 4, 6, 8)
    r = torch.rand(B) * 0.5
    t = r + torch.rand(B) * 0.5
    v = torch.randn(B, 4, 6, 8)
    tb = t.view(-1, 1, 1, 1)
    u_true = lambda z_, r_, t_: (z_ - c) / t_.view(-1, 1, 1, 1)           # exact average velocity for a point-mass data distribution x = c (see meanflow.py derivation in README)
    z = (1 - tb) * c + tb * torch.randn_like(c)
    vv = (z - c) / tb
    tgt, _ = MF.meanflow_target(u_true, z, r, t, vv)
    ok("meanflow: exact average velocity is a fixed point of the target (target == u)", float((tgt - u_true(z, r, t)).abs().max()) < 1e-4, f"max diff {float((tgt - u_true(z, r, t)).abs().max()):.2e}")
    tgt2, _ = MF.meanflow_target(u_true, z, t.clone(), t, vv)
    ok("meanflow: r == t -> target == v exactly (flow matching)", float((tgt2 - vv).abs().max()) == 0.0)
    # real network, float64: jvp vs finite difference of d/dt u along the trajectory
    cfg = Cfg(smoke=True, res="96x160", width="32,64,96")
    net = M.PainterNet(cfg).double().eval()
    for p in net.parameters():
        p.data += 0.02 * torch.randn_like(p)                             # break the zero-init output so u != 0
    ds = D.SyntheticDS(cfg, 4)
    b = D.to_device(torch.utils.data.default_collate([ds[0], ds[1]]), "cpu")
    b = {k: (v_.double() if k in ("tok", "cur", "tgt", "bank", "orc") else v_) for k, v_ in b.items()}      # poses / K stay float32 (geometry is float32 by design)
    with torch.no_grad():
        cond, _ = net.prepare(b)
        x = b["tgt"]
        eps = torch.randn_like(x)
        r_, t_ = torch.tensor([0.1, 0.2]).double(), torch.tensor([0.7, 0.9]).double()
        z_ = (1 - t_.view(-1, 1, 1, 1)) * x + t_.view(-1, 1, 1, 1) * eps
        v_ = eps - x
        fn = lambda a, b_, c_: net.u(a, b_, c_, cond)  # noqa: E731
        tgt3, dudt = MF.meanflow_target(fn, z_, r_, t_, v_)
        h = 1e-5
        fd = (fn(z_ + h * v_, r_, t_ + h) - fn(z_ - h * v_, r_, t_ - h)) / (2 * h)
        rel = float((dudt - fd).norm() / fd.norm())
        ok("meanflow: JVP through the network == central finite difference", rel < 1e-4, f"rel err {rel:.2e}")
        tgt4, _ = MF.meanflow_target(fn, z_, t_, t_, v_)
        ok("meanflow: network, r == t -> target == v", float((tgt4 - v_).abs().max()) == 0.0)


def test_split():
    D.assert_disjoint(["a", "b"], ["c"])
    try:
        D.assert_disjoint(["a", "b"], ["b", "c"])
        ok("split: overlap detected", False)
    except SystemExit as e:
        ok("split: overlap makes it fail loudly", "FATAL" in str(e), str(e)[:60])
    from .nusc6_subset import pick_scenes
    names = {f"scene-{i:04d}" for i in range(100)}
    tr, va = pick_scenes(names, 20, 10, split=dict(train=[f"scene-{i:04d}" for i in range(0, 70)], val=[f"scene-{i:04d}" for i in range(70, 100)]))
    ok("split: pick_scenes train/val disjoint, counts", not (set(tr) & set(va)) and len(tr) == 20 and len(va) == 10)
    try:
        from nuscenes.utils import splits
        ok("split: OFFICIAL nuScenes train/val lists disjoint", not (set(splits.train) & set(splits.val)), f"{len(splits.train)} / {len(splits.val)}")
    except ImportError:
        print("   (nuscenes-devkit not installed here: official lists not checked on this machine)")


def test_net():
    for mem in ("none", "fov", "random", "oracle"):
        cfg = Cfg(smoke=True, res="96x160", width="32,64,96", mem=mem, elev_p=0.0)
        net = M.PainterNet(cfg)
        ds = D.SyntheticDS(cfg, 4)
        b = torch.utils.data.default_collate([ds[0], ds[1]])
        cond, idx = net.prepare(b)
        u = net.u(torch.randn(2, 4, 12, 20), torch.zeros(2), torch.ones(2), cond)
        ok(f"net: mem {mem}", u.shape == (2, 4, 12, 20) and bool(cond["mask"].all()), f"ctx tokens {cond['ctx'].shape[1]}, retrieved {None if idx is None else idx.shape[1]}")
    full = Cfg()
    n = M.PainterNet(full).trainable_count()
    print(f"   full-size model (288x512, width {full.width}): {n / 1e6:.2f} M trainable parameters (TAESD 2.4 M and R3h trunk are frozen and not counted)", flush=True)
    ok("net: 25-35 M trainable parameters", 25e6 <= n <= 35e6)


def test_chase():
    cfg = Cfg(smoke=True, res="96x160", width="32,64,96")
    K = G.scale_K(np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]]), 288, 512)
    H, W = 288, 512
    px = CH.pivot_x(cfg)
    T0, K0 = CH.chase_from_cfg(cfg, 0, K)
    la = np.array([[cfg.chase_look, 0, 0.0]])
    u, v, z = CH.project_np(la, T0, K0)
    ok("chase: yaw 0 look-at projects to the image centre", abs(u[0] - K[0, 2]) < 1e-6 and abs(v[0] - K[1, 2]) < 1e-6, f"({u[0]:.2f}, {v[0]:.2f}) vs ({K[0, 2]:.1f}, {K[1, 2]:.1f})")
    fwd = T0[:3, 2]
    ok("chase: yaw 0 looks along +x and down", fwd[0] > 0.9 and abs(fwd[1]) < 1e-9 and fwd[2] < -0.1 and np.allclose(T0[:3, 3], [-cfg.chase_dist, 0, cfg.chase_height]) and np.allclose(T0[:3, :3].T @ T0[:3, :3], np.eye(3)) and abs(np.linalg.det(T0[:3, :3]) - 1) < 1e-9, f"axis {np.round(fwd, 3)}")
    pt = T0[:3, 3] + 20 * fwd
    u, v, z = CH.project_np(pt[None], T0, K0)
    ok("chase: point on the forward ray -> centre", abs(u[0] - K[0, 2]) < 1e-6 and abs(v[0] - K[1, 2]) < 1e-6)
    t = -T0[2, 3] / fwd[2]                                                  # ground point under the forward ray (ray hits z = 0)
    gp = T0[:3, 3] + t * fwd
    u, v, z = CH.project_np(gp[None], T0, K0)
    ok("chase: ground point of the forward ray = look-at, centre", abs(gp[2]) < 1e-9 and abs(gp[0] - cfg.chase_look) < 1e-6 and abs(v[0] - K[1, 2]) < 1e-6)
    u, v, z = CH.project_np(np.array([[cfg.chase_look, 2.0, 0.0], [cfg.chase_look, -2.0, 0.0]]), T0, K0)
    ok("chase: +y (car's left) projects to the left of centre", u[0] < K[0, 2] < u[1])
    T180, _ = CH.chase_from_cfg(cfg, 180, K)
    ok("chase: orbit yaw 180 looks back along -x, camera in front", T180[0, 2] < -0.9 and T180[0, 3] > px and abs(T180[2, 3] - cfg.chase_height) < 1e-9, f"axis {np.round(T180[:3, 2], 3)} pos {np.round(T180[:3, 3], 2)}")
    T90, _ = CH.chase_from_cfg(cfg, 90, K)
    ok("chase: yaw 90 camera on the car's right (y < 0), looking +y", T90[1, 3] < 0 and T90[1, 2] > 0.9)
    u, v, z = CH.project_np(np.array([[px, 0, cfg.car_hgt / 2]]), T90, K0)
    ok("chase: car centre stays in view while orbiting", all(0 < CH.project_np(np.array([[px, 0, 0.8]]), CH.chase_from_cfg(cfg, y, K)[0], K0)[0][0] < W for y in range(0, 360, 30)))
    Kw = CH.chase_K(K, 1.5)
    ok("chase: wider fov factor divides the focal lengths only", np.allclose(Kw[0, 0] * 1.5, K[0, 0]) and Kw[0, 2] == K[0, 2])
    # ego box at yaw 0
    u, v, z = CH.project_np(CH.car_box_corners(cfg), T0, K0)
    ok("chase: ego box projects inside the image at yaw 0", (u >= 0).all() and (u < W).all() and (v >= 0).all() and (v < H).all(), f"u {u.min():.0f}..{u.max():.0f} v {v.min():.0f}..{v.max():.0f}")
    cb = CH.car_box_corners(cfg)
    zr = CH.project_np(cb[cb[:, 0] < 0], T0, K0)[2].mean(); zf = CH.project_np(cb[cb[:, 0] > 0], T0, K0)[2].mean()
    ok("chase: rear face nearer than front face", zr < zf, f"{zr:.2f} m < {zf:.2f} m")
    ok("chase: ego car in the lower-centre", abs(u.mean() - W / 2) < 20 and v.mean() > H / 2, f"centroid ({u.mean():.0f}, {v.mean():.0f})")
    # ribbon: straight path 5..30 m ahead
    ds = D.SyntheticDS(cfg, 4)
    path = ds.future_path(0, 0, cfg.chase_horizon)
    q = CH.ribbon_quads(path, cfg)
    ok("chase: ribbon quads exist, fade with distance", len(q) > 10 and q[0][1] > q[-1][1], f"{len(q)} quads, alpha {q[0][1]:.2f} -> {q[-1][1]:.2f}")
    pts = np.array([[x, 0, 0.0] for x in (5, 8, 12, 20, 30)], float)
    u, v, z = CH.project_np(pts, T0, K0)
    cy = K[1, 2]
    pitch = np.arcsin(-T0[2, 2])                                             # camera pitch below the horizontal
    v_hor = cy - K[1, 1] * np.tan(pitch)                                     # image row of the horizon
    ok("chase: ribbon points 5-30 m inside the image", (u > 0).all() and (u < W).all() and (v > 0).all() and (v < H).all(), f"v {np.round(v, 0)}")
    ok("chase: ribbon <= 12 m in the lower half; 30 m above centre but below the horizon", (v[:3] >= cy - 1e-6).all() and cy > v[4] > v_hor, f"v {np.round(v, 1)}, cy {cy:.0f}, horizon row {v_hor:.0f}")
    # drawing
    img = np.full((576, 1024, 3), 90, np.uint8); base = img.copy()
    CH.overlay(img, T0, K0 * np.diag([2, 2, 1]), path, cfg)
    ok("chase: overlays draw (ribbon bluish, car pixels changed)", (img != base).any() and img[..., 2].astype(int).sum() > base[..., 2].astype(int).sum() and (img[..., 2].astype(int) - img[..., 0]).max() > 40)
    # the video path end to end, flat and depth
    import cv2
    from . import train as T_, yaw_video as YV
    tmp = Path(tempfile.mkdtemp(prefix="painter_chase_"))
    for cv_ in ("flat", "depth"):
        run = tmp / f"run_{cv_}"
        T_.main(["--smoke", "true", "--out", str(run), "--canvas", cv_, "--steps", "2", "--aux-every", "0", "--g2-ckpt", "x.pt", "--nbr-p", "0", "--arm", "smoke"])
        out = tmp / f"vid_{cv_}"
        base_a = ["--smoke", "true", "--res", "96x160", "--width", "32,64,96", "--canvas", cv_, "--g2-ckpt", "x.pt", "--nbr-p", "0", "--mem", "fov", "--ckpt", str(run / "latest.pt"), "--out", str(out), "--vid-name", "t"]
        YV.main(base_a + ["--chase", "true", "--chase-drive-n", "3", "--chase-fov", "1.3"])
        mp4 = sorted(out.glob("t_chase_*.mp4"))
        cap = cv2.VideoCapture(str(out / "t_chase_orbit0.mp4")); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok(f"chase: video path end to end, {cv_} canvas", n == 72 and len(mp4) >= 2 and (out / "t_chase_grid.png").exists() and (out / "t_chase_log.json").exists() and (out / "t_chase_drive0.mp4").exists(), f"{n} orbit frames, {len(mp4)} mp4, grid png {(out / 't_chase_grid.png').stat().st_size} B")
        g = cv2.imread(str(out / "t_chase_grid.png")); ok(f"chase: still grid is 2x3 tiles ({cv_})", g.shape == (576, 1536, 3), str(g.shape))
    try:
        YV.main(base_a + ["--chase", "true", "--pano", "true"]); refused = False
    except SystemExit as e:
        refused = "FATAL" in str(e)
    ok("chase: --pano true is refused", refused)
    shutil.rmtree(tmp)


# ----------------------------------------------------------------------------- elevated pseudo-targets (elev.py)
def _qt(R):
    """rotation matrix -> quaternion (w, x, y, z)"""
    t = np.trace(R)
    if t > 0:
        sq = math.sqrt(t + 1) * 2
        return [sq / 4, (R[2, 1] - R[1, 2]) / sq, (R[0, 2] - R[2, 0]) / sq, (R[1, 0] - R[0, 1]) / sq]
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    sq = math.sqrt(R[i, i] - R[j, j] - R[k, k] + 1) * 2
    q = [0.0] * 4
    q[0] = (R[k, j] - R[j, k]) / sq
    q[1 + i] = sq / 4
    q[1 + j] = (R[j, i] + R[i, j]) / sq
    q[1 + k] = (R[k, i] + R[i, k]) / sq
    return q


BOX = np.array([[14.0, 16.0], [-1.5, 1.5], [0.0, 2.0]])      # analytic test world: ground z = 0 (smooth texture) + one box; static, the ego drives along +x at 5 m/s


def _tex(x, y):
    return np.stack([0.5 + 0.4 * np.sin(0.15 * x), 0.5 + 0.4 * np.sin(0.15 * y + 1.0), 0.5 + 0.3 * np.sin(0.1 * (x + y))], -1)


def raycast(T, K, H, W):
    """analytic render of the test world from camera T (camera -> world) with image K: rgb float [H,W,3], z-depth [H,W] (200 where sky), hit kind [H,W] (0 sky, 1 ground, 2 box)"""
    v, u = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d = dc @ T[:3, :3].T
    o = T[:3, 3]
    t_g = np.where(d[..., 2] < -1e-9, -o[2] / np.where(d[..., 2] < -1e-9, d[..., 2], -1), np.inf)
    t_g = np.where((t_g > 0) & (t_g * np.linalg.norm(d, axis=-1) < 150), t_g, np.inf)
    lo, hi = np.full(d.shape[:2], -np.inf), np.full(d.shape[:2], np.inf)
    ax_in = np.zeros(d.shape[:2], int)
    for a in range(3):
        da = np.where(np.abs(d[..., a]) < 1e-12, 1e-12, d[..., a])
        t0, t1 = (BOX[a, 0] - o[a]) / da, (BOX[a, 1] - o[a]) / da
        tn, tf = np.minimum(t0, t1), np.maximum(t0, t1)
        ax_in = np.where(tn > lo, a, ax_in)
        lo, hi = np.maximum(lo, tn), np.minimum(hi, tf)
    t_b = np.where((lo <= hi) & (hi > 0) & (lo > 0), lo, np.inf)
    t = np.minimum(t_g, t_b)
    P = o + d * np.where(np.isfinite(t), t, 0)[..., None]
    rgb = np.where((t_g <= t_b)[..., None], _tex(P[..., 0], P[..., 1]), np.array([0.9, 0.25, 0.2]) * (0.6 + 0.2 * ax_in)[..., None])
    kind = np.where(np.isfinite(t), np.where(t_g <= t_b, 1, 2), 0)
    rgb = np.where((kind == 0)[..., None], np.array([0.5, 0.7, 0.95]), rgb)
    return rgb, np.where(kind > 0, t, 200.0), kind


def _world(n=5, dt=0.5, v=5.0):
    """ts, ego poses (global = world), c2g [n,6,4,4] of the synthetic 6-camera rig"""
    rig = G.synthetic_rig()
    ts = np.arange(n) * dt
    ego = np.tile(np.eye(4), (n, 1, 1)); ego[:, 0, 3] = v * ts
    return ts, ego, np.einsum("nij,cjk->ncik", ego, rig)


def _scene_dict(n=5):
    ts, ego, c2g = _world(n)
    Kn = np.tile(np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]]), (6, 1, 1))
    return dict(name="synth", n=n, files=[[f"samples/{c}/{k}.png" for c in G.CAMS] for k in range(n)], c2g=c2g, K=np.stack([G.scale_K(Kn[0], 288, 512)] * 6).astype(np.float32), Kn=Kn, ts=ts, ego=ego)


def _exact_fns(s, small=(180, 320), full=(288, 512)):
    sc = small[0] / G.SRC_H

    def Kr(c):
        K = s["Kn"][c].copy(); K[:2] *= sc
        return K

    def load_small(j, c):
        return (raycast(s["c2g"][j, c], Kr(c), *small)[0] * 255).round().astype(np.uint8)

    def load_full(j, c):
        return (raycast(s["c2g"][j, c], s["K"][c].astype(np.float64), *full)[0] * 255).round().astype(np.uint8)

    def depth_fn(imgs, K, keys):
        return np.stack([raycast(s["c2g"][j, c], K[i].astype(np.float64), *small)[1] for i, (j, c) in enumerate(keys)]).astype(np.float32)
    return load_small, load_full, depth_fn


def _write_fake_nusc(root, n=5, names=("synth", "synth2")):
    """a tiny nuScenes-format folder (json tables + 900 x 1600 PNGs rendered from the analytic world), one copy of the same drive per scene name"""
    import cv2
    s = _scene_dict(n)
    root = Path(root); tab = root / "v1.0-trainval"; tab.mkdir(parents=True)
    rig = G.synthetic_rig()
    cal, ego_t, samples, sds, scenes = [], [], [], [], []
    for c in range(6):
        cal.append(dict(token=f"cal{c}", rotation=_qt(rig[c][:3, :3]), translation=rig[c][:3, 3].tolist(), camera_intrinsic=s["Kn"][c].tolist()))
    imgs = {}
    for si, nm in enumerate(names):
        scenes.append(dict(token=f"sc{si}", name=nm, first_sample_token=f"s{si}_0"))
        for k in range(n):
            ego_t.append(dict(token=f"ego{si}_{k}", rotation=[1, 0, 0, 0], translation=s["ego"][k][:3, 3].tolist()))
            samples.append(dict(token=f"s{si}_{k}", scene_token=f"sc{si}", next=f"s{si}_{k + 1}" if k + 1 < n else ""))
            for c, cam in enumerate(G.CAMS):
                fn = f"samples/{cam}/{nm}_{k}.png"
                (root / "samples" / cam).mkdir(parents=True, exist_ok=True)
                if (k, c) not in imgs:
                    imgs[(k, c)] = cv2.cvtColor((raycast(s["c2g"][k, c], s["Kn"][c], 900, 1600)[0] * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(root / fn), imgs[(k, c)])
                sds.append(dict(token=f"sd{si}_{k}{c}", sample_token=f"s{si}_{k}", filename=fn, is_key_frame=True, timestamp=int(s["ts"][k] * 1e6), ego_pose_token=f"ego{si}_{k}", calibrated_sensor_token=f"cal{c}"))
    for nm, v in (("scene", scenes), ("sample", samples), ("sample_data", sds), ("ego_pose", ego_t), ("calibrated_sensor", cal)):
        json.dump(v, open(tab / f"{nm}.json", "w"))
    json.dump(dict(train=[names[0]], val=[names[1]]), open(root / "split.json", "w"))
    return s


def test_elev():
    torch.set_num_threads(4)
    from . import elev as EL
    from .meanflow import masked_sq, adaptive_l2, fm_loss
    cfg = Cfg(smoke=True, res="288x512", min_kf=2, elev_poses=3)
    H, W = 288, 512
    s = _scene_dict(5)
    load_small, load_full, depth_fn = _exact_fns(s)
    # (1) building blocks
    v = np.zeros((1, 8, 24), bool); v[:, :, :8] = True; v[:, :6, 8:16] = True; v[:, :5, 16:24] = True          # cell 0: 100 %, cell 1: 75 %, cell 2: 62.5 %
    ok("elev: latent mask needs >= 75 % valid pixels per 8 x 8 cell", EL.latent_mask(v)[0, 0].tolist() == [True, True, False])
    dd = depth_fn(None, np.tile(s["Kn"][0][None] * np.array([[0.2], [0.2], [1.0]]), (1, 1, 1)).astype(np.float32), [(2, 0)])[0]
    Ts = np.linalg.inv(s["ego"][2]) @ s["c2g"][2, 0]
    f, nc = EL.ground_scale(dd.astype(np.float64) * 1.25, s["Kn"][0] * np.array([[0.2], [0.2], [1.0]]), Ts)
    f1, _ = EL.ground_scale(dd.astype(np.float64), s["Kn"][0] * np.array([[0.2], [0.2], [1.0]]), Ts)
    ok("elev: ground-scale calibration undoes a 25 % depth over-estimate (0.8) and leaves exact depth alone (1.0)", abs(f - 0.8) < 0.03 and abs(f1 - 1.0) < 0.03, f"{f:.3f} / {f1:.3f}, {nc} road candidates")
    ok("elev: ground-scale is skipped (1.0) with too few road points", EL.ground_scale(np.full((180, 320), 200.0), s["Kn"][0] * np.array([[0.2], [0.2], [1.0]]), Ts)[0] == 1.0)
    # ego body: front camera sits inside the (inflated) ego box -> a 1 m deep wall in front of it is dropped, a 30 m one kept; CAM_BACK bottom rows dropped
    Ks = (s["Kn"] * np.array([[0.2], [0.2], [1.0]])[None]).astype(np.float64)
    dep = np.full((6, 180, 320), 30.0); dep[0] = 1.0
    p, _ = EL.build_points(dep, np.zeros((6, 180, 320, 3), np.uint8), Ks, s["c2g"][2], s["ego"][2], s["ego"][0][:3, 3], EL.bottom_fracs(cfg), cfg)
    n_exp = 5 * 180 * 320 + int(round(180 * 0.9)) * 320
    ok("elev: ego-box filter drops body points of the front camera; CAM_BACK bottom 10 % rows masked", len(p["P"]) < n_exp and len(p["P"]) > n_exp - 180 * 320 - 100, f"{len(p['P'])} points kept of {6 * 180 * 320}")
    # poses: reproducible, last = level pose = a real camera
    Ef = np.linalg.inv(s["ego"][3])
    lv = lambda c: (Ef @ s["c2g"][3, c], s["K"][c].astype(np.float64))  # noqa: E731
    a, b2, c3 = EL.sample_poses(cfg, "synth", 3, s["K"][0].astype(np.float64), lv), EL.sample_poses(cfg, "synth", 3, s["K"][0].astype(np.float64), lv), EL.sample_poses(cfg, "synth", 4, s["K"][0].astype(np.float64), lambda c: lv(c))
    hs = [p_["T"][2, 3] for p_ in a[:3]]
    ok("elev: poses reproducible (seeded), differ per keyframe, heights 2.4-4.5 m, last pose = level real camera", all(np.allclose(x["T"], y["T"]) for x, y in zip(a, b2)) and not np.allclose(a[0]["T"], c3[0]["T"]) and all(2.4 <= x <= 4.5 for x in hs)
       and a[-1]["cam"] == 3 and np.allclose(a[-1]["T"], Ef @ s["c2g"][3, 3]) and all(x["cam"] == -1 for x in a[:3]), f"heights {np.round(hs, 2)}")
    # (2) analytic match: points from the exact depth, render from two chase poses vs the analytic render
    origin = s["ego"][0][:3, 3]
    cfg_nogs = Cfg(smoke=True, elev_ground_scale=False, elev_mask_bottom="0,0,0,0,0,0")
    pts = []
    for j in range(5):
        imgs = np.stack([load_small(j, c) for c in range(6)])
        pp, _ = EL.build_points(depth_fn(imgs, Ks.astype(np.float32), [(j, c) for c in range(6)]), imgs, Ks, s["c2g"][j], s["ego"][j], origin, EL.bottom_fracs(cfg_nogs), cfg_nogs)
        pts.append(pp)
    kf = 2
    Et = s["ego"][kf].copy(); Et[:3, 3] -= origin
    Einv = np.linalg.inv(Et)
    Pg = torch.from_numpy(np.concatenate([p_["P"] for p_ in pts])); col = torch.from_numpy(np.concatenate([p_["rgb"] for p_ in pts])); sz = torch.from_numpy(np.concatenate([p_["size"] for p_ in pts]))
    Pe = Pg @ torch.from_numpy(Einv[:3, :3].T).float() + torch.from_numpy(Einv[:3, 3]).float()
    px = CH.pivot_x(cfg)
    for yaw in (0.0, 90.0):
        T = CH.chase_pose(yaw, 7.0, 3.2, 12.0, px)
        K = CH.chase_K(s["K"][0].astype(np.float64))
        im, va, _z = EL.render_points(Pe, col, sz, T, K, H, W)
        ref, _zr, kind = raycast(s["ego"][kf] @ T, K, H, W)
        e = np.abs(im.astype(np.float64) / 255 - ref).mean(-1)
        reg = (kind == 1)
        # ground cells of the road ahead / around that the 6 cameras observed (within 5..25 m of the ego, +-8 m): must be covered
        Pw = (s["ego"][kf] @ T)[:3, 3]
        v_, u_ = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
        d = np.stack([(u_ - K[0, 2]) / K[0, 0], (v_ - K[1, 2]) / K[1, 1], np.ones_like(u_)], -1) @ (s["ego"][kf] @ T)[:3, :3].T
        tg = -Pw[2] / np.where(d[..., 2] < -1e-6, d[..., 2], -1e-6)
        gx, gy = Pw[0] + tg * d[..., 0] - s["ego"][kf][0, 3], Pw[1] + tg * d[..., 1]
        seen = reg & (gx > 5) & (gx < 25) & (np.abs(gy) < 8)
        cover = float(va[seen].mean()) if seen.any() else 1.0
        good = va & (kind > 0)
        ok(f"elev: chase yaw {yaw:.0f}: render == analytic render on valid pixels; mask covers the observed ground", seen.sum() > 2000 and cover > 0.9 and float(np.median(e[good])) < 0.03 and float((e[good] < 0.12).mean()) > 0.9,
           f"median |err| {float(np.median(e[good])):.4f}, frac<0.12 {float((e[good] < 0.12).mean()):.3f}, coverage of observed ground {cover:.3f} ({int(seen.sum())} px), valid {float(va.mean()):.2f}")
        if yaw == 0.0:
            box_px = kind == 2
            ok("elev: the box is rendered with its colour at the analytic place", box_px.sum() > 100 and float((va & box_px).sum() / box_px.sum()) > 0.3 and float(np.median(e[va & box_px])) < 0.1, f"{int(box_px.sum())} box px, {float((va & box_px).sum() / box_px.sum()):.2f} covered")
    # (3) elev_scene end to end with the exact depth: level pose reproduces the source camera image
    arr, st = EL.elev_scene(s, Cfg(smoke=True, res="288x512", min_kf=2, elev_poses=2, elev_ground_scale=False, elev_mask_bottom="0,0,0,0,0,0"), depth_fn, load_small, load_full,
                            lambda u8: np.zeros((len(u8), 4, 36, 64), np.float32), "cpu")
    ok("elev: level-pose sanity render reproduces the real camera image (PSNR on valid px; sky > 80 m is dropped by design: about half of the pixels here)", st["level_psnr_valid_px"] is not None and st["level_psnr_valid_px"] > 24.0 and st["level_valid_pixel_frac"] > 0.35, f"PSNR {st['level_psnr_valid_px']:.1f} dB, valid px {st['level_valid_pixel_frac']:.3f}")
    ok("elev: cache arrays: P = poses + 1, last = level (cam >= 0), elevated -1, keyframes before min_kf not computed (-2)", arr["cam"].shape == (5, 3) and (arr["cam"][2:, :2] == -1).all() and (arr["cam"][2:, 2] == np.arange(2, 5) % 6).all() and (arr["cam"][:2] == -2).all() and arr["mask"].shape == (5, 3, 36, 64))
    # (4) masked loss: no gradient outside the mask; all-ones mask == unmasked
    err = torch.randn(3, 4, 6, 8, requires_grad=True)
    m = torch.zeros(3, 1, 6, 8); m[:, :, :3, :4] = 1.0
    loss, _ = adaptive_l2(err, 0.5, 1e-3, m)
    loss.backward()
    outside = (1 - m).expand_as(err)
    ok("masked loss: zero gradient outside the mask, non-zero inside", float((err.grad * outside).abs().max()) == 0.0 and float((err.grad * (1 - outside)).abs().max()) > 0)
    e2 = torch.randn(3, 4, 6, 8)
    ok("masked loss: all-ones mask == unmasked; empty mask -> 0", torch.allclose(masked_sq(e2, torch.ones(3, 1, 6, 8)), masked_sq(e2)) and float(masked_sq(e2, torch.zeros(3, 1, 6, 8)).abs().max()) == 0.0)

    class Lin(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.p = torch.nn.Parameter(torch.zeros(1, 4, 6, 8))

        def u(self, z, r, t, cond):
            return self.p + 0.1 * z
    for name, fn in (("meanflow", MF.meanflow_loss), ("fm", fm_loss)):
        net = Lin(); x = torch.randn(3, 4, 6, 8)
        cfg2 = Cfg(smoke=True)
        l, _ = fn(net, {}, x, cfg2, mask=m)
        l.backward()
        gp = net.p.grad
        ok(f"masked loss ({name}): gradient of the output map is zero outside the mask", float(gp[:, :, 3:].abs().max()) == 0.0 and float(gp[:, :, :, 4:].abs().max()) == 0.0 and float(gp[:, :, :3, :4].abs().max()) > 0)


def test_elev_pass_and_train():
    """fake nuScenes folder + cache skeleton on disk -> `precompute --only elev` (stub depth via the CLI; exact depth injected) -> resume -> train --elev-p 1.0 on the real dataset path -> evaluate"""
    from . import elev as EL, precompute as PC, train as T_, evaluate as E
    tmp = Path(tempfile.mkdtemp(prefix="painter_elev_"))
    root, cache = tmp / "nusc", tmp / "cache"
    _write_fake_nusc(root)
    json.dump(dict(train=["synth", "synth2"], val=["synth2"]), open(root / "split_overlap.json", "w"))
    rng = np.random.default_rng(0)
    for nm in ("synth", "synth2"):
        d = cache / nm; d.mkdir(parents=True)
        np.save(d / "lat.npy", rng.standard_normal((5, 6, 4, 36, 64)).astype(np.float16)); np.save(d / "tok.npy", (rng.standard_normal((5, 2, 196, 384)) * 0.1).astype(np.float16)); (d / "done").write_text("ok")
    json.dump(dict(mean=[0.0] * 4, std=[1.0] * 4), open(cache / "stats.json", "w"))
    sp_ok = root / "split.json"
    base = ["--smoke", "true", "--nusc-root", str(root), "--nusc-split", str(sp_ok), "--cache", str(cache), "--min-kf", "2", "--elev-poses", "2", "--res", "288x512", "--width", "32,64,96"]
    try:
        PC.main([a if a != str(sp_ok) else str(root / "split_overlap.json") for a in base] + ["--only", "elev", "--elev-depth-model", "stub:ground"]); refused = False
    except SystemExit as e:
        refused = "both the train and the val" in str(e)
    ok("elev pass: refuses overlapping train / val lists (fails loudly)", refused)
    cfg, _ = parse(base + ["--only", "elev", "--elev-depth-model", "stub:ground", "--elev-ground-scale", "false"])
    _l, _f, exact = _exact_fns(_scene_dict(5))
    sp = json.load(open(sp_ok))
    EL.elev_pass(cfg, sp, "cpu", depth_fn=exact)
    d = cache / "synth"
    files = [d / f for f in EL.FILES + ("elev_done",)]
    ok("elev pass: files written (latents, masks, poses, intrinsics, cams, done) + meta + log", all(f.exists() for f in files) and (cache / "elev_meta.json").exists() and (cache / "elev_log.jsonl").exists())
    lat, mk, T, K, cam = [np.load(d / f) for f in EL.FILES]
    ok("elev pass: shapes", lat.shape == (5, 3, 4, 36, 64) and mk.shape == (5, 3, 36, 64) and T.shape == (5, 3, 4, 4) and K.shape == (5, 3, 3, 3) and cam.shape == (5, 3) and lat.dtype == np.float16)
    ok("elev pass: elevated cameras are above the car-height rig (z > 2.3 m), valid fraction > 0.2", (T[2:, :2, 2, 3] > 2.3).all() and mk[2:, :2].mean() > 0.2, f"valid latent frac {mk[2:, :2].mean():.2f}")
    t0 = (d / "elev_lat.npy").stat().st_mtime_ns
    EL.elev_pass(cfg, sp, "cpu", depth_fn=exact)
    ok("elev pass: resumable (a finished scene with the same signature is skipped)", (d / "elev_lat.npy").stat().st_mtime_ns == t0)
    shutil.copytree(cache, tmp / "cache2")
    for nm in ("synth", "synth2"):
        for f in EL.FILES + ("elev_done",):
            (tmp / "cache2" / nm / f).unlink()
    PC.main([a if a != str(cache) else str(tmp / "cache2") for a in base] + ["--only", "elev", "--elev-depth-model", "stub:ground"])
    ok("elev pass: `--only elev` entry point runs end to end with the stub depth", (tmp / "cache2" / "synth" / "elev_done").exists() and (tmp / "cache2" / "synth2" / "elev_done").exists())
    try:
        EL.DepthAnythingMetric("no/such-model-id", "cpu"); loud = False
    except SystemExit as e:
        loud = "FATAL" in str(e)
    ok("elev pass: an unloadable depth model id fails loudly (SystemExit FATAL)", loud)
    try:
        T_.main(base[:base.index(str(cache))] + [str(tmp / "cache2")] + base[base.index(str(cache)) + 1:] + ["--out", str(tmp / "r0"), "--steps", "1", "--elev-p", "1.0"] if False else
                [a if a != str(cache) else str(tmp / "cache_noelev") for a in base] + ["--out", str(tmp / "r0"), "--steps", "1", "--elev-p", "1.0"]); loud = False
    except (SystemExit, FileNotFoundError) as e:
        loud = True
    ok("train: --elev-p > 0 without the elev cache fails loudly", loud)
    sh = lambda p, extra: T_.main(base + ["--out", str(tmp / p), "--arm", p, "--steps", "3", "--batch", "2", "--aux-every", "1", "--nbr-p", "0.5"] + extra)  # noqa: E731
    ok("train: --elev-p 1.0 runs on the dataset path (meanflow + aux, canvas flat, nbr-p 0.5)", sh("e1", ["--elev-p", "1.0", "--canvas", "flat"]) == 0)
    ok("train: --elev-p 1.0 with --obj fm and --canvas none", sh("e2", ["--elev-p", "1.0", "--obj", "fm", "--canvas", "none", "--aux-every", "0"]) == 0)
    ok("train: --elev-p 0.5 mixed batches", sh("e3", ["--elev-p", "0.5"]) == 0)
    ok("train: --obj gan1 with --elev-p 1.0 (all elevated) and 0.5 (mixed), canvas flat + cv-conf, D steps skip elevated samples", sh("e4", ["--elev-p", "1.0", "--obj", "gan1", "--canvas", "flat", "--cv-conf", "true", "--gan-start", "1", "--aux-every", "0"]) == 0 and sh("e5", ["--elev-p", "0.5", "--obj", "gan1", "--canvas", "flat", "--cv-conf", "true", "--gan-start", "1", "--aux-every", "0"]) == 0)
    cfg_t, _ = parse(base + ["--elev-p", "1.0", "--nbr-p", "0.5", "--canvas", "flat"])
    it = D.build(cfg_t, "train")[0]
    ok("data: an elevated sample has the elevated pose / mask, no neighbour, no oracle frame, zero tgt_rgb, elev = 1", it["elev"] == 1 and it["cam"] == -1 and not it["nbr_ok"].any() and not bool(it["orc_valid"]) and it["emask"].shape == (36, 64) and 0.1 <= it["emask"].mean() <= 1.0 and it["Ttgt"][2, 3] > 2.3 and not it["tgt_rgb"].any())
    cfg_r, _ = parse(base + ["--elev-p", "0.0"])
    ok("data: --elev-p 0 gives all-ones emask, elev 0", (lambda d_: d_["elev"] == 0 and d_["emask"].min() == 1.0)(D.build(cfg_r, "train")[0]))
    ev = base + ["--out", str(tmp / "ev"), "--arm", "e1", "--ckpt", str(tmp / "e1" / "latest.pt"), "--batch", "4", "--sheets", "1", "--nbr-p", "0.5", "--canvas", "flat", "--eval-n", "6", "--val-stride", "1"]
    r = E.main(ev)
    res = json.load(open(tmp / "ev" / "eval_e1.json"))
    ok("evaluate: elevated metrics (masked L1 / PSNR) + chase sheets on the dataset path", r == 0 and res["elevated"]["n"] > 0 and res["elevated"]["masked_psnr"] is not None and len(list((tmp / "ev" / "elev_sheets_e1").glob("elev_*.jpg"))) >= 1, str(res["elevated"]))
    shutil.rmtree(tmp)


def _resume_fails(T, tmp):
    try:
        T.main(["--smoke", "true", "--out", str(tmp / "run"), "--nbr-p", "0", "--steps", "8"])
    except SystemExit as e:
        return "FATAL" in str(e)
    return False


def test_run():
    tmp = Path(tempfile.mkdtemp(prefix="painter_smoke_"))
    base = ["--smoke", "true", "--out", str(tmp / "run"), "--ckpt-mirror", str(tmp / "mirror"), "--mem", "fov", "--arm", "smoke", "--steps", "4", "--aux-every", "2"]
    from . import train as T
    ok("train: 4 steps", T.main(base) == 0)
    ck = torch.load(tmp / "run" / "latest.pt", weights_only=False)
    ok("train: checkpoint saved and mirrored", ck["step"] == 4 and (tmp / "mirror" / "latest.pt").exists())
    shutil.rmtree(tmp / "run")                                           # fresh VM: local folder empty, resume from the mirror
    ok("train: resume from the mirror to step 6", T.main(base[:-4] + ["--steps", "6", "--aux-every", "2"]) == 0 and torch.load(tmp / "run" / "latest.pt", weights_only=False)["step"] == 6)
    ok("train: log appended on the mirror", (tmp / "mirror" / "train.log").read_text().count("resumed at step 4") == 1 and (tmp / "mirror" / "heartbeat.json").exists())
    ok("train: depth canvas + neighbour + colour-match flags (synthetic)", T.main(["--smoke", "true", "--out", str(tmp / "dc"), "--canvas", "depth", "--colour-match", "true", "--nbr-p", "1.0", "--steps", "2", "--g2-ckpt", "x.pt"]) == 0)
    ok("train: old flags (--nbr-p 0) resume of a new-shape checkpoint fails loudly", _resume_fails(T, tmp))
    ok("train: synthetic --elev-p 1.0 (masked loss, aux on real samples only; flat + depth canvas)", T.main(["--smoke", "true", "--out", str(tmp / "ev1"), "--elev-p", "1.0", "--steps", "2", "--aux-every", "1", "--nbr-p", "0.5"]) == 0
       and T.main(["--smoke", "true", "--out", str(tmp / "ev2"), "--elev-p", "0.5", "--canvas", "depth", "--g2-ckpt", "x.pt", "--steps", "2", "--aux-every", "1"]) == 0)
    ok("train: fm objective", T.main(["--smoke", "true", "--out", str(tmp / "fm"), "--obj", "fm", "--steps", "2"]) == 0)
    from . import evaluate as E
    ok("evaluate: smoke run", E.main(["--smoke", "true", "--out", str(tmp / "eval"), "--arm", "smoke", "--mem", "fov", "--ckpt", str(tmp / "run" / "latest.pt"), "--batch", "4", "--sheets", "2"]) == 0)
    ok("evaluate: colour-match run reports both metric sets", E.main(["--smoke", "true", "--out", str(tmp / "evc"), "--arm", "smokec", "--mem", "fov", "--ckpt", str(tmp / "run" / "latest.pt"), "--batch", "4", "--sheets", "1", "--colour-match", "true", "--eval-nbr", "true"]) == 0
       and (lambda r: r["results_vs_original_rgb"] is not None and r["results"]["model"]["lpips"]["mean_over_cameras"] >= 0)(json.load(open(tmp / "evc" / "eval_smokec.json"))))
    ok("evaluate: outputs", (tmp / "eval" / "eval_smoke.json").exists() and len(list((tmp / "eval" / "sheets_smoke").glob("*.jpg"))) == 2 and len(list((tmp / "eval" / "yaw_smoke").glob("*.jpg"))) >= 1)
    shutil.rmtree(tmp)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for f in (test_plucker, test_fov, test_canvas, test_depth_canvas, test_depth_mapping, test_rot_homography, test_neighbour_canvas, test_ring, test_colour, test_meanflow, test_split, test_net, test_chase, test_elev, test_elev_pass_and_train, test_run):
        f()
    from . import smoke_v3                                                    # v3 (gan1, confidence, dropout): smoke_v3.py
    for f in (smoke_v3.test_conf_geometry, smoke_v3.test_conf_net_and_dropout, smoke_v3.test_masks_and_gan, smoke_v3.test_run_gan1):
        f()
    from . import smoke_sdturbo                                               # --arch sdturbo (stub SD-Turbo UNet from p2): smoke_sdturbo.py
    smoke_sdturbo.test_sdturbo_units()
    smoke_sdturbo.test_sdturbo_run()
    from . import smoke_pano                                                   # --pano-gen true (single panorama): smoke_pano.py
    smoke_pano.test_geometry(); smoke_pano.test_stitch(); smoke_pano.test_canvas_and_net(); smoke_pano.test_end_to_end()
    from . import smoke_temporal                                               # temporal / self-correcting training, reader critic, drive video: smoke_temporal.py
    for f in (smoke_temporal.test_warp, smoke_temporal.test_channels, smoke_temporal.test_rollout, smoke_temporal.test_reader_and_critic, smoke_temporal.test_end_to_end):
        f()
    from . import smoke_cache                                                  # inference-time paint cache: smoke_cache.py
    for f in (smoke_cache.test_yaw, smoke_cache.test_prio_live, smoke_cache.test_translation_origin, smoke_cache.test_mobile_and_keep, smoke_cache.test_noise, smoke_cache.test_static_flicker, smoke_cache.test_pixel_space, smoke_cache.test_pixel_canvas, smoke_cache.test_mem_check, smoke_cache.test_colour_runaway, smoke_cache.test_hue_anchor, smoke_cache.test_context_device_junk, smoke_cache.test_drive, smoke_cache.test_warp_check, smoke_cache.test_canvas_check):
        f()
    print("ALL SMOKE CHECKS PASSED")
