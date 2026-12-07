"""CPU checks of the inference-time paint cache (paintcache.py, drive_video --paint-cache), stub UNet.   PYTHONPATH=. python -m painter.smoke_cache"""
import json
import math
import shutil
import tempfile
from pathlib import Path

import torch

from . import drive_video as DV
from . import model as M
from . import occ_cond as OC
from . import panogen as PG
from . import runtime as RT
from . import temporal as TM
from .paintcache import PaintCache
from . import panoimg as PI
from .smoke import _small, ok
from .smoke_temporal import _fake_b, _Rz

H, W = 32, 256


def _cfg(**kw):
    d = dict(arch="sdturbo", obj="gan1", canvas="depth", cv_conf=True, pano_gen=True, g2_ckpt="x.pt", pg_hw=f"{H}x{W}", pg_crop=16, pg_margin=2, amp="none", paint_cache=True, warp_space="latent", pc_max_dist=1e9, pc_context="all", pc_orphan_r=0, pc_junk_gate=False)
    d.update(kw)
    return _small(**d)


def _empty_canvas(cfg):
    return torch.zeros(1, cfg.canvas_ch, H, W)


def _paint(pc, cfg, b, z_model, t=0.0, occ=None, cv=None):
    pc.t = t
    cv = _empty_canvas(cfg) if cv is None else cv
    out = pc.compose(b, cv, occ)
    pc.noise((1, 4, H, W), "cpu")
    return out, pc.finish(z_model)


def test_yaw():
    cfg = _cfg()
    pc = PaintCache(cfg)
    z0 = torch.randn(1, 4, H, W)
    b0 = _fake_b(None)
    b0["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)                              # first frame: no previous keyframe
    cv0, zf0 = _paint(pc, cfg, b0, z0, 0.0)
    ok("cache: first frame = nothing cached, the model output is kept", float(cv0[:, 4].sum()) == 0 and torch.equal(zf0, z0))
    k1, k2 = 7, -3
    b1 = _fake_b(_Rz(2 * math.pi * k1 / W), o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    cv1, zf1 = _paint(pc, cfg, b1, torch.randn(1, 4, H, W), 0.5)
    e = float((cv1[:, :4] - torch.roll(z0, -k1, -1)).abs().max())
    ok("cache: pure yaw -> the composed canvas latent of the cached cells is the first painting un-rolled, exactly", e < 1e-3 and float(cv1[:, 4].min()) == 1.0, f"max err {e:.2e}, filled {float(cv1[:, 4].mean()):.2f}")
    ok("cache: --pc-keep hard: the FINAL latent is the cached latent (bit-stable)", float((zf1 - torch.roll(z0, -k1, -1)).abs().max()) < 1e-3)
    ok("cache: channel mapping: valid 1, age = 0.5 s / 8, depth = range / 80 (ground / far hypothesis), confidence = --pc-conf (0.5)",
       abs(float(cv1[:, 5].mean()) - 0.5 / 8) < 1e-6 and abs(float(cv1[:, -1].mean()) - 0.5) < 1e-6 and 0 < float(cv1[:, 6].min()) and float(cv1[:, 6].max()) <= 1.0)
    b2 = _fake_b(_Rz(2 * math.pi * k2 / W), o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    cv2, zf2 = _paint(pc, cfg, b2, torch.randn(1, 4, H, W), 1.0)
    e2 = float((zf2 - torch.roll(z0, -(k1 + k2), -1)).abs().max())
    ok("cache: two frames later, still the first painting (read from its origin, composed pose)", e2 < 1e-3 and abs(float(cv2[:, 5].mean()) - 1.0 / 8) < 1e-6, f"max err {e2:.2e}")
    ok("cache: --pc-frames drops old entries (cells older than N are repainted)", len(PaintCache(_cfg(pc_frames=2)).entries) == 0 and (lambda p: [_paint(p, _cfg(pc_frames=2), b1, z0, 0.5 * i) for i in range(5)] and len(p.entries))(PaintCache(_cfg(pc_frames=2))) == 2)
    # real canvas has priority
    cv = _empty_canvas(cfg); cv[:, :4] = 5.0; cv[:, 4, :, :32] = 1.0; cv[:, -1, :, :32] = 0.9
    pcb = PaintCache(cfg); _paint(pcb, cfg, b0, z0, 0.0)
    o, _ = _paint(pcb, cfg, _fake_b(None, o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5)), torch.randn(1, 4, H, W), 0.5, cv=cv)
    ok("cache: real observed canvas cells are left untouched (priority real > cache > nothing)", torch.equal(o[:, :, :, :32], cv[:, :, :, :32]) and float((o[:, 4, :, 32:] == 1).float().mean()) == 1.0)


def test_prio_live():
    z0 = torch.randn(1, 4, H, W)
    b0 = _fake_b(None); b0["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)
    b1 = _fake_b(None, o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    res = {}
    for prio in ("real", "live"):
        cfg = _cfg(pc_prio=prio)
        pc = PaintCache(cfg)
        _paint(pc, cfg, b0, z0, 0.0)
        cv = _empty_canvas(cfg)
        cv[:, :4, :, :32] = 5.0; cv[:, 4, :, :32] = 1.0; cv[:, 5, :, :32] = 0.5 / 8; cv[:, -1, :, :32] = 0.9       # old memory (age 0.5 s)
        cv[:, :4, :, 32:64] = 7.0; cv[:, 4, :, 32:64] = 1.0; cv[:, 5, :, 32:64] = 0.0; cv[:, -1, :, 32:64] = 1.0   # live camera (age 0)
        o, zf = _paint(pc, cfg, b1, torch.randn(1, 4, H, W) + 20, 0.5, cv=cv)
        res[prio] = (o, zf, pc.stats[-1])
    o, zf, st = res["live"]
    ok("prio live: a cell seen at frame 0 and only in OLD memory at frame 1 is replaced by the cache and bit-kept (hard keep)", float((o[:, :4, :, :32] - z0[:, :, :, :32]).abs().max()) < 1e-3 and float((zf[:, :, :, :32] - o[:, :4, :, :32]).abs().max()) == 0.0 and float((zf[:, :, :, :32] - 5.0).abs().min()) > 0.1)
    ok("prio live: live-camera cells stay untouched; shares live / cache / old_memory / new", torch.equal(o[:, :, :, 32:64], cv[:, :, :, 32:64]) if False else float((o[:, :4, :, 32:64] - 7.0).abs().max()) == 0.0 and abs(st["live"] - 32 / W) < 1e-6 and abs(st["cache"] - 224 / W) < 1e-6 and st["old_memory"] == 0.0 and abs(sum(st[k] for k in ("live", "cache", "old_memory", "new")) - 1) < 1e-6, str({k: round(v, 3) for k, v in st.items() if isinstance(v, float)}))
    o, zf, st = res["real"]
    ok("prio real (default, unchanged): old-memory cells keep the canvas latent; share old_memory = 32 / W", float((o[:, :4, :, :32] - 5.0).abs().max()) == 0.0 and abs(st["old_memory"] - 32 / W) < 1e-6 and abs(st["cache"] - 192 / W) < 1e-6)


def test_translation_origin():
    cfg = _cfg()
    pc = PaintCache(cfg)
    z0 = torch.randn(1, 4, H, W)
    b0 = _fake_b(None); b0["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)
    _paint(pc, cfg, b0, z0, 0.0)
    b1 = _fake_b(None, o_prev=(-5.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    cv1, zf1 = _paint(pc, cfg, b1, torch.randn(1, 4, H, W), 0.5)
    rho1, _ = TM.range_hypothesis(cfg, b1["Tcur"][:, 2, 3], _empty_canvas(cfg), None)
    ref1, ins1 = TM.warp_pano(z0, rho1, torch.eye(3)[None], torch.tensor([[5.0, 0, 0]]))
    m1 = (cv1[:, 4:5] > 0)
    ok("cache: forward translation over ground: cached cells = ONE bilinear warp of the first painting", float(m1.float().mean()) > 0.5 and float(((cv1[:, :4] - ref1).abs() * m1).max()) < 1e-4, f"filled {float(m1.float().mean()):.2f}")
    ok("cache: the frame-1 entry owns NOTHING it copied (origin tracking)", float((pc.entries[1]["own"] * m1).sum()) == 0.0)
    b2 = _fake_b(None, o_prev=(-5.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    cv2, zf2 = _paint(pc, cfg, b2, torch.randn(1, 4, H, W), 1.0)
    rho2, _ = TM.range_hypothesis(cfg, b2["Tcur"][:, 2, 3], _empty_canvas(cfg), None)
    once, _ = TM.warp_pano(z0, rho2, torch.eye(3)[None], torch.tensor([[10.0, 0, 0]]))
    twice, _ = TM.warp_pano(ref1, rho2, torch.eye(3)[None], torch.tensor([[5.0, 0, 0]]))
    o1, _ = TM.warp_pano(pc.entries[1]["own"], rho2, torch.eye(3)[None], torch.tensor([[5.0, 0, 0]]))
    m2 = (cv2[:, 4:5] > 0) & (o1 < 1e-6)                                                # cells that only the first painting can supply
    ok("cache: those cells exist", float(m2.float().mean()) > 0.5)
    e_once = float(((cv2[:, :4] - once).abs() * m2).max())
    e_twice = float(((cv2[:, :4] - twice).abs() * m2).max())
    ok("cache: after 10 m, cells are the ONE-resample warp straight from the original painting, not the iterated two-resample warp", e_once < 1e-4 and e_twice > 1e-2, f"vs once {e_once:.2e}, vs iterated {e_twice:.2e} (blur of iterating)")
    ok("cache: age channel = time since the ORIGINAL painting", abs(float(cv2[:, 5][m2[:, 0]].mean()) - 1.0 / 8) < 1e-5)


def test_mobile_and_keep():
    cfg = _cfg(occ_cond="gt")
    occ = torch.zeros(1, 6, H, W)
    occ[:, :4, 10:20, 100:140] = OC.PALETTE[3].view(1, 4, 1, 1)                        # a car in the layout
    occ[:, 5, 10:20, 100:140] = 1.0
    occ[:, 4, 10:20, 100:140] = 0.5
    mob = OC.mobile_mask(occ)
    ok("occ: the fabricated layout cells are movable (car)", float(mob.sum()) == 400)
    pc = PaintCache(cfg)
    z0 = torch.randn(1, 4, H, W)
    b0 = _fake_b(None); b0["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)
    _paint(pc, cfg, b0, z0, 0.0, occ=occ)
    b1 = _fake_b(_Rz(0.0), o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    occ1 = torch.zeros(1, 6, H, W)                                                      # frame 1: the car moved to other columns
    occ1[:, :4, 10:20, 150:170] = OC.PALETTE[3].view(1, 4, 1, 1); occ1[:, 5, 10:20, 150:170] = 1.0; occ1[:, 4, 10:20, 150:170] = 0.5
    cv1, zf1 = _paint(pc, cfg, b1, torch.randn(1, 4, H, W), 0.5, occ=occ1)
    f = cv1[:, 4:5] > 0
    ok("cache: movable-class cells (now) are never read from the cache", float((f.float() * OC.mobile_mask(occ1)).sum()) == 0.0)
    ok("cache: cells that WERE movable when painted are not cacheable (never read later)", float((f.float() * mob).sum()) == 0.0)
    ok("cache: everything else static and inside is read", float(f.float().sum()) == H * W - 400 - 200)
    # blend keep
    cb = _cfg(pc_keep="blend", pc_feather=2)
    pb = PaintCache(cb)
    pb.t = 0.0; cvb = pb.compose(b0, _empty_canvas(cb), None); pb.noise((1, 4, H, W), "cpu"); pb.finish(z0)
    cv_live = _empty_canvas(cb)
    cv_live[:, 4, :, 100:140] = 1.0                                                     # real cells in the middle: a hole in the cache region
    pb.t = 0.5; pb.compose(b1, cv_live, None); pb.noise((1, 4, H, W), "cpu")
    zm = torch.randn(1, 4, H, W) + 10
    zb = pb.finish(zm)
    w = pb.pending["final_weight"]
    ok("blend: weight is 1 deep inside the cache region, 0 in real cells, strictly between at the border", float(w[..., 0, 30]) == 1.0 and float(w[..., 0, 120]) == 0.0 and 0 < float(w[0, 0, 0, 99]) < 1 and float(w[0, 0, 0, 99]) < float(w[0, 0, 0, 97]) <= 1.0, f"{[round(float(w[0, 0, 0, j]), 2) for j in (96, 97, 98, 99, 100)]}")
    ok("blend: output = w * cached + (1 - w) * model", float((zb - (w * pb.pending["lat"] + (1 - w) * zm)).abs().max()) < 1e-5)
    ok("blend: blend-zone cells (0 < w < 1) are NOT owned (they keep the ownership of their original painting, nothing is re-blended each frame); real cells are", float((pb.entries[-1]["own"] * (w > 0).float()).sum()) == 0 and float(pb.entries[-1]["own"][0, 0, 0, 110]) == 1.0)


def Cfg_default_fixed():
    from .config import Cfg
    return Cfg().pc_noise == "fixed"


def test_noise():
    cfg = _cfg(pc_noise="warp")
    pc = PaintCache(cfg)
    z = torch.randn(1, 4, H, W)
    b0 = _fake_b(None); b0["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)
    pc.t = 0.0; pc.compose(b0, _empty_canvas(cfg), None); n0 = pc.noise((1, 4, H, W), "cpu"); pc.finish(z)
    b1 = _fake_b(_Rz(2 * math.pi * 5 / W), o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    pc.t = 0.5; pc.compose(b1, _empty_canvas(cfg), None); n1 = pc.noise((1, 4, H, W), "cpu"); pc.finish(z)
    ok("noise warp: pure yaw = the previous noise rolled exactly (world-anchored)", float((n1 - torch.roll(n0, -5, -1)).abs().max()) < 1e-6)
    b2 = _fake_b(None, o_prev=(-5.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    vs = []
    for i in range(6):
        pc.t = 1.0 + i; pc.compose(b2, _empty_canvas(cfg), None); n = pc.noise((1, 4, H, W), "cpu"); pc.finish(z); vs.append((float(n.var()), float(n.mean())))
    ok("noise warp: after 6 forward-translation warps (nearest sampling) variance stays ~1, mean ~0", all(0.9 < v < 1.1 and abs(m) < 0.08 for v, m in vs), f"var {[round(v, 3) for v, _ in vs]}")
    for mode in ("fixed", "fresh"):
        p = PaintCache(_cfg(pc_noise=mode)); p.t = 0.0; p.compose(b0, _empty_canvas(cfg), None); a = p.noise((1, 4, H, W), "cpu"); p.finish(z); p.compose(b1, _empty_canvas(cfg), None); c = p.noise((1, 4, H, W), "cpu")
        ok(f"noise {mode}: {'identical in pano coordinates every frame' if mode == 'fixed' else 'new every frame'}, unit variance", (torch.equal(a, c) == (mode == "fixed")) and 0.9 < float(c.var()) < 1.1)
    p = PaintCache(_cfg(pc_noise="warp")); p.t = 0.0; p.compose(b0, _empty_canvas(cfg), None); a = p.noise((1, 4, H, W), "cpu"); p.finish(z)
    ok("noise: a first frame is fresh and reproducible (seeded)", torch.equal(a, n0))
    g5 = torch.Generator().manual_seed(5)
    pf = PaintCache(_cfg(pc_noise="fixed"))
    pf.t = 0.0; pf.compose(b0, _empty_canvas(cfg), None); nf = pf.noise((1, 4, H, W), "cpu")
    ok("noise fixed (default) = exactly the field of the independent baseline / --prev-cond path (generator seed 5 in pano coordinates every frame)", torch.equal(nf, torch.randn((1, 4, H, W), generator=g5)) and Cfg_default_fixed())


def test_static_flicker():
    """a static scene the cameras do not see (canvas empty), car yawing by 3 cells per frame, stub UNet: the painted latent of a static world should not change"""
    from . import data as D
    from .config import parse
    flags = ["--smoke", "true", "--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--pano-gen", "true", "--g2-ckpt", "x.pt", "--pg-hw", "8x64", "--res", "96x160", "--warp-space", "latent", "--pc-max-dist", "1e9"]
    res = {}
    real_canvas = PG.pano_canvas
    PG.pano_canvas = lambda cfg, b, ph, pw, codec=None, want_rgb=False: (torch.zeros(b["cur"].shape[0], cfg.canvas_ch, ph, pw), None) if want_rgb else torch.zeros(b["cur"].shape[0], cfg.canvas_ch, ph, pw)
    try:
        for tag, extra in (("independent", []), ("cached", ["--paint-cache", "true"])):
            torch.manual_seed(0)
            cfg, _ = parse(flags + extra)
            net = M.build_net(cfg, "cpu").eval()
            vae = RT.build_vae(cfg, "cpu")
            ds = PG.build(cfg, "val")
            net.pc = PaintCache(cfg, codec=vae) if cfg.paint_cache else None
            zs, bs = [], []
            for i in range(5):
                b = D.to_device(torch.utils.data.default_collate([ds.get(0, i)]), "cpu")
                fb = _fake_b(_Rz(2 * math.pi * 3 / 64), o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
                fb["bank_valid"] = torch.tensor([[i > 0]])
                b.update(fb)
                if net.pc is not None:
                    net.pc.t = 0.5 * i
                img, z, cond, _ = PG.paint_pano(net, vae, cfg, b, "cpu")
                zs.append(z); bs.append(b)
            zero = torch.zeros(1, 1, 8, 64)
            rho = TM.range_hypothesis(cfg, bs[0]["Tcur"][:, 2, 3], None, None)[0]
            res[tag] = [DV._lat_flicker(bs[i], zs[i - 1], zs[i], rho, zero, zero) for i in range(1, 5)]
    finally:
        PG.pano_canvas = real_canvas
    print("   static latent change per frame  independent:", [round(x, 4) for x in res["independent"]], " cached (hard):", [round(x, 4) for x in res["cached"]])
    ok("static scene: --paint-cache --pc-keep hard gives latent change ~0 where independent painting gives clearly > 0", max(res["cached"]) < 1e-3 and min(res["independent"]) > 0.05)


def test_pixel_space():
    from . import model as MM
    vae = MM.Vae("x", None, stub=True)
    P = lambda z: vae.encode(vae.decode(z).clamp(0, 1))                          # noqa: E731  the stub codec is far from an identity: compare against ITS round trip
    pcfg = _cfg(warp_space="pixel")
    z0 = torch.randn(1, 4, H, W)
    rho = torch.full((1, 1, H, W), 30.0)
    k = 6
    R = _Rz(2 * math.pi * k / W)[None].transpose(1, 2).contiguous()[0:1]
    b = _fake_b(_Rz(2 * math.pi * k / W), o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    R_, t_ = TM.prev_to_cur_rt(b)
    zw, vw = TM.warp_latent(pcfg, vae, z0, torch.ones(1, 1, H, W), rho, None, R_, t_)
    ref = torch.roll(P(z0), -k, -1)
    e = float((zw - ref).abs().max())
    ok("pixel warp: pure yaw by an integer number of latent cells = the roll of the codec round trip after encode (stub tolerance)", e < 5e-2 and float(vw.min()) == 1.0, f"max err {e:.2e} (latent warp of the same would be {float((TM.warp_latent(_cfg(), vae, z0, torch.ones(1, 1, H, W), rho, None, R_, t_)[0] - torch.roll(z0, -k, -1)).abs().max()):.1e} from the raw latent)")
    # ground texture at pixel resolution: coordinate ramps, 5 m forward, analytic landing point
    h8, w8 = 8 * H, 8 * W
    cfgp = _cfg(pg_hw=f"{h8}x{w8}")
    bt = _fake_b(None, o_prev=(-5.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    rho_f, _ = TM.range_hypothesis(cfgp, bt["Tcur"][:, 2, 3], None, None)                 # exact per-pixel ground range
    cfgl = _cfg()
    rho_l, src_l = TM.range_hypothesis(cfgl, bt["Tcur"][:, 2, 3], None, None)
    rho_u = TM.upsample_range(rho_l, src_l)
    g = (src_l == TM.SRC_GROUND).float()
    gp = torch.nn.functional.interpolate(g, scale_factor=8, mode="nearest").bool()
    rel = ((rho_u - rho_f).abs() / rho_f)[gp & (rho_f < 40)]
    ok("upsample_range: ground range at pixel resolution within 5 % of the exact per-pixel ground range on cells < 40 m (log-bilinear within the source region)", float(rel.median()) < 0.02 and float(rel.quantile(0.95)) < 0.05, f"median {float(rel.median()):.4f} p95 {float(rel.quantile(0.95)):.4f}")
    jj, ii = torch.meshgrid(torch.arange(w8).float() + 0.5, torch.arange(h8).float() + 0.5, indexing="xy")
    Rb, tb = TM.prev_to_cur_rt(bt)
    out, _ = TM.warp_pano(torch.stack([ii, jj])[None], rho_u, Rb, tb)
    f = w8 / (2 * math.pi)
    errs = []
    for i in range(h8 // 2 + 40, h8, 9):
        for j in (w8 // 2 - 1, w8 // 2 + 160, w8 // 4):
            th = math.pi - 2 * math.pi * (j + .5) / w8
            te = (h8 / 2 - (i + .5)) / f
            dz, dxy = math.sin(math.atan(te)), math.cos(math.atan(te))
            s_ = 1.5 / -dz
            if s_ > 40 or not bool(gp[0, 0, i, j]):
                continue
            Vx, Vy = s_ * dxy * math.cos(th) + 5.0, s_ * dxy * math.sin(th)
            vp = h8 / 2 - f * (-1.5) / math.hypot(Vx, Vy)
            up_ = (math.pi - math.atan2(Vy, Vx)) / (2 * math.pi) * w8
            errs.append(max(abs(float(out[0, 0, i, j]) - vp), abs(float(out[0, 1, i, j]) - up_)))
    ok("pixel warp: a ground point 5 m ahead lands at its analytic (row, column) of the PIXEL pano within 1 px (range upsampled from cells)", len(errs) > 20 and max(errs) < 1.0, f"{len(errs)} points, max err {max(errs):.3f} px")
    # paint cache, pixel space: yaw -> composed canvas = roll of the codec round trip; origin tracking over 2 frames
    pc = PaintCache(pcfg, codec=vae)
    b0 = _fake_b(None); b0["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)
    _paint(pc, pcfg, b0, z0, 0.0)
    cv1, zf1 = _paint(pc, pcfg, b, torch.randn(1, 4, H, W), 0.5)
    fl = cv1[:, 4:5] > 0
    e1 = float(((cv1[:, :4] - torch.roll(P(z0), -k, -1)).abs() * fl).max())
    ok("pixel cache: yaw: cache-filled canvas cells = rolled codec round trip of the first painting; the inside-pano rows are all filled", e1 < 5e-2 and float(fl.float().mean()) > 0.9, f"err {e1:.2e}, filled {float(fl.float().mean()):.2f}")
    ok("pixel cache: entries hold the ORIGINAL RGB (fp16) and do not own copied cells", pc.entries[0]["img"].dtype == torch.float16 and float((pc.entries[1]["own"] * fl).sum()) == 0.0)
    # max-dist: an entry farther than --pc-max-dist is dropped (cells repainted), or used yaw-only
    for mode, want in (("drop", 0.0), ("yaw", 0.9)):
        cd = _cfg(pc_max_dist=3.0, pc_far_mode=mode)
        q = PaintCache(cd)
        _paint(q, cd, b0, z0, 0.0)
        o2, _ = _paint(q, cd, _fake_b(None, o_prev=(-5.0, 0, 1.5), o_cur=(0.0, 0, 1.5)), torch.randn(1, 4, H, W), 0.5)
        ok(f"pc-max-dist: entry 5 m away with limit 3 m, --pc-far-mode {mode}: {'nothing is read from it' if mode == 'drop' else 'used yaw-only'}", (float(o2[:, 4].mean()) == 0.0) if mode == "drop" else float(o2[:, 4].mean()) > want, f"filled {float(o2[:, 4].mean()):.2f}")
    # occlusion / disocclusion: a source cell the range map says is far but the destination expects near is invalid
    cd = _cfg(warp_space="pixel", pc_occl=True)
    q = PaintCache(cd, codec=vae)
    _paint(q, cd, b0, z0, 0.0)
    q.entries[0]["rho"] = torch.full_like(q.entries[0]["rho"], 3.0)                     # the source believes everything is 3 m away: inconsistent with the 5 m move over ground / far
    o3, _ = _paint(q, cd, _fake_b(None, o_prev=(-5.0, 0, 1.5), o_cur=(0.0, 0, 1.5)), torch.randn(1, 4, H, W), 0.5)
    cd2 = _cfg(warp_space="pixel", pc_occl=False)
    q2 = PaintCache(cd2, codec=vae); _paint(q2, cd2, b0, z0, 0.0)
    q2.entries[0]["rho"] = torch.full_like(q2.entries[0]["rho"], 3.0)
    o4, _ = _paint(q2, cd2, _fake_b(None, o_prev=(-5.0, 0, 1.5), o_cur=(0.0, 0, 1.5)), torch.randn(1, 4, H, W), 0.5)
    ok("pixel cache: forward-consistency check invalidates cells whose source range disagrees (fewer cells than with --pc-occl false)", float(o3[:, 4].mean()) < float(o4[:, 4].mean()) - 0.05, f"{float(o3[:, 4].mean()):.2f} < {float(o4[:, 4].mean()):.2f}")


def test_pixel_canvas():
    import numpy as np
    import cv2
    from . import data as D
    from . import gan as GAN
    from . import model as MM
    from . import panoimg as PI
    vae = MM.Vae("x", None, stub=True)
    cfg = _cfg(pg_hw="8x64", warp_space="pixel", canvas_space="pixel")
    cfl = _cfg(pg_hw="8x64", canvas_space="latent")
    ds = PG.PanoSynth(cfg, 32)
    b = D.to_device(torch.utils.data.default_collate([ds.get(0, 1)]), "cpu")
    ph, pw = cfg.pano_lat_hw
    cv, rgb = PG.pano_canvas(cfg, b, ph, pw, codec=vae, want_rgb=True)
    live = (cv[:, 4:5] > 0) & (cv[:, 5:6] < 1e-6)
    lp_ = torch.nn.functional.interpolate(live.float(), scale_factor=8, mode="nearest") > 0
    d = PI.pano_dirs(8 * ph, 8 * pw)
    ref = PG.texture(torch.atan2(d[1], d[0]), d[2] / torch.sqrt(d[0] ** 2 + d[1] ** 2), seed=1).reshape(3, 8 * ph, 8 * pw)
    err = float(((rgb[0] - ref).abs() * lp_[0]).sum() / (3 * lp_.sum()))
    ok("pixel canvas: the live region reproduces the known synthetic camera image (exact up to the bilinear resampling of a 160 x 96 image)", float(live.float().mean()) > 0.05 and err < 0.03, f"live cells {float(live.float().mean()):.2f}, mean abs err {err:.4f}")
    ok("pixel canvas: canvas latent = encode(RGB canvas) on valid cells; valid is conservative (subset of the latent canvas valid)", float((cv[:, :4] - TM.encode_circ(vae, rgb)).abs().mul(cv[:, 4:5]).max()) < 1e-4 and float((cv[:, 4] * (1 - PG.pano_canvas(cfl, b, ph, pw)[:, 4]).clamp(min=0)).sum()) == 0.0)
    # same geometry as the latent canvas, sharper: sources whose latent IS the 8x8 pooled picture (3 channels)
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.random((96, 160, 3)).astype(np.float32), (0, 0), 3)
    img = (img - img.min()) / (img.max() - img.min())
    u8 = (img * 255).astype(np.uint8)
    b2 = dict(b)
    b2["cur_rgb"] = torch.from_numpy(u8)[None]
    b2["bank_rgb"] = torch.from_numpy(np.repeat(u8[None], b["bank"].shape[1], 0))[None]
    pool = torch.nn.functional.avg_pool2d(torch.from_numpy(img).permute(2, 0, 1)[None], 8)
    lat = torch.cat([pool, torch.zeros(1, 1, *pool.shape[-2:])], 1)
    b2["cur"] = lat
    b2["bank"] = lat[:, None].repeat(1, b["bank"].shape[1], 1, 1, 1)
    cvp, rgbp = PG.pano_canvas(_cfg(pg_hw="8x64", warp_space="pixel", canvas_space="pixel", mem_check=False), b2, ph, pw, codec=vae, want_rgb=True)           # --mem-check off = the old z-buffer-winner behaviour
    cvl = PG.pano_canvas(cfl, b2, ph, pw)
    both = ((cvp[:, 4:5] > 0) & (cvl[:, 4:5] > 0)).float()
    pooled = torch.nn.functional.avg_pool2d(rgbp, 8)
    e_geo = float(((pooled - cvl[:, :3]).abs() * both).sum() / (3 * both.sum()))
    e_ctl = float(((torch.roll(pooled, 8, -1) - cvl[:, :3]).abs() * both).sum() / (3 * both.sum()))
    g = lambda x: (x[..., 1:, :-1] - x[..., :-1, :-1]).abs().mean() + (x[..., :-1, 1:] - x[..., :-1, :-1]).abs().mean()  # noqa: E731
    g_pix, g_lat = float(g(rgbp)), float(g(torch.nn.functional.interpolate(cvl[:, :3], scale_factor=8, mode="bilinear")))
    ok("pixel canvas: memory + live land where the latent canvas puts them (pooled pixel canvas = latent canvas, much closer than a shifted control) and are sharper", both.mean() > 0.2 and e_geo < 0.5 * e_ctl and g_pix > 1.3 * g_lat, f"geometry err {e_geo:.4f} vs shifted control {e_ctl:.4f}; gradient pixel {g_pix:.4f} vs upsampled latent {g_lat:.4f}")
    # keep-live
    net = MM.build_net(cfg, "cpu").eval()
    res = {}
    for kl in ("none", "hard", "blend"):
        c2 = _cfg(pg_hw="8x64", warp_space="pixel", canvas_space="pixel", keep_live=kl, keep_live_feather=3)
        torch.manual_seed(0)
        net2 = MM.build_net(c2, "cpu").eval()
        net2.load_state_dict(net.state_dict())
        img_, z_, cond_, _ = PG.paint_pano(net2, vae, c2, b, "cpu")
        res[kl] = (img_, z_, cond_, c2)
    w1 = PG.keep_live_weight(res["hard"][3], res["hard"][2])
    wb = PG.keep_live_weight(res["blend"][3], res["blend"][2])
    rgb_c = res["hard"][2]["canvas_rgb"]
    ok("keep-live hard: the final image in live cells IS the canvas RGB; none: it is the painted decode", float(((res["hard"][0] - rgb_c).abs() * w1).max()) < 1e-5 and float(w1.sum()) > 0 and float(((res["none"][0] - rgb_c).abs() * w1).max()) > 1e-3)
    ok("keep-live blend: weight 1 deep inside, between 0 and 1 at the live border, 0 outside; re-encoded latent = encode(final image)", float(wb.max()) > 0.9 and bool(((wb > 0) & (wb < 1)).any()) and float(wb.sum()) < float(w1.sum()) and float((res["hard"][1] - TM.encode_circ(vae, res["hard"][0].clamp(0, 1))).abs().max()) < 1e-4)
    # training weight on live cells
    from . import runtime as RT
    lp = RT.build_lpips("alex", "cpu", True)
    outs = []
    for wl in (0.0, 2.0):
        c3 = _cfg(pg_hw="8x64", warp_space="pixel", canvas_space="pixel", w_live=wl)
        torch.manual_seed(1)
        n3 = MM.build_net(c3, "cpu").eval()
        object.__setattr__(n3, "codec", vae)
        cond3, _ = n3.prepare(b)
        torch.manual_seed(2)
        _, logs, *_ = PG.pano_g_loss(n3, None, cond3, b, vae, lp, c3, "cpu", adv_on=False)
        outs.append(logs["g_lat_l1"])
    ok("training: --w-live adds weight on the latent L1 over live canvas cells (the logged latent L1 grows with it)", outs[1] > outs[0], f"{outs[0]:.4f} -> {outs[1]:.4f}")
    # cache + prev-cond + rollout with the pixel canvas
    from . import train as T
    tmp = Path(tempfile.mkdtemp(prefix="painter_pxc_"))
    flags = ["--smoke", "true", "--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--pano-gen", "true", "--g2-ckpt", "x.pt", "--pg-hw", "8x64", "--pg-crop", "16", "--pg-margin", "2", "--occ-cond", "gt", "--prev-cond", "true", "--seq-len", "3", "--w-temporal", "0.1", "--canvas-space", "pixel"]
    ok("training rollout (--seq-len 3, --prev-cond, --w-temporal, pixel canvas + --w-live): runs", T.main(["--smoke", "true", "--out", str(tmp), "--steps", "2", "--gan-start", "1", "--arm", "pano"] + flags[2:]) == 0)
    ck = __import__("torch").load(tmp / "latest.pt", map_location="cpu", weights_only=False)
    ok("the choice is stored in the checkpoint cfg", ck["cfg"].get("canvas_space") == "pixel")
    from .config import parse
    c4, _ = parse(flags + ["--canvas-space", "pixel"])
    RT.load_into(MM.build_net(c4, "cpu"), ck["model"], dict(ck["cfg"], canvas_space="latent"), c4, "old")
    ok("a checkpoint trained without --canvas-space (or with latent) keeps latent canvases when loaded", c4.canvas_space == "latent")
    shutil.rmtree(tmp)


def test_mem_check():
    from . import data as D
    from . import model as MM
    cfg = _cfg(pg_hw="8x64", canvas_space="pixel", mem_min_views=1, mem_smooth=9)
    Himg, Wimg, h, w = 96, 160, 12, 20
    fx = 200.0
    K = torch.tensor([[[fx, 0, 80.0], [0, fx, 48.0], [0, 0, 1.0]]])
    Rc = torch.tensor([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])                          # camera z = ego x (forward), x = -y, y = -z
    def cam(px):
        T = torch.eye(4); T[:3, :3] = Rc; T[0, 3] = px
        return T
    H8, W8 = 64, 512
    d = PI.pano_dirs(H8, W8).reshape(1, 3, -1)
    wall = 20.0                                                                           # a fronto-parallel wall at x = 20 m
    R0 = torch.where(d[:, 0] > 0.3, wall / d[:, 0].clamp(min=0.3), torch.full_like(d[:, 0], 90.0))
    P = d * R0[:, None]
    T = torch.stack([cam(0.0), cam(-5.0), cam(-10.0), cam(-14.0)])[None]
    good = lambda px: torch.full((1, h, w), wall - px)                                  # noqa: E731  the true depth of the wall seen from x = px
    depth = torch.cat([good(0.0)[:, None], good(-5.0)[:, None], torch.full((1, 1, h, w), 45.0), good(-14.0)[:, None]], 1)
    ages = torch.tensor([[0.5, 1.0, 1.4]])
    sel, acc, err, q, anyacc, grids = PG.select_sources(cfg, P, R0, T, K, depth, ages, torch.zeros(1, H8 * W8).long(), Himg, Wimg, W8)
    inside_fov = acc[:, 1].reshape(H8, W8)
    ok("mem-check: a frame with the WRONG depth (45 m for a wall at 30 m) is rejected everywhere, consistent frames are accepted", float(acc[:, 2].float().sum()) == 0 and float(acc[:, 1].float().sum()) > 500 and float(acc[:, 3].float().sum()) > 500, f"accepted pixels per frame {[int(acc[0, k].sum()) for k in range(4)]}")
    # live frame (index 0) is accepted where consistent; the winner marking lets the live frame in even when its own depth is off
    sel0, acc0, *_ = PG.select_sources(cfg, P, R0, T, K, depth.clone().index_fill_(1, torch.tensor([0]), 99.0), ages, torch.zeros(1, H8 * W8).long(), Himg, Wimg, W8)
    ok("mem-check: the live frame passes as z-buffer winner even with an off depth, memory needs consistency", float(acc0[:, 0].float().sum()) > 500)
    # footprint: a far, coarse view is refused
    tight = _cfg(pg_hw="8x64", canvas_space="pixel", mem_min_views=1, mem_max_footprint=0.05)
    _, acc_f, *_ = PG.select_sources(tight, P, R0, T, K, depth, ages, torch.zeros(1, H8 * W8).long(), Himg, Wimg, W8)
    ok("mem-check: --mem-max-footprint rejects too coarse sources", float(acc_f[:, 1:].float().sum()) == 0)
    far = _cfg(pg_hw="8x64", canvas_space="pixel", mem_min_views=1, mem_max_dist=10.0)
    _, acc_d, *_ = PG.select_sources(far, P, R0, T, K, depth, ages, torch.zeros(1, H8 * W8).long(), Himg, Wimg, W8)
    ok("mem-check: --mem-max-dist rejects points farther than the limit", float(acc_d[:, 1:].float().sum()) == 0)
    # source map: piecewise constant after the majority filter
    g = torch.Generator().manual_seed(0)
    noisy = torch.where(torch.rand(sel.shape, generator=g) < 0.2, torch.randint(0, 4, sel.shape, generator=g), sel)         # a salt-and-pepper source map
    maj = PG._majority(noisy, torch.ones_like(anyacc), H8, W8, 9, 4).reshape(H8, W8)
    ch = float((maj[:, 1:] != maj[:, :-1]).float().mean())
    ch_raw = float((noisy.reshape(H8, W8)[:, 1:] != noisy.reshape(H8, W8)[:, :-1]).float().mean())
    ok("mem-check: the majority filter turns a speckled source map into (nearly) piecewise-constant regions", ch < 0.2 * ch_raw, f"source changes per pixel pair {ch:.4f} (speckled {ch_raw:.4f})")
    # end to end: canvas with check on is a SUBSET of the latent canvas cells and its memory cells are fewer than with the check off; texture of the live part unchanged
    vae = MM.Vae("x", None, stub=True)
    c_on, c_off = _cfg(pg_hw="8x64", canvas_space="pixel", mem_check=True), _cfg(pg_hw="8x64", canvas_space="pixel", mem_check=False)
    bb = D.to_device(torch.utils.data.default_collate([PG.PanoSynth(c_on, 32).get(0, 1)]), "cpu")
    ph, pw = c_on.pano_lat_hw
    cv_on, rgb_on = PG.pano_canvas(c_on, bb, ph, pw, codec=vae, want_rgb=True)
    cv_off, _ = PG.pano_canvas(c_off, bb, ph, pw, codec=vae, want_rgb=True)
    mem_on = float(((cv_on[:, 4:5] > 0) & (cv_on[:, 5:6] > 0)).float().mean())
    mem_off = float(((cv_off[:, 4:5] > 0) & (cv_off[:, 5:6] > 0)).float().mean())
    live_on = float(((cv_on[:, 4:5] > 0) & (cv_on[:, 5:6] < 1e-6)).float().sum())
    live_off = float(((cv_off[:, 4:5] > 0) & (cv_off[:, 5:6] < 1e-6)).float().sum())
    lo = ((cv_off[:, 4:5] > 0) & (cv_off[:, 5:6] < 1e-6)).float()
    ln = ((cv_on[:, 4:5] > 0) & (cv_on[:, 5:6] < 1e-6)).float()
    _, rgb_off = PG.pano_canvas(c_off, bb, ph, pw, codec=vae, want_rgb=True)
    px = torch.nn.functional.interpolate(lo, scale_factor=8, mode="nearest")
    ok("mem-check on: the LIVE region equals the live region with the check off (every live cell kept, same pixels, same latents; no margin / mean fill / depth test on the live frame)", float((lo * (1 - ln)).sum()) == 0 and float(((rgb_on - rgb_off).abs() * px).max()) < 1e-5 and float(((cv_on[:, :4] - cv_off[:, :4]).abs() * lo).max()) < 1e-4, f"live cells off {float(lo.sum()):.0f} on {float(ln.sum()):.0f}")
    ok("mem-check on vs off (synthetic scene whose bank depths are inconsistent): fewer memory cells with the check, live cells kept, confidence channel written", mem_on < mem_off and live_on >= 0.8 * live_off and float(cv_on[:, -1].max()) <= 1.0, f"memory cells {mem_on:.2f} vs {mem_off:.2f}, live {live_on:.0f} vs {live_off:.0f}")


class _ColourCodec:
    """a colour-preserving stand-in for TAESD (8x8 block means in the first 3 latent channels): lets the smoke measure colour statistics through the cache"""

    def encode(self, img):
        z = torch.nn.functional.avg_pool2d(img.float(), 8)
        return torch.cat([z, torch.zeros_like(z[:, :1])], 1)

    def decode(self, z):
        return torch.nn.functional.interpolate(z[:, :3].float(), scale_factor=8, mode="nearest")


def _run_runaway(sat=1.05, rot_deg=0.0, tint=False, **kw):
    """40 frames of a camera yawing one cell per frame (live region fixed in pano coordinates, 3-frame cache) with a stub painter that continues the context's colour and then multiplies the chroma by `sat` and rotates the hue by `rot_deg`.
    -> (side chroma series, reference chroma, PaintCache, hue-shift series in degrees vs the live reference)"""
    import math
    from .paintcache import chroma, fill_invalid, rotate_hue, scale_chroma
    base_kw = dict(pc_context="all", pc_orphan_r=0, pc_junk_gate=False)
    base_kw.update(kw)
    cfg = _cfg(pg_hw="8x64", warp_space="pixel", pc_frames=3, pc_keep="blend", pc_feather=1, pc_edge_px=0, pc_occl=False, **base_kw)
    codec = _ColourCodec()
    pc = PaintCache(cfg, codec=codec)
    H8, W8 = 8 * 8, 8 * 64
    up = lambda x: torch.nn.functional.interpolate(x.float(), scale_factor=8, mode="nearest")  # noqa: E731
    jj = torch.arange(W8).float()
    bias = torch.tensor([0.58, 0.5, 0.44]).view(3, 1, 1) if tint else torch.full((3, 1, 1), 0.5)
    world = lambda shift: (bias + 0.28 * torch.stack([torch.sin((jj + shift) / 23.0), torch.sin((jj + shift) / 31.0 + 2), torch.sin((jj + shift) / 41.0 + 4)])[:, None, :]).clamp(0, 1).expand(3, H8, W8)  # noqa: E731
    ref_img = world(0)[None, :, :, :8 * 12]
    _, _, rcb, rcr = chroma(ref_img)
    from .paintcache import mean_hue
    ref_ang = mean_hue(rcb, rcr)[0]
    ch_series, hue_series = [], []
    for t in range(40):
        b = _fake_b(_Rz(2 * math.pi * 1 / 64), o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
        b["bank_valid"] = torch.tensor([[t > 0]])
        rgb = torch.full((1, 3, H8, W8), 0.5)
        rgb[:, :, :, :8 * 12] = world(8 * t)[None][:, :, :, :8 * 12]
        cv = torch.zeros(1, 8, 8, 64)
        cv[:, :4] = codec.encode(rgb); cv[:, 4, :, :12] = 1.0; cv[:, 6, :, :12] = 0.3; cv[:, 7, :, :12] = 1.0
        cv[:, :4] = cv[:, :4] * cv[:, 4:5]
        pc.t = 0.5 * t
        out = pc.compose(b, cv, None, rgb=rgb)
        base = codec.decode(out[:, :4])
        painted = fill_invalid(base, up(out[:, 4:5]))
        painted = scale_chroma(painted, sat)
        if rot_deg:
            painted = rotate_hue(painted, math.radians(rot_deg))
        zf = pc.finish(codec.encode(painted))
        img = codec.decode(zf)
        c, _, cb, cr = chroma(img[..., 8 * 14:])
        ch_series.append(float(c.mean()))
        d = mean_hue(cb, cr)[0] - ref_ang
        hue_series.append(abs(math.degrees((d + math.pi) % (2 * math.pi) - math.pi)))
    return ch_series, float(chroma(ref_img)[0].mean()), pc, hue_series


class _OverlapCodec(_ColourCodec):
    """encoder with overlapping context (9 x 9 box blur before the 8 x 8 pooling), like a real conv encoder"""

    def encode(self, img):
        x = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(img.float(), (4, 4, 4, 4), mode="replicate"), 9, stride=1)
        return super().encode(x)


def test_context_device_junk():
    import inspect
    from . import data as D
    from .paintcache import chroma
    codec = _ColourCodec()
    # (1) every tensor created in the cache / warp / pixel-canvas code is created with an explicit device (CUDA safety): record factory calls without device=
    offenders = []
    names = ["zeros", "ones", "full", "arange", "eye", "tensor", "rand", "randn", "linspace", "empty"]
    orig = {n: getattr(torch, n) for n in names}
    allowed = {"reset", "_advance"}                                                      # CPU pose bookkeeping (moved with .to(dev) where used)
    watch = {"paintcache.py", "temporal.py"}
    watch_fn = {"_pixel_canvas", "select_sources", "_majority", "live_priority", "pano_canvas", "keep_live_weight", "live_cells"}
    def wrap(n):
        def f(*a, **k):
            fr = inspect.currentframe().f_back
            fn, name = fr.f_code.co_filename, fr.f_code.co_name
            if "device" not in k and ((fn.split("/")[-1] in watch and name not in allowed) or name in watch_fn):
                offenders.append((fn.split("/")[-1], name, n))
            return orig[n](*a, **k)
        return f
    for n in names:
        setattr(torch, n, wrap(n))
    try:
        cfg = _cfg(pg_hw="8x64", warp_space="pixel", canvas_space="pixel", pc_context="gen0", pc_orphan_r=3, pc_junk_gate=True)
        pc = PaintCache(cfg, codec=codec)
        for t in range(3):
            b = _fake_b(_Rz(2 * math.pi / 64), o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5)); b["bank_valid"] = torch.tensor([[t > 0]])
            rgb = torch.full((1, 3, 64, 512), 0.5); cv = torch.zeros(1, 8, 8, 64); cv[:, 4, :, :12] = 1.0; cv[:, 6, :, :12] = 0.3
            pc.t = 0.5 * t
            pc.compose(b, cv, None, rgb=rgb)
            pc.finish(torch.randn(1, 4, 8, 64))
        c_on = _cfg(pg_hw="8x64", canvas_space="pixel", mem_check=True)
        bb = D.to_device(torch.utils.data.default_collate([PG.PanoSynth(c_on, 32).get(0, 1)]), "cpu")
        PG.pano_canvas(c_on, bb, 8, 64, codec=codec, want_rgb=True)
    finally:
        for n in names:
            setattr(torch, n, orig[n])
    ok("device safety: every tensor created by the cache / warp / pixel canvas code carries an explicit device (only the CPU pose bookkeeping does not)", not offenders, str(sorted(set(offenders))[:6]))
    # (2) --pc-context gen0 hides cached paint (generation >= 1) from the model but still displays it
    res = {}
    for ctx in ("all", "gen0"):
        c2 = _cfg(pg_hw="8x64", warp_space="pixel", pc_context=ctx, pc_orphan_r=0, pc_junk_gate=False, pc_frames=4)
        q = PaintCache(c2, codec=codec)
        b0 = _fake_b(None); b0["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)
        rgb = torch.full((1, 3, 64, 512), 0.5); cv = torch.zeros(1, 8, 8, 64); cv[:, 4, :, :12] = 1.0; cv[:, 6, :, :12] = 0.3
        q.t = 0.0; q.compose(b0, cv, None, rgb=rgb); q.finish(torch.randn(1, 4, 8, 64))
        q.t = 0.5
        o = q.compose(_fake_b(None, o_prev=(0.0, 0, 1.5), o_cur=(0.0, 0, 1.5)), cv, None, rgb=rgb)
        res[ctx] = (float(o[:, 4].sum()), float((q.pending["filled"] > 0).float().sum()))
    ok("pc-context gen0: cached generation >= 1 paint is displayed (filled) but hidden from the model's canvas; 'all' shows it", res["gen0"][0] < res["all"][0] and res["gen0"][1] == res["all"][1] and res["gen0"][0] <= 12 * 8 + 1, f"canvas valid cells {res['gen0'][0]:.0f} (gen0) vs {res['all'][0]:.0f} (all); displayed {res['gen0'][1]:.0f}")
    # (3) orphans (paint with no real context within --pc-orphan-r cells) and junk (out-of-range decode) are not cached
    c3 = _cfg(pg_hw="8x64", warp_space="pixel", pc_context="gen0", pc_orphan_r=3, pc_junk_gate=True)
    q = PaintCache(c3, codec=codec)
    b0 = _fake_b(None); b0["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)
    rgb = torch.full((1, 3, 64, 512), 0.5); cv = torch.zeros(1, 8, 8, 64); cv[:, 4, :, :12] = 1.0; cv[:, 6, :, :12] = 0.3
    q.t = 0.0; q.compose(b0, cv, None, rgb=rgb)
    z = torch.full((1, 4, 8, 64), 0.5); z[:, :3, :, 16:18] = 3.0                          # cells 16, 17 decode to values far above 1: junk
    q.finish(z)
    own = q.entries[0]["own"][0, 0, 0]
    ok("orphan / junk gate: paint within 3 cells of real context is cached; farther paint (nothing real nearby: the model invents things) and out-of-range junk cells are not", float(own[13]) == 1.0 and float(own[40]) == 0.0 and float(own[16]) == 0.0 and float(own[17]) == 0.0 and q.stats[-1]["orphan_share"] > 0 and q.stats[-1]["junk_share"] > 0, f"own[13] {float(own[13])}, own[40] {float(own[40])}, own[16] {float(own[16])}")
    # (4) live cells do not depend on memory next to them, with the check on or off, even with an encoder that sees context
    oc = _OverlapCodec()
    c_on, c_off = _cfg(pg_hw="8x64", canvas_space="pixel", mem_check=True), _cfg(pg_hw="8x64", canvas_space="pixel", mem_check=False)
    bb = D.to_device(torch.utils.data.default_collate([PG.PanoSynth(c_on, 32).get(0, 1)]), "cpu")
    cv_on, rgb_on = PG.pano_canvas(c_on, bb, 8, 64, codec=oc, want_rgb=True)
    cv_off, rgb_off = PG.pano_canvas(c_off, bb, 8, 64, codec=oc, want_rgb=True)
    lo = ((cv_off[:, 4:5] > 0) & (cv_off[:, 5:6] < 1e-6)).float()
    ln = ((cv_on[:, 4:5] > 0) & (cv_on[:, 5:6] < 1e-6)).float()
    ok("live cells: bit-equal latents with --mem-check on and off for an encoder with overlapping context (live cells are encoded from the live camera alone)", float(lo.sum()) > 0 and float((lo * (1 - ln)).sum()) == 0 and float(((cv_on[:, :4] - cv_off[:, :4]).abs() * lo).max()) == 0.0, f"{float(lo.sum()):.0f} live cells")


def test_colour_runaway():
    from .paintcache import chroma, fill_invalid
    # live priority (majority filter must not override live pixels)
    acc = torch.zeros(1, 3, 10, dtype=torch.bool); acc[:, 0, 3] = True; acc[:, 1, :] = True
    maj = torch.ones(1, 10, dtype=torch.long)
    ok("live priority: pixels the live frame accepts are never switched to a memory frame by the majority filter", int(PG.live_priority(maj, acc)[0, 3]) == 0 and int(PG.live_priority(maj, acc)[0, 4]) == 1)
    # invalid pixels never become colour
    img = torch.zeros(1, 3, 16, 64); img[:, 0] = 0.9; v = torch.zeros(1, 1, 16, 64); v[..., :20] = 1.0
    f = fill_invalid(img, v)
    ok("fill_invalid: empty pixels take the colour of valid neighbours (not grey / black), 0.5 only where nothing valid is near", float((f[:, 0, :, 20:34] - 0.9).abs().max()) < 1e-5 and float(f[:, 0, :, 40].mean()) == 0.5)
    s_free, ref, pc_free, _ = _run_runaway(pc_color_anchor=False, pc_max_gen=99, pc_hue_deg=0.0)
    s_safe, _, pc_safe, _ = _run_runaway(pc_color_anchor=True, pc_max_gen=3, pc_context="all")
    print("   side chroma over 40 frames (reference live chroma %.4f): unsafeguarded last %.4f max %.4f | anchored+gen-limited last %.4f max %.4f" % (ref, s_free[-1], max(s_free), s_safe[-1], max(s_safe)))
    ok("colour runaway: a painter that adds 5 % saturation grows without bound under the cache WITHOUT the safeguards", s_free[-1] > 1.8 * s_free[5] and s_free[-1] > s_free[20] > s_free[10], f"{s_free[5]:.3f} -> {s_free[10]:.3f} -> {s_free[20]:.3f} -> {s_free[-1]:.3f}")
    ok("colour runaway: with the colour anchor + generation limit the chroma stays bounded (<= 1.3 x the real camera chroma, and no growth trend over 40 frames)", max(s_safe[5:]) < 1.3 * ref and s_safe[-1] < 0.6 * s_free[-1] and s_safe[-1] < 1.2 * max(s_safe[:10]), f"max {max(s_safe):.3f} vs reference {ref:.3f}")
    gens = [int(e["gen"][e["own"] > 0].max()) for e in pc_free.entries if float(e["own"].sum()) > 0]
    gens_s = [int(e["gen"][e["own"] > 0].max()) for e in pc_safe.entries if float(e["own"].sum()) > 0]
    e0 = _run_gen_first()
    ok("generations: real cells are 0, the first painting next to real context is 1; later paint next to cache cells counts up; owned cells never exceed --pc-max-gen", e0 == (0, 1) and max(gens) >= 2 and max(gens_s) <= 3, f"first frame (real, painted) = {e0}, unsafeguarded max owned gen {max(gens)}, limited {max(gens_s)}")
    ok("generation histogram is reported per frame", len(pc_safe.stats[-1]["gen_hist"]) == 5 and "anchor_gain" in pc_safe.stats[-1] and "anchor_hue_deg" in pc_safe.stats[-1])


def test_hue_anchor():
    """unit test of the hue anchor (the closed-loop hue measurement on a tiny stub pano is too noisy to assert on): new paint whose hue is rotated 40 deg away from the real-camera reference is rotated back to within --pc-hue-deg"""
    import math
    from .paintcache import chroma, mean_hue, rotate_hue
    codec = _ColourCodec()
    res = {}
    for deg in (10.0, 0.0):
        cfg = _cfg(pg_hw="8x64", warp_space="pixel", pc_hue_deg=deg, pc_color_anchor=True)
        pc = PaintCache(cfg, codec=codec)
        jj = torch.arange(512).float()
        tint = torch.tensor([0.6, 0.5, 0.42]).view(1, 3, 1, 1)
        ref = (tint + 0.1 * torch.sin(jj / 17.0).view(1, 1, 1, -1)).clamp(0, 1).expand(1, 3, 64, 512).clone()
        img = ref.clone()
        img[..., 8 * 20:] = rotate_hue(ref[..., 8 * 20:], math.radians(40.0))               # new paint, hue rotated 40 degrees
        seen = torch.zeros(1, 1, 8, 64); seen[..., :12] = 1.0
        newc = torch.zeros(1, 1, 8, 64); newc[..., 20:] = 1.0
        z, gain, hue = pc._anchor(codec.encode(img), newc, torch.zeros_like(seen), seen, torch.zeros_like(seen))
        out = codec.decode(z)
        _, _, cb, cr = chroma(out)
        _, _, rb, rr = chroma(ref)
        a_new = mean_hue(cb[..., 8 * 20:], cr[..., 8 * 20:])[0]
        a_ref = mean_hue(rb[..., :8 * 12], rr[..., :8 * 12])[0]
        d = abs(math.degrees((a_new - a_ref + math.pi) % (2 * math.pi) - math.pi))
        res[deg] = (d, hue)
    ok("hue anchor: new paint rotated 40 deg away from the real-camera hue is corrected to within --pc-hue-deg (10); with 0 (off) it is left alone", res[10.0][0] < 13.0 and res[0.0][0] > 30.0 and abs(res[10.0][1]) > 20, f"shift {res[10.0][0]:.1f} deg (anchor on, correction {res[10.0][1]:.1f} deg) vs {res[0.0][0]:.1f} deg (off)")


def _run_gen_first():
    cfg = _cfg(pg_hw="8x64", warp_space="pixel", pc_frames=3)
    pc = PaintCache(cfg, codec=_ColourCodec())
    b = _fake_b(None); b["bank_valid"] = torch.zeros(1, 1, dtype=torch.bool)
    rgb = torch.full((1, 3, 64, 512), 0.5); cv = torch.zeros(1, 8, 8, 64); cv[:, 4, :, :12] = 1.0; cv[:, 6, :, :12] = 0.3
    pc.t = 0.0
    pc.compose(b, cv, None, rgb=rgb)
    pc.finish(torch.randn(1, 4, 8, 64))
    g = pc.entries[0]["gen"]
    return int(g[..., :12].max()), int(g[..., 40:].min())


def test_drive():
    base = ["--smoke", "true", "--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--pano-gen", "true", "--g2-ckpt", "x.pt", "--pg-hw", "8x64", "--pg-crop", "16", "--pg-margin", "2", "--occ-cond", "gt", "--res", "96x160", "--drive-interp-fps", "0"]
    from .config import parse
    tmp = Path(tempfile.mkdtemp(prefix="painter_pc_"))
    res = {}
    for tag, extra in (("off", []), ("on", ["--paint-cache", "true", "--pc-compare", "true"]), ("on_prev", ["--paint-cache", "true", "--pc-compare", "true", "--prev-cond", "true", "--pc-keep", "blend", "--pc-noise", "fresh"])):
        torch.manual_seed(0)
        cfg, _ = parse(base + extra + ["--out", str(tmp / tag)])
        device = "cpu"
        net = M.build_net(cfg, device).eval()
        vae = RT.build_vae(cfg, device)
        from . import data as D
        ds = D.build(cfg, "val") if not cfg.pano_gen else PG.build(cfg, "val")
        res[tag] = DV.drive_main(cfg, net, vae, ds, cfg.out, tag, device, 0)
    ok("drive_video: cache off still runs; json keeps the old keys and has no paint_cache block", "paint_cache" not in res["off"] and "flicker_mean" in res["off"]["summary"])
    pcj = res["on"]["paint_cache"]
    hd = pcj["headline"]
    fs = sorted(p.name for p in (tmp / "on").glob("on_drive_*.mp4"))
    ok("drive_video: cache on + --pc-compare: json has shares, mean age, headline for cached and independent; side-by-side videos written", set(pcj["share_mean"]) == {"live", "cache", "old_memory", "new"} and abs(sum(pcj["share_mean"].values()) - 1) < 1e-6
       and hd["static_change_pixel_cached"] is not None and hd["static_change_latent_independent"] is not None and "on_drive_cmp_forward.mp4" in fs and "on_drive_cmp_strip.mp4" in fs and "lpips_forward_mean" in res["on"]["summary"], f"shares {pcj['share_mean']}, age {pcj['cache_age_mean_s']}")
    ok("drive_video: with --prev-cond + blend + fresh noise it also runs end to end", "headline" in res["on_prev"]["paint_cache"])
    print("   headline (stub weights, synthetic poses):", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in hd.items() if k != "note"}))
    shutil.rmtree(tmp)


def test_warp_check():
    from . import warp_check as WC
    tmp = Path(tempfile.mkdtemp(prefix="painter_wc_"))
    argv = ["--smoke", "true", "--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--pano-gen", "true", "--g2-ckpt", "x.pt", "--pg-hw", "8x64", "--res", "96x160", "--occ-cond", "gt", "--out", str(tmp), "--wc-k", "0", "--wc-len", "2"]
    ok("warp_check.py runs end to end on the synthetic scene (no-occ and occ ranges, 5 methods) and writes PNGs + json", WC.main(argv) == 0 and len(list(tmp.glob("*.png"))) == 8 and (tmp / "warp_check_k0_L2.json").exists())
    shutil.rmtree(tmp)


def test_canvas_check():
    from . import canvas_check as CC
    tmp = Path(tempfile.mkdtemp(prefix="painter_cc_"))
    argv = ["--smoke", "true", "--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--pano-gen", "true", "--g2-ckpt", "x.pt", "--pg-hw", "8x64", "--res", "96x160", "--out", str(tmp), "--cc-k", "0", "--cc-n", "2"]
    ok("canvas_check.py runs end to end (latent vs pixel canvas on live / memory cells, forward LPIPS with / without keep-live)", CC.main(argv) == 0 and (tmp / "canvas_check.json").exists() and "forward_lpips_keep_live" in json.load(open(tmp / "canvas_check.json"))[0])
    shutil.rmtree(tmp)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for f in (test_yaw, test_prio_live, test_translation_origin, test_mobile_and_keep, test_noise, test_static_flicker, test_pixel_space, test_pixel_canvas, test_mem_check, test_colour_runaway, test_hue_anchor, test_context_device_junk, test_drive, test_warp_check, test_canvas_check):
        f()
    print("ALL PAINT-CACHE SMOKE CHECKS PASSED")
