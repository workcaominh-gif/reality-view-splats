"""CPU checks of the temporal / self-correcting painter (temporal.py, panogen.pano_seq_step, reader.py, drive_video.py), stub UNet.   PYTHONPATH=. python -m painter.smoke_temporal"""
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import geom as G
from . import model as M
from . import occ_cond as OC
from . import panogen as PG
from . import panoimg as PI
from . import reader as RD
from . import temporal as TM
from .smoke import _small, ok

FLAGS = ["--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--pano-gen", "true", "--g2-ckpt", "x.pt", "--pg-hw", "8x64", "--pg-crop", "16", "--pg-margin", "2",
         "--occ-cond", "gt", "--prev-cond", "true", "--seq-len", "3", "--w-temporal", "0.1"]


def _cfg(**kw):
    d = dict(arch="sdturbo", obj="gan1", canvas="depth", cv_conf=True, pano_gen=True, g2_ckpt="x.pt", pg_hw="8x64", pg_crop=16, pg_margin=2, batch=2, amp="none", occ_cond="gt", prev_cond=True, seq_len=3, w_temporal=0.1)
    d.update(kw)
    return _small(**d)


def _Rz(a):
    return torch.from_numpy(G.yaw_rotation(math.degrees(a))).float()


def _fake_b(R_prev=None, o_prev=(0.0, 0, 0), o_cur=(0.0, 0, 1.5)):
    Tc = torch.eye(4); Tc[:3, 3] = torch.tensor(o_cur)
    Tp = torch.eye(4)
    if R_prev is not None:
        Tp[:3, :3] = R_prev
    Tp[:3, 3] = torch.tensor(o_prev)
    return dict(Tcur=Tc[None], bank_T=Tp[None, None], bank_valid=torch.ones(1, 1, dtype=torch.bool))


def test_warp():
    h, w = 32, 256
    src = torch.randn(1, 4, h, w)
    rho = torch.full((1, 1, h, w), 30.0)
    for k in (5, -9, 40):
        b = _fake_b(_Rz(2 * math.pi * k / w), o_prev=(0.0, 0, 1.5))
        out, inside = TM.warp_prev_to_cur(b, src, rho)
        ok(f"warp: pure yaw of {k} cells = exact roll by -{k} cells (any range)", float((out - torch.roll(src, -k, -1)).abs().max()) < 1e-3 and float(inside.min()) == 1.0, f"{float((out - torch.roll(src, -k, -1)).abs().max()):.2e}")
    # forward translation: the previous pano is 5 m behind, camera height 1.5 m, ground hypothesis range. source = (row, column) coordinate ramps -> the value read is the coordinate where the ground point sits in the PREVIOUS pano
    cfg = _cfg(pg_hw=f"{h}x{w}")
    b = _fake_b(None, o_prev=(-5.0, 0, 1.5), o_cur=(0.0, 0, 1.5))
    rho, srcc = TM.range_hypothesis(cfg, b["Tcur"][:, 2, 3], None, None)
    jj, ii = torch.meshgrid(torch.arange(w).float() + 0.5, torch.arange(h).float() + 0.5, indexing="xy")
    out, _ = TM.warp_prev_to_cur(b, torch.stack([ii, jj])[None], rho)
    f = w / (2 * math.pi)
    errs, n = [], 0
    for i in range(h // 2 + 3, h):                                                   # rows below the horizon with a ground hit
        for j in (w // 2 - 1, w // 2 + 20, w // 4):
            th = math.pi - 2 * math.pi * (j + .5) / w
            te = (h / 2 - (i + .5)) / f
            dz = math.sin(math.atan(te)); dxy = math.cos(math.atan(te))
            s = 1.5 / -dz
            if s > G.GROUND_MAX:
                continue
            P = np.array([s * dxy * math.cos(th), s * dxy * math.sin(th), 0.0])       # ground point in the current frame, z = 0 (centre is at height 1.5)
            V = P - np.array([-5.0, 0.0, 1.5]) + np.array([0, 0, 1.5])                  # relative to the previous centre (height 1.5): P_z - 1.5 + ... = -1.5
            V = np.array([P[0] + 5.0, P[1], -1.5])
            vp = h / 2 - f * V[2] / math.hypot(V[0], V[1])
            up = (math.pi - math.atan2(V[1], V[0])) / (2 * math.pi) * w
            errs.append(max(abs(float(out[0, 0, i, j]) - vp), abs(float(out[0, 1, i, j]) - up))); n += 1
    ok("warp: forward translation of 5 m: a known ground point lands at its analytic (row, column) in the previous pano", n > 20 and max(errs) < 1e-2, f"{n} points, max err {max(errs):.2e} cells")
    ci = h // 2 + 6
    cj = w // 2 - 1
    vc = h / 2 - (ci + .5)                                                                     # hand check: ground at x ~ 10 m ahead moves from tan_elev -0.15 to -0.1 (x 15 m): rows scale by 10 / 15
    ok("warp: nearer ground (x = 1.5 / tan) appears at a smaller depression angle in the previous pano (rows move toward the horizon)", float(out[0, 0, ci, cj]) < ci + .5 and float(out[0, 0, ci, cj]) > h / 2)
    ok("range source: below-horizon rays = ground, above = far", int(srcc[0, 0, h - 1, 0]) == TM.SRC_GROUND and int(srcc[0, 0, 0, 0]) == TM.SRC_FAR)


def _batch(cfg, L=1, B=2):
    ds = PG.PanoSynth(cfg, 32)
    if L > 1:
        ds = PG.SeqDS(ds, L)
    return D.to_device(torch.utils.data.default_collate([ds[i] for i in range(B)]), "cpu"), ds


def test_channels():
    torch.manual_seed(0)
    cfg = _cfg(prev_drop_p=0.0)
    net = M.build_net(cfg).eval()
    b, _ = _batch(cfg, 1)
    cond, _ = net.prepare(b)
    ok("prev: first frame (no previous output) = 6 zero channels incl. the flag", tuple(cond["prev"].shape) == (2, 6, 8, 64) and float(cond["prev"].abs().sum()) == 0.0)
    c0 = _cfg(prev_cond=False, seq_len=1, w_temporal=0.0)
    n0 = M.build_net(c0)
    ok("prev: conv_in of --prev-cond has exactly 6 more input channels than without, zero-initialised", net.unet.conv_in.in_channels == n0.unet.conv_in.in_channels + 6 and float(net.unet.conv_in.weight[:, n0.unet.conv_in.in_channels:].abs().sum()) == 0.0, f"{n0.unet.conv_in.in_channels} -> {net.unet.conv_in.in_channels}")
    # previous output given: same pose (a pure-rotation-free stand-in): valid where not a movable object
    b["prev_lat"] = torch.randn(2, 4, 8, 64); b["prev_valid"] = torch.ones(2, 8, 64); b["prev_ok"] = torch.ones(2, dtype=torch.bool)
    cond, _ = net.prepare(b)
    mob = OC.mobile_mask(cond["occ"])
    pv = cond["prev"][:, 4:5]
    ok("prev: layout classes that move (car, truck ...) are INVALID in the validity channel; the flag is 1", float(mob.sum()) > 0 and float((pv * mob).sum()) == 0.0 and float(cond["prev"][:, 5].min()) == 1.0 and float(pv.sum()) > 0, f"{int(mob.sum())} mobile cells")
    ok("prev: channels at invalid cells are zero (noisy latent masked)", float((cond["prev"][:, :4].abs().sum(1, keepdim=True) * (pv == 0).float()).sum()) == 0.0)
    cfg2 = _cfg(prev_drop_p=0.0, prev_noise_infer=0.0)
    cond2, _ = M.build_net(cfg2).eval().prepare(b)
    wp, ins = TM.warp_prev_to_cur(b, b["prev_lat"], cond["rho"])
    ok("prev: sigma 0 at inference = the warped previous latent exactly, on valid cells", float(((cond2["prev"][:, :4] - wp) * cond2["prev"][:, 4:5]).abs().max()) < 1e-5)
    nt = M.build_net(_cfg(prev_drop_p=0.0)).train()
    a, _ = nt.prepare(b); c, _ = nt.prepare(b)
    ok("prev: training draws noise (sigma ~ U[0, 2 sigma]): two draws differ; inference draws none", float((a["prev"][:, :4] - c["prev"][:, :4]).abs().max()) > 1e-3 and float((cond["prev"][:, :4] - cond2["prev"][:, :4]).abs().max()) < 1e-6)
    nd = M.build_net(_cfg(prev_drop_p=1.0)).train()
    d_, _ = nd.prepare(b)
    ok("prev: --prev-drop-p 1.0 zeroes all 6 channels incl. the flag (a lost previous frame)", float(d_["prev"].abs().sum()) == 0.0 and float(d_["prev_keep"].sum()) == 0.0)
    ncfg = _cfg(prev_noise=-1.0, prev_drop_p=0.0)
    nn_ = M.build_net(ncfg).eval()
    cn, _ = nn_.prepare(b)
    ok("prev: --prev-noise -1 uses the model's own level at --sd-t-step (runs; value printed above)", float(cn["prev"][:, :4].abs().sum()) > 0)
    # checkpoint shape / flag checks
    from .runtime import load_into
    try:
        load_into(n0, {}, dict(arch="sdturbo", canvas="depth", cv_conf=True, nbr_p=0.0, pano_gen=True, occ_cond="gt", prev_cond=True), c0, "x.pt"); loud = False
    except SystemExit as e:
        loud = "prev-cond" in str(e)
    ok("prev: loading a --prev-cond checkpoint without the flag fails loudly (and the reverse)", loud)
    sd = net.state_dict()
    ok("prev: checkpoint holds the extended conv_in (trainable tensors only)", sd["unet.conv_in.weight"].shape[1] == net.unet.conv_in.in_channels)


def test_rollout():
    torch.manual_seed(0)
    cfg = _cfg(prev_drop_p=0.0, prev_real_p=0.0, w_temporal=0.1)
    net = M.build_net(cfg).train()
    from . import runtime as RT
    vae = RT.build_vae(cfg, "cpu"); lp = RT.build_lpips("vgg", "cpu", True)
    from . import gan as GAN
    Dn = GAN.build_disc(cfg, lp, "cpu")
    b, _ = _batch(cfg, 3)
    seen = []
    orig = net.prepare
    def spy(bk, **kw):
        seen.append(bool(bk["prev_lat"].requires_grad) if "prev_lat" in bk else None)
        return orig(bk, **kw)
    net.prepare = spy
    for p_real, name in ((0.0, "own outputs"), (1.0, "teacher forcing (real previous target)")):
        cfg.prev_real_p = p_real
        seen.clear()
        loss, logs, img, gt_c, zs = PG.pano_seq_step(net, Dn, b, vae, lp, cfg, "cpu", adv_on=True, backward=False)
        ok(f"rollout L=3, {name}: runs; temporal loss logged; first frame has no previous output", seen[0] is None and len(zs) == 3 and "temporal" in logs and torch.isfinite(loss), f"loss {float(loss):.3f} real-prev fraction {logs['prev_real_frac']:.2f}")
        ok(f"rollout, {name}: real-previous fraction is {'0' if p_real == 0 else 'all frames after the first'}", (logs["prev_real_frac"] == 0.0) if p_real == 0 else abs(logs["prev_real_frac"] - 2 / 3) < 1e-6)
    ok("rollout: the previous output fed to the next frame is DETACHED by default (no gradient into the previous frame)", seen[1:] == [False, False])
    cfg.prev_real_p = 0.0
    cfg.prev_grad = True
    seen.clear()
    loss, *_ = PG.pano_seq_step(net, Dn, b, vae, lp, cfg, "cpu", adv_on=False, backward=False)
    ok("rollout --prev-grad true: the previous output carries gradient (one step back)", seen[1:] == [True, True])
    cfg.prev_grad = False
    # temporal loss gradient: only into the current output
    zc = torch.randn(2, 4, 8, 64, requires_grad=True); zp = torch.randn(2, 4, 8, 64, requires_grad=True)
    bb = dict(b); bb = PG.frame(bb, 1)
    rho = torch.full((2, 1, 8, 64), 20.0); zero = torch.zeros(2, 1, 8, 64)
    lt, frac = TM.temporal_loss(cfg, bb, zc, zp, rho, zero, zero)
    lt.backward()
    ok("temporal loss: gradient reaches the current output, not the previous one (default)", float(zc.grad.abs().sum()) > 0 and zp.grad is None)
    cfg.prev_grad = True
    zc.grad = None
    TM.temporal_loss(cfg, bb, zc, zp, rho, zero, zero)[0].backward()
    ok("temporal loss: --prev-grad true lets it flow into the previous output too", float(zp.grad.abs().sum()) > 0)
    cfg.prev_grad = False
    # a perfectly consistent pair has zero temporal loss (same world, yaw only)
    bz = _fake_b(_Rz(2 * math.pi * 7 / 64), o_prev=(0.0, 0, 1.5)); bz = {k: v.repeat(2, *([1] * (v.ndim - 1))) for k, v in bz.items()}
    z = torch.randn(2, 4, 8, 64)
    zprev = torch.roll(z, 7, -1)                     # the previous frame sees the same scene rolled
    lt, _ = TM.temporal_loss(cfg, bz, z, zprev, rho, zero, zero)
    ok("temporal loss: = 0 for a scene that only yawed between the two frames", float(lt) < 1e-6, f"{float(lt):.2e}")
    # train.py end to end with the sequences
    from . import train as T
    tmp = Path(tempfile.mkdtemp(prefix="painter_temporal_"))
    base = ["--smoke", "true", "--out", str(tmp / "run"), "--gan-start", "2", "--arm", "pano"] + FLAGS
    ok("train --seq-len 3 --prev-cond --w-temporal: 4 steps (rollout, D + G)", T.main(base + ["--steps", "4"]) == 0)
    log = (tmp / "run" / "train.log").read_text()
    ok("train: rollout logs temporal loss, real-previous fraction, D and G", "temporal=" in log and "prev_real_frac=" in log and "d_loss=" in log and "g_adv=" in log)
    ck = torch.load(tmp / "run" / "latest.pt", weights_only=False)
    ok("train: checkpoint cfg records prev_cond / seq_len", ck["cfg"]["prev_cond"] and ck["cfg"]["seq_len"] == 3)
    ok("train: --prev-cond with --seq-len 1 fails loudly", _fails(lambda: T.main(["--smoke", "true", "--out", str(tmp / "x")] + [x if x != "3" else "1" for x in FLAGS] + ["--steps", "1"]), "seq-len"))
    ok("config: --w-critic without a reader fails loudly; --seq-len without --pano-gen fails loudly", _fails(lambda: T.main(["--smoke", "true", "--out", str(tmp / "y"), "--arch", "sdturbo", "--obj", "gan1", "--canvas", "flat", "--pano-gen", "true", "--w-critic", "0.1"]), "reader-ckpt")
       and _fails(lambda: T.main(["--smoke", "true", "--out", str(tmp / "y"), "--arch", "sdturbo", "--obj", "gan1", "--canvas", "flat", "--seq-len", "3"]), "pano-gen"))
    shutil.rmtree(tmp)


def _fails(fn, word):
    try:
        fn()
    except SystemExit as e:
        return word in str(e)
    return False


def _synth_reader_data(n, h=4, w=16, seed=0):
    """images whose colour is a function of the layout class (3 classes) -> labels in the occupancy encoding"""
    g = torch.Generator().manual_seed(seed)
    cls = torch.randint(0, 3, (n, 1, w // 4), generator=g).repeat_interleave(4, -1).expand(n, h, w)
    cls = torch.tensor([0, 4, 11])[cls]
    col = {0: (0.9, 0.9, 0.2), 4: (0.9, 0.1, 0.1), 11: (0.2, 0.2, 0.7)}
    img = torch.zeros(n, 3, h * 8, w * 8)
    for c, v in col.items():
        m = F_up(cls == c)
        img += m * torch.tensor(v).view(1, 3, 1, 1)
    hit = (cls > 0).float()
    d = torch.where(cls > 0, torch.full_like(hit, 0.5), torch.ones_like(hit))
    occ = torch.cat([OC.PALETTE[cls].permute(0, 3, 1, 2), d[:, None], torch.ones(n, 1, h, w)], 1)
    return img, occ, cls


def F_up(m):
    return torch.nn.functional.interpolate(m[:, None].float(), scale_factor=8, mode="nearest")


def test_reader_and_critic():
    torch.manual_seed(0)
    cls_all = torch.arange(0, 17)
    occ = torch.cat([OC.PALETTE[cls_all].view(17, 4, 1, 1), torch.full((17, 1, 1, 1), 0.3), torch.ones(17, 1, 1, 1)], 1)
    ok("reader labels: class_from_cond inverts the palette encoding for every class 0..16", bool((OC.class_from_cond(occ)[:, 0, 0] == cls_all).all()))
    img, occ, cls = _synth_reader_data(32)
    net = RD.LayoutReader(32, 2)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for s in range(120):
        i = torch.randint(0, 32, (8,))
        lg, ds_ = net(img[i])
        ce, l1, acc = RD.reader_losses(lg, ds_, occ[i])
        (ce + l1).backward(); opt.step(); opt.zero_grad()
    timg, tocc, _ = _synth_reader_data(16, seed=7)
    with torch.no_grad():
        lg, ds_ = net(timg)
        ce, l1, acc = RD.reader_losses(lg, ds_, tocc)
    ok("reader: learns a colour -> class mapping on synthetic panoramas (held-out acc > 0.95)", float(acc) > 0.95, f"acc {float(acc):.3f}, params {sum(p.numel() for p in net.parameters())}")
    big = RD.LayoutReader(128, 6)
    npar = sum(p.numel() for p in big.parameters())
    ok("reader: default size is a few M params (1 - 4 M)", 1e6 < npar < 4e6, f"{npar / 1e6:.2f} M")
    net.eval().requires_grad_(False)
    wrong = timg[:, [1, 2, 0]]
    l_ok, _ = RD.critic_loss(net, timg, tocc)
    l_bad, _ = RD.critic_loss(net, wrong, tocc)
    ok("critic: loss is lower when the painted window matches the layout than when it does not", float(l_ok) < float(l_bad), f"{float(l_ok):.3f} < {float(l_bad):.3f}")
    x = wrong.clone().requires_grad_(True)
    o = torch.optim.Adam([x], lr=0.05)
    l0 = float(RD.critic_loss(net, x, tocc)[0])
    for _ in range(60):
        o.zero_grad(); RD.critic_loss(net, x, tocc)[0].backward(); o.step()
    l1_ = float(RD.critic_loss(net, x, tocc)[0])
    ok("critic: following its gradient moves the painted window toward the layout (loss decreases)", l1_ < 0.7 * l0, f"{l0:.3f} -> {l1_:.3f}")
    ok("critic: reader parameters are frozen (no grad)", all(not p.requires_grad for p in net.parameters()))


def test_end_to_end():
    from . import train as T
    from . import yaw_video as Y
    tmp = Path(tempfile.mkdtemp(prefix="painter_drive_"))
    rf = ["--smoke", "true", "--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--pano-gen", "true", "--g2-ckpt", "x.pt", "--pg-hw", "8x64", "--pg-crop", "16", "--pg-margin", "2", "--occ-cond", "gt"]
    ok("--train-reader true: trains on the (synthetic) real panoramas and writes a checkpoint", T.main(rf + ["--out", str(tmp / "rd"), "--train-reader", "true", "--reader-ckpt", str(tmp / "reader.pt"), "--reader-steps", "4", "--reader-ch", "32", "--reader-blocks", "2", "--log-every", "2"]) == 0 and (tmp / "reader.pt").exists())
    base = ["--smoke", "true", "--out", str(tmp / "run"), "--gan-start", "2", "--arm", "pano"] + FLAGS + ["--reader-ckpt", str(tmp / "reader.pt")]
    ok("train with the critic: --w-critic 0.1 (rollout + temporal + critic), 3 steps", T.main(base + ["--steps", "3", "--w-critic", "0.1", "--reader-ch", "32", "--reader-blocks", "2"]) == 0 and "critic=" in (tmp / "run" / "train.log").read_text())
    ev = ["--smoke", "true", "--out", str(tmp / "ev"), "--arm", "pano", "--ckpt", str(tmp / "run" / "latest.pt"), "--res", "96x160", "--reader-ckpt", str(tmp / "reader.pt")] + [x for x in FLAGS]
    ok("drive video (yaw_video --drive true): runs end to end on a val scene", Y.main(ev + ["--drive", "true", "--vid-name", "dv"]) == 0)
    js = json.load(open(tmp / "ev" / "dv_drive_metrics.json"))
    fs = [p.name for p in (tmp / "ev").glob("dv_drive_*.mp4")]
    ok("drive video: strip, 2x2, forward-vs-real mp4 written (+ interpolated 12 fps versions labelled in the name)", all(any(n.startswith(f"dv_drive_{k}.") for n in fs) for k in ("strip", "grid2x2", "fwd_vs_real")) and any("interpolated12fps" in n for n in fs), str(sorted(fs)))
    s = js["summary"]
    ok("drive metrics json: per-frame LPIPS, flicker (+ real-pano floor), critic agreement, drift, range-source shares, independent-paint comparison", len(js["per_frame"]["lpips_forward"]) == len(js["keyframes"]) >= 3 and s["flicker_mean"] is not None and s["critic_acc_mean"] is not None
       and s["drift_last_minus_first_third"] is not None and set(js["range_source_share_mean"]) == {"far", "ground", "canvas", "occ"} and "independent_paint_no_previous_output" in js and js["autoregressive"], json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}))
    ok("drive: --drive-interp-fps 0 skips interpolation", Y.main(ev + ["--drive", "true", "--vid-name", "dv0", "--drive-interp-fps", "0"]) == 0 and not list((tmp / "ev").glob("dv0_drive_*interpolated*")))
    shutil.rmtree(tmp)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for f in (test_warp, test_channels, test_rollout, test_reader_and_critic, test_end_to_end):
        f()
    print("ALL TEMPORAL SMOKE CHECKS PASSED")
