"""CPU checks of painter v3 (gan1 objective, discriminator, masks, canvas confidence, canvas dropout).   PYTHONPATH=. python -m painter.smoke_v3
Stubs for TAESD / LPIPS / pretrained features are allowed (no downloads); with the stub LPIPS (plain L1) and stub decoder (non-overlapping 8x8 transposed conv) the mask-gradient test is exact."""
import shutil
import tempfile
from pathlib import Path

import torch

from . import data as D
from . import gan as GAN
from . import geom as G
from . import meanflow as MF
from . import model as M
from . import runtime as RT
from .config import Cfg
from .smoke import _canvas_setup, _small, ok


def _batch(cfg, n=3, cams=(0, 1, 3)):
    ds = D.SyntheticDS(cfg, 8)
    return torch.utils.data.default_collate([ds.item(0, 4, c) for c in cams[:n]])


def test_conf_geometry():
    torch.manual_seed(0)
    K, Kl, rig, h, w = _canvas_setup()
    T0 = rig[0].clone()                                                 # front camera
    lat = torch.randn(1, 4, h, w)
    # flat canvas, target == source: confidence 1 on every valid cell
    c, v, a, cf = G.reproject_canvas(Kl, T0[None], lat[None], T0[None, None], Kl[:, None], torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), h, w, conf=True)
    ok("conf flat: target == live frame -> confidence 1 on all valid cells", bool(v.min() == 1) and float(cf.min()) > 0.995 and float(cf.max()) <= 1.0 + 1e-6, f"min {float(cf.min()):.4f}")
    # flat canvas, target 3 m ahead of the source: the ground ahead is magnified in the source -> conf < 1 on the ground cells
    Tf = T0.clone(); Tf[:3, 3] += 3.0 * T0[:3, 2]                          # 3 m along the optical axis
    c2, v2, a2, cf2 = G.reproject_canvas(Kl, Tf[None], lat[None], T0[None, None], Kl[:, None], torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), h, w, conf=True)
    vm = v2[0, 0] > 0
    ok("conf flat: target moved 3 m forward -> valid cells have confidence < 1 (magnification + parallax), never > 1", bool(vm.any()) and float(cf2[0, 0][vm].min()) < 0.9 and float(cf2.max()) <= 1.0 + 1e-6 and float(cf2[0, 0][~vm].abs().sum()) == 0.0, f"min {float(cf2[0, 0][vm].min()):.3f} mean {float(cf2[0, 0][vm].mean()):.3f}")
    # depth canvas, wall at 10 m: identity -> 1; target 5 m ahead -> magnification 2 -> conf 0.5; age 4 s -> x 0.5
    N = 1
    dep = torch.full((1, N, h, w), 10.0)
    args = lambda Tt, Ts, age: (Kl, Tt[None], lat[None], dep, torch.ones(1, N, dtype=torch.bool), Ts[None, None], Kl[:, None], age, torch.ones(1, N, dtype=torch.bool), torch.tensor([True]), torch.tensor([[True]]), h, w)  # noqa: E731
    out, cfd = G.depth_canvas(*args(T0, T0, torch.zeros(1, N)), conf=True)
    ok("conf depth: target == live frame (depth in range and sky / missing cells via far fallback) -> confidence 1", float(cfd[out[:, 4:5] > 0].min()) > 0.995, f"min {float(cfd[out[:, 4:5] > 0].min()):.4f}")
    dep2 = dep.clone(); dep2[..., :, :5] = 0.0                                          # a band without depth: flat / far fallback of the live frame
    a_ = list(args(T0, T0, torch.zeros(1, N))); a_[3] = dep2
    out_f, cff = G.depth_canvas(*a_, conf=True)
    ok("conf depth: live-frame fallback cells (no depth) are still confidence 1 when target == live frame", float(cff[out_f[:, 4:5] > 0].min()) > 0.99, f"min {float(cff[out_f[:, 4:5] > 0].min()):.4f}")
    Tm = T0.clone(); Tm[:3, 3] += 5.0 * T0[:3, 2]
    out5, cf5 = G.depth_canvas(*args(Tm, T0, torch.zeros(1, N)), conf=True)
    vm5 = out5[:, 4:5] > 0
    ok("conf depth: target 5 m ahead of a wall at 10 m (x2 magnification) -> splat cells have confidence ~0.5", bool(vm5.any()) and abs(float(cf5[vm5].median()) - 0.5) < 0.1, f"median {float(cf5[vm5].median()):.3f}")
    out4, cf4 = G.depth_canvas(*args(T0, T0, torch.full((1, N), 4.0)), conf=True)
    ok("conf depth: source age 4 s (identity geometry) -> confidence 1 / (1 + 4 / AGE_TAU) = 0.5", abs(float(cf4[out4[:, 4:5] > 0].median()) - 0.5) < 1e-3 and abs(G.conf_age(4.0) - 0.5) < 1e-9, f"median {float(cf4[out4[:, 4:5] > 0].median()):.3f}")
    ok("conf: invalid cells have confidence 0", float(cf5[~vm5].abs().sum()) == 0.0)


def test_conf_net_and_dropout():
    torch.manual_seed(0)
    for canvas in ("flat", "depth"):
        cfg = _small(canvas=canvas, nbr_p=0.5, g2_ckpt="x.pt", cv_conf=True, obj="gan1")
        net = M.PainterNet(cfg).train()
        ds = D.SyntheticDS(cfg, 8)
        b = torch.utils.data.default_collate([ds.item(0, 4, 0, 0), ds.item(0, 4, 1, +1), ds.item(0, 4, 3, 0), ds.item(0, 4, 0, 0)])
        cond, _ = net.prepare(b)
        cv = cond["canvas"]
        L = GAN.canvas_layout(cfg)
        conf, typ, valid, age = cv[:, L["conf"]:L["conf"] + 1], cv[:, -1:], cv[:, 4:5], cv[:, 5:6]
        ok(f"conf net ({canvas}): channel count {cfg.canvas_ch} = canvas + conf + type, UNet input {net.unet.inp.weight.shape[1]}", cv.shape[1] == cfg.canvas_ch and net.unet.inp.weight.shape[1] == 10 + cfg.canvas_ch and L["type"] == cv.shape[1] - 1)
        live = GAN.live_mask(cv, cfg)
        # cells with no G2 depth (outside its crop) that the splat's pinhole fill (pre-existing behaviour) fills from neighbours honestly get FILL_CONF; everything else of the live frame is 1
        lv = live[0] & ((b["dcur"][0] > 0) if canvas == "depth" else torch.ones_like(live[0, 0]))
        ok(f"conf net ({canvas}): target = front camera (live-frame identity) -> live cells with depth have confidence ~1; no-depth cells are either ~1 (live flat / far fallback) or pinhole-filled at {G.FILL_CONF}", bool(lv.any()) and float(conf[0][lv].min()) > 0.97 and bool((((conf[0][live[0] & ~lv] - G.FILL_CONF).abs() < 1e-6) | (conf[0][live[0] & ~lv] > 0.97)).all()), f"min {float(conf[0][lv].min()):.4f}, {int((live[0] & ~lv).sum())} no-depth live cells")
        nb = typ == 1.0
        ok(f"conf net ({canvas}): neighbour cells have confidence NBR_CONF (0.3); other-camera observed cells mean < 0.9; zero where invalid", bool(nb[1].any()) and bool((conf[nb] == G.NBR_CONF).all()) and float(conf[1][(typ[1] == 0.5)].mean()) < 0.9 and float(conf[valid == 0].abs().sum()) == 0.0,
           f"neighbour fraction {float(nb[1].float().mean()):.2f}, side-camera observed conf mean {float(conf[1][typ[1] == 0.5].mean()):.3f}" if bool((typ[1] == 0.5).any()) else "")
        old = (conf[valid > 0] < 0.9).float().mean()
        ok(f"conf net ({canvas}): some cells below 0.9 exist (old / magnified / neighbour / fallback)", float(old) > 0.0, f"fraction {float(old):.2f}")
        # dropout
        cfg.cv_drop_p, cfg.cv_drop_all_p = 1.0, 0.0
        torch.manual_seed(1)
        d1 = GAN.canvas_dropout(cv, cfg)
        dropped = (valid > 0) & (d1[:, 4:5] == 0)
        hi_live = live & (conf >= cfg.cv_keep_conf)
        ok(f"dropout ({canvas}): threshold rule never drops live-frame cells with confidence >= {cfg.cv_keep_conf}; dropped cells are zero in every channel; kept cells identical", not bool((dropped & hi_live).any()) and bool(dropped.any()) and float(d1.permute(0, 2, 3, 1)[dropped[:, 0]].abs().sum()) == 0.0
           and bool((d1 == cv)[:, :, :, :].permute(0, 2, 3, 1)[~dropped[:, 0]].all()) and bool(((conf < 0.9) & (valid > 0))[dropped].all()), f"dropped {float(dropped.float().mean()):.2f} of the cells")
        cfg.cv_drop_p, cfg.cv_drop_all_p = 0.0, 1.0
        d2 = GAN.canvas_dropout(cv, cfg)
        ok(f"dropout ({canvas}): drop-all removes every valid non-live cell and keeps every live cell", bool(((d2[:, 4:5] > 0) == live).all()) and bool((d2[:, :4][live.expand(-1, 4, -1, -1)] == cv[:, :4][live.expand(-1, 4, -1, -1)]).all()))
        cfg.cv_drop_p, cfg.cv_drop_all_p = 0.0, 0.0
        ok(f"dropout ({canvas}): p = 0 is the identity", bool((GAN.canvas_dropout(cv, cfg) == cv).all()))
        cfg.cv_drop_p, cfg.cv_drop_all_p = 0.3, 0.1
        cond2, _ = net.prepare(b, cv_drop=True)
        cond3, _ = net.prepare(b, cv_drop=False)
        ok(f"dropout ({canvas}): prepare(cv_drop=False) is deterministic and unchanged", bool((cond3["canvas"] == cv).all()) and cond2["canvas"].shape == cv.shape)
        # flag compat
        net_old = M.PainterNet(_small(canvas=canvas, nbr_p=0.5, g2_ckpt="x.pt"))
        try:
            RT.load_into(net, net_old.state_dict(), dict(canvas=canvas, nbr_p=0.5), cfg, "old.pt")
            ok("compat: checkpoint without the confidence channel into a --cv-conf net must fail", False)
        except SystemExit as e:
            ok(f"compat ({canvas}): checkpoint without confidence channel + --cv-conf true fails loudly and names the fix", "FATAL" in str(e) and "--cv-conf false" in str(e), str(e)[:80])
        RT.load_into(net, net.state_dict(), dict(canvas=canvas, nbr_p=0.5, cv_conf=True, obj="gan1"), cfg, "new.pt")


def test_masks_and_gan():
    torch.manual_seed(0)
    cfg = _small(obj="gan1", canvas="none", mem="none")
    ds = D.SyntheticDS(cfg, 8)
    b = torch.utils.data.default_collate([ds[0], ds[1]])
    print("synthetic batch elev / emask-mean:", b["elev"].tolist(), b["emask"].mean((1, 2)).tolist())
    b.pop("emask"); b.pop("elev")                                          # the mask tests below set their own mask; a batch without the keys = everything valid
    vae = RT.build_vae(cfg, "cpu")
    lp = RT.build_lpips("vgg", "cpu", True)
    B, _, h, w = b["tgt"].shape
    m = torch.zeros(B, 1, h, w); m[:, :, :, : w // 2] = 1.0
    z0 = torch.randn_like(b["tgt"]).requires_grad_(True)
    D_ = GAN.build_disc(cfg, lp, "cpu")
    # masked L1 gradient is zero outside the mask
    a = z0.clone().detach().requires_grad_(True)
    GAN.masked_l1(a, b["tgt"], m).backward()
    ok("masked L1: gradient is exactly zero outside the mask, non-zero inside", float(a.grad[(m == 0).expand_as(a)].abs().sum()) == 0.0 and float(a.grad[(m == 1).expand_as(a)].abs().sum()) > 0)
    # full image path (decoder + L1 + LPIPS stub + D adversarial): zero gradient w.r.t. the latent in invalid cells
    bm = dict(b, emask=m[:, 0])
    loss, logs, img, gt_c = GAN.image_losses(z0, bm, vae, lp, cfg)
    adv = GAN.g_hinge(D_(img))
    (loss + adv).backward()
    g = z0.grad
    # cells within 2 columns of the mask edge are excluded: a REAL TAESD decoder has a receptive field of several cells, so valid pixels next to the edge legitimately send gradient into the first invalid cells (decoder border effect);
    # the 8x8-patch stub decoder has none. Far from the edge the gradient must be exactly zero outside the mask with either decoder.
    far = torch.zeros_like(m); far[:, :, :, w // 2 + 2:] = 1.0
    deep = torch.zeros_like(m); deep[:, :, :, : w // 2 - 2] = 1.0
    ok("masked image losses (latent L1 + decoded L1 + LPIPS + D hinge): zero gradient on latent cells outside emask (>= 2 cells from the edge: decoder border effect excluded), non-zero inside", float(g[(far == 1).expand_as(g)].abs().sum()) == 0.0 and float(g[(deep == 1).expand_as(g)].abs().sum()) > 0, f"|g| inside {float(g[(m == 1).expand_as(g)].abs().sum()):.3g}, outside-at-edge {float(g[(m == 0).expand_as(g)].abs().sum()):.3g}")
    ok("masked image losses: composite target equals the generator's own output at invalid pixels (zero residual)", bool((GAN.composite(torch.ones_like(img), img, GAN.img_mask(m, img.shape[-2:]))[:, :, :, -4:] == img[:, :, :, -4:]).all()))
    z1 = z0.detach().clone().requires_grad_(True)
    l_nomask, _, _, _ = GAN.image_losses(z1, b, vae, lp, cfg)
    l_nomask.backward()
    ok("no emask: gradient reaches every latent cell", float(z1.grad.abs().min()) > 0.0 or float((z1.grad != 0).float().mean()) > 0.99)
    # elevated samples (elev = 1): NO pixel-space loss at all (tgt_rgb is zeros), latent L1 masked by emask
    be = dict(b, emask=m[:, 0], elev=torch.tensor([1, 0]), tgt_rgb=b["tgt_rgb"].clone())
    be["tgt_rgb"][0] = 0
    z2 = torch.randn_like(b["tgt"]).requires_grad_(True)
    l2, lg2, img2, gt2 = GAN.image_losses(z2, be, vae, lp, cfg)
    l2.backward()
    g2 = z2.grad
    ok("gan1 + elevated sample: latent L1 only inside emask; decoded L1 / LPIPS see nothing of the elevated sample (target rgb = own output)", bool(torch.equal(gt2[0], img2[0].detach())) and float(g2[0][(m[0] == 0).expand_as(g2[0])].abs().sum()) == 0.0 and float(g2[1][(m[1] == 0).expand_as(g2[1])].abs().sum()) == 0.0 and float(g2[0].abs().sum()) > 0)
    # discriminator: real = random images, fake = constant -> logits separate
    D2 = GAN.build_disc(cfg, lp, "cpu")
    cfg_fast = _small(obj="gan1", d_lr=3e-3)                               # toy problem: a bigger lr than the training default
    opt = GAN.build_disc_opt(D2, cfg_fast)
    real = torch.rand(4, 3, 64, 96)
    fake = torch.full((4, 3, 64, 96), 0.5)
    r0, f0 = [float(sum(x.mean() for x in D2(t)) / len(D2(t))) for t in (real, fake)]
    for _ in range(60):
        lg = GAN.d_step(D2, opt, fake, real)
    ok("discriminator: after 60 steps on (real = noise, fake = constant) the logits move apart and the hinge loss drops", lg["d_real"] - lg["d_fake"] > (r0 - f0) + 0.3 and lg["d_loss"] < 1.8, f"gap {r0 - f0:.3f} -> {lg['d_real'] - lg['d_fake']:.3f}, d_loss {lg['d_loss']:.3f}")
    ok("discriminator: frozen features are not in D's parameters (only the heads train)", all(n.startswith("heads.") for n, _ in D2.named_parameters()))
    # D state round trip
    D3 = GAN.build_disc(cfg, lp, "cpu"); o3 = GAN.build_disc_opt(D3, cfg_fast)
    D3.load_state_dict(D2.state_dict()); o3.load_state_dict(opt.state_dict())
    x = torch.rand(2, 3, 64, 96)
    ok("discriminator: state_dict + optimiser state restore reproduces the logits", all(bool(torch.allclose(p, q)) for p, q in zip(D2.eval()(x), D3.eval()(x))) and len(o3.state_dict()["state"]) == len(opt.state_dict()["state"]) > 0)
    # missing LPIPS: real (non-smoke) config must fail loudly
    try:
        GAN.LpipsVGGFeatures(lambda a, b: a)
        ok("lpips_vgg backbone without a real LPIPS object must fail", False)
    except RuntimeError as e:
        ok("lpips_vgg backbone fails loudly without a real LPIPS object", "lpips" in str(e).lower())
    try:
        GAN.DinoFeatures("cpu")
        print("   (dinov2 loaded)", flush=True)
    except SystemExit as e:
        ok("dinov2_vits14 backbone fails loudly when it cannot load (no download here)", "FATAL" in str(e), str(e)[:90])


def test_run_gan1():
    from . import evaluate as E
    from . import train as T
    tmp = Path(tempfile.mkdtemp(prefix="painter_v3_"))
    base = ["--smoke", "true", "--out", str(tmp / "run"), "--ckpt-mirror", str(tmp / "mirror"), "--obj", "gan1", "--canvas", "depth", "--nbr-p", "0.5", "--cv-conf", "true", "--g2-ckpt", "x.pt", "--gan-start", "2", "--arm", "v3"]
    ok("gan1 train: 4 steps (2 L1 + LPIPS, 2 with G + D), canvas depth + nbr + confidence + dropout", T.main(base + ["--steps", "4"]) == 0)
    log = (tmp / "run" / "train.log").read_text()
    ok("gan1 train: D logits and losses are logged after gan-start", "d_loss=" in log and "d_real=" in log and "d_fake=" in log and "g_adv=" in log, [l for l in log.splitlines() if "step 4/" in l][0][-170:])
    ck = torch.load(tmp / "run" / "latest.pt", weights_only=False)
    ok("gan1 checkpoint: D state + D optimiser saved (and mirrored)", "disc" in ck["extra"] and len(ck["extra"]["opt_d"]["state"]) > 0 and (tmp / "mirror" / "latest.pt").exists())
    shutil.rmtree(tmp / "run")
    ok("gan1 resume from the mirror to step 6 restores D", T.main(base + ["--steps", "6"]) == 0 and "resumed at step 4" in (tmp / "run" / "train.log").read_text())
    ck6 = torch.load(tmp / "run" / "latest.pt", weights_only=False)
    ok("gan1 resume: D weights kept training from the restored state (differ from step 4)", ck6["step"] == 6 and any(not torch.equal(ck["extra"]["disc"][k], ck6["extra"]["disc"][k]) for k in ck["extra"]["disc"] if ck["extra"]["disc"][k].is_floating_point()))
    ck_nod = dict(ck); ck_nod["extra"] = {"hash": None}
    torch.save(ck_nod, tmp / "run" / "latest.pt")
    try:
        T.main(base + ["--steps", "8"])
        ok("gan1 resume of a checkpoint without D must fail", False)
    except SystemExit as e:
        ok("gan1 resume of a checkpoint without D fails loudly", "FATAL" in str(e) and "discriminator" in str(e))
    torch.save(ck, tmp / "run" / "latest.pt")
    # sampling path: evaluate (incl. fps, sheets, yaw strips), pano, yaw_video all go through meanflow.sample -> one-step
    calls = dict(one=0, euler=0)
    o1, o2 = MF.sample_one_step, MF.sample_euler
    MF.sample_one_step = lambda *a, **k: (calls.__setitem__("one", calls["one"] + 1), o1(*a, **k))[1]
    MF.sample_euler = lambda *a, **k: (calls.__setitem__("euler", calls["euler"] + 1), o2(*a, **k))[1]
    try:
        ok("gan1 evaluate: smoke run (one-step generation, fps reported)", E.main(["--smoke", "true", "--out", str(tmp / "ev"), "--arm", "v3", "--canvas", "depth", "--nbr-p", "0.5", "--cv-conf", "true", "--g2-ckpt", "x.pt", "--obj", "gan1", "--ckpt", str(tmp / "run" / "latest.pt"), "--batch", "4", "--sheets", "1"]) == 0
           and "model_only" in __import__("json").load(open(tmp / "ev" / "eval_v3.json"))["fps_batch1"])
        ok("gan1 evaluate: used the one-step sampler only", calls["one"] > 0 and calls["euler"] == 0, str(calls))
        from . import pano as P
        cfg = _small(canvas="depth", nbr_p=0.5, g2_ckpt="x.pt", cv_conf=True, obj="gan1")
        net = M.PainterNet(cfg).eval()
        vae = RT.build_vae(cfg, "cpu")
        b0 = torch.utils.data.default_collate([D.SyntheticDS(cfg, 8).item(0, 4, 0)])
        c0 = calls["one"]
        ring = P.build_ring(net, vae, cfg, b0, "cpu")
        ok("gan1 pano: ring of 8 anchors built with one-step generation", calls["one"] - c0 == 8 and calls["euler"] == 0 and bool(torch.isfinite(ring["lat"]).all()))
        from . import yaw_video as Y
        ok("gan1 yaw_video: smoke run (per-yaw generation, one-step)", _yaw_ok(Y, tmp, calls))
    finally:
        MF.sample_one_step, MF.sample_euler = o1, o2
    shutil.rmtree(tmp)


def _yaw_ok(Y, tmp, calls):
    c0 = calls["one"]
    try:
        r = Y.main(["--smoke", "true", "--out", str(tmp / "yv"), "--arm", "v3", "--canvas", "depth", "--nbr-p", "0.5", "--cv-conf", "true", "--g2-ckpt", "x.pt", "--obj", "gan1", "--ckpt", str(tmp / "run" / "latest.pt"), "--vid-name", "v3", "--res", "96x160", "--width", "32,64,96"])
    except Exception as e:                                           # noqa: BLE001
        print(f"   yaw_video smoke raised {type(e).__name__}: {e}", flush=True)
        return False
    return calls["one"] > c0 and calls["euler"] == 0


if __name__ == "__main__":
    torch.set_num_threads(4)
    for f in (test_conf_geometry, test_conf_net_and_dropout, test_masks_and_gan, test_run_gan1):
        f()
    print("ALL V3 SMOKE CHECKS PASSED")
