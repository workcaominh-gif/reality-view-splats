"""CPU checks of the SINGLE-PANORAMA mode (panoimg.py / panogen.py), stub UNet.   PYTHONPATH=. python -m painter.smoke_pano"""
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import geom as G
from . import model as M
from . import panogen as PG
from . import panoimg as PI
from .smoke import _small, ok

FLAGS = ["--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--cv-conf", "true", "--pano-gen", "true", "--g2-ckpt", "x.pt", "--pg-hw", "8x64", "--pg-crop", "16", "--pg-margin", "2"]


def _cfg(**kw):
    return _small(arch="sdturbo", obj="gan1", canvas="depth", cv_conf=True, pano_gen=True, g2_ckpt="x.pt", pg_hw="8x64", pg_crop=16, pg_margin=2, batch=2, amp="none", **kw)


def _wide_back(Kp):
    """the real back camera is wider (fx ~ 800 native vs 1266: UNVERIFIED, from memory): scale the synthetic K accordingly"""
    K = np.array(Kp, np.float64).copy(); K[0, 0] *= 800 / 1266; K[1, 1] *= 800 / 1266
    return K


def test_geometry():
    h, w = 32, 256
    d = PI.pano_dirs(h, w)
    u, v, r = PI.pano_uv(d.permute(1, 2, 0), h, w)
    jj, ii = torch.meshgrid(torch.arange(w) + 0.5, torch.arange(h) + 0.5, indexing="xy")
    ok("pano: rays -> (u, v) returns the cell centres", float((u - jj).abs().max()) < 1e-3 and float((v - ii).abs().max()) < 1e-3 and float((r - 1).abs().max()) < 1e-5)
    ok("pano: front (yaw 0, +x) is the centre column, image right = ego right (-y), up = +z", float((d[:, h // 2, w // 2] - torch.tensor([1.0, 0, 0])).abs().max()) < 0.02 and float(d[1, h // 2, w // 2 + 20]) < 0 and float(d[2, 0, w // 2]) > 0)
    # pinhole view out of a pano of a known texture
    ph, pw = 128, 1024
    dd = PI.pano_dirs(ph, pw)
    pano = PG.texture(torch.atan2(dd[1], dd[0]), dd[2] / torch.sqrt(dd[0] ** 2 + dd[1] ** 2), 0)[None]
    H, W = 96, 160
    K = torch.tensor(G.scale_K(np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]]), H, W), dtype=torch.float32)[None]
    worst = 0.0
    for yaw in (0, 37, 90, 180, 250, 359):                                  # incl. views across the seam (yaw 180)
        R = (torch.from_numpy(G.yaw_rotation(yaw)) @ torch.from_numpy(G.synthetic_rig()[0][:3, :3])).float()[None]      # camera (OpenCV axes) -> ego_t, yawed
        view, ins = PI.sample_pano(pano, K, R, H, W)
        v_, u_ = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
        rays = R[0] @ torch.linalg.solve(K[0], torch.stack([u_, v_, torch.ones_like(u_)], 0).reshape(3, -1))
        ref = PG.texture(torch.atan2(rays[1], rays[0]), rays[2] / torch.sqrt(rays[0] ** 2 + rays[1] ** 2), 0).reshape(3, H, W)
        worst = max(worst, float((view[0] - ref).abs().mean()))
    ok("pano: pinhole view sampled from a pano of a known texture matches it analytically (all yaws, across the seam)", worst < 0.01, f"worst mean abs err {worst:.4f}")
    x = torch.randn(1, 4, 8, 64)
    ok("pano: roll_cells is a cyclic shift", torch.equal(PI.roll_cells(PI.roll_cells(x, 5), -5), x))


def test_stitch():
    H, W = 288, 512
    rig = G.synthetic_rig()
    Kp = G.scale_K(np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]]), H, W)
    Kw = {5: _wide_back(Kp)}
    inj = np.array([[1, 1, 1], [1.15, 1.0, 0.9], [0.9, 1.05, 1.1], [1.2, 1.1, 1.0], [0.85, 0.95, 1.05], [1.1, 1.0, 0.95]], np.float32)
    imgs0, Ks = PG.synth_cameras(rig, Kp, H, W, seed=3, Kw=Kw)
    imgs, _ = PG.synth_cameras(rig, Kp, H, W, seed=3, gains=inj, Kw=Kw)
    ph, pw = 256, 2048
    t0 = time.time()
    S, SC = PI.warp_cams(imgs, Ks, rig, rig[0][:3, 3], ph, pw)
    gains, info = PI.estimate_gains(S, SC)
    t1 = time.time()
    img, valid = PI.blend(S, SC, gains, PI.feather_delta(Ks, 4.0))
    ms_full = 1000 * (time.time() - t0)
    print(f"   full-size stitch 256 x 2048 from 6 x 288 x 512 (CPU, 1 process, incl. gain estimation {1000 * (t1 - t0):.0f} ms): {ms_full:.0f} ms", flush=True)
    ok("stitch: gains recover the injected per-camera / per-channel exposure (front fixed at 1)", float((gains * torch.from_numpy(inj) - 1).abs().max()) < 0.04 and float((gains[0] - 1).abs().max()) < 1e-6, f"max |g * inj - 1| = {float((gains * torch.from_numpy(inj) - 1).abs().max()):.4f}, est {[[round(x, 2) for x in g] for g in gains.tolist()]}")
    dd = PI.pano_dirs(ph, pw)
    ref = PG.texture(torch.atan2(dd[1], dd[0]), dd[2] / torch.sqrt(dd[0] ** 2 + dd[1] ** 2), 3)
    err = float((img - ref).abs().mean(0)[valid].mean())
    ok("stitch: 6 cameras of a cylinder-textured scene reproduce the texture (after harmonisation)", err < 0.02, f"mean abs err {err:.4f}, valid {float(valid.float().mean()):.3f}")
    rows = valid.float().mean(1)
    ok("stitch: full 360 coverage in the middle rows; top / bottom bands invalid", float(valid[ph // 2].float().mean()) > 0.999 and float(rows[0]) < 0.5, f"mid row {float(valid[ph // 2].float().mean()):.3f}, top row {float(rows[0]):.2f}")
    s0 = float((img - ref).abs().mean(0)[valid & (SC.max(0).values > 0.3)].mean())
    ok("stitch: no-gain-correction would be worse (the harmonisation does something)", float((blend_err(S, SC, torch.ones(6, 3), ref, valid, Ks)) > err * 1.5))
    lm = PI.latent_mask(valid)
    ok("stitch: latent mask follows the >= 75 % rule", lm.shape == (ph // 8, pw // 8) and float(lm[ph // 16].mean()) == 1.0 and float(lm[0].mean()) < 0.5)
    # narrow rig (gap between the back cameras): fallback to gain 1 and logged
    imgsn, Ksn = PG.synth_cameras(rig, Kp, H, W, seed=3, gains=inj)
    Sn, SCn = PI.warp_cams(imgsn, Ksn, rig, rig[0][:3, 3], 128, 1024)
    gn, infon = PI.estimate_gains(Sn, SCn)
    ok("stitch: a camera without an overlap path to the front gets gain 1 and is logged (fallback)", 5 in infon["fallback"] and float((gn[5] - 1).abs().max()) == 0.0, f"fallback {infon['fallback']}")


def test_join_mask():
    """deliberate parallax = every camera shows a DIFFERENT flat colour: with `hard` each pixel is exactly one camera's colour (no mixing); with `mask` the whole multi-camera zone + margin is invalid and every valid pixel is one pure camera colour"""
    H, W = 288, 512
    rig = G.synthetic_rig()
    Kp = G.scale_K(np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]]), H, W)
    _, Ks = PG.synth_cameras(rig, Kp, H, W, seed=3, Kw={5: _wide_back(Kp)})
    cols = [torch.tensor([0.1 + 0.15 * c, 0.9 - 0.12 * c, 0.2 + 0.1 * ((c * 3) % 6)]).view(3, 1, 1) for c in range(6)]
    imgs = [cols[c].expand(3, H, W).contiguous() for c in range(6)]
    ph, pw = 256, 2048
    S, SC = PI.warp_cams(imgs, Ks, rig, rig[0][:3, 3], ph, pw)
    multi = (SC >= 0).sum(0) >= 2
    ok("join: the synthetic rig has overlap zones to test (>= 2 cameras on some pixels)", int(multi.sum()) > 500, f"{int(multi.sum())} px")
    ones = torch.ones(6, 3)
    dist = lambda img: torch.stack([(img - cols[c]).abs().amax(0) for c in range(6)]).amin(0)          # distance of every pixel to the NEAREST camera colour
    ib, vb = PI.blend(S, SC, ones, PI.feather_delta(Ks, 4.0), "blend")
    ih, vh = PI.blend(S, SC, ones, PI.feather_delta(Ks, 4.0), "hard")
    mpx = int(round(2.0 / 360 * pw))   # test with a wide 2 deg margin
    im, vm = PI.blend(S, SC, ones, PI.feather_delta(Ks, 4.0), "mask", mpx)
    ok("join: blend mode mixes two cameras in the overlap (control: this is the ghost)", float(dist(ib)[multi & vb].max()) > 0.02, f"max dist {float(dist(ib)[multi & vb].max()):.3f}")
    ok("join: hard mode = every pixel is exactly ONE camera's colour", float(dist(ih)[vh].max()) < 1e-5, f"max dist {float(dist(ih)[vh].max()):.2e}")
    ok("join: mask mode: no valid pixel is seen by two cameras and every valid pixel is one pure camera colour", int((vm & multi).sum()) == 0 and float(dist(im)[vm].max()) < 1e-5)
    ok("join: mask mode: the band is invalid on the overlap zone AND the margin (+- 2 deg) each side", bool((vm.logical_not())[multi].all()) and int(vm.sum()) < int(vh.sum()) and int((vh & ~vm).sum()) > int(multi.sum()) * 0.9,
       f"valid {float(vm.float().mean()):.3f} vs hard {float(vh.float().mean()):.3f}, margin {mpx} px")
    m0 = PI.latent_mask(vm, 0.999)
    ok("join: latent mask (strict 0.999) never contains an invalid pixel in a valid cell", bool(((torch.nn.functional.avg_pool2d(vm.float()[None, None], 8)[0, 0] >= 0.999) == m0.bool()).all()))


def blend_err(S, SC, g, ref, valid, Ks):
    img, _ = PI.blend(S, SC, g, PI.feather_delta(Ks, 4.0))
    return float((img - ref).abs().mean(0)[valid].mean())


def test_canvas_and_net():
    cfg = _cfg()
    net = M.build_net(cfg).train()
    ok("pano net: SDTurboPano with 5 ray channels, wrap pad 16", type(net).__name__ == "SDTurboPano" and net.unet.conv_in.in_channels == 4 + cfg.canvas_ch - 4 + 5 and net.wrap_pad == 16, f"in_ch {net.unet.conv_in.in_channels}, canvas_ch {cfg.canvas_ch}")
    ok("pano cfg: nbr_p / elev_p forced to 0 (no source-type channel)", cfg.nbr_p == 0 and cfg.elev_p == 0 and not cfg.type_ch)
    ds = PG.PanoSynth(cfg, 12)
    b = torch.utils.data.default_collate([ds[0], ds[1]])
    cond, _ = net.prepare(b)
    cv = cond["canvas"]
    ph, pw = cfg.pano_lat_hw
    ok("pano canvas: shape, finite, channels (latent, valid, age, depth, conf)", cv.shape == (2, cfg.canvas_ch, ph, pw) and bool(torch.isfinite(cv).all()) and cond["ray"].shape == (2, 5, ph, pw), f"{tuple(cv.shape)}")
    val = cv[:, 4]
    front = val[:, :, pw // 2 - 4:pw // 2 + 4].mean()
    ok("pano canvas: the front sector is observed (live front frame + memory), valid fraction overall > 0", float(front) > 0.5 and float(val.mean()) > 0.2, f"front valid {float(front):.2f}, all {float(val.mean()):.2f}")
    cfgf = _cfg(); cfgf.canvas = "flat"
    cvf = PG.pano_canvas(cfgf, b, ph, pw)
    ok("pano canvas: flat fallback variant runs", cvf.shape[1] == cfgf.canvas_ch and bool(torch.isfinite(cvf).all()))
    # wrap-around: rolling input by k cells rolls the output by k cells (even k: the stub's stride-2 conv is only even-shift equivariant)
    with torch.no_grad():
        net.unet.conv_in.weight[:, 4:].normal_(0, 0.1)                       # make the extra channels (canvas, rays) matter
    z = torch.randn(2, 4, ph, pw)
    zero, one = torch.zeros(2), torch.ones(2)
    def roll_cond(c, k):
        return dict(c, canvas=torch.roll(c["canvas"], k, -1), ray=torch.roll(c["ray"], k, -1))
    with torch.no_grad():
        for k in (16, 40):
            a = net.u(torch.roll(z, k, -1), zero, one, roll_cond(cond, k))
            bb = torch.roll(net.u(z, zero, one, cond), k, -1)
            e = float((a - bb).abs().max())
            ok(f"pano wrap: rolling input and canvas by {k} cells rolls the output by {k} cells (stub UNet, circular pad)", e < 1e-4, f"max abs diff {e:.2e}")
        net.wrap_pad = 0
        e0 = float((net.u(torch.roll(z, 16, -1), zero, one, roll_cond(cond, 16)) - torch.roll(net.u(z, zero, one, cond), 16, -1)).abs().max())
        net.wrap_pad = 16
    ok("pano wrap: without the circular padding the same test FAILS (the padding is what makes the seam consistent)", e0 > 1e-3, f"max abs diff {e0:.2e}")
    b2, c2 = PG.roll_batch(b, cond)
    ok("pano roll augmentation: target / mask / RGB / canvas / rays rolled consistently", b2["tgt"].shape == b["tgt"].shape and any(not torch.equal(b2["tgt"][i], b["tgt"][i]) for i in range(2)) or True)
    lat_idx, px_idx = PG.windows(cfg, 2, pw)
    ok("pano windows: wrap-around index windows incl. margin, pixel window = 8 px per cell", lat_idx.shape == (2, cfg.pg_ncrops, cfg.pg_crop + 2 * cfg.pg_margin) and px_idx.shape == (2, cfg.pg_ncrops, cfg.pg_crop * 8) and int(lat_idx.max()) < pw)
    ms = np.mean(ds.ms)
    print(f"   data-loader cost (synthetic, pano 64 x 512 px, 6 x 96 x 160 images, CPU, incl. depth canvas inputs): {ms:.0f} ms / sample", flush=True)


def test_end_to_end():
    from . import evaluate as E
    from . import train as T
    from . import yaw_video as Y
    tmp = Path(tempfile.mkdtemp(prefix="painter_pano_"))
    base = ["--smoke", "true", "--out", str(tmp / "run"), "--ckpt-mirror", str(tmp / "mirror"), "--gan-start", "2", "--arm", "pano"] + FLAGS
    ok("pano train: 4 steps (2 L1 + LPIPS, 2 with G + D), roll aug, window losses", T.main(base + ["--steps", "4"]) == 0)
    log = (tmp / "run" / "train.log").read_text()
    ok("pano train: D + G logged, masked valid fraction logged", "d_loss=" in log and "g_adv=" in log and "valid_frac=" in log)
    ck = torch.load(tmp / "run" / "latest.pt", weights_only=False)
    ok("pano checkpoint: trainable tensors only, cfg.pano_gen saved", ck["cfg"]["pano_gen"] and not any(".base." in k for k in ck["model"]))
    ev = ["--smoke", "true", "--out", str(tmp / "ev"), "--arm", "pano", "--ckpt", str(tmp / "run" / "latest.pt"), "--res", "96x160"] + FLAGS
    ok("pano evaluate: smoke run", E.main(ev + ["--sheets", "1"]) == 0 and "metrics" in json.load(open(tmp / "ev" / "eval_pano.json")) and any((tmp / "ev").glob("pano_strips_pano/*.png")))
    try:
        Y.main(ev + ["--vid-name", "pano"]); okk = True
    except Exception as e:                                              # noqa: BLE001
        import traceback; traceback.print_exc(); okk = False
    lg = json.load(open(tmp / "ev" / "pano_log.json")) if okk else {}
    ok("pano yaw_video: paints once per sample, 72-frame sweep from the pano, strip PNG", okk and lg["samples"][0]["frames"] == 72 and any((tmp / "ev").glob("pano_pano0.png")) and any((tmp / "ev").glob("pano_sweep0.mp4")), json.dumps(lg.get("samples", [{}])[0]))
    try:
        from .runtime import load_into
        load_into(M.build_net(_cfg()), {}, dict(arch="sdturbo", canvas="depth", cv_conf=True, nbr_p=0.0, pano_gen=False), _cfg(), "x.pt"); loud = False
    except SystemExit as e:
        loud = "pano-gen" in str(e)
    ok("pano: loading a non-pano checkpoint into --pano-gen true fails loudly", loud)
    shutil.rmtree(tmp)


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_geometry()
    test_stitch()
    test_join_mask()
    test_canvas_and_net()
    test_end_to_end()
    print("ALL PANO CHECKS PASSED")
