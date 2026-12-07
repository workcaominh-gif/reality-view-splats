"""CPU checks of `--arch sdturbo` (sdturbo.py) with p2's stub UNet (no download).   PYTHONPATH=. python -m painter.smoke_sdturbo"""
import json
import shutil
import tempfile
from pathlib import Path

import torch

from . import data as D
from . import model as M
from . import runtime as RT
from .config import Cfg, parse
from .smoke import _small, ok

STATS = dict(mean=[0.3, -0.2, 0.5, 0.1], std=[1.7, 0.6, 2.2, 0.9])
FLAGS = ["--arch", "sdturbo", "--obj", "gan1", "--canvas", "depth", "--nbr-p", "0.5", "--cv-conf", "true", "--g2-ckpt", "x.pt"]


def _cfg():
    return _small(arch="sdturbo", obj="gan1", canvas="depth", nbr_p=0.5, g2_ckpt="x.pt", cv_conf=True, batch=4, lr=1e-4, amp="none")


def _cond(net, cfg, n=2):
    ds = D.SyntheticDS(cfg, 8)
    b = torch.utils.data.default_collate([ds.item(0, 4, c) for c in (0, 1, 3)[:n]])
    cond, _ = net.prepare(b)
    return b, cond


def test_sdturbo_units():
    torch.manual_seed(0)
    cfg = _cfg()
    net = M.build_net(cfg).train()
    net.mean.copy_(torch.tensor(STATS["mean"]).view(1, 4, 1, 1)); net.std.copy_(torch.tensor(STATS["std"]).view(1, 4, 1, 1))
    x = torch.randn(3, 4, 12, 20) * 2
    ok("sdturbo: normalised <-> raw TAESD latent round trip (stats.json convention)", float((net.to_norm(net.to_raw(x)) - x).abs().max()) < 1e-5 and float((net.to_raw(torch.zeros(1, 4, 1, 1))[0, :, 0, 0] - net.mean[0, :, 0, 0]).abs().max()) < 1e-7)
    d = parse(["--arch", "sdturbo", "--obj", "gan1", "--canvas", "flat"])[0]
    ok("sdturbo: defaults batch 4, lr 1e-4, p2's sd id / taesd id / lora rank", d.batch == 4 and d.lr == 1e-4 and d.sd_id == "stabilityai/sd-turbo" and d.taesd_id == "madebyollin/taesd" and d.lora_rank == 24, f"{d.sd_id} {d.taesd_id} r{d.lora_rank}")
    ok("sdturbo: default arch small keeps batch 48 / lr 4e-4", parse([])[0].batch == 48 and parse([])[0].lr == 4e-4)
    for bad in (["--arch", "sdturbo"], ["--arch", "sdturbo", "--obj", "gan1", "--canvas", "none"]):
        try:
            parse(bad); loud = False
        except SystemExit as e:
            loud = "FATAL" in str(e)
        ok(f"sdturbo: refuses {' '.join(bad)}", loud)
    names = net.trainable_names()
    base = [n for n, p in net.unet.named_parameters() if not p.requires_grad]
    ok("sdturbo: only LoRA (A / B) + conv_in train; the base is frozen", len(base) > 0 and all(n.startswith("unet.conv_in") or ".A." in n or ".B." in n for n in names) and not any(".base." in n for n in names) and net.lora_layers > 0, f"{len(names)} trainable tensors, {net.lora_layers} LoRA layers")
    print("   counts:", json.dumps(M.count_report(net)), flush=True)
    ok("sdturbo: conv_in has 4 + canvas_ch + 2 inputs (4 latent + canvas channels without latent + 6 rays)", net.unet.conv_in.in_channels == 4 + cfg.canvas_ch + 2, f"{net.unet.conv_in.in_channels} (canvas_ch {cfg.canvas_ch})")
    b, cond = _cond(net, cfg)
    ok("sdturbo: prepare() builds the canvas / rays without the cross-attention context", cond["ctx"] is None and cond["canvas"].shape[1] == cfg.canvas_ch)
    z = torch.randn(2, 4, *cfg.lat_hw)
    zero = torch.zeros(2); one = torch.ones(2)
    u = net.u(z, zero, one, cond)
    ok("sdturbo: u has the latent's shape (36 x 64 style padding cropped), finite", u.shape == z.shape and bool(torch.isfinite(u).all()))
    # zero-init: the extra channels (valid / age / depth / conf / type / rays) change nothing at the start
    cond2 = dict(cond, ray=cond["ray"] + 3.0, canvas=torch.cat([cond["canvas"][:, :5], cond["canvas"][:, 5:] + 1.0], 1))
    ok("sdturbo: extra conv_in channels are zero-initialised (output unchanged by them at step 0)", float((net.u(z, zero, one, cond2) - u).abs().max()) < 1e-5)
    # noise only where the canvas is empty: x0 = z - u does not depend on z where all cells are valid, does where invalid
    cv_all = cond["canvas"].clone(); cv_all[:, 4] = 1.0
    cv_none = cond["canvas"].clone(); cv_none[:, 4] = 0.0
    z2 = torch.randn_like(z)
    x0 = lambda cv, zz: zz - net.u(zz, zero, one, dict(cond, canvas=cv))  # noqa: E731
    ok("sdturbo: fully observed canvas -> the output does not depend on the noise", float((x0(cv_all, z) - x0(cv_all, z2)).abs().max()) < 1e-4)
    ok("sdturbo: unseen cells -> the noise enters the output (stochastic generation)", float((x0(cv_none, z) - x0(cv_none, z2)).abs().max()) > 1e-4)
    # gradients: frozen base none, LoRA B and the new conv_in channels yes
    net.zero_grad()
    (net.u(z, zero, one, cond) ** 2).mean().backward()
    nb = [p for n, p in net.named_parameters() if ".base." in n]
    gB = [p for n, p in net.named_parameters() if ".B." in n]
    ci = net.unet.conv_in.weight.grad
    ok("sdturbo: frozen base params get no gradient; LoRA B and conv_in (incl. the new channels) do", all(p.grad is None for p in nb) and all(p.grad is not None for p in gB) and any(float(p.grad.abs().max()) > 0 for p in gB) and float(ci[:, 4:].abs().max()) > 0, f"{len(gB)} LoRA B tensors")
    # state dict = trainable only, round trip, strict
    sd = net.state_dict()
    ok("sdturbo: state_dict / EMA / checkpoint hold only the trainable tensors", set(sd) == set(names) and not any(".base." in k for k in sd))
    net2 = M.build_net(cfg).train()
    net2.load_state_dict({k: v + 0.5 for k, v in sd.items()})
    ok("sdturbo: load_state_dict round trip", all(torch.allclose(dict(net2.named_parameters())[k], v + 0.5) for k, v in sd.items()))
    try:
        net2.load_state_dict({k: v for k, v in list(sd.items())[1:]}); loud = False
    except RuntimeError:
        loud = True
    ok("sdturbo: load_state_dict with missing keys fails loudly", loud)
    try:
        RT.load_into(M.PainterNet(_small(canvas="depth", nbr_p=0.5, g2_ckpt="x.pt", cv_conf=True)), {}, dict(arch="sdturbo", canvas="depth", nbr_p=0.5, cv_conf=True), _small(canvas="depth", nbr_p=0.5, g2_ckpt="x.pt", cv_conf=True), "x.pt"); loud = False
    except SystemExit as e:
        loud = "--arch" in str(e)
    ok("sdturbo: loading an sdturbo checkpoint into --arch small fails loudly", loud)


def test_sdturbo_run():
    from . import evaluate as E
    from . import pano as P
    from . import train as T
    from . import yaw_video as Y
    tmp = Path(tempfile.mkdtemp(prefix="painter_sdt_"))
    base = ["--smoke", "true", "--out", str(tmp / "run"), "--ckpt-mirror", str(tmp / "mirror"), "--gan-start", "2", "--arm", "sdt"] + FLAGS
    ok("sdturbo train: 4 steps (2 L1 + LPIPS, 2 with G + D), canvas depth + nbr + confidence + dropout + elevated mix", T.main(base + ["--steps", "4"]) == 0)
    log = (tmp / "run" / "train.log").read_text()
    ok("sdturbo train: parameter counts printed, D + G logged", "extra_input_channels" in log and "lora_layers_wrapped" in log and "d_loss=" in log and "g_adv=" in log, [l for l in log.splitlines() if "params" in l][0][-260:])
    ck = torch.load(tmp / "run" / "latest.pt", weights_only=False)
    ok("sdturbo checkpoint: trainable tensors only (no frozen base) + D, mirrored", set(ck["model"]) == set(ck["ema"]) and not any(".base." in k for k in ck["model"]) and "disc" in ck["extra"] and (tmp / "mirror" / "latest.pt").exists(), f"{len(ck['model'])} tensors")
    shutil.rmtree(tmp / "run")
    ok("sdturbo resume from the mirror to step 6", T.main(base + ["--steps", "6"]) == 0 and "resumed at step 4" in (tmp / "run" / "train.log").read_text())
    ck6 = torch.load(tmp / "run" / "latest.pt", weights_only=False)
    ok("sdturbo resume: weights kept training (differ from step 4), step 6", ck6["step"] == 6 and any(not torch.equal(ck["model"][k], ck6["model"][k]) for k in ck["model"]))
    ev = ["--smoke", "true", "--out", str(tmp / "ev"), "--arm", "sdt", "--ckpt", str(tmp / "run" / "latest.pt")] + FLAGS
    ok("sdturbo evaluate: smoke run (one-step, fps reported)", E.main(ev + ["--batch", "4", "--sheets", "1"]) == 0 and "model_only" in json.load(open(tmp / "ev" / "eval_sdt.json"))["fps_batch1"])
    cfg = _cfg()
    cfg.out = str(tmp / "run")
    net = M.build_net(cfg).eval()
    vae = RT.build_vae(cfg, "cpu")
    b0 = torch.utils.data.default_collate([D.SyntheticDS(cfg, 8).item(0, 4, 0)])
    ring = P.build_ring(net, vae, cfg, b0, "cpu")
    ok("sdturbo pano: ring of 8 anchors built", bool(torch.isfinite(ring["lat"]).all()))
    try:
        Y.main(ev[:-len(FLAGS)] + FLAGS + ["--vid-name", "sdt", "--res", "96x160"]); okk = True
    except Exception as e:                                           # noqa: BLE001
        print(f"   yaw_video raised {type(e).__name__}: {e}", flush=True); okk = False
    ok("sdturbo yaw_video: smoke run", okk)
    shutil.rmtree(tmp)


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_sdturbo_units()
    test_sdturbo_run()
    print("ALL SDTURBO CHECKS PASSED")
