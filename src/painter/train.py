"""Train one arm of painter v0.   python -m painter.train --arm fov --mem fov --out work/painter_runs/fov --ckpt-mirror DRIVE/painter/v0/fov ...
Resumable (latest.pt, restored from the mirror on a fresh VM), CUMULATIVE time cap over all resumes (--max-minutes, hard), checkpoints every --ckpt-minutes, heartbeat on the mirror."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import gan as GAN
from . import meanflow as MF
from . import model as M
from . import runtime as RT
from .config import R3_HASH, parse


def aux_loss(net, cond, b, vae, lp, cfg, device):
    """auxiliary LPIPS + L1 on the DECODED one-step sample (gradient flows through the frozen TAESD decoder into the UNet). GAN hook: see below."""
    real = b["elev"] == 0 if "elev" in b else torch.ones(b["tgt"].shape[0], dtype=torch.bool, device=device)
    if not bool(real.any()):
        return b["tgt"].sum() * 0.0, dict(aux_l1=0.0, aux_lpips=0.0)           # all-elevated batch: no pixel ground truth for the aux losses
    z0 = MF.sample_one_step(net, cond, b["tgt"].shape, device)[real]               # aux only on REAL-camera samples (elevated ones have no RGB target)
    img = vae.decode(z0)
    gt = b["tgt_rgb"][real].permute(0, 3, 1, 2).float() / 255.0
    l1 = (img - gt).abs().mean()
    lpv = lp(img * 2 - 1, gt * 2 - 1).mean()
    # GAN HOOK (v0: none). A discriminator on `img` vs `gt` would go here; cfg.gan_weight must stay 0.
    return cfg.w_l1 * l1 + cfg.w_lpips * lpv, dict(aux_l1=float(l1), aux_lpips=float(lpv))


def run(cfg):
    t_start = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    # v3: --gan-weight is used only by --obj gan1 (gan.py); ignored by the other objectives (v0 refused a non-zero value here)
    device = RT.pick_device()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(cfg.out)
    log = RT.Log(out, cfg.ckpt_mirror, hb_sec=cfg.heartbeat_sec)
    log(f"[painter] arm {cfg.arm} mem {cfg.mem} obj {cfg.obj} res {cfg.res} device {device} seed {cfg.seed} steps {cfg.steps}")
    hash0 = RT.check_trunk_hash(cfg, R3_HASH)
    log(f"[painter] R3h trunk + FCW head hash {hash0} (expected {R3_HASH}; smoke without checkpoint: skipped)")
    if cfg.prev_cond and cfg.seq_len < 2:
        raise SystemExit("FATAL: --prev-cond trains on rollouts: pass --seq-len 2 or more")
    ds = D.build(cfg, "train")
    reader = None
    if cfg.w_critic > 0:
        from . import reader as RD
        reader, rck = RD.load_reader(cfg.reader_ckpt, device)
        log(f"[painter] critic: frozen layout reader {cfg.reader_ckpt} (step {rck['step']}, metrics {rck['metrics']}), w_critic {cfg.w_critic}")
    net = M.build_net(cfg, device).to(device).train()
    vae = RT.build_vae(cfg, device)
    object.__setattr__(net, "codec", vae)                                                            # TAESD for the pixel canvas / pixel warps (panogen.pano_canvas, temporal.warp_latent)
    lp = RT.build_lpips(cfg.lpips_net, device, cfg.smoke)
    log(f"[painter] params {json.dumps(M.count_report(net, vae))}")
    decay, nodecay = [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue                                                                      # sdturbo: the frozen 865 M base never enters the optimiser
        (nodecay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=cfg.wd), dict(params=nodecay, weight_decay=0.0)], lr=cfg.lr, betas=(0.9, 0.99))
    for g in opt.param_groups:
        g["base_lr"] = cfg.lr
    ema = RT.EMA(net, cfg.ema)
    # --- v3 gan1: discriminator on the frozen LPIPS-VGG / DINOv2 features + its own Adam (state saved in the checkpoint's `extra`)
    gan1 = cfg.obj == "gan1"
    Dn = opt_d = None
    if gan1:
        Dn = GAN.build_disc(cfg, lp, device)
        opt_d = GAN.build_disc_opt(Dn, cfg)
        log(f"[painter] gan1: disc {cfg.disc_backbone} heads {sum(p.numel() for p in Dn.parameters())} params, gan_weight {cfg.gan_weight} from step {cfg.gan_start}, d_lr {cfg.d_lr}")
    # --- end v3
    step, elapsed0 = 0, 0.0
    RT.restore_from_mirror(out, cfg.ckpt_mirror)
    latest = out / "latest.pt"
    if cfg.resume and latest.exists():
        ck = RT.load_ckpt(latest)
        RT.load_into(net, ck["model"], ck.get("cfg"), cfg, str(latest)); opt.load_state_dict(ck["opt"]); ema.sd = ck["ema"]; ema.to(device)
        step, elapsed0 = ck["step"], ck["elapsed"]
        if gan1:                                                                          # v3: restore D and its optimiser (fail loudly when the checkpoint has none)
            if "disc" not in ck.get("extra", {}):
                raise SystemExit(f"FATAL: {latest} has no discriminator state but --obj gan1 resumes it")
            Dn.load_state_dict(ck["extra"]["disc"]); opt_d.load_state_dict(ck["extra"]["opt_d"])
        log(f"[painter] resumed at step {step}, cumulative training time {elapsed0 / 60:.1f} min of {cfg.max_minutes}")
    workers = 0 if cfg.smoke else cfg.workers
    loader = D.make_loader(ds, cfg.batch, workers, seed=cfg.seed * 100003 + step)
    log(f"[painter] {len(ds)} training samples, mem_frames {cfg.mem_frames}, K {cfg.k_mem}")
    it = iter(loader)
    aux_on = cfg.aux_every > 0 and cfg.obj == "meanflow" and not gan1
    if cfg.aux_every > 0 and not aux_on:
        log("[painter] aux LPIPS/L1 needs a one-step sample: disabled for --obj fm")

    def save(p):
        ex = dict(hash=hash0)
        if gan1:
            ex.update(disc=Dn.state_dict(), opt_d=opt_d.state_dict())                      # v3
        RT.save_ckpt(p, net, opt, ema, step, cfg, elapsed0 + time.time() - t_start, extra=ex, mirror=cfg.ckpt_mirror)

    last_ckpt, t0, acc, n_acc, status = time.time(), time.time(), {}, 0, "done"
    while step < cfg.steps:
        if elapsed0 + time.time() - t_start > cfg.max_minutes * 60:
            status = "time cap"
            break
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            b = next(it)
        b = D.to_device(b, device)
        sc = RT.lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * sc
        img_f = gt_c = None
        done_bw = False
        if cfg.pano_gen and b["tgt"].ndim == 5:                                           # rollout training (panogen.pano_seq_step): backward per frame inside
            from . import panogen as PG
            opt.zero_grad(set_to_none=True)
            lv, logs, img_f, gt_c, _ = PG.pano_seq_step(net, Dn, b, vae, lp, cfg, device, adv_on=step >= cfg.gan_start, step=step, reader=reader)
            loss, done_bw = torch.tensor(lv), True
        else:
            cond, _ = net.prepare(b, cv_drop=gan1)
        if done_bw:
            pass
        elif cfg.pano_gen:                                                                  # single-panorama mode (panogen.py): roll aug, window losses
            from . import panogen as PG
            if cfg.pg_roll:
                b, cond = PG.roll_batch(b, cond)
            loss, logs, img_f, gt_c = PG.pano_g_loss(net, Dn, cond, b, vae, lp, cfg, device, adv_on=step >= cfg.gan_start, reader=reader)
        elif gan1:                                                                          # v3: one-step G with L1 + LPIPS (+ hinge GAN after gan_start); D step after the G step; masked by b["emask"] (elevated samples)
            loss, logs, img_f, gt_c = GAN.gan1_g_loss(net, Dn, cond, b, vae, lp, cfg, device, adv_on=step >= cfg.gan_start)
        elif cfg.obj == "meanflow":
            loss, logs = MF.meanflow_loss(net, cond, b["tgt"], cfg, mask=b["emask"][:, None])                 # fp32 (see meanflow.py)
        else:
            with RT.autocast(cfg, device):
                loss, logs = MF.fm_loss(net, cond, b["tgt"], cfg, mask=b["emask"][:, None])
        if aux_on and step % cfg.aux_every == 0 and not done_bw:
            al, al_logs = aux_loss(net, cond, b, vae, lp, cfg, device)
            loss = loss + al
            logs.update(al_logs)
        if not torch.isfinite(loss):
            log(f"[painter] step {step + 1}: non-finite loss, skipped")
            opt.zero_grad(set_to_none=True)
            continue
        if not done_bw:
            opt.zero_grad(set_to_none=True)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip)
        if not torch.isfinite(gn):
            log(f"[painter] step {step + 1}: non-finite grad norm, skipped")
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        ema.update(net)
        if gan1 and step >= cfg.gan_start:
            real = (b["elev"] == 0) if ("elev" in b and not cfg.pano_gen) else torch.ones(img_f.shape[0], dtype=torch.bool, device=img_f.device)   # elevated samples have no pixel ground truth: not shown to D
            if bool(real.any()):
                logs.update(GAN.d_step(Dn, opt_d, img_f[real], gt_c[real]))
        step += 1
        logs.update(loss=float(loss), gnorm=float(gn))
        for k, v in logs.items():
            acc.setdefault(k, []).append(v)
        acc.setdefault("elev_frac", []).append(float(b["elev"].float().mean()) if "elev" in b else 0.0)
        n_acc += 1
        if step % cfg.log_every == 0 or step == 1:
            msg = " ".join(f"{k}={sum(v) / len(v):.4g}" for k, v in sorted(acc.items()))
            log(f"[painter] step {step}/{cfg.steps} {(time.time() - t0) / n_acc:.2f}s/it lr {sc:.3f} | {msg}")
            acc, n_acc, t0 = {}, 0, time.time()
        log.heartbeat(arm=cfg.arm, step=step, steps=cfg.steps, elapsed_min=round((elapsed0 + time.time() - t_start) / 60, 2), loss=float(loss))
        if time.time() - last_ckpt > cfg.ckpt_minutes * 60:
            save(latest)
            last_ckpt = time.time()
    hash1 = RT.check_trunk_hash(cfg, R3_HASH)
    if hash1 != hash0:
        log(f"[painter] TRUNK HASH CHANGED {hash0} -> {hash1}; NOT saving")
        return "hash_changed", step
    save(latest)
    save(out / f"step_{step}.pt")
    log(f"[painter] {status} at step {step}; checkpoint {latest}; cumulative minutes {(elapsed0 + time.time() - t_start) / 60:.1f}")
    return status, step


def main(argv=None):
    cfg, _ = parse(argv)
    if cfg.smoke:
        cfg.batch, cfg.log_every, cfg.warmup, cfg.workers = 2, 1, 2, 0
        if "--steps" not in (argv or sys.argv):
            cfg.steps = 4
        if "--res" not in (argv or sys.argv):
            cfg.res = "96x160"
        cfg.width = cfg.width if "--width" in (argv or sys.argv) else "32,64,96"
    if cfg.train_reader:
        from . import reader as RD
        RD.train_reader(cfg)
        return 0
    status, _ = run(cfg)
    return 0 if status in ("done", "time cap") else 1


if __name__ == "__main__":
    sys.exit(main())
