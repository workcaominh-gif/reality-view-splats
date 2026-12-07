"""PHASE 2 (and optional phase 1) of the world model: train the 7 heads from packed shards. world.py describes the model.

  python world_train.py --shards work/shards --checkpoint $D/jepa/vn_ft/vn_jepa_prod.pt --run work/world_run --mirror $D/hydra/world_run \
      --epochs 14 --steps 800 --batch 16
  python world_train.py --selftest [--code-dir DIR_WITH_modeling_finetune]     CPU, synthetic shards, random weights, 2 epochs + resume

* encoder = gen0 init only (no risk head, no anchor); pos-embed interpolated to 14x24; layer-wise lr decay 0.75, new heads x10
* Kendall learned log-variance per head (brake/ego initialised to the largest weight), bf16 autocast, EMA 0.999, cosine lr
* augmentation: h-flip (boxes, lateral offsets, path, roll), crop / pitch jitter, photometric; sampler oversamples turns, dense
  two-wheeler scenes and braking windows
* per epoch ONE printed line + metrics.jsonl: running train-batch metrics only (no eval pass, no gate)
* checkpoints EVERY epoch: last.pt (resume) and ema_epNN.pt (EMA weights, fp16, what render_results.py loads), mirrored to --mirror (Drive)
* hard stop: touch <stop-file> (default <mirror>/STOP) or --hours N: saves and exits rc 2; re-running the same command resumes
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import copy
import subprocess

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import heads as OLD  # noqa: E402  (only build_optimizer is reused)
import world as W  # noqa: E402
import world_data as WD  # noqa: E402


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def mirror(src, dst_dir):
    if dst_dir:
        Path(dst_dir).mkdir(parents=True, exist_ok=True)
        tmp = Path(dst_dir) / (Path(src).name + ".tmp")
        shutil.copy(src, tmp)
        os.replace(tmp, Path(dst_dir) / Path(src).name)


def load_v6_remap(st, own):
    """v6 checkpoint -> v7 layout: heat channels (old car, ped, bicycle, sign, light -> vehicle, pedestrian, cyclist, sign, light; cone new), obj / sem convs padded with the new
    channels, spat Linear index shift. Everything new (cam_emb, scene, lat_grid, s4, ...) stays at its init."""
    st = {k: v for k, v in st.items()}
    new = {}
    for k, v in st.items():
        k2 = k.replace("spat.3.", "spat.4.")
        if k2 not in own:
            continue
        o = own[k2]
        v = v.float() if v.dtype.is_floating_point else v
        if v.shape == o.shape:
            new[k2] = v
        elif k2 in ("heat.weight", "heat.bias"):
            t = o.clone()
            for i, j in enumerate((1, 3, 4, 5, 6)):
                t[i] = v[j]
            new[k2] = t
        elif v.dim() >= 1 and v.shape[1:] == o.shape[1:] and v.shape[0] < o.shape[0]:      # obj / sem conv: first rows are the old outputs
            t = o.clone()
            t[:v.shape[0]] = v
            new[k2] = t
        elif k2 == "log_var":
            t = o.clone()
            t[:min(len(v), len(o))] = v[:len(o)]
            new[k2] = t
    return new


def load_weights(path):
    p = Path(path) if path else Path(__file__).resolve().parent / "v7_loss_weights.json"
    return json.loads(p.read_text())


def load_opt_partial(opt, model, ck_opt, new_names):
    """Resume the AdamW moments of every parameter that existed in the checkpoint; the params in `new_names` (new layers) start with empty state.
    Group layout is the same as before (new params are 'new'-group members); within a group the old params keep their relative order."""
    names = {id(p): n for n, p in model.named_parameters()}
    n_ok = 0
    for g_new, g_old in zip(opt.param_groups, ck_opt["param_groups"]):
        old_names = [names[id(p)] for p in g_new["params"] if names[id(p)] not in new_names]
        if len(old_names) != len(g_old["params"]):
            say(f"opt resume: group size mismatch ({len(old_names)} vs {len(g_old['params'])}); this group restarts fresh")
            continue
        by_name = {names[id(p)]: p for p in g_new["params"]}
        for n, oi in zip(old_names, g_old["params"]):
            st = ck_opt["state"].get(oi)
            if st:
                opt.state[by_name[n]] = {k: (v.clone().to(by_name[n].device) if (torch.is_tensor(v) and v.ndim > 0) else (v.clone() if torch.is_tensor(v) else v)) for k, v in st.items()}   # 'step' stays a CPU scalar tensor
                n_ok += 1
    say(f"opt resume: moments restored for {n_ok} params, {len(new_names)} new params fresh")


def lr_scale(step, total, warm):
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm)))) * 0.97 + 0.03


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+")
    ap.add_argument("--checkpoint", default=None, help="gen0 student checkpoint (encoder init only)")
    ap.add_argument("--init-from", default=None, help="phase-1 last.pt / ema file to start phase 2 from (encoder + heads)")
    ap.add_argument("--run", default="world_run")
    ap.add_argument("--mirror", default=None)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--steps", type=int, default=800, help="steps per epoch (the sampler draws batch*steps samples)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--code-dir", default=os.environ.get("VIDEOMAE_DIR", "work"))
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--sync-from", default=None, help="waterfall: Drive shard dir; new complete shards are copied into --shards[0] at every epoch start")
    ap.add_argument("--sync-extra", nargs=2, default=None, metavar=("SRC", "DST"), help="second waterfall (BDD): copy new complete shards SRC -> DST every sync")
    ap.add_argument("--min-shards", type=int, default=1, help="wait (polling) until this many shards exist before the first epoch")
    ap.add_argument("--wait-hours", type=float, default=3.0, help="give up waiting for --min-shards after this long")
    ap.add_argument("--label-tag", default="labels_v0 (assumed camera, flow VO)", help="stored in every checkpoint and metrics line")
    ap.add_argument("--render-video", default=None, help="after every epoch render this clip with the fresh EMA checkpoint")
    ap.add_argument("--render-start", type=float, default=0.0)
    ap.add_argument("--render-seconds", type=float, default=20.0)
    ap.add_argument("--render-out", default=None, help="default <mirror>/../videos")
    ap.add_argument("--gt", action="store_true", help="ground-truth Waymo shards (gt_data.GTDataset)")
    ap.add_argument("--no-latent", action="store_true")
    ap.add_argument("--gt-val", default=None, help="val shard dir: after every epoch a background gt_render.py writes videos/epNN_20s.mp4 + metrics.jsonl")
    ap.add_argument("--gt-out", default=None)
    ap.add_argument("--brake-decel", type=float, default=1.5)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest(a.code_dir)
    return train(a)


def make_ds(a):
    if a.gt and W.V7:
        import gt_data7
        return gt_data7.GT7Dataset(a.shards, train=True, thr=a.brake_decel, latent=not a.no_latent, render=os.environ.get("RENDER_HEAD", "1") == "1")
    if a.gt:
        import gt_data
        return gt_data.GTDataset(a.shards, train=True, thr=a.brake_decel, latent=not a.no_latent, render=os.environ.get("RENDER_HEAD", "0") == "1")
    return WD.WorldDataset(a.shards, train=True)


def count_shards(dirs):
    return sum(len(list(Path(d).glob("*.ann.npz"))) for d in dirs)


def sync_shards(src, dst, limit=None):
    """copy complete shards (ann.npz is written last, atomically) that dst does not have yet; jpg first, ann last."""
    Path(dst).mkdir(parents=True, exist_ok=True)
    n = 0
    for ann in sorted(Path(src).glob("*.ann.npz")):
        if (Path(dst) / ann.name).exists():
            continue
        jpg = ann.with_name(ann.name.replace(".ann.npz", ".jpg"))
        if not jpg.exists():
            continue
        # waterfall safety: the packers write the .ann.npz LAST and atomically, so a visible ann means all its JPEGs are complete; v7 also takes FRONT_LEFT / FRONT_RIGHT
        side = [ann.with_name(ann.name.replace(".ann.npz", e)) for e in (".c2.jpg", ".c3.jpg")] if W.V7 else []
        side = [f for f in side if f.exists()]
        if W.V7 and ann.name.startswith("bdd") is False and len(side) < 2:
            continue                                                       # Waymo shard whose side-camera files are not there yet: skip this scan
        for f in [jpg] + side + [ann]:
            tmp = Path(dst) / (f.name + ".part")
            shutil.copy(f, tmp)
            os.replace(tmp, Path(dst) / f.name)
        n += 1
        if limit and n >= limit:
            break
    return n


def render_epoch(a, ep, run, dev):
    """auto video after every epoch: a subprocess (own CUDA context freed after), failures never stop training"""
    import subprocess
    out = a.render_out or str(Path(a.mirror or run).parent / "videos")
    ck = run / f"ema_ep{ep:02d}.pt"
    cmd = [sys.executable, "-u", str(HERE / "render_results.py"), "--ckpt", str(ck), "--videos", a.render_video, "--out", out,
           "--start", str(a.render_start), "--max-seconds", str(a.render_seconds), "--name", f"ep{ep:02d}_{int(a.render_seconds)}s.mp4",
           "--tag", a.label_tag, "--code-dir", a.code_dir]
    try:
        r = subprocess.run(cmd, timeout=1500)
        say(f"render ep{ep:02d} rc={r.returncode} -> {out}")
    except Exception as e:  # noqa: BLE001
        say("render failed (training continues):", repr(e))


def train(a):
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    stop = a.stop_file or (str(Path(a.mirror) / "STOP") if a.mirror else str(run / "STOP"))
    waited = time.time()
    while True:                                                   # waterfall: wait for enough shards to appear
        if a.sync_from:
            sync_shards(a.sync_from, a.shards[0], limit=a.min_shards)
        if count_shards(a.shards) >= max(1, a.min_shards):
            break
        if os.path.exists(stop) or time.time() - waited > a.wait_hours * 3600:
            say("no start: stop flag or wait timeout with", count_shards(a.shards), "shards")
            return 2
        say(f"waiting for shards: {count_shards(a.shards)}/{a.min_shards}")
        time.sleep(60)
    if a.sync_from:
        import threading

        def bg():
            while not os.path.exists(stop):
                try:
                    sync_shards(a.sync_from, a.shards[0])
                    if a.sync_extra:
                        sync_shards(a.sync_extra[0], a.sync_extra[1])
                except Exception as e:  # noqa: BLE001
                    say("bg sync error", repr(e))
                time.sleep(60)
        threading.Thread(target=bg, daemon=True).start()
    ds = make_ds(a)
    say(f"START training with {count_shards(a.shards)} shards, label version {a.label_tag}")
    say(f"{len(ds.segs)} segments, {len(ds)} windows; brake-positive windows "
        f"{int(ds.brake_pos.sum()) if a.gt else sum(1 for s, t in ds.index if (ds.segs[s].brake[t, 1:] == 1).any())}")
    if a.gt:
        say("sources (windows / sampling mass / brake-positive):", json.dumps(ds.source_info))
    assert len(ds) > 0, "no shards found"
    def make_loader(ds):
        return torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=ds.sampler(a.batch * a.steps), num_workers=a.workers, drop_last=True,
                                           prefetch_factor=4 if a.workers > 0 else None)
    net = W.build_encoder(a.checkpoint, a.code_dir)
    model = W.World(net).to(dev)
    ema = W.EMA(model, a.ema)
    lw = load_weights(os.environ.get("LOSS_WEIGHTS")) if W.V7 else None
    trunk = list(model.net.blocks[-1].parameters()) if W.V7 else []
    gn_every = int(os.environ.get("GRADNORM_EVERY", "200"))
    seen = {}                                                          # unique-window coverage: segment name -> bool[n, 3 cams]
    tgt = copy.deepcopy(model.net).eval().requires_grad_(False) if (a.gt and not a.no_latent) else None
    opt = OLD.build_optimizer(model, lr=a.lr)
    base_lr = [g["lr"] for g in opt.param_groups]
    ep0, step = 0, 0
    last = run / "last.pt"
    if not last.exists() and a.mirror and (Path(a.mirror) / "last.pt").exists():
        shutil.copy(Path(a.mirror) / "last.pt", last)
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        miss = model.load_state_dict(ck["model"], strict=False)                  # v7b: new Gaussian-head layers are absent from a v7 checkpoint (they start zero-init)
        if miss.missing_keys or miss.unexpected_keys:
            say(f"resume: {len(miss.missing_keys)} new params kept at init, {len(miss.unexpected_keys)} unexpected:", sorted({k.split('.')[0] for k in miss.missing_keys}), miss.unexpected_keys[:3])
        sh_ = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
        sh_.update({k: v.float().to(sh_[k].device) for k, v in ck["ema"].items() if k in sh_ and v.shape == sh_[k].shape})   # same device as the model (the EMA update mixes them)
        ema.shadow = sh_
        if miss.missing_keys:
            load_opt_partial(opt, model, ck["opt"], set(miss.missing_keys))
        else:
            opt.load_state_dict(ck["opt"])
        ep0, step = ck["epoch"], ck["step"]
        if tgt is not None:                                   # future-latent target encoder: restart from the resumed encoder (was: reset to the pretrained init on every resume)
            tgt.load_state_dict(ck["tgt"] if "tgt" in ck else model.net.state_dict())
        say(f"resumed at epoch {ep0} step {step}")
    elif a.init_from:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        st = ck.get("model") or ck["ema"]
        own = model.state_dict()
        if W.V7:
            st = load_v6_remap(st, own)
        st = {k: v.float() if v.dtype.is_floating_point else v for k, v in st.items() if k in own}
        if st["log_var"].shape != own["log_var"].shape:                 # v1 -> v2: pad the Kendall log-variances of the new heads with 0
            lv = own["log_var"].clone()
            lv[:len(st["log_var"])] = st["log_var"]
            st["log_var"] = lv
        model.load_state_dict(st, strict=False)
        ema = W.EMA(model, a.ema)
        if tgt is not None and os.environ.get("TGT_FROM_INIT") == "1":      # v7.1: the latent target encoder starts from the resumed encoder, not the pretrained init
            tgt.load_state_dict(model.net.state_dict())
        say("initialised from", a.init_from)
    total = a.epochs * a.steps
    warm = min(300, total // 10)
    for ep in range(ep0, a.epochs):
        if ep > ep0:
            ds = make_ds(a)            # rescan: shards that landed during the last epoch join now
            assert len(ds) > 0
            say(f"epoch {ep + 1}: {len(ds.segs)} shards, {len(ds)} windows", json.dumps(getattr(ds, "source_info", {})))
        sampler_ = ds.sampler(a.batch * a.steps)
        sampled = list(sampler_) if W.V7 else None                   # draw the epoch's indices up front so unique coverage can be logged
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=sampled, num_workers=a.workers, drop_last=True, prefetch_factor=4 if a.workers > 0 else None) if W.V7 else make_loader(ds)
        model.train()
        met, run_loss, n, t0 = W.Metrics(), {}, 0, time.time()
        for batch in dl:
            if os.path.exists(stop) or (a.hours and time.time() - t_start > a.hours * 3600):
                save(model, ema, opt, ep, step, run, a.mirror, tag=False, label=a.label_tag)
                say("STOP flag / time cap: saved last.pt, exiting rc=2")
                return 2
            bt = W.to_device(batch, dev)
            for g, b in zip(opt.param_groups, base_lr):
                g["lr"] = b * lr_scale(step, total, warm)
            x = W.prep_video(bt["video"], train=True)
            if tgt is not None:                                   # self-supervised future latent: EMA copy of our own encoder on the clip ending +1 s
                with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    tk = W.tokens(tgt, W.prep_video(bt["fvideo"], train=False)).float()          # B 8 GH GW C of the clip AFTER the input window
                    bt["latent"] = torch.nn.functional.adaptive_avg_pool2d(tk.mean(1).permute(0, 3, 1, 2), (3, 4)) if W.LATENT_GRID else tk.mean((1, 2, 3))
                    if W.LATENT_GRID and (W.LATENT_DELTA or n % 20 == 19 or n == 0):    # target encoder on the INPUT clip: every step for v7d (change target), else metric steps (copy baseline)
                        tn = W.tokens(tgt, W.prep_video(bt["video"], train=False)).float()
                        bt["latent_now"] = torch.nn.functional.adaptive_avg_pool2d(tn.mean(1).permute(0, 3, 1, 2), (3, 4))
                bt["has_latent"] = bt["lat_ok"] if "lat_ok" in bt else torch.ones(x.shape[0], dtype=torch.bool, device=dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                kw = dict(cam=bt["cam_id"]) if W.V7 else {}
                out = model(x, src=bt["video"][:, -1], gcam=(bt["rinv"], bt["rK"] * 2.0), **kw) if "rinv" in bt else model(x, **kw)
            L = W.head_losses(out, bt)
            if W.V7:
                loss, parts, wd = W.fixed_weighted(L, lw)
                if not torch.is_tensor(loss):
                    loss = model.log_var.sum() * 0.0
                if gn_every and step % gn_every == 0 and wd:                                      # weighted gradient norm of every task on the last trunk block
                    gnorm = {}
                    for h, v in wd.items():
                        g_ = torch.autograd.grad(v, trunk, retain_graph=True, allow_unused=True)
                        gnorm[h] = round(float(torch.sqrt(sum((x_.float() ** 2).sum() for x_ in g_ if x_ is not None) + 0.0)), 4)
                    with open(run / "gradnorm.jsonl", "a") as gf:
                        gf.write(json.dumps(dict(step=step, gradnorm=gnorm)) + "\n")
                    say("gradnorm", json.dumps(gnorm))
            else:
                loss, parts = W.kendall(L, model.log_var)
            if os.environ.get("RENDER_HEAD") == "1" and not torch.isfinite(loss):     # fail fast: v5 job self-stops on this
                raise RuntimeError(f"NON-FINITE LOSS at step {step}: {parts}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ema.update(model, step)
            if tgt is not None:
                with torch.no_grad():
                    dd = 0.996
                    tp, mp_ = list(tgt.parameters()), list(model.net.parameters())
                    torch._foreach_mul_(tp, dd)
                    torch._foreach_add_(tp, [p.detach() for p in mp_], alpha=1 - dd)
            step += 1
            n += 1
            for k, v in parts.items():
                run_loss[k] = run_loss.get(k, 0.0) + v
            if n % 20 == 0 or n == 1:
                met.update({k: (v.detach() if torch.is_tensor(v) else v) for k, v in out.items()}, bt)
            elif "_kp_stats" in bt:                               # pose labels are rare: count them on every step
                met.add_kp(bt["_kp_stats"])
            if n % 100 == 0:
                if os.environ.get("JOBLOG"):
                    left = (a.epochs - ep - 1) * a.steps + a.steps - n
                    eta = (time.time() - t0) / n * left / 60
                    with open(os.environ["JOBLOG"], "a") as jf:
                        jf.write(f"{time.strftime('%H:%M:%S')} step {step}/{total} - train ep {ep + 1}/{a.epochs} loss {float(loss):.3f} - ETA {eta:.0f} min (labels_v0)\n")
                say(f"ep {ep + 1} step {n}/{a.steps} loss {float(loss):.3f}", {k: round(v / n, 3) for k, v in run_loss.items()})
            if n >= a.steps:
                break
        if W.V7:
            idx_ = np.array([ds.index[i] for i in sampled]) if sampled else np.zeros((0, 3), int)
            for si_, t_, c_ in (idx_.tolist() if len(idx_) else []):
                seen.setdefault(ds.segs[si_].name, set()).add((t_, c_))
            tot_ = len(ds)
            cov = dict(unique_windows_seen=sum(len(v) for v in seen.values()), windows_available=tot_, drives_touched=len(seen))
            say("coverage", json.dumps(cov))
        rec = dict(epoch=ep + 1, step=step, labels=a.label_tag, shards=len(ds.segs), sec=round(time.time() - t0), loss={k: round(v / max(n, 1), 4) for k, v in run_loss.items()},
                   log_var={h: round(float(v), 3) for h, v in zip(W.HEADS, model.log_var)} if not W.V7 else None, metrics=met.summary(), **(dict(coverage=cov, source_info=ds.source_info) if W.V7 else {}))
        with open(run / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        say("EPOCH", json.dumps(rec))
        save(model, ema, opt, ep + 1, step, run, a.mirror, tag=True, label=a.label_tag)
        if a.gt_out:
            try:
                Path(a.gt_out).mkdir(parents=True, exist_ok=True)
                shutil.copy(run / "metrics.jsonl", Path(a.gt_out) / "metrics.jsonl")
            except Exception as e:  # noqa: BLE001
                say("metrics copy failed", repr(e))
        if os.environ.get("VAL_HOOK"):                              # v7.1: synchronous per-epoch val / gates; exit code 42 = early stop
            if dev == "cuda":
                torch.cuda.empty_cache()
            rc_ = subprocess.run(os.environ["VAL_HOOK"].split() + [str(run / f"ema_ep{ep + 1:02d}.pt"), str(ep + 1)]).returncode
            say("val hook rc", rc_)
            if rc_ == 42:
                say("EARLY STOP: a gate failed badly")
                return 42
        if a.gt and a.gt_val and dev == "cuda":                    # background: shares the GPU, never blocks the next epoch
            out_dir = a.gt_out or str(Path(a.mirror or run).parent)
            cmd = [sys.executable, "-u", str(HERE / ("gt_render7.py" if W.V7 else "gt_render.py")), "--ckpt", str(run / f"ema_ep{ep + 1:02d}.pt"), "--val-shards", a.gt_val,
                   "--out", out_dir + "/videos", "--name", f"ep{ep + 1:02d}_20s.mp4", "--metrics-jsonl", out_dir + "/metrics.jsonl",
                   "--epoch", str(ep + 1), "--brake-decel", str(a.brake_decel), "--code-dir", a.code_dir, "--max-eval-segs", "6"]
            subprocess.Popen(cmd, stdout=open(str(run / f"render_ep{ep + 1:02d}.log"), "w"), stderr=subprocess.STDOUT)
        if W.V7 and dev == "cuda" and (ep + 1) % int(os.environ.get("REALITY_EVERY", "3")) == 0 and os.environ.get("REALITY", "1") == "1":   # milestone reality-view videos (author rule); never blocks training
            try:
                subprocess.Popen(["bash", str(HERE / "v7_reality.sh"), str(run / f"ema_ep{ep + 1:02d}.pt"), str(Path(a.gt_out or run) / "reality" / f"ep{ep + 1:02d}")],
                                 stdout=open(str(run / f"reality_ep{ep + 1:02d}.log"), "w"), stderr=subprocess.STDOUT)
            except Exception as e:  # noqa: BLE001
                say("reality launch failed", repr(e))
        if a.render_video and dev == "cuda" and not a.gt:
            render_epoch(a, ep + 1, run, dev)
    say("training done")
    return 0


def save(model, ema, opt, epoch, step, run, mirror_dir, tag, label=""):
    atomic_save(dict(model=model.state_dict(), ema=ema.shadow, opt=opt.state_dict(), epoch=epoch, step=step, labels=label), run / "last.pt")
    files = ["last.pt", "metrics.jsonl"]
    if tag:
        name = f"ema_ep{epoch:02d}.pt"
        atomic_save(dict(ema={k: (v.half() if v.dtype == torch.float32 else v) for k, v in ema.shadow.items()}, epoch=epoch, step=step, labels=label,
                         heads=list(W.HEADS)), run / name)
        files.append(name)
    for f in files:
        if (run / f).exists():
            mirror(run / f, mirror_dir)


def selftest(code_dir):
    import tempfile
    import world_pack as WP
    d = Path(WP.selftest())
    ds = WD.WorldDataset(d, train=True)
    print("windows", len(ds), "brake windows", sum(1 for s, t in ds.index if (ds.segs[s].brake[t, 1:] == 1).any()))
    s = ds[0]
    assert s["video"].shape == (16, W.H_IN, W.W_IN, 3) and s["obj_box"].shape == (W.MAXO, 4)
    # flip + crop keep boxes consistent
    base = ds.build(ds.segs[0], ds.index[5][1])
    import copy
    f1 = copy.deepcopy(base)
    WD.flip_sample(f1)
    WD.flip_sample(f1)
    assert np.allclose(np.nan_to_num(f1["obj_box"]), np.nan_to_num(base["obj_box"]), atol=1e-6)
    run = Path(tempfile.mkdtemp())
    args = ["--shards", str(d), "--run", str(run / "r"), "--mirror", str(run / "m"), "--epochs", "2", "--steps", "3", "--batch", "2",
            "--workers", "0", "--code-dir", code_dir]
    assert main(args) == 0
    assert (run / "m" / "ema_ep02.pt").exists() and (run / "m" / "last.pt").exists()
    assert main(args) == 0                                       # resume: nothing left to do
    (run / "m" / "STOP").write_text("x")
    shutil.rmtree(run / "r" / "last.pt", ignore_errors=True)
    args2 = args[:]
    args2[args2.index("--epochs") + 1] = "3"
    assert main(args2) == 2                                      # stop flag honoured, saved
    rec = [json.loads(x) for x in (run / "r" / "metrics.jsonl").read_text().splitlines()]
    print("metrics keys:", sorted(rec[-1]["metrics"]))
    assert all(np.isfinite(v) for r in rec for v in r["loss"].values())
    print("TRAIN SELFTEST OK", run)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
