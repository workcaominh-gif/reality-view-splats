"""Shared helpers: device, frozen parts, checkpoints (atomic, mirrored, resumable), EMA, LR schedule, logging with an appended Drive copy, heartbeat."""
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

from . import model as M

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eval.fcw.e2e.runtime import mirror_ckpt, restore_from_mirror  # noqa: E402,F401  (reused as is: size-verified copy via temp name, pull latest.pt back on a fresh VM)


def pick_device():
    forced = os.environ.get("PAINTER_DEVICE")
    return forced or ("cuda" if torch.cuda.is_available() else "cpu")


def load_stats(cfg):
    p = Path(cfg.cache) / "stats.json" if cfg.cache else None
    return json.load(open(p)) if p and p.exists() else None


def build_vae(cfg, device):
    stats = load_stats(cfg)
    try:
        if cfg.smoke:
            import diffusers  # noqa: F401
        v = M.Vae(cfg.taesd_id, stats, stub=False)
    except Exception as e:                                           # noqa: BLE001
        if not cfg.smoke:
            raise
        print(f"[smoke] TAESD unavailable ({type(e).__name__}); conv stand-in", flush=True)
        v = M.Vae(cfg.taesd_id, stats, stub=True)
    return v.to(device)


def build_lpips(net, device, smoke):
    try:
        import lpips
        return lpips.LPIPS(net=net, verbose=False).to(device).eval().requires_grad_(False)
    except Exception as e:                                           # noqa: BLE001
        if not smoke:
            raise
        print(f"[smoke] lpips unavailable ({type(e).__name__}); L1 stand-in", flush=True)
        return lambda a, b: (a - b).abs().mean(dim=(1, 2, 3))


def check_trunk_hash(cfg, expect):
    """load the frozen R3h trunk (CPU, nothing flows through it in training) and assert its hash; returns the hash. In smoke without the checkpoint: skipped (None)."""
    if cfg.smoke and not Path(cfg.r3h).exists():
        return None
    return M.FrozenTrunk(cfg.r3h, cfg.trunk_tpool).assert_hash(expect)


class EMA:
    def __init__(self, net, decay):
        self.decay = decay
        self.sd = {k: v.detach().clone() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def update(self, net):
        for k, v in net.state_dict().items():
            if v.dtype.is_floating_point:
                self.sd[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.sd[k].copy_(v)

    def to(self, device):
        self.sd = {k: v.to(device) for k, v in self.sd.items()}


def lr_at(step, cfg):
    if step < cfg.warmup:
        return (step + 1) / cfg.warmup
    p = (step - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


def save_ckpt(path, net, opt, ema, step, cfg, elapsed, extra=None, mirror=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = dict(step=step, cfg=dict(vars(cfg)), model=net.state_dict(), ema=ema.sd if ema else None, opt=opt.state_dict() if opt else None, elapsed=elapsed, extra=extra or {}, time=time.time())
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)                                            # atomic
    if mirror and not mirror_ckpt(path, mirror):
        raise RuntimeError(f"mirror copy of {path} to {mirror} has the wrong size")


def load_ckpt(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class Log:
    """prints, appends to <out>/train.log and (when set) APPENDS to <mirror>/train.log on Drive (never overwritten); heartbeat.json on the mirror"""

    def __init__(self, out, mirror, name="train.log", hb_sec=60.0):
        Path(out).mkdir(parents=True, exist_ok=True)
        self.f = open(Path(out) / name, "a")
        self.mf = None
        self.mirror = Path(mirror) if mirror else None
        if self.mirror:
            self.mirror.mkdir(parents=True, exist_ok=True)
            self.mf = open(self.mirror / name, "a")
        self.hb_sec, self.last_hb = hb_sec, 0.0

    def __call__(self, s):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
        print(line, flush=True)
        for f in (self.f, self.mf):
            if f:
                f.write(line + "\n"); f.flush()

    def heartbeat(self, **kw):
        if self.mirror and time.time() - self.last_hb > self.hb_sec:
            self.last_hb = time.time()
            tmp = self.mirror / "heartbeat.json.tmp"
            tmp.write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)))
            os.replace(tmp, self.mirror / "heartbeat.json")


def autocast(cfg, device, enabled=True):
    if not enabled or cfg.amp == "none" or device != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if cfg.amp == "bf16" else torch.float16)


def load_into(net, sd, ck_cfg, cfg, what="checkpoint"):
    """load_state_dict with a LOUD shape check: the UNet input channels depend on --canvas / --nbr-p (source-type channel). Old checkpoints (no nbr_p in their cfg) = nbr_p 0."""
    c = ck_cfg or {}
    if c and c.get("arch", "small") != cfg.arch:
        raise SystemExit(f"FATAL: {what} was trained with --arch {c.get('arch', 'small')} but the flags ask for --arch {cfg.arch}")
    old = dict(canvas=c.get("canvas", "flat"), type_ch=str(c.get("canvas", "flat")) != "none" and float(c.get("nbr_p", 0.0)) > 0)
    new = dict(canvas=cfg.canvas, type_ch=cfg.type_ch)
    if old != new:
        raise SystemExit(f"FATAL: {what} was trained with canvas={old['canvas']} source-type-channel={old['type_ch']} but the flags ask for canvas={new['canvas']} source-type-channel={new['type_ch']}: "
                         f"pass matching flags (e.g. `--canvas {old['canvas']} --nbr-p {'0.5' if old['type_ch'] else '0'}`)")
    if bool(c.get("pano_gen", False)) != bool(cfg.pano_gen):
        raise SystemExit(f"FATAL: {what} was trained with --pano-gen {bool(c.get('pano_gen', False))} but the flags ask for {cfg.pano_gen}")
    old_conf, new_conf = bool(c.get("cv_conf", False)) and old["canvas"] != "none", bool(cfg.cv_conf) and new["canvas"] != "none"      # v3: canvas confidence channel
    if old_conf != new_conf:
        raise SystemExit(f"FATAL: {what} was trained with canvas-confidence-channel={old_conf} but the flags ask for {new_conf}: pass `--cv-conf {'true' if old_conf else 'false'}`")
    if (c.get("occ_cond", "none") != "none") != (cfg.occ_cond != "none"):
        raise SystemExit(f"FATAL: {what} was trained with --occ-cond {c.get('occ_cond', 'none')} but the flags ask for {cfg.occ_cond}: pass matching flags (the UNet has 6 more input channels with it)")
    if bool(c.get("prev_cond", False)) != bool(cfg.prev_cond):
        raise SystemExit(f"FATAL: {what} was trained with --prev-cond {bool(c.get('prev_cond', False))} but the flags ask for {cfg.prev_cond}: pass matching flags (the UNet has 6 more input channels with it)")
    if c.get("obj", cfg.obj) != cfg.obj and "gan1" in (c.get("obj"), cfg.obj):
        print(f"[warn] {what}: trained with --obj {c.get('obj')}, now --obj {cfg.obj} (loads, but the (r, t) conditioning meaning differs)", flush=True)
    if bool(c.get("colour_match", False)) != bool(cfg.colour_match):
        print(f"[warn] {what}: colour_match was {bool(c.get('colour_match', False))} at training, now {cfg.colour_match} (loads, but targets / metrics differ)", flush=True)
    if cfg.pano_gen and c:
        old_cs = c.get("canvas_space", "latent")                                   # checkpoints trained before --canvas-space existed saw latent canvases
        if cfg.canvas_space != old_cs:
            print(f"[warn] {what}: trained with --canvas-space {old_cs}: using it (the flags asked for {cfg.canvas_space}); the canvas distribution is part of what the model learned", flush=True)
            cfg.canvas_space = old_cs
    net.load_state_dict(sd)
