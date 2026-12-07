"""LAYOUT READER = the critic of the self-correcting painter.   Train:  python -m painter.train --train-reader true --pano-gen true --occ-cond gt ... --reader-ckpt OUT.pt   (README, "Temporal training").

A small fully-convolutional net that reads a DECODED panorama window (RGB 0..1, height 8 h) and predicts, at LATENT resolution (one output cell per 8 x 8 pixels): the layout class of the first hit of the ray through the cell
(17 classes: 0 = no hit / free, 1..16 = the SurroundOcc classes of occ_cond.py; recovered from the 4-D palette part of the occupancy render by `occ_cond.class_from_cond`) and the normalised log-distance of that hit (channel 4 of the render).
TRAINING DATA = REAL target panoramas ONLY (stitched RGB, or their TAESD round trip with probability --reader-rt-p so that the reader also knows the decoder's look), labels = the occupancy render of the same frame, valid cells only
(render valid flag x pano emask). The painter never touches it: it is FROZEN when used as a critic (`critic_loss`): gradients flow through the reader into the decoded window, through the TAESD decoder into the painter.
Params: about 2 M at the defaults (--reader-ch 128 --reader-blocks 6), reported at start."""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import occ_cond as OC

NCLS = 17


def _gn(c):
    return nn.GroupNorm(8, c)


class Block(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=dil, dilation=dil)
        self.b = nn.Conv2d(c, c, 3, padding=1)
        self.n1, self.n2 = _gn(c), _gn(c)

    def forward(self, x):
        y = self.a(F.silu(self.n1(x)))
        return x + self.b(F.silu(self.n2(y)))


class LayoutReader(nn.Module):
    def __init__(self, ch=128, blocks=6):
        super().__init__()
        self.ch, self.blocks = ch, blocks
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(), nn.Conv2d(64, ch, 3, 2, 1))     # x 1/8
        self.body = nn.Sequential(*[Block(ch, (1, 2, 4)[i % 3]) for i in range(blocks)])
        self.head = nn.Conv2d(ch, NCLS + 1, 1)

    def forward(self, img):
        """img [B,3,H,W] 0..1 -> logits [B,17,H/8,W/8], dist [B,1,H/8,W/8] in 0..1 (sigmoid of the last channel)"""
        o = self.head(F.silu(self.body(self.stem(img * 2 - 1))))
        return o[:, :NCLS], torch.sigmoid(o[:, NCLS:])


def labels(occ):
    """occ [B,6,h,w] -> class [B,h,w] long, dist [B,1,h,w], valid [B,1,h,w]"""
    return OC.class_from_cond(occ), occ[:, 4:5], (occ[:, 5:6] > 0.5).float()


def reader_losses(logits, dist, occ, extra_mask=None):
    cls, d, v = labels(occ)
    if extra_mask is not None:
        v = v * extra_mask
    den = v.sum().clamp(min=1.0)
    ce = (F.cross_entropy(logits, cls, reduction="none")[:, None] * v).sum() / den
    l1 = ((dist - d).abs() * v).sum() / den
    acc = ((logits.argmax(1, keepdim=True) == cls[:, None]).float() * v).sum() / den
    return ce, l1, acc


def critic_loss(reader, img, occ_w):
    """the painter's critic term: CE on the class + L1 on the log-distance of the frozen reader's reading of the DECODED window `img` [N,3,H,L] against the conditioning layout `occ_w` [N,6,H/8,L/8] (valid cells only).
    -> (ce + l1, logs). The reader's parameters are frozen; gradients reach `img`."""
    logits, dist = reader(img)
    ce, l1, acc = reader_losses(logits, dist, occ_w)
    return ce + l1, dict(critic_ce=float(ce), critic_dist=float(l1), critic_acc=float(acc))


def load_reader(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    r = LayoutReader(ck["ch"], ck["blocks"])
    r.load_state_dict(ck["model"])
    return r.to(device).eval().requires_grad_(False), ck


def train_reader(cfg, device=None):
    """--train-reader true. Real panoramas only. -> final metrics dict (also in <reader-ckpt>.json)"""
    from . import occ_cond as OCm
    from . import panogen as PG
    from . import runtime as RT
    device = device or RT.pick_device()
    torch.manual_seed(cfg.seed)
    ds = PG.build(cfg, "train")
    if isinstance(ds, PG.SeqDS):
        ds = ds.base
    vae = RT.build_vae(cfg, device)
    net = LayoutReader(cfg.reader_ch, cfg.reader_blocks).to(device)
    print(f"[reader] params {sum(p.numel() for p in net.parameters())}, {len(ds)} real panoramas, steps {cfg.reader_steps}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.reader_lr, weight_decay=1e-4)
    from . import data as D
    loader = D.make_loader(ds, cfg.batch, 0 if cfg.smoke else cfg.workers, seed=cfg.seed)
    it, step, t0, hist = iter(loader), 0, time.time(), []
    while step < cfg.reader_steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader); b = next(it)
        b = D.to_device(b, device)
        with torch.no_grad():
            occ = OCm.cond_from_batch(cfg, b, "pano")
            rgb = b["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0
            if cfg.reader_rt_p > 0:
                rt = vae.decode(b["tgt"]).clamp(0, 1)
                use = (torch.rand(rgb.shape[0], device=device) < cfg.reader_rt_p).view(-1, 1, 1, 1)
                rgb = torch.where(use, rt, rgb)
            k = int(torch.randint(0, rgb.shape[-1] // 8, (1,)))                         # random horizontal roll (the seam is never special); images and labels together
            rgb, occ, em = torch.roll(rgb, 8 * k, -1), torch.roll(occ, k, -1), torch.roll(b["emask"][:, None].float(), k, -1)
        logits, dist = net(rgb)
        ce, l1, acc = reader_losses(logits, dist, occ, em)
        loss = ce + l1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        hist.append((float(ce), float(l1), float(acc)))
        if step % max(cfg.log_every, 1) == 0 or step == 1:
            m = [sum(x) / len(x) for x in zip(*hist[-50:])]
            print(f"[reader] step {step}/{cfg.reader_steps} ce {m[0]:.4f} dist_l1 {m[1]:.4f} acc {m[2]:.3f} {(time.time() - t0) / step:.2f}s/it", flush=True)
    m = [sum(x) / len(x) for x in zip(*hist[-50:])]
    res = dict(steps=step, ce=m[0], dist_l1=m[1], acc=m[2], params=sum(p.numel() for p in net.parameters()), train_only_on="real target panoramas (stitched RGB / TAESD round trip), valid cells", note="acc is on TRAINING batches; hold-out accuracy needs the val split")
    p = Path(cfg.reader_ckpt)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), ch=cfg.reader_ch, blocks=cfg.reader_blocks, ncls=NCLS, step=step, metrics=res), p)
    p.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("[reader] saved", p, json.dumps(res), flush=True)
    return res
