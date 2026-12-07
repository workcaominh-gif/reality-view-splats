"""LEGACY (19-head plan, off by default since 24/11/2026: run 1 is world.py / world_train.py, 7 heads). Kept for reference.

Hydra heads, losses and a multitask training stub on the gen0 ViT-S student (docs/hydra_plan.md).

WHAT THIS ADDS TO THE STUDENT. The student (fcw_student.Student -> VideoMAEv2 VisionTransformer, tubelet 2, patch 16) turns
16 frames into 8 x h x w tokens (h = w = S / 16, 8 temporal slices). The shipped model mean-pools them into ONE vector and
applies one linear layer (the risk head). That pooled path is kept exactly (same fc_norm, same head, same loss hook), and the
unpooled tokens now feed:

  per-frame heads  (read the LAST temporal slice = frames 15-16, a stride-16 map)
      ViTDet simple feature pyramid (strides 4, 8, 16, 32)  ->  detection (anchor-free, stride 8), lane marking,
      drivable area, metric depth (stride 4 merged map)
  clip-level heads (read the whole 8 x h x w token volume: mean over time + last-minus-first slice)
      risk (existing pooled head, untouched), corridor entry (hindsight 1/2/3 s bins + dense corridor aux),
      closing rate (per-object vz read at box centres)

BORROWED (licence, what, file):
  facebookresearch/detectron2 (Apache-2.0)  SimpleFeaturePyramid, detectron2/modeling/backbone/vit.py:363 (ported: the
                                           ConvTranspose x2 / x4, MaxPool x0.5, 1x1 + 3x3 conv + LayerNorm per level; the
                                           Backbone/top_block plumbing is dropped)
  chequanghuy/TwinLiteNetPlus (MIT)        lane / drivable loss recipe: Tversky (alpha .9 lane, .7 drivable; gamma 4/3) + focal
                                           (alpha .25, gamma 2), loss.py TotalLoss and hyperparameters/twinlitev2_hyper.yaml
  datvuthanh/HybridNets (MIT)              same Tversky(.7,.3,4/3) + FocalSeg(.25) pair for segmentation, hybridnets/model.py:19-20;
                                           BiFPN-decoder idea of summing upsampled pyramid levels into one dense map
  hustvl/YOLOP (MIT)                       multi-head loss with per-head gains (lambdas) and CIoU box term, lib/core/loss.py
  DepthAnything/Depth-Anything-V2 (Apache) SiLogLoss(lambd=0.5), metric_depth/util/loss.py
  CenterNet (Zhou et al. 2019)             penalty-reduced focal loss on a centre heat map (formula only, own code)
OURS: the anchor-free head layout, token extraction, pos-embed resizing, entry head, vz sampling, loss routing and masks.

MASKS, NOT ZEROS. A sample whose label is missing for a head (BDD100K keyframe rule, schema.py) contributes nothing to that
head's loss. Every loss returns a zero tensor when no sample in the batch has the label.

  python heads.py --selftest [--size 224 256 320]    shapes + finite losses + gradients into the encoder, CPU, random weights
"""
import argparse
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
FCW = HERE.parent
for _p in (str(HERE), str(FCW), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from schema import CLIP_FRAMES, DET_CLASSES, LABEL_RES  # noqa: E402

NC = len(DET_CLASSES)


# ----------------------------------------------------------------------------- ViT tokens


def sinusoid_resize(pos, t, h0, w0, h, w):
    """Trilinear resize of the fixed sinusoid table [1, t*h0*w0, C] to a [1, t*h*w, C] grid (positions keep their meaning
    over the picture, as MAE/ViTDet do for learned tables). Used when fine-tuning at a larger input than 224."""
    c = pos.shape[-1]
    g = pos.reshape(1, t, h0, w0, c).permute(0, 4, 1, 2, 3)
    g = F.interpolate(g, size=(t, h, w), mode="trilinear", align_corners=False)
    return g.permute(0, 2, 3, 4, 1).reshape(1, t * h * w, c)


def build_net(size=224, weights=None, code_dir="work", drop_path=0.1):
    """gen0 backbone at `size` px. Loads a fcw_student checkpoint (a whole Student state dict or its .net) when given.
    size != 224 rebuilds the patch grid (16-px patches -> size/16) and resizes the fixed sinusoid pos-embed (see above);
    the weights themselves are independent of the grid."""
    import fcw_student as S

    st = S.Student(None, code_dir=code_dir, drop_path=drop_path)
    net = st.net
    if size != 224:
        import modeling_finetune as M
        from functools import partial  # noqa: F401

        old = net
        net = M.VisionTransformer(img_size=size, patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4,
                                  qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), num_classes=1,
                                  all_frames=CLIP_FRAMES, tubelet_size=2, drop_path_rate=drop_path, use_mean_pooling=True,
                                  init_scale=0.001)
        net.pos_embed = sinusoid_resize(old.pos_embed, CLIP_FRAMES // 2, 14, 14, size // 16, size // 16)
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=False)
        for k in ("module", "model", "state_dict"):
            if isinstance(state, dict) and k in state:
                state = state[k]
        state = {k.removeprefix("net."): v for k, v in state.items()}
        own = net.state_dict()
        keep = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
        net.load_state_dict(keep, strict=False)
        print(f"loaded {len(keep)}/{len(own)} tensors from {weights}")
    return net


def vit_tokens(net, x):
    """x: B x 3 x 16 x S x S -> (tokens B x T' x h x w x C after fc_norm, pooled risk feature B x C). Same arithmetic as
    VisionTransformer.forward_features, without the final mean."""
    B = x.size(0)
    t = net.patch_embed(x)
    t = t + net.pos_embed.expand(B, -1, -1).type_as(t).to(t.device)
    t = net.pos_drop(t)
    for blk in net.blocks:
        t = blk(t)
    pooled = net.fc_norm(t.mean(1))
    T = CLIP_FRAMES // net.tubelet_size
    n = t.shape[1] // T
    h = w = int(round(math.sqrt(n)))
    tok = net.fc_norm(t).reshape(B, T, h, w, -1)
    return tok, pooled


# ----------------------------------------------------------------------------- modules


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.w, self.b, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.w[:, None, None] * x + self.b[:, None, None]


class SimpleFeaturePyramid(nn.Module):
    """Port of detectron2's SimpleFeaturePyramid (ViTDet): one stride-16 map -> maps at scale_factors x. Scale 4 =
    two ConvTranspose (C -> C/2 -> C/4), 2 = one ConvTranspose (C -> C/2), 1 = identity, 0.5 = MaxPool; each level then gets
    1x1 conv + LN + 3x3 conv + LN to `out`. Core ML converts ConvTranspose / MaxPool / LN as is."""

    def __init__(self, dim=384, out=128, scales=(4.0, 2.0, 1.0, 0.5)):
        super().__init__()
        self.scales, self.levels = scales, nn.ModuleList()
        for s in scales:
            od = dim
            if s == 4.0:
                layers = [nn.ConvTranspose2d(dim, dim // 2, 2, 2), LayerNorm2d(dim // 2), nn.GELU(),
                          nn.ConvTranspose2d(dim // 2, dim // 4, 2, 2)]
                od = dim // 4
            elif s == 2.0:
                layers, od = [nn.ConvTranspose2d(dim, dim // 2, 2, 2)], dim // 2
            elif s == 1.0:
                layers = []
            elif s == 0.5:
                layers = [nn.MaxPool2d(2, 2)]
            else:
                raise NotImplementedError(s)
            layers += [nn.Conv2d(od, out, 1, bias=False), LayerNorm2d(out), nn.Conv2d(out, out, 3, padding=1, bias=False),
                       LayerNorm2d(out)]
            self.levels.append(nn.Sequential(*layers))

    def forward(self, f):
        return [lv(f) for lv in self.levels]  # strides 4, 8, 16, 32 for a stride-16 input


def conv_gn(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True))


class DenseHead(nn.Module):
    def __init__(self, c, out):
        super().__init__()
        self.net = nn.Sequential(conv_gn(c, c), conv_gn(c, c), nn.Conv2d(c, out, 1))

    def forward(self, x):
        return self.net(x)


class DetHead(nn.Module):
    """Anchor-free (CenterNet / FCOS-style) on the stride-8 level: class heat map, box distances to the four edges
    (fraction of the picture), traffic-light colour. Chosen over anchors (YOLOP, HybridNets) to avoid anchor k-means on a
    new aspect ratio, and over DETR (Hungarian matching needs long schedules; stage-1 data is 100k images)."""

    def __init__(self, c, nc=NC):
        super().__init__()
        self.tower = nn.Sequential(conv_gn(c, c), conv_gn(c, c))
        self.heat, self.ltrb, self.tl = nn.Conv2d(c, nc, 1), nn.Conv2d(c, 4, 1), nn.Conv2d(c, 4, 1)
        nn.init.constant_(self.heat.bias, -4.6)  # prior 0.01

    def forward(self, x):
        t = self.tower(x)
        return dict(heat=self.heat(t), ltrb=F.softplus(self.ltrb(t)) * 0.1, tl=self.tl(t))


class EntryHead(nn.Module):
    """Corridor entry: attention pooling over the temporal feature map -> 4 logits (none, (0,1], (1,2], (2,3] s)."""

    def __init__(self, c, hidden=256):
        super().__init__()
        self.att = nn.Conv2d(c, 1, 1)
        self.mlp = nn.Sequential(nn.Linear(c, hidden), nn.GELU(), nn.Linear(hidden, 4))

    def forward(self, f):
        a = self.att(f).flatten(2).softmax(-1)               # B x 1 x hw
        v = (f.flatten(2) * a).sum(-1)                        # B x C
        return self.mlp(v)


class Hydra(nn.Module):
    """student net + pyramid + heads. forward(x) -> dict of raw outputs (logits, maps)."""

    def __init__(self, net, width=128, heads=("det", "lane", "drivable", "depth", "entry", "vz"), dense_source="vit"):
        super().__init__()
        self.net, self.heads, self.width = net, tuple(heads), width
        C = net.embed_dim
        self.dense_source = dense_source
        self.fpn = SimpleFeaturePyramid(C, width) if dense_source == "vit" else None
        self.t_fuse = nn.Sequential(nn.Conv2d(2 * C, C, 1), nn.GELU())  # [mean over time ; last - first]
        if "det" in heads:
            self.det = DetHead(width)
        if "lane" in heads:
            self.lane = DenseHead(width, 1)
        if "drivable" in heads:
            self.drivable = DenseHead(width, 3)
        if "depth" in heads:
            self.depth = DenseHead(width, 1)
        if "entry" in heads:
            self.entry, self.corridor = EntryHead(C), nn.Sequential(conv_gn(C, 128, 1), nn.Conv2d(128, 1, 1))
        if "vz" in heads:
            self.vz = nn.Sequential(conv_gn(C, 128, 1), nn.Conv2d(128, 1, 1))

    def forward(self, x, ext_feats=None):
        tok, pooled = vit_tokens(self.net, x)                       # B T h w C
        out = dict(risk=self.net.head(self.net.head_dropout(pooled)).reshape(-1))   # existing head, unchanged
        last = tok[:, -1].permute(0, 3, 1, 2).contiguous()          # B C h w, frames 15-16
        tmp = torch.cat([tok.mean(1), tok[:, -1] - tok[:, 0]], -1).permute(0, 3, 1, 2).contiguous()
        tmp = self.t_fuse(tmp)
        feats = ext_feats if self.dense_source == "external" else self.fpn(last)   # p2 p3 p4 p5
        p2, p3, p4 = feats[0], feats[1], feats[2]
        dense = p2 + F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False) \
            + F.interpolate(p4, size=p2.shape[-2:], mode="bilinear", align_corners=False)   # HybridNets-style merge
        if "det" in self.heads:
            out["det"] = self.det(p3)
        if "lane" in self.heads:
            out["lane"] = self.lane(dense)
        if "drivable" in self.heads:
            out["drivable"] = self.drivable(dense)
        if "depth" in self.heads:
            out["depth"] = self.depth(dense)
        if "entry" in self.heads:
            out["entry"], out["corridor"] = self.entry(tmp), self.corridor(tmp)
        if "vz" in self.heads:
            out["vz"] = self.vz(tmp)
        return out


class ExternalDenseNeck(nn.Module):
    """FALLBACK (docs/hydra_plan.md section 7): project the pyramid of a small image backbone (e.g. FastViT-T8/S12 features at
    strides 4, 8, 16, 32) to `width` so Hydra(dense_source="external") can use it for the per-frame heads while the ViT-S stays
    the risk / world trunk. Not trained or tested beyond shapes."""

    def __init__(self, in_channels=(64, 128, 256, 512), width=128):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, width, 1, bias=False), LayerNorm2d(width),
                                                 nn.Conv2d(width, width, 3, padding=1, bias=False), LayerNorm2d(width))
                                   for c in in_channels])

    def forward(self, feats):
        return [p(f) for p, f in zip(self.proj, feats)]


# ----------------------------------------------------------------------------- losses


def resize_to(t, hw, mode):
    if t.shape[-2:] == tuple(hw):
        return t
    if mode == "nearest":
        return F.interpolate(t, size=hw, mode="nearest")
    if t.shape[-1] > hw[1]:
        return F.interpolate(t, size=hw, mode="area")
    return F.interpolate(t, size=hw, mode="bilinear", align_corners=False)


def zero(ref):
    return ref.sum() * 0.0


def focal_bce(logit, target, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    a = alpha * target + (1 - alpha) * (1 - target)
    return (a * (1 - pt) ** gamma * bce).mean()


def tversky(prob, target, alpha, gamma=4.0 / 3, eps=1e-6):
    """Binary soft Tversky loss, (1 - TI) ** gamma, alpha weights false negatives' complement as in TwinLiteNet+/HybridNets
    (alpha .9 on lanes: thin structures, recall matters)."""
    dims = tuple(range(1, prob.dim()))
    tp = (prob * target).sum(dims)
    fp = (prob * (1 - target)).sum(dims)
    fn = ((1 - prob) * target).sum(dims)
    ti = (tp + eps) / (tp + alpha * fp + (1 - alpha) * fn + eps)
    return ((1 - ti) ** gamma).mean()


def lane_loss(logit, target, has):
    if not has.any():
        return zero(logit)
    lg, tg = logit[has], resize_to(target[has].unsqueeze(1).float(), logit.shape[-2:], "area")
    return tversky(torch.sigmoid(lg), tg, 0.9) + focal_bce(lg, tg)


def drivable_loss(logit, target, has):
    if not has.any():
        return zero(logit)
    lg = logit[has]
    tg = resize_to(target[has].unsqueeze(1).float(), lg.shape[-2:], "nearest").squeeze(1).long()
    ce = F.cross_entropy(lg, tg, ignore_index=255)
    valid = (tg != 255)
    prob = lg.softmax(1)
    oh = F.one_hot(tg.clamp(max=2), 3).permute(0, 3, 1, 2).float() * valid[:, None]
    tv = sum(tversky(prob[:, c] * valid, oh[:, c], 0.7) for c in range(2)) / 2   # direct, alternative
    return ce + tv


def silog(pred_log, target, lam=0.5):
    """DepthAnything V2 SiLogLoss on log depth (target > 0 valid)."""
    valid = target > 0.1
    if valid.sum() < 16:
        return zero(pred_log)
    d = torch.log(target[valid]) - pred_log[valid]
    return torch.sqrt((d ** 2).mean() - lam * d.mean() ** 2 + 1e-8)


def depth_loss(out, target, has):
    if not has.any():
        return zero(out)
    pred = out[has][:, 0]
    tg = resize_to(target[has].unsqueeze(1).float(), pred.shape[-2:], "nearest")[:, 0]
    return silog(pred, tg)               # the head predicts log metres


def corridor_loss(logit, target, has):
    if not has.any():
        return zero(logit)
    tg = resize_to(target[has].unsqueeze(1).float(), logit.shape[-2:], "area")
    return F.binary_cross_entropy_with_logits(logit[has], tg) + tversky(torch.sigmoid(logit[has]), tg, 0.7)


def entry_loss(logit, cls, weights=(0.5, 1.0, 1.0, 1.0)):
    m = cls >= 0
    if not m.any():
        return zero(logit)
    return F.cross_entropy(logit[m], cls[m], weight=torch.tensor(weights, device=logit.device))


def centernet_focal(logit, gt, npos, cmask=None):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pl = -((1 - p) ** 2) * torch.log(p) * pos
    nl = -((1 - gt) ** 4) * (p ** 2) * torch.log(1 - p) * (1 - pos)
    if cmask is not None:                       # classes this source does not label (MOT has no light / sign): no loss
        pl, nl = pl * cmask, nl * cmask
    return (pl.sum() + nl.sum()) / max(npos, 1)


def giou(a, b, eps=1e-7):
    ix1, iy1, ix2, iy2 = torch.max(a[:, 0], b[:, 0]), torch.max(a[:, 1], b[:, 1]), torch.min(a[:, 2], b[:, 2]), torch.min(a[:, 3], b[:, 3])
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    aa, ab = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa + ab - inter + eps
    cx1, cy1, cx2, cy2 = torch.min(a[:, 0], b[:, 0]), torch.min(a[:, 1], b[:, 1]), torch.max(a[:, 2], b[:, 2]), torch.max(a[:, 3], b[:, 3])
    c = (cx2 - cx1) * (cy2 - cy1) + eps
    return inter / union - (c - union) / c


def det_targets(boxes, cls, H, W, nc=NC):
    """Gaussian centre heat map (CenterNet radius from box size) + the 3x3 cells around each centre as positives.
    Returns heat nc x H x W, list of (cell y, cell x, box index, weight)."""
    heat = torch.zeros(nc, H, W)
    pos = []
    ys, xs = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    for i, (b, c) in enumerate(zip(boxes, cls)):
        cx, cy = float((b[0] + b[2]) / 2 * W), float((b[1] + b[3]) / 2 * H)
        bw, bh = max(float(b[2] - b[0]) * W, 1e-3), max(float(b[3] - b[1]) * H, 1e-3)
        sigma = max(0.5, (bw + bh) / 12.0)
        g = torch.exp(-((xs - int(cx)) ** 2 + (ys - int(cy)) ** 2) / (2 * sigma ** 2))
        g[g < 0.01] = 0
        heat[int(c)] = torch.max(heat[int(c)], g)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, x = int(cy) + dy, int(cx) + dx
                if 0 <= y < H and 0 <= x < W:
                    pos.append((y, x, i, 1.0 if dx == dy == 0 else 0.5))
        if 0 <= int(cy) < H and 0 <= int(cx) < W:
            heat[int(c), int(cy), int(cx)] = 1.0
    return heat, pos


def det_loss(out, batch, vz_map=None):
    """Heat focal (masked by det_class_valid) + 2 x GIoU + 1 x L1 on box distances + CE traffic-light colour + smooth-L1 looming / closing rate (read from the
    temporal vz map at the box centre). Returns (total, parts)."""
    heat_l, B, (H, W) = out["heat"], out["heat"].shape[0], out["heat"].shape[-2:]
    has = batch["has_det"]
    if not has.any():
        z = zero(heat_l)
        return z, dict(heat=z, box=z, tl=z, vz=z)
    gts = torch.zeros_like(heat_l)
    npos, bl, ll, tl_loss, vz_loss, nb, ntl, nvz = 0, [], [], [], [], 0, 0, 0
    for b in range(B):
        if not has[b]:
            continue
        boxes, cls = batch["det_boxes"][b].float(), batch["det_cls"][b].long()
        if len(boxes) == 0:
            continue
        heat, pos = det_targets(boxes, cls, H, W)
        gts[b] = heat.to(heat_l.device)
        npos += len(boxes)
        for (y, x, i, w) in pos:
            cx, cy = (x + 0.5) / W, (y + 0.5) / H
            bx = boxes[i].to(heat_l.device)
            pred = out["ltrb"][b, :, y, x]
            pbox = torch.stack([cx - pred[0], cy - pred[1], cx + pred[2], cy + pred[3]])
            tl_t = torch.stack([cx - bx[0], cy - bx[1], bx[2] - cx, bx[3] - cy]).clamp(min=0)
            bl.append(w * (1 - giou(pbox[None], bx[None])[0]))
            ll.append(w * (pred - tl_t).abs().sum())
            nb += 1
            if w == 1.0:
                if int(cls[i]) == 8 and "det_tl" in batch and int(batch["det_tl"][b][i]) >= 0:
                    tl_loss.append(F.cross_entropy(out["tl"][b, :, y, x][None], batch["det_tl"][b][i][None].long().to(heat_l.device)))
                if vz_map is not None and "det_loom" in batch:
                    v = float(batch["det_loom"][b][i])
                    if v == v:
                        vz_loss.append(F.smooth_l1_loss(vz_map[b, 0, min(int((y + 0.5) / H * vz_map.shape[-2]), vz_map.shape[-2] - 1),
                                                                 min(int((x + 0.5) / W * vz_map.shape[-1]), vz_map.shape[-1] - 1)],
                                                        torch.tensor(v, device=heat_l.device)))
    cm = batch.get("det_class_valid")
    cm = cm[has].float()[:, :, None, None].to(heat_l.device) if cm is not None else None
    hm = centernet_focal(heat_l[has], gts[has], npos, cm)
    z = zero(heat_l)
    box = (sum(bl) / max(nb, 1)) if bl else z
    l1 = (sum(ll) / max(nb, 1)) if ll else z
    tl = (sum(tl_loss) / len(tl_loss)) if tl_loss else z
    vz = (sum(vz_loss) / len(vz_loss)) if vz_loss else z
    return hm + 2.0 * box + 1.0 * l1, dict(heat=hm, box=box, tl=tl, vz=vz)


DEFAULT_WEIGHTS = dict(risk=1.0, det=1.0, lane=1.0, drivable=1.0, depth=0.5, corridor=0.3, entry=0.3, tl=0.2, vz=0.2)


def default_risk_loss(logit, batch):
    m = batch.get("has_risk")
    if m is None or not m.any():
        return zero(logit)
    return F.binary_cross_entropy_with_logits(logit[m], batch["risk"][m].float())


def multitask_loss(out, batch, weights=None, risk_loss=default_risk_loss):
    """Weighted sum; returns (total, dict of per-head floats). `risk_loss(logit, batch)` is the EXISTING risk objective:
    pass fcw_student's BCE (default) or a closure over loop/recipe.py's KD / RiskProp loss so the risk head keeps its loss."""
    w = dict(DEFAULT_WEIGHTS)
    w.update(weights or {})
    parts = {"risk": risk_loss(out["risk"], batch)}
    if "det" in out:
        dl, dp = det_loss(out["det"], batch, out.get("vz"))
        parts.update(det=dl, tl=dp["tl"], vz=dp["vz"])
    if "lane" in out:
        parts["lane"] = lane_loss(out["lane"], batch["lane"], batch["has_lane"]) if "lane" in batch else zero(out["lane"])
    if "drivable" in out:
        parts["drivable"] = drivable_loss(out["drivable"], batch["drivable"], batch["has_drivable"]) if "drivable" in batch else zero(out["drivable"])
    if "depth" in out:
        parts["depth"] = depth_loss(out["depth"], batch["depth"], batch["has_depth"]) if "depth" in batch else zero(out["depth"])
    if "entry" in out:
        parts["entry"] = entry_loss(out["entry"], batch["entry_cls"]) if "entry_cls" in batch else zero(out["entry"])
        parts["corridor"] = corridor_loss(out["corridor"], batch["corridor"], batch["has_corridor"]) if "corridor" in batch else zero(out["corridor"])
    total = sum(w[k] * v for k, v in parts.items())
    return total, {k: float(v) for k, v in parts.items()}


@torch.no_grad()
def decode_det(det, thr=0.3, topk=50):
    """heat/ltrb -> per image list of (cls, score, x1, y1, x2, y2) in 0..1 (3x3 max-pool NMS as CenterNet)."""
    heat = torch.sigmoid(det["heat"])
    keep = (F.max_pool2d(heat, 3, 1, 1) == heat).float() * heat
    B, C, H, W = keep.shape
    res = []
    for b in range(B):
        sc, idx = keep[b].flatten().topk(min(topk, keep[b].numel()))
        rows = []
        for s, i in zip(sc.tolist(), idx.tolist()):
            if s < thr:
                break
            c, y, x = i // (H * W), (i % (H * W)) // W, i % W
            cx, cy = (x + 0.5) / W, (y + 0.5) / H
            l, t, r, bt = det["ltrb"][b, :, y, x].tolist()
            rows.append((c, s, cx - l, cy - t, cx + r, cy + bt))
        res.append(rows)
    return res


# ----------------------------------------------------------------------------- cost + optimiser + stub


def student_gmacs(size, depth=12, d=384, frames=CLIP_FRAMES, tubelet=2):
    """Multiply-accumulates of the ViT-S encoder: per block 12 N d^2 (qkv, proj, 4x MLP) + 2 N^2 d (attention)."""
    n = (frames // tubelet) * (size // 16) ** 2
    return depth * (12 * n * d * d + 2 * n * n * d) / 1e9


def build_optimizer(model, lr=1e-4, head_mult=10.0, decay=0.75, weight_decay=0.05):
    """Encoder UNFROZEN with layer-wise lr decay (as fcw_student.Student.groups: block i learns lr * decay^(depth-i)), new
    heads at lr * head_mult. The existing risk head (net.head) is treated as a head."""
    for p in model.parameters():
        p.requires_grad_(True)
    net = model.net
    depth = len(net.blocks) + 1
    groups = {}
    head_ids = {id(p) for p in net.head.parameters()}
    for name, p in net.named_parameters():
        if id(p) in head_ids:
            layer = depth + 100
        elif name.startswith(("patch_embed", "pos_embed", "cls_token")):
            layer = 0
        elif name.startswith("blocks."):
            layer = int(name.split(".")[1]) + 1
        else:
            layer = depth
        wd = 0.0 if p.ndim == 1 else weight_decay
        scale = head_mult if layer > depth else decay ** (depth - layer)
        groups.setdefault((layer, wd), dict(params=[], lr=lr * scale, weight_decay=wd))["params"].append(p)
    net_ids = {id(p) for p in net.parameters()}
    for wd_flag in (True, False):
        ps = [p for p in model.parameters() if id(p) not in net_ids and ((p.ndim > 1) == wd_flag)]
        if ps:
            groups[("new", wd_flag)] = dict(params=ps, lr=lr * head_mult, weight_decay=weight_decay if wd_flag else 0.0)
    return torch.optim.AdamW(list(groups.values()))


def train_step(model, opt, batch, weights=None, risk_loss=default_risk_loss, clip=5.0):
    model.train()
    out = model(batch["video"])
    total, parts = multitask_loss(out, batch, weights, risk_loss)
    opt.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return float(total), parts


def synthetic_batch(B, size, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    R = LABEL_RES
    boxes = [torch.tensor([[0.3, 0.4, 0.5, 0.7], [0.6, 0.5, 0.7, 0.6]]), torch.zeros(0, 4)][:B] + [torch.tensor([[0.1, 0.1, 0.2, 0.3]])] * max(0, B - 2)
    boxes = boxes[:B]
    return dict(
        video=torch.randn(B, 3, CLIP_FRAMES, size, size, generator=g),
        risk=torch.tensor([1.0, 0.0] * B)[:B], has_risk=torch.tensor([True, False] * B)[:B],
        det_boxes=boxes, det_cls=[torch.tensor([2, 8])[: len(b)] for b in boxes], det_tl=[torch.tensor([-1, 1])[: len(b)] for b in boxes],
        det_loom=[torch.tensor([-3.0, float("nan")])[: len(b)] for b in boxes], has_det=torch.tensor([True, True] * B)[:B],
        lane=torch.rand(B, R, R, generator=g) * (torch.rand(B, R, R, generator=g) > 0.9), has_lane=torch.tensor([True, False] * B)[:B],
        drivable=torch.randint(0, 3, (B, R, R), generator=g), has_drivable=torch.tensor([True, True] * B)[:B],
        depth=torch.rand(B, R, R, generator=g) * 40, has_depth=torch.tensor([False, True] * B)[:B],
        corridor=(torch.rand(B, R, R, generator=g) > 0.8).float(), has_corridor=torch.tensor([False, True] * B)[:B],
        entry_cls=torch.tensor([1, -1] * B)[:B],
    )


def selftest(sizes, code_dir):
    torch.manual_seed(0)
    for size in sizes:
        net = build_net(size, None, code_dir)
        model = Hydra(net)
        h = size // 16
        batch = synthetic_batch(2, size)
        model.eval()
        with torch.no_grad():
            out = model(batch["video"])
            ref = net(batch["video"]).reshape(-1)
            assert torch.allclose(out["risk"], ref, atol=1e-5), "risk head must equal the original student forward"
        shapes = {k: (tuple(v.shape) if torch.is_tensor(v) else {kk: tuple(vv.shape) for kk, vv in v.items()}) for k, v in out.items()}
        n_new = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("net."))
        n_net = sum(p.numel() for p in net.parameters())
        print(f"size {size}: tokens 8x{h}x{h}  encoder {n_net/1e6:.1f}M  new heads {n_new/1e6:.2f}M  encoder {student_gmacs(size):.0f} GMACs")
        for k, v in shapes.items():
            print("   ", k, v)
        assert out["lane"].shape[-1] == 4 * h and out["det"]["heat"].shape == (2, NC, 2 * h, 2 * h)
        opt = build_optimizer(model, lr=1e-4)
        total, parts = train_step(model, opt, batch)
        assert math.isfinite(total), parts
        g = net.patch_embed.proj.weight.grad
        assert g is not None and float(g.abs().sum()) > 0, "gradient must reach the unfrozen encoder"
        print("   loss", round(total, 3), {k: round(v, 3) for k, v in parts.items()})
        det = decode_det(model.eval()(batch["video"])["det"], thr=0.0, topk=3)
        assert len(det) == 2
        # an all-masked batch must not break (keyframe rule)
        b2 = dict(batch)
        for k in ("has_det", "has_lane", "has_drivable", "has_depth", "has_corridor", "has_risk"):
            b2[k] = torch.zeros(2, dtype=torch.bool)
        b2["entry_cls"] = torch.tensor([-1, -1])
        model.train()
        t2, p2 = multitask_loss(model(b2["video"]), b2)
        assert math.isfinite(float(t2)), p2
        print("   all-masked batch ok, total", float(t2))
    # fallback neck shapes
    fb = ExternalDenseNeck()
    feats = [torch.randn(1, c, 64 // s, 64 // s) for c, s in zip((64, 128, 256, 512), (1, 2, 4, 8))]
    assert [tuple(f.shape[1:]) for f in fb(feats)] == [(128, 64, 64), (128, 32, 32), (128, 16, 16), (128, 8, 8)]
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--size", type=int, nargs="+", default=[224, 256])
    ap.add_argument("--code-dir", default=os.environ.get("VIDEOMAE_DIR", "work"))
    a = ap.parse_args()
    if a.selftest:
        selftest(a.size, a.code_dir)
    else:
        print(__doc__)
