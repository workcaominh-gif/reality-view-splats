"""v8 run 1: LEARNED object memory on a frozen v7 encoder (Sparse4D-v3 / PF-Track style), 24/11/2026.

State = K slots, each a query feature (D) + a metric anchor in the current ego frame [x, y, z, logL, logW, logH, sin(yaw), cos(yaw), vx, vy]
(x forward, y left, metres; velocity m/s in the ego frame, absolute = world motion expressed in ego axes).
Every step (5 Hz):
  1. carried anchors are moved by their own velocity and by the ego motion (rigid SE(3) warp; Waymo poses in run 1);
  2. carried slots + K_new learned "birth" queries attend to each other and sample the frozen v7 feature map at the projected anchor
     (+ learned offsets) -> refined anchors + class scores;
  3. the top-K slots become the next state (identity `uid` carried with them).
Nothing hand-made decides association: a slot keeps an object because training rewards it.

Training on clips of T consecutive steps, backprop through time over the whole clip:
  * ID-locked matching: a slot matched to ground-truth track `tid` keeps that target while the track exists; the rest by Hungarian;
  * losses: focal classification, box (centre / size / heading), velocity, and a WORLD-FRAME motion-consistency loss (predicted displacement
    of the same slot between steps vs the ground-truth track's displacement; parked cars -> zero);
  * temporal denoising: noisy copies of last step's ground truth, warped forward, must be corrected to this step's ground truth;
  * carried-feature dropout and whole-frame blanking so the memory learns to coast.

  WORLD_V7=1 INPUT_SCALE=2 S4=1 GS_UP=2 HR_IMAGES=1 FOCAL_HEAD=1 FUTURE_3D=1 LATENT_DELTA=1 \
    python v8_mem.py --ckpt EMA --train DIR --val DIR --out DIR [--hours 6]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, "work"]
import gt_data7 as D7  # noqa: E402
import gt_eval as E  # noqa: E402
import world as W  # noqa: E402

WT2C = {1: 0, 2: 1, 4: 2}
CLSN = ("vehicle", "pedestrian", "cyclist")
NC = 3
MAXG = 64
PRIOR_DIMS = torch.tensor([[4.5, 1.9, 1.6], [0.8, 0.8, 1.7], [1.8, 0.7, 1.6]])


# ----------------------------------------------------------------------------- data
class ClipSet(torch.utils.data.Dataset):
    """random clips of T steps (every `stride` frames) from Waymo FRONT; ground truth from the LiDAR track table (objx)."""

    def __init__(self, dirs, T=6, stride=2, part="all", every=5, n_items=None):
        self.ds = D7.GT7Dataset(dirs, train=False, thr=1.5, latent=False, render=False)
        segs = [i for i, s in enumerate(self.ds.segs) if s.waymo and s.full and s.has_pose]
        if part != "all":
            want = 0 if part == "dev" else 1
            segs = [i for i in segs if int(hashlib.sha1(self.ds.segs[i].ann_path.name[:-8].encode()).hexdigest(), 16) % 2 == want]
        self.T, self.stride = T, stride
        self.items = [(i, s) for i in segs for s in range(15, self.ds.segs[i].n - stride * (T - 1) - 1, every)]
        self.segs = segs
        self.n_items = n_items

    def __len__(self):
        return self.n_items or len(self.items)

    def gt(self, sg, f):
        R = sg.pose[f][:3, :3]
        rows = sg.objx_rows(f)
        out = np.zeros((MAXG, 12), np.float32)          # tid, cls, x, y, z, L, W, H, yaw, vx, vy, static
        m = np.zeros(MAXG, bool)
        k = 0
        for tid, r in rows.items():
            wt = int(r[2])
            if wt not in WT2C or not np.isfinite(r[4:11]).all() or not np.isfinite(r[11:13]).all():
                continue
            rng = float(np.hypot(r[4], r[5]))
            if rng > 60 or r[4] < 1.0 or not (r[29] >= 0.2):   # FRONT-visible (objx col 29 = vis_front), ahead of the car, within 60 m
                continue
            v = R.T @ np.array([r[11], r[12], 0.0])          # world velocity -> ego axes
            out[k] = [tid, WT2C[wt], r[4], r[5], r[6], r[7], r[8], r[9], r[10], v[0], v[1], float(np.hypot(r[11], r[12]) < 0.2)]
            m[k] = True
            k += 1
            if k == MAXG:
                break
        return out, m

    def __getitem__(self, i):
        if self.n_items:
            i = np.random.randint(len(self.items))
        si, s = self.items[i]
        sg = self.ds.segs[si]
        fr = [s + self.stride * k for k in range(self.T)]
        p0 = np.linalg.inv(sg.pose[fr[0]])
        vids, gts, ms, poses = [], [], [], []
        span = np.concatenate([self.ds.read_clip(sg, fr[-1] - 16, 0), self.ds.read_clip(sg, fr[-1], 0)]) if fr[-1] - 31 >= 0 else None
        for f in fr:                                           # one contiguous 32-frame read per clip instead of T overlapping 16-frame reads
            if span is not None and fr[-1] - f + 16 <= 32:
                e = 32 - (fr[-1] - f)
                vids.append(span[e - 16:e])
            else:
                vids.append(self.ds.read_clip(sg, f, 0))
            g, m = self.gt(sg, f)
            gts.append(g); ms.append(m)
            poses.append(p0 @ sg.pose[f])
        return dict(video=np.stack(vids), gt=np.stack(gts), gm=np.stack(ms), pose=np.stack(poses).astype(np.float32),
                    K=np.asarray(sg.cam_K[0], np.float32), ext=np.asarray(sg.cam_ext[0], np.float32))


# ----------------------------------------------------------------------------- model
def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class MemLayer(nn.Module):
    def __init__(self, D, n_pts=8, heads=8):
        super().__init__()
        self.sa = nn.MultiheadAttention(D, heads, batch_first=True)
        self.n1, self.n2, self.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.off = nn.Linear(D, n_pts * 2)
        self.wt = nn.Linear(D, n_pts)
        self.vproj = nn.Linear(D, D)
        self.ffn = mlp(D, 4 * D, D)
        self.box = mlp(D, D, 10)
        self.n_pts = n_pts
        nn.init.zeros_(self.off.weight); nn.init.zeros_(self.off.bias)
        nn.init.zeros_(self.box[2].weight); nn.init.zeros_(self.box[2].bias)

    def forward(self, q, a, pe, feat, uv, ok, attn_mask=None):
        h = q + pe
        q = self.n1(q + self.sa(h, h, q, attn_mask=attn_mask, need_weights=False)[0])
        B, N, D = q.shape
        off = torch.tanh(self.off(q)).view(B, N, self.n_pts, 2) * 0.08              # +-0.08 of the image (normalised) around the projected centre
        w = torch.softmax(self.wt(q), -1)
        g = (uv[:, :, None, :] + off).clamp(-1.2, 1.2)                               # B N P 2
        smp = F.grid_sample(feat, g, mode="bilinear", padding_mode="zeros", align_corners=False)   # B D N P
        smp = (smp.permute(0, 2, 3, 1) * w[..., None]).sum(2) * ok[..., None]          # B N D
        q = self.n2(q + self.vproj(smp))
        q = self.n3(q + self.ffn(q))
        d = self.box(q)
        a = torch.cat([a[..., :3] + d[..., :3], a[..., 3:6] + 0.2 * torch.tanh(d[..., 3:6]), F.normalize(a[..., 6:8] + d[..., 6:8], dim=-1), a[..., 8:10] + d[..., 8:10]], -1)
        return q, a


class MemNet(nn.Module):
    def __init__(self, C=128, D=256, K_new=64, K_carry=128, L=3):
        super().__init__()
        self.D, self.K_new, self.K_carry = D, K_new, K_carry
        self.feat = nn.Sequential(nn.Conv2d(C, D, 1), nn.GroupNorm(16, D))
        self.new_q = nn.Embedding(K_new, D)
        g = torch.stack(torch.meshgrid(torch.linspace(6, 55, 8), torch.linspace(-14, 14, 8), indexing="ij"), -1).reshape(-1, 2)
        a0 = torch.zeros(K_new, 10)
        a0[:, :2] = g[:K_new]; a0[:, 2] = 0.9; a0[:, 3:6] = PRIOR_DIMS[0].log(); a0[:, 7] = 1.0
        self.new_a = nn.Parameter(a0)
        self.pe = mlp(13, D, D)
        self.layers = nn.ModuleList([MemLayer(D) for _ in range(L)])
        self.cls = nn.Linear(D, NC)
        nn.init.constant_(self.cls.bias, -4.0)
        self.dn_q = nn.Parameter(torch.zeros(1, 1, D))
        self.blank = nn.Parameter(torch.zeros(1, D, 1, 1))

    @staticmethod
    def warp(a, Trel, dt):
        """anchors in ego frame (t-1) -> ego frame (t): move by own velocity for dt, then rigid ego transform Trel = inv(pose_t) @ pose_{t-1}"""
        R, t = Trel[:, None, :2, :2], Trel[:, None, :2, 3]
        p = a[..., :2] + a[..., 8:10] * dt
        p = (R @ p[..., None])[..., 0] + t
        v = (R @ a[..., 8:10, None])[..., 0]
        hd = (R @ a[..., 6:8, None])[..., 0]
        return torch.cat([p, a[..., 2:6], hd, v], -1)

    def pos_enc(self, a):
        rng = a[..., :2].norm(dim=-1, keepdim=True)
        return self.pe(torch.cat([a[..., :3] / 30.0, a[..., 3:6], a[..., 6:8], a[..., 8:10] / 10.0, rng / 30.0, torch.log1p(rng), torch.ones_like(rng)], -1))

    @staticmethod
    def project(a, K, ext):
        """anchor centres (ego frame) -> normalised grid coords of the 224x384 crop + validity"""
        p = torch.cat([a[..., :3], torch.ones_like(a[..., :1])], -1)                     # B N 4
        pc = (torch.linalg.inv(ext)[:, None] @ p[..., None])[..., 0]                      # Waymo camera axes: x fwd, y left, z up
        x = pc[..., 0].clamp(min=0.5)
        u = K[:, None, 2] - K[:, None, 0] * pc[..., 1] / x
        v = K[:, None, 3] - K[:, None, 1] * pc[..., 2] / x
        ok = (pc[..., 0] > 1.0) & (u > -40) & (u < 424) & (v > -40) & (v < 264)
        return torch.stack([u / 384.0 * 2 - 1, v / 224.0 * 2 - 1], -1), ok.float()

    def step(self, state, feat, K, ext, Trel, dt, extra_q=None, extra_a=None):
        """state: dict(q [B,S,D], a [B,S,10]) or None -> (q, a, logits) over [carried ; new ; extra (denoising)]"""
        B = feat.shape[0]
        nq = self.new_q.weight[None].expand(B, -1, -1)
        na = self.new_a[None].expand(B, -1, -1)
        if state is not None and state["q"].shape[1]:
            q = torch.cat([state["q"], nq], 1)
            a = torch.cat([self.warp(state["a"], Trel, dt), na], 1)
        else:
            q, a = nq, na
        n_main = q.shape[1]
        mask = None
        if extra_q is not None:
            q = torch.cat([q, extra_q], 1)
            a = torch.cat([a, extra_a], 1)
            n = q.shape[1]
            mask = torch.zeros(n, n, dtype=torch.bool, device=q.device)
            mask[:n_main, n_main:] = True                                                   # real queries never see the denoising ones
        f = self.feat(feat.float())
        for lyr in self.layers:
            uv, ok = self.project(a, K, ext)
            q, a = lyr(q, a, self.pos_enc(a), f, uv, ok, attn_mask=mask)
        return q, a, self.cls(q)


# ----------------------------------------------------------------------------- matching + losses
def sigmoid_focal(logits, target, alpha=0.25, gamma=2.0):
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    return (ce * ((1 - pt) ** gamma) * (alpha * target + (1 - alpha) * (1 - target))).sum()


def box_l1(a, g):
    """a [N,10] pred anchors, g [N,12] gt rows -> per-object loss (centre weighted down with range)"""
    rng = g[:, 2:4].norm(dim=-1)
    wc = 1.0 / (1.0 + rng / 20.0)
    lc = ((a[:, :2] - g[:, 2:4]).abs().sum(-1) * wc + (a[:, 2] - g[:, 4]).abs())
    ld = (a[:, 3:6] - g[:, 5:8].clamp(min=0.1).log()).abs().sum(-1)
    lh = (a[:, 6:8] - torch.stack([g[:, 8].sin(), g[:, 8].cos()], -1)).abs().sum(-1)
    lv = (a[:, 8:10] - g[:, 9:11]).abs().sum(-1)
    return lc, ld, lh, lv


@torch.no_grad()
def match(a, logits, uid_tid, g, gm):
    """per batch item: ID-locked + Hungarian. a [S,10], logits [S,NC], uid_tid [S] (gt tid this slot followed, -1), g [MAXG,12], gm [MAXG]
    -> assigned gt index per slot (-1 = background)"""
    from scipy.optimize import linear_sum_assignment
    S = a.shape[0]
    asg = torch.full((S,), -1, dtype=torch.long)
    gi = torch.nonzero(gm).flatten().tolist()
    if not gi:
        return asg
    tid2g = {int(g[j, 0]): j for j in gi}
    used = set()
    for s in range(S):
        t = int(uid_tid[s])
        if t >= 0 and t in tid2g and tid2g[t] not in used:
            asg[s] = tid2g[t]; used.add(tid2g[t])
    free_s = [s for s in range(S) if asg[s] < 0]
    free_g = [j for j in gi if j not in used]
    if free_s and free_g:
        aa, gg = a[free_s].float().cpu(), g[free_g].float().cpu()
        pc = logits[free_s].float().sigmoid().cpu()
        cls = gg[:, 1].long()
        c_cls = -pc[:, cls]
        c_ctr = torch.cdist(aa[:, :2], gg[:, 2:4]) / (1.0 + gg[:, 2:4].norm(dim=-1)[None] / 20.0)
        C = (c_ctr + 2.0 * c_cls).numpy()
        r, c = linear_sum_assignment(C)
        for x, y in zip(r, c):
            if C[x, y] < 6.0:
                asg[free_s[x]] = free_g[y]
    return asg


# ----------------------------------------------------------------------------- run
def encode(model, video, cam, feats):
    """frozen v7: video uint8 [B,16,H,W,3] -> the stride-8 feature map d [B,128,56,96] (captured by a hook on model.tower)"""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = W.prep_video(video, train=False)
        model(x, cam=cam)
    return feats["d"].float()


def run_clip(net, model, feats, bt, dev, train=True, p_drop=0.15, p_blank=0.1, n_dn=16):
    B, T = bt["video"].shape[:2]
    cam = torch.zeros(B, dtype=torch.long, device=dev)
    K, ext, pose = bt["K"].to(dev), bt["ext"].to(dev), bt["pose"].to(dev)
    gt, gm = bt["gt"].to(dev), bt["gm"].to(dev)
    state, uid_tid, uids, next_uid = None, None, None, 0
    L = dict(cls=0.0, ctr=0.0, dim=0.0, hd=0.0, vel=0.0, motion=0.0, dn=0.0)
    n_pos, n_mot, n_dn_tot = 1e-6, 1e-6, 1e-6
    prev = None                                                         # (assigned gt tid per slot, predicted world centre) of last step
    logs = []
    for k in range(T):
        feat = encode(model, bt["video"][:, k].to(dev), cam, feats)
        if train and np.random.rand() < p_blank and k > 0:
            feat = feat * 0.0                                               # blank frame: the memory has to coast
        Trel = torch.linalg.inv(pose[:, k]) @ pose[:, k - 1] if k > 0 else torch.eye(4, device=dev)[None].expand(B, -1, -1)
        dt = 0.2 if k > 0 else 0.0
        if state is not None and train and p_drop > 0:
            keep = (torch.rand(state["q"].shape[:2], device=dev) > p_drop).float()[..., None]
            state = dict(q=state["q"] * keep, a=state["a"])
        # temporal denoising: last step's ground truth + noise, warped to now, must become this step's ground truth
        ex_q = ex_a = None
        dn_tg = None
        if train and k > 0 and n_dn:
            g0, m0 = gt[:, k - 1], gm[:, k - 1]
            idx = torch.multinomial(m0.float() + 1e-6, n_dn, replacement=True)
            gsel = torch.gather(g0, 1, idx[..., None].expand(-1, -1, 12))
            msel = torch.gather(m0, 1, idx)
            noise = torch.randn(B, n_dn, 10, device=dev) * torch.tensor([1.0, 0.6, 0.2, 0.1, 0.1, 0.1, 0.15, 0.15, 0.7, 0.7], device=dev)
            a_dn = torch.cat([gsel[..., 2:5], gsel[..., 5:8].clamp(min=0.1).log(), torch.stack([gsel[..., 8].sin(), gsel[..., 8].cos()], -1), gsel[..., 9:11]], -1) + noise
            a_dn = torch.cat([a_dn[..., :6], F.normalize(a_dn[..., 6:8], dim=-1), a_dn[..., 8:]], -1)
            ex_a = MemNet.warp(a_dn, Trel, dt)
            ex_q = net.dn_q.expand(B, n_dn, -1)
            g1 = gt[:, k]
            dn_tg = []
            for b in range(B):
                t2j = {int(g1[b, j, 0]): j for j in torch.nonzero(gm[b, k]).flatten().tolist()}
                dn_tg.append([t2j.get(int(gsel[b, i, 0]), -1) if bool(msel[b, i]) else -1 for i in range(n_dn)])
        q, a, lg = net.step(state, feat, K, ext, Trel, dt, ex_q, ex_a)
        n_main = q.shape[1] - (n_dn if ex_q is not None else 0)
        qm, am, lm = q[:, :n_main], a[:, :n_main], lg[:, :n_main]
        # slot identities: carried slots keep uid / followed tid, new slots get fresh uids
        n_car = 0 if state is None else state["q"].shape[1]
        if uid_tid is None:
            uid_tid = torch.full((B, n_main), -1, dtype=torch.long)
            uids = torch.arange(n_main)[None].repeat(B, 1) + next_uid
        else:
            uid_tid = torch.cat([uid_tid, torch.full((B, n_main - n_car), -1, dtype=torch.long)], 1)
            uids = torch.cat([uids, torch.arange(n_main - n_car)[None].repeat(B, 1) + next_uid], 1)
        next_uid += n_main
        tgt = torch.zeros_like(lm)
        for b in range(B):
            asg = match(am[b].detach(), lm[b].detach(), uid_tid[b], gt[b, k], gm[b, k])
            pos = torch.nonzero(asg >= 0).flatten()
            new_tid = torch.full((n_main,), -1, dtype=torch.long)
            if len(pos):
                gi = asg[pos].to(dev)
                gg = gt[b, k][gi]
                tgt[b, pos.to(dev), gg[:, 1].long()] = 1.0
                lc, ld, lh, lv = box_l1(am[b, pos.to(dev)], gg)
                L["ctr"] = L["ctr"] + lc.sum(); L["dim"] = L["dim"] + ld.sum(); L["hd"] = L["hd"] + lh.sum(); L["vel"] = L["vel"] + lv.sum()
                n_pos += len(pos)
                new_tid[pos] = gg[:, 0].long().cpu()
                # world-frame motion consistency for slots that followed the same track last step
                if prev is not None:
                    ptid, pw = prev[b]
                    cw = (pose[b, k][:2, :2] @ am[b, pos.to(dev), :2, None])[..., 0] + pose[b, k][:2, 3]
                    for ii, s in enumerate(pos.tolist()):
                        if s < len(ptid) and ptid[s] >= 0 and ptid[s] == int(new_tid[s]):
                            g_prev = [j for j in torch.nonzero(gm[b, k - 1]).flatten().tolist() if int(gt[b, k - 1, j, 0]) == ptid[s]]
                            if not g_prev:
                                continue
                            gp = gt[b, k - 1, g_prev[0]]
                            gw_now = (pose[b, k][:2, :2] @ gg[ii, 2:4, None])[..., 0] + pose[b, k][:2, 3]
                            gw_prev = (pose[b, k - 1][:2, :2] @ gp[2:4, None])[..., 0] + pose[b, k - 1][:2, 3]
                            w_ = 3.0 if gg[ii, 11] > 0.5 else 1.0                                   # parked cars: no motion, weighted up
                            L["motion"] = L["motion"] + w_ * ((cw[ii] - pw[s]) - (gw_now - gw_prev)).abs().sum()
                            n_mot += 1
            uid_tid[b] = torch.where(new_tid >= 0, new_tid, uid_tid[b])
        L["cls"] = L["cls"] + sigmoid_focal(lm, tgt)
        if dn_tg is not None:
            for b in range(B):
                for i, j in enumerate(dn_tg[b]):
                    if j < 0:
                        continue
                    lc, ld, lh, lv = box_l1(a[b, n_main + i][None], gt[b, k, j][None])
                    L["dn"] = L["dn"] + (lc + 0.5 * ld + 0.5 * lh + lv).sum()
                    n_dn_tot += 1
        # next state: top-K slots by score; remember their world centres for the motion loss
        sc = lm.detach().sigmoid().max(-1).values
        top = sc.topk(min(net.K_carry, n_main), dim=1).indices
        state = dict(q=torch.gather(qm, 1, top[..., None].expand(-1, -1, net.D)), a=torch.gather(am, 1, top[..., None].expand(-1, -1, 10)))
        uid_tid = torch.gather(uid_tid, 1, top.cpu())
        uids = torch.gather(uids, 1, top.cpu())
        prev = []
        for b in range(B):
            cw = (pose[b, k][:2, :2] @ state["a"][b, :, :2, None])[..., 0] + pose[b, k][:2, 3]
            prev.append((uid_tid[b].tolist(), cw))
        logs.append(dict(state=state, uid=uids.clone(), tid=uid_tid.clone(), logits=torch.gather(lm, 1, top[..., None].expand(-1, -1, NC)).detach()))
    loss = (L["cls"] / n_pos + (2.0 * L["ctr"] + 0.5 * L["dim"] + 0.5 * L["hd"] + 1.0 * L["vel"]) / n_pos + 2.0 * L["motion"] / n_mot + 1.0 * L["dn"] / n_dn_tot)
    parts = {k: float(v) / (n_mot if k == "motion" else n_dn_tot if k == "dn" else n_pos) for k, v in L.items()}
    return loss, parts, logs


@torch.no_grad()
def stream_eval(net, model, feats, val, dev, n_drives=8, thr=0.2):
    """stream whole val drives at 5 Hz carrying the memory across the drive (longer than training clips) and score like the tracker baseline:
    recall of moving FRONT-visible ground-truth objects, parked-object stillness (same slot, world frame, 0.2 s and 1 s), position error."""
    net.eval()
    ds = val.ds
    segs = val.segs[:n_drives]
    jump, d1, err, rec_hit, rec_tot, uid_kept = [], [], [], 0, 0, []
    for si in segs:
        sg = ds.segs[si]
        p0 = np.linalg.inv(sg.pose[15])
        K = torch.tensor(np.asarray(sg.cam_K[0], np.float32), device=dev)[None]
        ext = torch.tensor(np.asarray(sg.cam_ext[0], np.float32), device=dev)[None]
        state, prev_pose, uid, next_uid = None, None, None, 0
        hist = {}                                            # gt tid -> list of (f, slot uid, world xy, static, range)
        for f in range(15, sg.n, 2):
            pose = torch.tensor((p0 @ sg.pose[f]).astype(np.float32), device=dev)[None]
            feat = encode(model, torch.from_numpy(val.ds.read_clip(sg, f, 0))[None].to(dev), torch.zeros(1, dtype=torch.long, device=dev), feats)
            Trel = torch.linalg.inv(pose) @ prev_pose if prev_pose is not None else torch.eye(4, device=dev)[None]
            q, a, lg = net.step(state, feat, K, ext, Trel, 0.2 if prev_pose is not None else 0.0)
            n_car = 0 if state is None else state["q"].shape[1]
            nu = torch.arange(q.shape[1] - n_car) + next_uid
            next_uid += q.shape[1] - n_car
            uid = nu if uid is None else torch.cat([uid, nu])
            sc = lg.sigmoid().max(-1).values[0]
            top = sc.topk(min(net.K_carry, q.shape[1])).indices
            state = dict(q=q[:, top], a=a[:, top])
            uid = uid[top.cpu()]
            sct, clst = sc[top], lg[0, top].argmax(-1)
            prev_pose = pose
            g, m = val.gt(sg, f)
            det = [(int(uid[i]), int(clst[i]), state["a"][0, i, :2].cpu().numpy()) for i in range(len(top)) if float(sct[i]) >= thr]
            Pw = pose[0].cpu().numpy()
            for j in np.nonzero(m)[0]:
                gx = g[j]
                c = int(gx[1])
                rng = float(np.hypot(gx[2], gx[3]))
                gate = (2.5, 1.2, 1.5)[c] * max(1.0, rng / 25.0)
                cand = [(float(np.linalg.norm(p - gx[2:4])), u, p) for u, cc, p in det if cc == c]
                hit = min(cand, key=lambda x: x[0]) if cand else None
                moving = gx[11] < 0.5
                if moving:
                    rec_tot += 1
                    rec_hit += int(hit is not None and hit[0] < gate)
                if hit is not None and hit[0] < gate:
                    pw = (Pw[:2, :2] @ hit[2]) + Pw[:2, 3]
                    hist.setdefault(int(gx[0]), []).append((f, hit[1], pw, bool(gx[11] > 0.5), rng))
                    if gx[11] > 0.5 and rng < 40:
                        err.append(hit[0])
        for tid, seq in hist.items():
            fr = {s[0]: s for s in seq}
            for f, s in fr.items():
                if not s[3] or s[4] > 40:
                    continue
                s2 = fr.get(f + 2)
                if s2 is not None and s2[3]:
                    uid_kept.append(s2[1] == s[1])
                    if s2[1] == s[1]:
                        jump.append(float(np.linalg.norm(s2[2] - s[2])))
                s10 = fr.get(f + 10)
                if s10 is not None and s10[3]:
                    d1.append(float(np.linalg.norm(s10[2] - s[2])) if s10[1] == s[1] else np.nan)
    net.train()
    d1 = np.array(d1, float)
    return dict(drives=len(segs), moving_recall=round(rec_hit / max(rec_tot, 1), 3), parked_jump_0p2s_m=round(float(np.mean(jump)), 3) if jump else None,
                parked_disp_1s_mean_m=round(float(np.nanmean(d1)), 3) if np.isfinite(d1).any() else None,
                parked_disp_1s_p95_m=round(float(np.nanpercentile(d1, 95)), 3) if np.isfinite(d1).any() else None,
                slot_kept_0p2s=round(float(np.mean(uid_kept)), 3) if uid_kept else None, slot_kept_1s=round(float(np.mean(np.isfinite(d1))), 3) if len(d1) else None,
                parked_pos_err_median_m=round(float(np.median(err)), 3) if err else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-drives", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    say = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)  # noqa: E731
    model, meta = E.load_ema(a.ckpt, "work", dev)
    model.eval().requires_grad_(False)
    feats = {}
    model.tower.register_forward_hook(lambda m, i, o: feats.__setitem__("d", o))
    say("frozen v7 encoder from", a.ckpt, "epoch", meta.get("epoch"))
    tr = ClipSet([a.train], T=a.T, n_items=a.steps * a.batch)
    va = ClipSet([a.val], T=a.T, part="dev")
    say(f"train clips {len(tr.items)} from {len(tr.segs)} drives; val drives {len(va.segs)}")
    net = MemNet().to(dev)
    say("memory net params", sum(p.numel() for p in net.parameters()) / 1e6, "M")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
    ep0 = 0
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); ep0 = ck["epoch"]
        say("resumed at epoch", ep0)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, num_workers=a.workers, persistent_workers=True, collate_fn=lambda xs: {k: torch.from_numpy(np.stack([x[k] for x in xs])) for k in xs[0]})
    t_start = time.time()
    total = a.epochs * a.steps
    for ep in range(ep0, a.epochs):
        run, n, t0 = {}, 0, time.time()
        for bt in dl:
            step = ep * a.steps + n
            lr = a.lr * min(1.0, (step + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0)))
            for g in opt.param_groups:
                g["lr"] = lr
            loss, parts, _ = run_clip(net, model, feats, bt, dev, train=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            for k_, v in parts.items():
                run[k_] = run.get(k_, 0.0) + v
            n += 1
            if n % 50 == 0:
                say(f"ep {ep + 1} step {n}/{a.steps} loss {float(loss):.3f}", {k_: round(v / n, 3) for k_, v in run.items()}, f"{(time.time() - t0) / n:.2f}s/it")
            if time.time() - t_start > a.hours * 3600:
                break
        ev = stream_eval(net, model, feats, va, dev, n_drives=a.eval_drives)
        rec = dict(epoch=ep + 1, sec=round(time.time() - t0), loss={k_: round(v / max(n, 1), 4) for k_, v in run.items()}, stream_eval=ev,
                   baseline_hand_tracker=dict(moving_recall_vehicle=0.61, parked_jump_0p2s_m=0.26, parked_disp_1s_mean_m=0.68, parked_disp_1s_p95_m=2.23))
        say("EPOCH", json.dumps(rec))
        with open(os.path.join(a.out, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), epoch=ep + 1), last + ".tmp")
        os.replace(last + ".tmp", last)
        if time.time() - t_start > a.hours * 3600:
            say("time cap reached")
            break
    say("V8 RUN1 DONE")


if __name__ == "__main__":
    main()
