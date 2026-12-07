"""World-model run 1: gen0 ViT-S at 224x384 (16:9) + exactly 7 core heads.

HEADS (Kendall learned log-variance per head, bf16 autocast, EMA, see world_train.py):
  1 path      ego future path at +0.5/1/1.5/2/3 s as image points (x, y in 0..1 of the frame)
  2 objects   motorbike / car / truck_bus / pedestrian / bicycle: centre heat map + ltrb box + log distance + lateral offset (m)
              read at the box centre on a stride-8 map (28 x 48)
  3 future    per-object box delta at +0.5/1/1.5 s and corridor-entry logit (hindsight labels)
  4 loom      per-object closing rate d ln(w)/dt (1/s), scale invariant
  5 ego/BRAKE the PRIMARY decision head (imitation of the driver's braking): P(firm brake, decel > 1.5 m/s2 = the trained --brake-decel threshold, starting within
              +0.5/+1/+2 s) + predicted peak deceleration over the next 2 s + "brake with an object in the corridor" logit
              (separates threat braking from red-light / traffic stops) + ego speed. Highest loss priority (log-variance init -1)
  6 camera    horizon row (0..1 of frame height) and roll (rad): the mount normaliser
  7 latent    pooled V-JEPA 2 ViT-L embedding (1024) of the clip ending +1 s, cosine + L1
NO risk head, NO anchor: gen0 only initialises the encoder (pos-embed 8x14x14 is interpolated to 8x14x24).
Every label may be missing (NaN / -1 / mask False): it then contributes nothing, and an all-masked head adds no loss term.

Sample dict (numpy, produced by world_data.py; coordinates normalised 0..1 over the 224x384 frame):
  video uint8 16xHxWx3 | path 5x2, path_ok 5 | obj_* padded to MAXO (valid, box, cls, dist, lat, fut 3x4 abs boxes, enter, loom)
  speed, brake 3 (0/1, -1 unknown), decel, brake_kind, horizon, roll, latent 1024, has_latent
"""
import math
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---- run v7 switches (all default OFF => v6 behaviour, v6 checkpoints and the running v6 job are unaffected). v7 job sets WORLD_V7=1.
V7 = os.environ.get("WORLD_V7", "0") == "1"
S4 = V7 and os.environ.get("S4", "1") == "1"                         # v7: true stride-4 detection branch (shallow conv stem on the full-res last frame), ON by default (S4=0 = v7 ablation)
RES = float(os.environ.get("INPUT_SCALE", "2" if V7 else "1"))        # v7: encoder input = stored 224x384 frame up-sampled by RES (448x768 at 2), pos-embed interpolated; labels stay on the 224x384 frame
FUTURE_3D = V7 and os.environ.get("FUTURE_3D", "0") == "1"             # v7e: metric future heads: depth the camera will see in 1 s (LiDAR) + top-down occupancy now / +1 s (LiDAR boxes)
BEV_N, BEV_M = 50, 1.0                                                  # occupancy grid: 50 x 50 cells of 1 m, camera frame: forward 0..50 m, lateral -25..25 m
FOCAL_HEAD = V7 and os.environ.get("FOCAL_HEAD", "0") == "1"           # v7c: predict the camera focal length (fu / frame width), trained on Waymo's true K under zoom in / out augmentation
LATENT_GRID = V7 and os.environ.get("LATENT_MODE", "grid") == "grid"
LATENT_DELTA = LATENT_GRID and os.environ.get("LATENT_DELTA", "0") == "1"   # v7d: the head predicts the CHANGE (future - present, both from the target encoder), not the future itself  # v7: spatial (3x4 grid) future-latent target instead of one global mean
H_IN, W_IN = 224, 384                                              # label frame (shards)
ENC_H, ENC_W = int(round(224 * RES)), int(round(384 * RES))
GH, GW = ENC_H // 16, ENC_W // 16
FRAMES, FPS = 16, 8
CLASSES = ["motorbike", "car", "truck_bus", "pedestrian", "bicycle", "sign", "light"]
if V7:    # v7: generic vehicle (Waymo TYPE_VEHICLE includes motorcycles and trucks); sub-types are a separate head (SUBS) trained only where known
    CLASSES = ["vehicle", "pedestrian", "cyclist", "sign", "light", "cone_barrier"]
NC = len(CLASSES)
LIGHT_C = CLASSES.index("light")
CORE_NC = 3 if V7 else 5                                           # classes with 3-D labels (vehicle, pedestrian, cyclist) / v6 five
SUBS = ["car", "truck_bus", "motorbike", "bicycle"]               # v7 subtype head (vehicle: car/truck_bus/motorbike, cyclist: bicycle/motorbike)
N_SUB = len(SUBS)
KP_N = 15                                                          # v7 pedestrian keypoints (Waymo human keypoint types 1..15), offsets relative to the box
KP_FLIP = [0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 13, 14]       # left <-> right slot permutation under a horizontal flip
WEATHER = ["clear", "cloudy", "rain", "snow_fog"]
TOD = ["day", "night", "dawn_dusk"]
PATH_T = (0.5, 1.0, 1.5, 2.0, 3.0)
FUT_T = (0.5, 1.0, 1.5)
MAXO = 96                          # v6: positives per image (was 32; the rest were silently turned into negatives)
MAXI = 64                          # v6: ignore boxes per image (tiny / overflow / unlabelled-class objects: no negative loss there)
MIN_POS_PX = 8.0                   # v6: a box is a heat-map positive when max(w_px, h_px) >= this on the 224x384 frame (else it is an ignore region)
OBJ_WEIGHT = float(__import__("os").environ.get("OBJ_WEIGHT", "3.0"))   # v6: fixed weight of the objects loss, outside Kendall (v5 learned exp(-s)=0.43)
# classes Waymo does NOT label (its LiDAR boxes: vehicle->car, trucks/buses/motorbikes are not separate, no lights; signs ARE labelled: 28% of Waymo boxes): no negative loss on these channels in Waymo frames
WAYMO_CLS_OK = (False, True, False, True, True, True, False)
if V7:    # vehicle, pedestrian, cyclist, sign labelled by Waymo; light never; cone_barrier only where segmentation labels exist (set per frame by the dataset)
    WAYMO_CLS_OK = (True, True, True, True, False, False)
BRAKE_T = (0.5, 1.0, 2.0)          # hard brake starting within these horizons
BRAKE_POS_WEIGHT = float(__import__("os").environ.get("BRAKE_POS_WEIGHT", "1.0"))
BRAKE_DECEL = 3.0                  # m/s2; LEGACY default of the v1 pseudo-label pipeline only (world_data.py). The ground-truth runs (v2+) label brake at --brake-decel 1.5
# v7.1 loss switches (defaults reproduce the v7 losses exactly)
_E = __import__("os").environ.get
SMALL_OBJ_W = float(_E("SMALL_OBJ_W", "1"))      # detection weight (heat positive + box) of objects with box height < 16 px of the 224 px frame
BRAKE_W = float(_E("BRAKE_W", "3.0"))
BRAKE_FOCAL_G = float(_E("BRAKE_FOCAL_G", "0"))   # > 0: focal BCE
BRAKE_MONO = float(_E("BRAKE_MONO", "0"))         # penalty for P(0.5 s) > P(1 s) > P(2 s)
SPLIT_POS3D = _E("SPLIT_POS3D", "0") == "1"       # pos3d = height only; dims3 / head3 become their own weighted terms
MOTION_FLAT = float(_E("MOTION_FLAT", "0"))       # extra tight dz / pitch term on samples whose GT pose is flat (|dz| < 0.1 m over 1 s)
LAT_DIM = 384                      # self-supervised future latent = pooled EMA-encoder tokens (ViT-S, 384)
HEADS = ("path", "objects", "future", "loom", "ego", "camera", "latent", "pos3d", "vel", "fut3d", "path3", "motion", "depth",
         "seg", "drv", "lane", "light", "render")                      # run v2 heads (appended, so v1 checkpoints load: log_var is padded)
N_SEG = 19                         # cityscapes train ids (BDD10k seg)
EGO_KEY = "ego"
if V7:
    HEADS = ("path", "objects", "future", "loom", "ego", "camera", "latent", "pos3d", "vel", "fut3d", "path3", "motion", "depth",
             "seg", "drv", "lane", "light", "render", "subtype", "accel", "keypoints", "scene", "lane_type")
    N_SEG = 20                     # 19 cityscapes ids + 19 = cone / barrier / delineator
N_LTYPE = 8                        # v7 typed lane map (BDD lane_cat 1..8)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)


# ----------------------------------------------------------------------------- encoder


def sinusoid_resize(pos, t, h0, w0, h, w):
    c = pos.shape[-1]
    g = pos.reshape(1, t, h0, w0, c).permute(0, 4, 1, 2, 3)
    g = F.interpolate(g, size=(t, h, w), mode="trilinear", align_corners=False)
    return g.permute(0, 2, 3, 4, 1).reshape(1, t * h * w, c)


def build_encoder(weights=None, code_dir="work", drop_path=0.1):
    """VideoMAEv2 ViT-S, tubelet 2, patch 16, input 224x384. gen0 weights (any fcw_student checkpoint) are loaded by name and
    shape (patch-embed, blocks, norms); the fixed sinusoid pos-embed is interpolated 8x14x14 -> 8x14x24."""
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import modeling_finetune as M

    if not getattr(M.Attention, "_sdpa", False):                 # memory-efficient attention, identical weights / maths (batch 16 OOM'd in the eager softmax)
        def _fwd(self, x):
            B, N, C = x.shape
            bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias)) if self.q_bias is not None else None
            qkv = F.linear(input=x, weight=self.qkv.weight, bias=bias).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(B, N, -1)
            return self.proj_drop(self.proj(o))
        M.Attention.forward = _fwd
        M.Attention._sdpa = True
    net = M.VisionTransformer(img_size=(ENC_H, ENC_W), patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4,
                              qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), num_classes=1, all_frames=FRAMES,
                              tubelet_size=2, drop_path_rate=drop_path, use_mean_pooling=True, init_scale=0.001)
    old = M.get_sinusoid_encoding_table((FRAMES // 2) * 14 * 14, 384)
    net.pos_embed = sinusoid_resize(old, FRAMES // 2, 14, 14, GH, GW)
    if weights:
        st = torch.load(weights, map_location="cpu", weights_only=False)
        for k in ("module", "model", "state_dict"):
            if isinstance(st, dict) and k in st:
                st = st[k]
        st = {k.removeprefix("net."): v for k, v in st.items()}
        own = net.state_dict()
        keep = {k: v for k, v in st.items() if k in own and v.shape == own[k].shape}
        net.load_state_dict(keep, strict=False)
        print(f"gen0 init: loaded {len(keep)}/{len(own)} tensors from {weights}", flush=True)
    return net


def tokens(net, x):
    """B x 3 x 16 x 224 x 384 -> B x 8 x 14 x 24 x 384 (after fc_norm)."""
    B = x.size(0)
    if x.shape[-2] != ENC_H:                                     # v7: stored frames are 224x384; the encoder runs at RES x that
        x = F.interpolate(x.permute(0, 2, 1, 3, 4).flatten(0, 1), size=(ENC_H, ENC_W), mode="bilinear", align_corners=False).reshape(B, -1, 3, ENC_H, ENC_W).permute(0, 2, 1, 3, 4)
    t = net.patch_embed(x)
    t = t + net.pos_embed.expand(B, -1, -1).type_as(t).to(t.device)
    t = net.pos_drop(t)
    for blk in net.blocks:
        t = blk(t)
    return net.fc_norm(t).reshape(B, FRAMES // 2, GH, GW, -1)


def conv_gn(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True))


N_OBJ_BASE = 4 + 1 + 1 + 3 * 4 + 1 + 1 + 15
N_OBJ_X = (N_SUB + 4 + KP_N * 2) if V7 else 0     # v7: subtype logits, accel (abs fwd/right, rel fwd/right), keypoints
N_OBJ_OUT = 4 + 1 + 1 + 3 * 4 + 1 + 1 + 15  # ltrb, log-dist, lateral, 3 x box delta, enter logit, loom, [z, vel xyz, log dims xyz, heading sin/cos, 3 x (dfwd, dright)]


N_OBJ_OUT = N_OBJ_BASE + N_OBJ_X


class World(nn.Module):
    def __init__(self, net, width=128):
        super().__init__()
        self.net, C = net, net.embed_dim
        self.t_fuse = nn.Sequential(nn.Conv2d(2 * C, C, 1), nn.GELU())
        self.up = nn.Sequential(nn.ConvTranspose2d(C, 192, 2, 2), nn.GroupNorm(8, 192), nn.GELU(), conv_gn(192, width))
        self.tower = nn.Sequential(conv_gn(width, width), conv_gn(width, width))
        self.heat = nn.Conv2d(width, NC, 1)
        nn.init.constant_(self.heat.bias, -4.6)
        self.obj = nn.Conv2d(width, N_OBJ_OUT, 1)
        self.depth = nn.Conv2d(width, 1, 1)                      # sparse-LiDAR-supervised log depth at stride 8 (muted at deploy)
        if FUTURE_3D:
            self.fdepth = nn.Conv2d(width, 1, 1)                 # v7e: log depth of what this camera will see 1 s later (future LiDAR)
            self.bev_in = nn.Conv2d(width, 32, 1)                # v7e: image features lifted onto the ground grid by the (detached) splat points
            self.bev = nn.Sequential(conv_gn(33, 64), conv_gn(64, 64), conv_gn(64, 64), nn.Conv2d(64, 2, 1))   # -> occupancy logits: now, +1 s
        self.sem_up = nn.Sequential(nn.ConvTranspose2d(width, 64, 2, 2), nn.GroupNorm(8, 64), nn.ReLU(inplace=True), conv_gn(64, 64))
        # 56 x 96 channels: [semantic 19][drivable 3][lane 1] (+ v7: [cone 1][lane type 8]); v7 seg output = first 19 + the cone channel
        self.sem = nn.Conv2d(64, 19 + 3 + 1 + ((1 + N_LTYPE) if V7 else 0), 1)
        if S4:                                                     # v7: seg / drivable / lane / lane-type run on the stride-4 branch too (112x192 at 2x input), not on the 28x48 map
            self.sem_s4 = nn.Sequential(conv_gn(width, 64), conv_gn(64, 64))
        self.light = nn.Conv2d(width, 4, 1)                       # traffic-light colour (off / red / green / yellow) read at the object centre
        self.gs_up = nn.Sequential(nn.ConvTranspose2d(width, 64, 2, 2), nn.GroupNorm(8, 64), nn.ReLU(inplace=True), conv_gn(64, 64))   # run v5: Gaussian head (56 x 96)
        self.gs_fuse = conv_gn(64 + 3, 64)
        self.gs = nn.Conv2d(64, 15, 1)
        nn.init.zeros_(self.gs.weight)
        nn.init.zeros_(self.gs.bias)
        import splat as _sp
        if _sp.GS_UP > 1:                                          # v7b finer grid (112x192): the 56x96 head above is kept (warm start) and a zero-init residual branch adds the detail
            cin = width if S4 else 64                              # S4: up-sample the stride-4 feature (it carries the full-resolution stem)
            self.gs_up2 = nn.Sequential(nn.ConvTranspose2d(cin, 32, 2, 2), nn.GroupNorm(8, 32), nn.ReLU(inplace=True), conv_gn(32, 32))
            self.gs_fuse2 = conv_gn(32 + 3, 32)
            self.gs2 = nn.Conv2d(32, 15, 1)
            nn.init.zeros_(self.gs2.weight)
            nn.init.zeros_(self.gs2.bias)
        self.spat = nn.Sequential(nn.Conv2d(C, 32, 1), nn.GELU(), nn.AdaptiveAvgPool2d((14, 24)), nn.Flatten(), nn.Linear(32 * 14 * 24, 512), nn.GELU())   # fixed 14x24 so v6 weights load at any RES
        zin = 512 + C
        self.path = nn.Sequential(nn.Linear(zin, 512), nn.GELU(), nn.Linear(512, len(PATH_T) * 2))
        self.ego = nn.Sequential(nn.Linear(zin, 256), nn.GELU(), nn.Linear(256, 6))
        self.cam = nn.Sequential(nn.Linear(zin, 128), nn.GELU(), nn.Linear(128, 2))
        if FOCAL_HEAD:                                       # log(fu / W): 0 at init = fu equal to the frame width (~53 deg horizontal field of view)
            self.focal = nn.Sequential(nn.Linear(zin, 128), nn.GELU(), nn.Linear(128, 1))
            nn.init.zeros_(self.focal[2].weight)
            nn.init.zeros_(self.focal[2].bias)
        self.latent = nn.Sequential(nn.Linear(zin, 1024), nn.GELU(), nn.Linear(1024, LAT_DIM))
        self.path3 = nn.Sequential(nn.Linear(zin, 256), nn.GELU(), nn.Linear(256, len(PATH_T) * 2))
        self.motion = nn.Sequential(nn.Linear(zin, 256), nn.GELU(), nn.Linear(256, 6))
        if V7:
            self.cam_emb = nn.Embedding(3, C)                      # v7 camera id (FRONT / FRONT_LEFT / FRONT_RIGHT): geometry differs, image statistics do not
            nn.init.zeros_(self.cam_emb.weight)
            self.scene = nn.Sequential(nn.Linear(zin, 128), nn.GELU(), nn.Linear(128, len(WEATHER) + len(TOD)))
            self.lat_grid = nn.Conv2d(C, LAT_DIM, 1)               # spatial future latent: 3 x 4 grid of cells
        if S4:
            self.s4 = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2, bias=False), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
                                    nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.GroupNorm(8, 64), nn.ReLU(inplace=True))      # full-res last frame -> stride 4
            self.s4_fuse = nn.Sequential(conv_gn(width + 64, width), conv_gn(width, width))
        lv = torch.zeros(len(HEADS))
        lv[HEADS.index(EGO_KEY)] = -1.0      # brake is the primary output: start with a larger loss weight
        self.log_var = nn.Parameter(lv)
        self.keep = False                                       # renderer only: also return tokens / z for the latent-space panel

    def lift_bev(self, d, means):
        """d [B,w,28,48] features, means [B,N,3] splat centres (source camera, OpenCV, original frame) on the GS grid -> occupancy logits [B,2,BEV_N,BEV_N]
        (row = forward metre 0..50, col = lateral metre -25..25). Lift = scatter-mean of features at the predicted 3-D points (points detached: depth is trained elsewhere)."""
        import splat
        B = d.shape[0]
        pts = means.detach().float().reshape(B, splat.GS_H, splat.GS_W, 3).permute(0, 3, 1, 2)
        pts = F.adaptive_avg_pool2d(pts, (56, 96)).flatten(2)                           # B 3 5376
        ft = self.bev_in(F.interpolate(d, size=(56, 96), mode="bilinear", align_corners=False)).float().flatten(2)   # B 32 5376
        zi = torch.floor(pts[:, 2] / BEV_M).long()
        xi = torch.floor(pts[:, 0] / BEV_M + BEV_N / 2).long()
        ok = (zi >= 0) & (zi < BEV_N) & (xi >= 0) & (xi < BEV_N)
        idx = torch.where(ok, zi * BEV_N + xi, torch.zeros_like(zi))
        w_ = ok.float()[:, None]
        g = torch.zeros(B, 32, BEV_N * BEV_N, device=d.device).scatter_add_(2, idx[:, None].expand(-1, 32, -1), ft * w_)
        c = torch.zeros(B, 1, BEV_N * BEV_N, device=d.device).scatter_add_(2, idx[:, None], w_)
        g = torch.cat([g / c.clamp(min=1), torch.log1p(c)], 1).reshape(B, 33, BEV_N, BEV_N)
        return self.bev(g.to(d.dtype))

    def forward(self, x, src=None, gcam=None, cam=None):
        """src: optional uint8 B x H x W x 3 last frame (before photometric aug); gcam: (rinv [B,3,3], K [B,4]) -> also build the Gaussians (out['gs'])."""
        if x.shape[-2] != ENC_H:
            x = F.interpolate(x.permute(0, 2, 1, 3, 4).flatten(0, 1), size=(ENC_H, ENC_W), mode="bilinear", align_corners=False).reshape(x.shape[0], -1, 3, ENC_H, ENC_W).permute(0, 2, 1, 3, 4)
        tok = tokens(self.net, x)
        tmp = torch.cat([tok.mean(1), tok[:, -1] - tok[:, 0]], -1).permute(0, 3, 1, 2).contiguous()
        f = self.t_fuse(tmp)                                    # B C 14 24
        if V7 and cam is not None:
            f = f + self.cam_emb(cam)[:, :, None, None].to(f.dtype)
        z = torch.cat([self.spat(f), f.mean((2, 3))], -1)
        d = self.tower(self.up(f))                               # B w 28 48
        dd = d
        if S4:                                                   # v7b: detection head runs at stride 4 (56 x 96) on up-sampled d fused with a full-resolution stem
            dd = self.s4_fuse(torch.cat([F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False), self.s4(x[:, :, -1].to(d.dtype))], 1))
        o = self.obj(dd)
        ego = self.ego(z)
        cam = self.cam(z)
        sm = self.sem(self.sem_s4(dd)) if S4 else self.sem(self.sem_up(d))      # S4: output stays at the stride-4 grid; losses up-sample the 56x96 labels (nearest)
        dep = self.depth(d)[:, 0]
        if RES != 1.0:                                          # labels live on the 224x384 frame: depth 28x48 (seg 56x96 unless S4)
            if not S4:
                sm = F.interpolate(sm, size=(56, 96), mode="bilinear", align_corners=False)
            dep = F.interpolate(dep[:, None], size=(28, 48), mode="bilinear", align_corners=False)[:, 0]
        if gcam is not None:
            import splat
            if src is None:
                s56 = x[:, :, -1].float() * STD[:, :, 0].to(x.device) + MEAN[:, :, 0].to(x.device)
            else:
                s56 = src.float().div(255).permute(0, 3, 1, 2)
            s_hi = F.adaptive_avg_pool2d(s56, (splat.GS_H, splat.GS_W))
            s56 = F.adaptive_avg_pool2d(s56, (56, 96))
            gu = self.gs_up(d)
            if gu.shape[-2:] != (56, 96):
                gu = F.adaptive_avg_pool2d(gu, (56, 96))
            raw = self.gs(self.gs_fuse(torch.cat([gu, s56.to(d.dtype) - 0.5], 1)))
            if splat.GS_UP > 1:                                    # v7b: 112x192 = bilinear up-sample of the 56x96 prediction + zero-init residual from the stride-4 branch
                hf = self.gs_up2(dd if S4 else gu)
                if hf.shape[-2:] != (splat.GS_H, splat.GS_W):
                    hf = F.adaptive_avg_pool2d(hf, (splat.GS_H, splat.GS_W))
                raw = F.interpolate(raw.float(), size=(splat.GS_H, splat.GS_W), mode="bilinear", align_corners=False) + self.gs2(self.gs_fuse2(torch.cat([hf, s_hi.to(hf.dtype) - 0.5], 1))).float()
                s56 = s_hi
            with torch.autocast(device_type=x.device.type, enabled=False):
                extra_gs = dict(gs=splat.build_gaussians(raw, dep, s56, gcam[0], gcam[1]))
        else:
            extra_gs = {}
        extra = dict(**extra_gs)
        if V7:
            b0 = N_OBJ_BASE
            extra.update(sub=o[:, b0:b0 + N_SUB], acc=o[:, b0 + N_SUB:b0 + N_SUB + 4], kp=o[:, b0 + N_SUB + 4:b0 + N_SUB + 4 + KP_N * 2] * 0.5 + 0.5,
                         scene=self.scene(z), lane_type=sm[:, 24:24 + N_LTYPE],
                         latent_grid=self.lat_grid(F.adaptive_avg_pool2d(f, (3, 4))))
            seg_out = torch.cat([sm[:, :19], sm[:, 23:24]], 1)
        else:
            seg_out = sm[:, :N_SEG]
        if FUTURE_3D:
            fd = self.fdepth(d)
            extra["fdepth"] = (F.interpolate(fd, size=(28, 48), mode="bilinear", align_corners=False) if fd.shape[-2:] != (28, 48) else fd)[:, 0]
            if "gs" in extra:
                extra["occ"] = self.lift_bev(d, extra["gs"]["means"])
        if FOCAL_HEAD:
            extra["focal"] = self.focal(z)[:, 0].float().clamp(-1.5, 1.5).exp()  # fu / W of the (augmented) input frame
        extra.update(dict(lat_tok=tok[:, -1], lat_z=z, lat_pool=tok.mean((1, 2, 3))) if self.keep else {})
        return dict(
            **extra, path=self.path(z).reshape(-1, len(PATH_T), 2) * 0.5 + torch.tensor([0.5, 0.7], device=z.device),
            heat=self.heat(dd), ltrb=F.softplus(o[:, 0:4]) * 0.1, logd=o[:, 4], lat=o[:, 5], fut=o[:, 6:18], enter=o[:, 18],
            loom=o[:, 19], speed=F.softplus(ego[:, 0]) * 10.0, brake=ego[:, 1:4], decel=F.softplus(ego[:, 4]) * 2.0, brake_kind=ego[:, 5], horizon=0.5 + cam[:, 0] * 0.25,
            roll=cam[:, 1] * 0.1, latent=self.latent(z),
            seg=seg_out, drv=sm[:, 19:22], lane=sm[:, 22], light=self.light(dd),
            depth=dep, z3=o[:, 20], vel=o[:, 21:24], dims=o[:, 24:27], hd=o[:, 27:29], fut3d=o[:, 29:35],
            path3=self.path3(z).reshape(-1, len(PATH_T), 2) * 10.0, motion=self.motion(z) * torch.tensor([10, 3, 1, 0.1, 0.1, 0.3], device=z.device))


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model, step=None):
        d = min(self.decay, (1 + (step or 10 ** 9)) / (10 + (step or 10 ** 9)))   # warm-up so early EMA is not stale
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)

    def load_into(self, model):
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in self.shadow.items()})


# ----------------------------------------------------------------------------- losses

GRID_H, GRID_W = (4 * GH, 4 * GW) if S4 else (2 * GH, 2 * GW)


def giou_1(a, b, eps=1e-7):
    ix1, iy1 = torch.max(a[:, 0], b[:, 0]), torch.max(a[:, 1], b[:, 1])
    ix2, iy2 = torch.min(a[:, 2], b[:, 2]), torch.min(a[:, 3], b[:, 3])
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    u = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + eps
    c = (torch.max(a[:, 2], b[:, 2]) - torch.min(a[:, 0], b[:, 0])) * (torch.max(a[:, 3], b[:, 3]) - torch.min(a[:, 1], b[:, 1])) + eps
    return inter / u - (c - u) / c


def heat_targets(box, cls, valid, H=GRID_H, W=GRID_W):
    """B x M x 4 (0..1), B x M, B x M bool -> B x NC x H x W CenterNet gaussians (peak 1 on the centre cell)."""
    B, M = cls.shape
    cx, cy = (box[..., 0] + box[..., 2]) / 2 * W, (box[..., 1] + box[..., 3]) / 2 * H
    ix, iy = cx.floor().clamp(0, W - 1), cy.floor().clamp(0, H - 1)
    bw, bh = (box[..., 2] - box[..., 0]) * W, (box[..., 3] - box[..., 1]) * H
    sig = ((bw + bh) / 12.0).clamp(min=0.6)
    ys = torch.arange(H, device=box.device).view(1, 1, H, 1).float()
    xs = torch.arange(W, device=box.device).view(1, 1, 1, W).float()
    g = torch.exp(-((xs - ix[..., None, None]) ** 2 + (ys - iy[..., None, None]) ** 2) / (2 * sig[..., None, None] ** 2))
    g = g * valid[..., None, None]
    g = torch.where(g < 0.01, torch.zeros_like(g), g)
    return torch.stack([(g * (cls == c)[..., None, None]).amax(1) for c in range(NC)], 1), ix.long(), iy.long()


def ignore_mask(ign_box, ign_valid, H=GRID_H, W=GRID_W):
    """B x K x 4 (0..1), B x K bool -> B x 1 x H x W bool: cells whose centre lies in an ignore box (grown by half a cell)."""
    ys = ((torch.arange(H, device=ign_box.device).float() + 0.5) / H).view(1, 1, H, 1)
    xs = ((torch.arange(W, device=ign_box.device).float() + 0.5) / W).view(1, 1, 1, W)
    b = ign_box[..., None, None]
    px, py = 0.5 / W, 0.5 / H
    inside = (xs >= b[:, :, 0] - px) & (xs <= b[:, :, 2] + px) & (ys >= b[:, :, 1] - py) & (ys <= b[:, :, 3] + py) & ign_valid[..., None, None]
    return inside.any(1, keepdim=True)


def focal_heat(logit, gt, npos, det_ok=None, neg_w=None, pos_w=None):
    """det_ok [B] bool: images whose boxes are not labelled contribute nothing (no false negatives taught).
    neg_w [B,NC|1,H,W] in {0,1}: 0 = no negative loss there (ignore boxes, classes the source does not label); positives always count."""
    p = torch.sigmoid(logit.float()).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = -((1 - gt) ** 4) * p ** 2 * torch.log(1 - p) * (1 - pos)
    if neg_w is not None:
        neg = neg * neg_w
    l = -((1 - p) ** 2) * torch.log(p) * pos * (1.0 if pos_w is None else pos_w) + neg
    if det_ok is not None:
        l = l * det_ok.float().view(-1, 1, 1, 1)
    return l.sum() / max(npos, 1)


def sl1(a, b):
    return F.smooth_l1_loss(a, b, reduction="none")


def gather_cells(out, b, iy, ix):
    """maps (B x Ch x H x W dict values) at cells -> K x Ch."""
    return {k: out[k][b, ..., iy, ix] if out[k].dim() == 3 else out[k][b, :, iy, ix]
            for k in ("ltrb", "logd", "lat", "fut", "enter", "loom", "z3", "vel", "dims", "hd", "fut3d") + (("sub", "acc", "kp") if V7 else ())}


def head_losses(out, bt):
    """-> dict head -> (loss or None). None = no label in this batch for the head. bt: tensors on device."""
    dev = out["heat"].device
    L = {}
    # 1 path
    pm = bt["path_ok"]
    if pm.any():
        L["path"] = (F.smooth_l1_loss(out["path"].float(), bt["path"], reduction="none").sum(-1) * pm).sum() / pm.sum()
    # 2 objects / 3 future / 4 loom
    valid = bt["obj_valid"]
    if valid.any():
        box, cls = bt["obj_box"], bt["obj_cls"]
        gt, ix, iy = heat_targets(box, cls, valid)
        npos = int(valid.sum())
        neg_w = None
        if "ign_box" in bt:
            neg_w = (~ignore_mask(bt["ign_box"], bt["ign_valid"])).float() * bt["cls_ok"].float()[:, :, None, None]
        small = valid & ((box[..., 3] - box[..., 1]) * H_IN < 16)
        pos_w = None
        if SMALL_OBJ_W != 1 and small.any():
            pos_w = torch.ones_like(gt)
            sb_, sm_ = small.nonzero(as_tuple=True)
            pos_w[sb_, cls[sb_, sm_].long(), iy[sb_, sm_].long(), ix[sb_, sm_].long()] = SMALL_OBJ_W
        lh = focal_heat(out["heat"], gt, npos, bt.get("det_ok"), neg_w, pos_w)
        bi, mi = valid.nonzero(as_tuple=True)
        ow = 1.0 + (SMALL_OBJ_W - 1.0) * small[bi, mi].float()
        tot = dict(box=[], dist=[], lat=[], fut=[], enter=[], loom=[], pos3d=[], vel=[], fut3d=[], subtype=[], accel=[], keypoints=[], dims3=[], head3=[])
        wsum = 0.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                w = 1.0 if dx == dy == 0 else 0.4
                x_ = (ix[bi, mi] + dx).clamp(0, GRID_W - 1)
                y_ = (iy[bi, mi] + dy).clamp(0, GRID_H - 1)
                P = gather_cells(out, bi, y_, x_)
                cxy = torch.stack([(x_.float() + 0.5) / GRID_W, (y_.float() + 0.5) / GRID_H], -1)
                tb = box[bi, mi]
                pb = torch.cat([cxy - P["ltrb"][:, 0:2].float(), cxy + P["ltrb"][:, 2:4].float()], -1)
                tot["box"].append(w * ow * (1 - giou_1(pb, tb)))
                tot["box"].append(w * ow * (P["ltrb"].float() - torch.cat([cxy - tb[:, :2], tb[:, 2:] - cxy], -1).clamp(min=0)).abs().sum(-1))
                d, la = bt["obj_dist"][bi, mi], bt["obj_lat"][bi, mi]
                ok = torch.isfinite(d) & (d > 0)
                if ok.any():
                    tot["dist"].append(w * sl1(P["logd"].float()[ok], torch.log(d[ok])))
                ok = torch.isfinite(la)
                if ok.any():
                    tot["lat"].append(w * sl1(P["lat"].float()[ok] / 10.0, la[ok] / 10.0))
                fu = bt["obj_fut"][bi, mi]                                  # K x 3 x 4 absolute (nan missing)
                dl = (fu - tb[:, None, :]).reshape(-1, 12)
                ok = torch.isfinite(dl)
                if ok.any():
                    tot["fut"].append(w * (sl1(P["fut"].float() * 0.3, dl.nan_to_num() * 0.3) * ok).sum(-1) / 4)
                en = bt["obj_enter"][bi, mi]
                ok = en >= 0
                if ok.any():
                    tot["enter"].append(w * F.binary_cross_entropy_with_logits(P["enter"].float()[ok], en[ok], reduction="none"))
                lo = bt["obj_loom"][bi, mi]
                ok = torch.isfinite(lo)
                if ok.any():
                    tot["loom"].append(w * sl1(P["loom"].float()[ok], lo[ok].clamp(-3, 3)))
                if "obj_vel" in bt:
                    zt, dm, hd = bt["obj_z"][bi, mi], bt["obj_dims"][bi, mi], bt["obj_hd"][bi, mi]
                    ok = torch.isfinite(zt) & torch.isfinite(dm).all(-1) & torch.isfinite(hd)
                    if ok.any():
                        ang = torch.stack([torch.sin(hd), torch.cos(hd)], -1)
                        lz = sl1(P["z3"].float()[ok], zt[ok])
                        ld = sl1(P["dims"].float()[ok], torch.log(dm[ok].clamp(min=0.05))).sum(-1)
                        lhd = sl1(P["hd"].float()[ok], ang[ok]).sum(-1)
                        if SPLIT_POS3D:
                            tot["pos3d"].append(w * lz); tot["dims3"].append(w * ld); tot["head3"].append(w * lhd)
                        else:
                            tot["pos3d"].append(w * (lz + ld + lhd))
                    vt = bt["obj_vel"][bi, mi]
                    ok = torch.isfinite(vt).all(-1)
                    if ok.any():
                        tot["vel"].append(w * sl1(P["vel"].float()[ok] / 5.0, vt[ok] / 5.0).sum(-1))
                    f3 = bt["obj_fut3d"][bi, mi].reshape(-1, 6)
                    ok = torch.isfinite(f3).all(-1)
                    if ok.any():
                        tot["fut3d"].append(w * sl1(P["fut3d"].float()[ok] / 5.0, f3[ok] / 5.0).sum(-1))
                if V7 and "obj_sub" in bt:            # v7: sub-type CE only where the sub-type is known (-1 = unknown = no loss), acceleration, pedestrian keypoints
                    sb = bt["obj_sub"][bi, mi]
                    ok = sb >= 0
                    if ok.any():
                        tot["subtype"].append(w * F.cross_entropy(P["sub"].float()[ok], sb[ok], reduction="none"))
                    ac = bt["obj_acc"][bi, mi]
                    ok = torch.isfinite(ac).all(-1)
                    if ok.any():
                        tot["accel"].append(w * sl1(P["acc"].float()[ok] / 2.0, ac[ok] / 2.0).sum(-1))
                    kp = bt["obj_kp"][bi, mi]                                   # K x 15 x 2 (u, v relative to the box, nan = not labelled / occluded)
                    okk = torch.isfinite(kp).all(-1)
                    ok = okk.any(-1)
                    if ok.any():
                        pk = P["kp"].float().reshape(-1, KP_N, 2)[ok]
                        tot["keypoints"].append(w * (sl1(pk, kp[ok].nan_to_num()) * okk[ok][..., None]).sum((-1, -2)) / okk[ok].sum(-1).clamp(min=1))
                        with torch.no_grad():                                   # pose metric: PCK@0.1 / 0.2 of the box height, vs a constant mean-pose baseline
                            bx = bt["obj_box"][bi, mi][ok].float()
                            bw, bh = (bx[:, 2] - bx[:, 0]).clamp(min=1e-4), (bx[:, 3] - bx[:, 1]).clamp(min=1e-4)
                            g, m_ = kp[ok].float(), okk[ok]
                            mean_pose = torch.where(m_[..., None], g.nan_to_num(), 0).sum(0) / m_.sum(0).clamp(min=1)[:, None]
                            def _err(q):
                                return torch.sqrt(((q[..., 0] - g[..., 0].nan_to_num()) * (bw / bh)[:, None]) ** 2 + (q[..., 1] - g[..., 1].nan_to_num()) ** 2)
                            e, e0 = _err(pk), _err(mean_pose[None].expand_as(pk))
                            ks = bt.setdefault("_kp_stats", dict(n=0, c10=0, c20=0, b10=0, b20=0, err=0.0))
                            ks["n"] += int(m_.sum()); ks["err"] += float(e[m_].sum())
                            ks["c10"] += int((e[m_] < 0.1).sum()); ks["c20"] += int((e[m_] < 0.2).sum())
                            ks["b10"] += int((e0[m_] < 0.1).sum()); ks["b20"] += int((e0[m_] < 0.2).sum())
                wsum += w

        def red(v):
            return torch.cat(v).sum() / (wsum * max(len(v), 1) / max(len(v), 1) * 1.0) / max(1, npos) if v else None

        def mean(v, den=None):
            return torch.cat(v).sum() / (den or 1) if v else None
        den = 4.2 * 1.0                                                    # sum of the 3x3 weights = 1 + 8 x 0.4
        n_box = max(npos, 1)
        L["objects"] = lh + 2.0 * mean(tot["box"], den * n_box)
        if tot["dist"]:
            L["objects"] = L["objects"] + mean(tot["dist"], den * max(1, sum(len(t) for t in tot["dist"]) // 9))
        if tot["lat"]:
            L["objects"] = L["objects"] + mean(tot["lat"], den * max(1, sum(len(t) for t in tot["lat"]) // 9))
        fl = [t for t in (tot["fut"],) if t]
        en = tot["enter"]
        if tot["fut"] or en:
            parts = []
            if tot["fut"]:
                parts.append(mean(tot["fut"], den * max(1, sum(len(t) for t in tot["fut"]) // 9)))
            if en:
                parts.append(mean(en, den * max(1, sum(len(t) for t in en) // 9)))
            L["future"] = sum(parts)
        if tot["loom"]:
            L["loom"] = mean(tot["loom"], den * max(1, sum(len(t) for t in tot["loom"]) // 9))
        for hname in ("pos3d", "dims3", "head3", "vel", "fut3d", "subtype", "accel", "keypoints"):
            if tot[hname]:
                L[hname] = mean(tot[hname], den * max(1, sum(len(t) for t in tot[hname]) // 9))
        del fl, red
    # run v2: semantic / drivable / lane (per-sample masks), traffic-light colour
    def up(t, ref):                                   # nearest up-sampling of a label map to the head's output resolution
        return t if t.shape[-2:] == ref.shape[-2:] else F.interpolate(t[:, None].float(), size=ref.shape[-2:], mode="nearest")[:, 0].to(t.dtype)
    for k, nm in (("seg", "seg"), ("drv", "drv")):
        if k in bt and bt[k + "_ok"].any():
            ok = bt[k + "_ok"]
            L[nm] = F.cross_entropy(out[k].float()[ok], up(bt[k][ok], out[k]).long(), ignore_index=255)
    if V7 and "drv_bin" in bt and bt["drvb_ok"].any():          # Waymo: binary drivable (camera-seg road / lane + road markings) on the logsumexp(direct, alternative) vs background logit
        ok = bt["drvb_ok"]
        lg = torch.logsumexp(out["drv"].float()[ok][:, 1:], 1) - out["drv"].float()[ok][:, 0]
        tg = up(bt["drv_bin"][ok], lg)
        m = tg != 255
        if m.any():
            L["drv"] = (L["drv"] + F.binary_cross_entropy_with_logits(lg[m], tg[m].float())) if "drv" in L else F.binary_cross_entropy_with_logits(lg[m], tg[m].float())
    if "lane" in bt and bt["lane_ok"].any():
        ok = bt["lane_ok"]
        L["lane"] = F.binary_cross_entropy_with_logits(out["lane"].float()[ok], up(bt["lane"][ok], out["lane"]).float(), pos_weight=torch.tensor(8.0, device=dev))
    if "obj_attr" in bt and valid.any():
        bi_, mi_ = ((bt["obj_attr"] >= 0) & valid & (bt["obj_cls"] == LIGHT_C)).nonzero(as_tuple=True)
        if len(bi_):
            bx = bt["obj_box"][bi_, mi_]
            cx = (((bx[:, 0] + bx[:, 2]) / 2) * GRID_W).floor().long().clamp(0, GRID_W - 1)
            cy = (((bx[:, 1] + bx[:, 3]) / 2) * GRID_H).floor().long().clamp(0, GRID_H - 1)
            L["light"] = F.cross_entropy(out["light"].float()[bi_, :, cy, cx], bt["obj_attr"][bi_, mi_].clamp(0, 3))
    if V7 and "scene" in bt:                     # weather / time of day (Waymo stats + BDD tags); -1 = unknown
        sc_ = bt["scene"]
        parts_ = []
        for j, (o0, n_) in enumerate(((0, len(WEATHER)), (len(WEATHER), len(TOD)))):
            ok = sc_[:, j] >= 0
            if ok.any():
                parts_.append(F.cross_entropy(out["scene"].float()[:, o0:o0 + n_][ok], sc_[ok, j]))
        if parts_:
            L["scene"] = sum(parts_)
    if V7 and "lane_cat" in bt and bt["lane_ok"].any():     # typed lanes (BDD): CE on lane pixels only, 0 = no lane / ignore
        lc = up(bt["lane_cat"], out["lane_type"]).long()
        bt = dict(bt, lane_ok=bt["lane_ok"][:, None, None])
        lc = torch.where(bt["lane_ok"] & (lc > 0), lc - 1, torch.full_like(lc, 255))
        if (lc != 255).any():
            L["lane_type"] = F.cross_entropy(out["lane_type"].float(), lc, ignore_index=255)
    if "depth" in bt:
        dg = bt["depth"].float()
        ok = torch.isfinite(dg) & (dg > 0.5)
        if ok.any():
            L["depth"] = sl1(out["depth"].float()[ok], torch.log(dg[ok])).mean()
    if "fdepth" in out and "fdepth" in bt:                       # v7e future depth (1 s ahead, LiDAR)
        dg = bt["fdepth"].float()
        ok = torch.isfinite(dg) & (dg > 0.5)
        if ok.any():
            L["fdepth"] = sl1(out["fdepth"].float()[ok], torch.log(dg[ok])).mean()
    if "occ" in out and "occ" in bt and bt["occ_ok"].any():      # v7e top-down occupancy now / +1 s (LiDAR boxes), inside the camera's field of view only
        m = bt["occ_mask"].float()[bt["occ_ok"]][:, None].expand(-1, 2, -1, -1)
        tg = bt["occ"].float()[bt["occ_ok"]]
        lg = out["occ"].float()[bt["occ_ok"]]
        bce = F.binary_cross_entropy_with_logits(lg, tg, pos_weight=torch.tensor(4.0, device=lg.device), reduction="none")
        L["occ"] = (bce * m).sum() / m.sum().clamp(min=1)
    if "gs" in out and "rtgt" in bt and bt["rok"].any():       # run v5: re-render the source-frame Gaussians into other frames of the clip (Waymo only)
        import splat
        rl, rs = splat.render_all(out["gs"], bt)                # v7b: + moved dynamic objects (render_dyn) + cross-camera views (render_xcam)
        L.update(rl)
        bt["_splat_stats"] = rs
    if V7 and "gs" in out and "depth" in bt:                      # v7 splat geometry from LiDAR: expected (forward) depth of the Gaussian grid vs projected LiDAR returns
        dg = bt["depth"].float()
        okd = torch.isfinite(dg) & (dg > 0.5)
        if okd.any():
            gd = F.adaptive_avg_pool2d(torch.log(out["gs"]["depth"].float().clamp(min=0.3))[:, None], (28, 48))[:, 0]          # GS grid -> 28x48
            L["splat_depth"] = sl1(gd[okd], torch.log(dg[okd])).mean()
    # path3 / motion (3-D ego labels, ground truth from vehicle pose)
    if "path3_ok" in bt and bt["path3_ok"].any():
        ok = bt["path3_ok"]
        L["path3"] = (sl1(out["path3"].float() / 5.0, bt["path3"] / 5.0).sum(-1)[ok]).mean()
    if "motion_ok" in bt and bt["motion_ok"].any():
        ok = bt["motion_ok"]
        sc = torch.tensor([10, 3, 1, 0.1, 0.1, 0.3], device=ok.device)
        ml = sl1(out["motion"].float() / sc, bt["motion"] / sc)
        if "motion_w" in bt:                                   # v7.1 BDD: only the components the IMU / GPS label (forward speed, yaw)
            ml = ml * bt["motion_w"]
        L["motion"] = ml.sum(-1)[ok].mean()
        flat = ok & (bt["motion"][:, 2].abs() < 0.1)
        if "motion_w" in bt:
            flat = flat & (bt["motion_w"][:, 2] > 0)
        if MOTION_FLAT > 0 and flat.any():
            fs = torch.tensor([0.1, 0.01], device=ok.device)
            L["motion"] = L["motion"] + MOTION_FLAT * sl1(out["motion"].float()[flat][:, [2, 4]] / fs, bt["motion"][flat][:, [2, 4]] / fs).mean()
    # 5 ego
    sp = bt["speed"]
    parts = []
    ok = torch.isfinite(sp)
    if ok.any():
        parts.append(sl1(out["speed"].float()[ok] / 10.0, sp[ok] / 10.0).mean())
    bk = bt["brake"]                                         # B x 3 (0/1, -1 unknown)
    okb = bk >= 0
    if okb.any():
        pw = torch.tensor(BRAKE_POS_WEIGHT, device=bk.device)  # v4: 1.0 (was 3.0; with 5x oversampling it inflated P(brake) ~15x)
        bl = out["brake"].float()
        bce = F.binary_cross_entropy_with_logits(bl[okb], bk[okb], pos_weight=pw, reduction="none")
        if BRAKE_FOCAL_G > 0:
            pt = torch.exp(-F.binary_cross_entropy_with_logits(bl[okb], bk[okb], reduction="none"))
            bce = bce * (1 - pt).clamp(min=0) ** BRAKE_FOCAL_G
        parts.append(BRAKE_W * bce.mean())
        if BRAKE_MONO > 0:
            parts.append(BRAKE_MONO * (F.relu(torch.sigmoid(bl[:, 0]) - torch.sigmoid(bl[:, 1])) + F.relu(torch.sigmoid(bl[:, 1]) - torch.sigmoid(bl[:, 2]))).mean())
    dc = bt["decel"]
    ok = torch.isfinite(dc)
    if ok.any():
        parts.append(2.0 * sl1(out["decel"].float()[ok], dc[ok]).mean())
    kd = bt["brake_kind"]
    ok = kd >= 0
    if ok.any():
        parts.append(F.binary_cross_entropy_with_logits(out["brake_kind"].float()[ok], kd[ok]))
    if parts:
        L["ego"] = sum(parts)
    # 6 camera
    hz, rl = bt["horizon"], bt["roll"]
    parts = []
    ok = torch.isfinite(hz)
    if ok.any():
        parts.append(sl1(out["horizon"].float()[ok] * 4, hz[ok] * 4).mean())
    ok = torch.isfinite(rl)
    if ok.any():
        parts.append(sl1(out["roll"].float()[ok] * 10, rl[ok] * 10).mean())
    if "focal" in out and "focal" in bt:
        fo = bt["focal"].float()
        ok = torch.isfinite(fo) & (fo > 0)
        if ok.any():
            parts.append(sl1(torch.log(out["focal"][ok]) * 5, torch.log(fo[ok]) * 5).mean())
    if parts:
        L["camera"] = sum(parts)
    # 7 latent
    hl = bt["has_latent"]
    if hl.any() and LATENT_DELTA and "latent_grid" in out and "latent_now" in bt:       # v7d: change prediction; direction (cosine) + size (L1 in units of the batch's change RMS)
        p = out["latent_grid"].float()[hl]
        t = (bt["latent"][hl] - bt["latent_now"][hl]).float()
        sc = t.pow(2).mean().sqrt().clamp(min=1e-6).detach()
        L["latent"] = (1 - F.cosine_similarity(p, t, dim=1)).mean() + F.smooth_l1_loss(p / sc, t / sc)
    elif hl.any() and LATENT_GRID and "latent_grid" in out and bt["latent"].dim() == 4:     # v7: spatial 3x4 grid of future-only EMA-encoder tokens
        p = F.normalize(out["latent_grid"].float()[hl], dim=1)
        t = F.normalize(bt["latent"][hl].float(), dim=1)
        L["latent"] = (1 - (p * t).sum(1)).mean() + (p - t).abs().mean() * 10.0
    elif hl.any():
        p = F.normalize(out["latent"].float()[hl], dim=-1)
        t = F.normalize(bt["latent"][hl].float(), dim=-1)
        L["latent"] = (1 - (p * t).sum(-1)).mean() + (p - t).abs().mean() * 10.0
    return L


def kendall(L, log_var, clamp=3.0):
    """sum_h exp(-s_h) L_h + s_h over the heads that have labels in the batch (learned homoscedastic weighting)."""
    total, parts = 0.0, {}
    for i, h in enumerate(HEADS):
        if h in L and L[h] is not None:
            if h == "objects" and OBJ_WEIGHT > 0:           # v6: fixed weight, not learned (Kendall let it settle at 0.43 vs 20 for the easy heads)
                total = total + OBJ_WEIGHT * L[h] + log_var[i] * 0.0
                parts[h] = float(L[h])
                continue
            s = log_var[i].clamp(-clamp, clamp)
            total = total + torch.exp(-s) * L[h] + s
            parts[h] = float(L[h])
    if isinstance(total, float):
        total = log_var.sum() * 0.0
    return total, parts


def fixed_weighted(L, weights):
    """v7 replacement of Kendall: total = sum_h w_h * L_h over the heads that have labels in this batch. Each L_h is already a mean over that head's valid labels
    (per-task normalisation); heads with no labels are absent from L and add nothing (so there is no zero-loss gradient noise). -> total, parts (unweighted floats), weighted dict (tensors)"""
    total, parts, wd = 0.0, {}, {}
    for h, v in L.items():
        w = float(weights.get(h, 0.0))
        if v is None or w <= 0:
            continue
        wd[h] = w * v
        parts[h] = float(v)
        total = total + wd[h]
    return total, parts, wd


# ----------------------------------------------------------------------------- metrics (running, on the training batches)


def iou_mat(a, b):
    lt, rb = torch.max(a[:, None, :2], b[None, :, :2]), torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(0).prod(-1)
    aa, ab = (a[:, 2:] - a[:, :2]).prod(-1), (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (aa[:, None] + ab[None] - inter + 1e-9)


@torch.no_grad()
def decode_objects(out, b, thr=0.3, topk=100):
    """-> list of dict(cls, score, box, dist, lat, fut(3x4 abs), enter p, loom) for image b."""
    heat = torch.sigmoid(out["heat"][b].float())
    keep = (F.max_pool2d(heat[None], 3, 1, 1)[0] == heat).float() * heat
    sc, idx = keep.flatten().topk(min(topk, keep.numel()))
    res = []
    for s, i in zip(sc.tolist(), idx.tolist()):
        if s < thr:
            break
        c, y, x = i // (GRID_H * GRID_W), (i % (GRID_H * GRID_W)) // GRID_W, i % GRID_W
        cx, cy = (x + 0.5) / GRID_W, (y + 0.5) / GRID_H
        l, t, r, bt = out["ltrb"][b, :, y, x].float().tolist()
        box = [cx - l, cy - t, cx + r, cy + bt]
        fut = out["fut"][b, :, y, x].float().reshape(3, 4).cpu().numpy() + np.array(box)[None]
        res.append(dict(cls=c, score=s, box=box, dist=float(torch.exp(out["logd"][b, y, x].float())), lat=float(out["lat"][b, y, x]),
                        fut=fut, enter=float(torch.sigmoid(out["enter"][b, y, x].float())), loom=float(out["loom"][b, y, x]),
                        z3=float(out["z3"][b, y, x]), vel=out["vel"][b, :, y, x].float().cpu().numpy(), dims=torch.exp(out["dims"][b, :, y, x].float()).cpu().numpy(),
                        hd=float(torch.atan2(out["hd"][b, 0, y, x].float(), out["hd"][b, 1, y, x].float())), fut3d=out["fut3d"][b, :, y, x].float().reshape(3, 2).cpu().numpy(),
                        **(dict(sub=int(out["sub"][b, :, y, x].argmax()), acc=out["acc"][b, :, y, x].float().cpu().numpy(), kp=out["kp"][b, :, y, x].float().reshape(KP_N, 2).cpu().numpy()) if "sub" in out else {})))
    return res


SIZE_BINS = ((0, 16, "h<16px"), (16, 48, "h16-48px"), (48, 1e9, "h>48px"))      # box height in px of the 224-high frame


def size_bin(h_px):
    for lo, hi, nm in SIZE_BINS:
        if lo <= h_px < hi:
            return nm


def match_dets(dets, gbox, gcls, ibox=None, cls_ok=None, iou=0.5):
    """greedy one-to-one (score order, same class) of ALL decoded detections (low threshold) vs ground truth.
    -> gt_score [G] (score of the detection that matched, -1 = missed) , gt_any [G] (best score of a class-agnostic IoU>=iou det, -1),
       det list of (score, cls, tp, skip): skip = unmatched det that lies on an ignore box or on a class channel the source does not label (not a false positive).
    Greedy in score order => the assignment above any threshold t is the same as matching only the dets >= t, so one pass serves a whole threshold sweep."""
    G = len(gcls)
    gs, ga = np.full(G, -1.0), np.full(G, -1.0)
    used, res = set(), []
    gb = np.asarray(gbox, np.float64).reshape(-1, 4)
    ib = None if ibox is None or not len(ibox) else np.asarray(ibox, np.float64).reshape(-1, 4)
    for i in sorted(range(len(dets)), key=lambda i: -dets[i]["score"]):
        d = dets[i]
        bx = np.asarray(d["box"], np.float64)
        best, bj = iou, None
        if G:
            lt, rb = np.maximum(bx[:2], gb[:, :2]), np.minimum(bx[2:], gb[:, 2:])
            inter = np.clip(rb - lt, 0, None).prod(-1)
            u = (bx[2] - bx[0]) * (bx[3] - bx[1]) + (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]) - inter
            v = inter / np.maximum(u, 1e-9)
            for j in np.where(v >= iou)[0]:
                if ga[j] < 0:
                    ga[j] = d["score"]
            for j in np.argsort(-v):
                if v[j] < best:
                    break
                if j not in used and gcls[j] == d["cls"]:
                    best, bj = v[j], int(j)
                    break
        if bj is not None:
            used.add(bj)
            gs[bj] = d["score"]
            res.append((d["score"], d["cls"], True, False))
            continue
        skip = cls_ok is not None and not bool(cls_ok[d["cls"]])
        if not skip and ib is not None:
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            skip = bool(((cx >= ib[:, 0]) & (cx <= ib[:, 2]) & (cy >= ib[:, 1]) & (cy <= ib[:, 3])).any())
        res.append((d["score"], d["cls"], False, skip))
    return gs, ga, res


def ap_from(det_rows, n_gt):
    """det_rows: list of (score, tp) for one class (skips removed) -> average precision (all-point interpolation)."""
    if not n_gt:
        return float("nan")
    r = sorted(det_rows, key=lambda x: -x[0])
    if not r:
        return 0.0
    tp = np.cumsum([x[1] for x in r])
    prec = tp / np.arange(1, len(r) + 1)
    rec = tp / n_gt
    mp = np.concatenate([[0.0], prec, [0.0]])
    mr = np.concatenate([[0.0], rec, [1.0]])
    for k in range(len(mp) - 2, -1, -1):
        mp[k] = max(mp[k], mp[k + 1])
    return float(((mr[1:] - mr[:-1]) * mp[1:]).sum())


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort() + 1.0
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class Metrics:
    """Accumulates per-head numbers over the training batches of an epoch (no separate eval pass)."""

    def __init__(self):
        self.s = {}
        self.brake_p, self.brake_y = [], []

    def add_kp(self, ks):
        """v7 pedestrian pose: share of labelled joints within 0.1 / 0.2 box heights (model vs the batch's mean pose), mean error in box heights"""
        if not ks or ks["n"] <= 0:
            return
        n_ = ks["n"]
        self.add("kp_pck10", ks["c10"] / n_, n_); self.add("kp_pck20", ks["c20"] / n_, n_)
        self.add("kp_pck10_meanpose", ks["b10"] / n_, n_); self.add("kp_pck20_meanpose", ks["b20"] / n_, n_)
        self.add("kp_err_boxh", ks["err"] / n_, n_)

    def add(self, k, v, n=1):
        a = self.s.setdefault(k, [0.0, 0])
        a[0] += float(v) * n
        a[1] += n

    @torch.no_grad()
    def update(self, out, bt):
        B = out["heat"].shape[0]
        W_PX = 384.0
        self.add_kp(bt.get("_kp_stats"))
        for k_, v_ in (bt.get("_splat_stats") or {}).items():              # v7b splat metrics (training batches): same-view / temporal / dynamic / cross-camera PSNR
            self.add("splat_" + k_, v_)
        if "gs" in out and "depth" in bt:
            import splat
            ar_ = splat.depth_absrel(out["gs"], bt)
            if ar_ is not None:
                self.add("splat_depth_absrel", ar_)
        for b in range(B):
            v = bt["obj_valid"][b]
            if not v.any():
                continue
            dets_all = decode_objects(out, b, thr=0.05, topk=100)
            dets = [d for d in dets_all if d["score"] >= 0.3]
            vi = v.nonzero().flatten().tolist()
            if vi and (bt["det_ok"][b] if "det_ok" in bt else True):          # v6 detection stats: recall by class / size, precision, AP (one-to-one greedy, IoU 0.5)
                gb_, gc_ = bt["obj_box"][b, vi].cpu().numpy(), bt["obj_cls"][b, vi].cpu().numpy()
                ib_ = bt["ign_box"][b][bt["ign_valid"][b]].cpu().numpy() if "ign_box" in bt else None
                ok_ = bt["cls_ok"][b].cpu().numpy() if "cls_ok" in bt else None
                gs_, ga_, dr_ = match_dets(dets_all, gb_, gc_, ib_, ok_)
                for k in range(len(vi)):
                    hpx = float(gb_[k, 3] - gb_[k, 1]) * H_IN
                    hit = gs_[k] >= 0.3
                    self.add("det_recall", hit)
                    self.add("det_recall_agn", ga_[k] >= 0.3)
                    self.add(f"det_recall_{size_bin(hpx)}", hit)
                    self.s.setdefault("_gtn", {}).setdefault(int(gc_[k]), 0)
                    self.s["_gtn"][int(gc_[k])] += 1
                for d_ in dr_:
                    if not d_[3]:
                        self.s.setdefault("_dets", []).append(d_)
            for m in vi:
                gb, gc = bt["obj_box"][b, m], int(bt["obj_cls"][b, m])
                hit = None
                if dets:
                    pb = torch.tensor([d["box"] for d in dets], device=gb.device)
                    ious = iou_mat(pb, gb[None])[:, 0]
                    for j in ious.argsort(descending=True).tolist():
                        if dets[j]["cls"] == gc and ious[j] >= 0.5:
                            hit = dets[j]
                            break
                self.add("recall", float(hit is not None))
                self.add(f"recall_{CLASSES[gc]}", float(hit is not None))
                if hit is None:
                    continue
                d = float(bt["obj_dist"][b, m])
                if math.isfinite(d) and d > 0:
                    self.add("dist_absrel", abs(hit["dist"] - d) / d)
                fu = bt["obj_fut"][b, m]
                if torch.isfinite(fu).all():
                    gcn = ((fu[:, :2] + fu[:, 2:]) / 2).cpu().numpy()
                    pcn = (hit["fut"][:, :2] + hit["fut"][:, 2:]) / 2
                    self.add("fut_ade_px", np.linalg.norm((gcn - pcn) * np.array([W_PX, 224.0]), axis=-1).mean())
                lo = float(bt["obj_loom"][b, m])
                if math.isfinite(lo):
                    self.add("loom_mae", abs(hit["loom"] - lo))
                en = float(bt["obj_enter"][b, m])
                if en >= 0:
                    self.s.setdefault("_enter", []).append((hit["enter"] > 0.5, en > 0.5))
        sp = bt["speed"]
        ok = torch.isfinite(sp)
        if ok.any():
            self.add("speed_mae", (out["speed"].float()[ok] - sp[ok]).abs().mean(), int(ok.sum()))
        okb = bt["brake"][:, 1] >= 0                         # AUC on the +1 s horizon
        if okb.any():
            self.brake_p += torch.sigmoid(out["brake"][:, 1].float()[okb]).tolist()
            self.brake_y += bt["brake"][:, 1][okb].tolist()
        ok = torch.isfinite(bt["decel"])
        if ok.any():
            self.add("decel_mae", (out["decel"].float()[ok] - bt["decel"][ok]).abs().mean(), int(ok.sum()))
        ok = torch.isfinite(bt["horizon"])
        if ok.any():
            self.add("horizon_err_px", (out["horizon"].float()[ok] - bt["horizon"][ok]).abs().mean() * 224, int(ok.sum()))
        if "fdepth" in out and "fdepth" in bt:                         # v7e: future depth AbsRel vs copying the model's own current depth
            dg = bt["fdepth"].float()
            ok = torch.isfinite(dg) & (dg > 0.5)
            if ok.any():
                n_ = int(ok.sum())
                self.add("fdepth_absrel", ((out["fdepth"].float()[ok].exp() - dg[ok]).abs() / dg[ok]).mean(), n_)
                self.add("fdepth_absrel_copy", ((out["depth"].float()[ok].exp() - dg[ok]).abs() / dg[ok]).mean(), n_)
        if "occ" in out and "occ" in bt and bt["occ_ok"].any():         # v7e: occupancy IoU now / +1 s, and +1 s if you copy "now"
            ok = bt["occ_ok"]
            m = bt["occ_mask"][ok].bool()
            pr = out["occ"].float()[ok] > 0
            tg = bt["occ"][ok] > 0.5

            def iou(a, b):
                return float(((a & b) & m).sum()) / max(float(((a | b) & m).sum()), 1.0)
            self.add("occ_iou_now", iou(pr[:, 0], tg[:, 0]), int(ok.sum()))
            self.add("occ_iou_1s", iou(pr[:, 1], tg[:, 1]), int(ok.sum()))
            self.add("occ_iou_1s_copy_pred", iou(pr[:, 0], tg[:, 1]), int(ok.sum()))
            self.add("occ_iou_1s_copy_truth", iou(tg[:, 0], tg[:, 1]), int(ok.sum()))
        if "focal" in out and "focal" in bt:
            ok = torch.isfinite(bt["focal"]) & (bt["focal"] > 0)
            if ok.any():
                self.add("focal_err_pct", ((out["focal"].float()[ok] / bt["focal"][ok].float()) - 1).abs().mean() * 100, int(ok.sum()))
        pm = bt["path_ok"]
        if pm.any():
            self.add("path_ade_px", ((out["path"].float() - bt["path"]).abs() * torch.tensor([384.0, 224.0], device=pm.device)).norm(dim=-1)[pm].mean(), int(pm.sum()))
        hl = bt["has_latent"]
        if hl.any():
            if bt["latent"].dim() == 4 and LATENT_DELTA and "latent_now" in bt:   # v7d: head output = predicted change
                pr_, tg_, nw_ = out["latent_grid"].float()[hl], bt["latent"][hl].float(), bt["latent_now"][hl].float()
                self.add("latent_cos", F.cosine_similarity(nw_ + pr_, tg_, dim=1).mean(), int(hl.sum()))
                self.add("latent_cos_copy", F.cosine_similarity(nw_, tg_, dim=1).mean(), int(hl.sum()))
                self.add("latent_change_cos", F.cosine_similarity(pr_, tg_ - nw_, dim=1).mean(), int(hl.sum()))
                self.add("latent_beats_copy", (F.cosine_similarity(nw_ + pr_, tg_, dim=1).mean((1, 2)) > F.cosine_similarity(nw_, tg_, dim=1).mean((1, 2))).float().mean(), int(hl.sum()))
            elif bt["latent"].dim() == 4:
                self.add("latent_cos", F.cosine_similarity(out["latent_grid"].float()[hl], bt["latent"][hl].float(), dim=1).mean(), int(hl.sum()))
                if "latent_now" in bt:                                       # skill vs "the next 1.6 s looks like now"
                    pr_, tg_, nw_ = out["latent_grid"].float()[hl], bt["latent"][hl].float(), bt["latent_now"][hl].float()
                    self.add("latent_cos_copy", F.cosine_similarity(nw_, tg_, dim=1).mean(), int(hl.sum()))
                    self.add("latent_change_cos", F.cosine_similarity(pr_ - nw_, tg_ - nw_, dim=1).mean(), int(hl.sum()))
            else:
                self.add("latent_cos", F.cosine_similarity(out["latent"].float()[hl], bt["latent"][hl].float(), dim=-1).mean(), int(hl.sum()))

    def summary(self):
        r = {k: round(v[0] / max(v[1], 1), 4) for k, v in self.s.items() if not k.startswith("_")}
        tp = fp = fn = 0
        for p, t in self.s.get("_enter", []):
            tp += p and t
            fp += p and not t
            fn += (not p) and t
        if self.s.get("_enter"):
            r["entry_f1"] = round(2 * tp / max(2 * tp + fp + fn, 1), 4)
        dets_ = self.s.get("_dets", [])
        if dets_:
            kept = [d for d in dets_ if d[0] >= 0.3]
            r["det_precision"] = round(sum(d[2] for d in kept) / max(len(kept), 1), 4)
            aps = {}
            for c in range(NC):
                n = self.s.get("_gtn", {}).get(c, 0)
                if n:
                    aps[CLASSES[c]] = ap_from([(d[0], d[2]) for d in dets_ if d[1] == c], n)
                    kc = [d for d in kept if d[1] == c]
                    r[f"det_precision_{CLASSES[c]}"] = round(sum(d[2] for d in kc) / max(len(kc), 1), 4)
            for k, v in aps.items():
                r[f"det_ap_{k}"] = round(v, 4)
            if aps:
                r["det_map"] = round(float(np.mean(list(aps.values()))), 4)
        y = np.array(self.brake_y)
        if len(y):
            v = auc(np.array(self.brake_p)[y == 1], np.array(self.brake_p)[y == 0])
            if v == v:
                r["brake_auc"] = round(v, 4)
        return r


# ----------------------------------------------------------------------------- input / device side


def photometric(x):
    """x B x 3 x T x H x W in [0,1]: brightness / contrast / gamma, one draw per sample."""
    sh = [x.shape[0], 1, 1, 1, 1]
    d = lambda lo, hi: torch.empty(sh, device=x.device).uniform_(lo, hi)  # noqa: E731
    on = lambda: (torch.rand(sh, device=x.device) < 0.5).float()  # noqa: E731
    x = x * (1 + on() * (d(0.7, 1.3) - 1))
    m = x.mean((1, 2, 3, 4), keepdim=True)
    x = (x - m) * (1 + on() * (d(0.7, 1.3) - 1)) + m
    return x.clamp(1e-4, 1) ** (1 + on() * (d(0.7, 1.4) - 1))


def prep_video(v, train=False):
    """uint8 B x 16 x H x W x 3 -> normalised float B x 3 x 16 x H x W."""
    x = v.float().div(255).permute(0, 4, 1, 2, 3)
    if train:
        x = photometric(x)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def to_device(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def numpy_to_tensors(d):
    return {k: torch.as_tensor(v) for k, v in d.items()}
