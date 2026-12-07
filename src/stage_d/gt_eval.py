"""Final evaluation of a ground-truth world-model checkpoint (EMA) on ALL packed validation shards. No teacher models, labels only.

  python gt_eval.py --ckpt $G/v3/run/last.pt --run v3 --waymo-val $G/val_shards --bdd-val $G/bdd_val_shards --out $G/eval/v3_final.json
  python gt_eval.py --compare v2_final.json v3_final.json --names v2 v3 --md comparison.md

WAYMO val (10 Hz, every 5th window ending at t, windows with 3 s of future): brake AUC / average precision / Brier / calibration at 0.5, 1, 2 s
  (mean P on negatives and positives, 10-bin ECE, ECE after undoing the BCE pos_weight 3, segment-bootstrap AUC interval), brake probability by ego
  speed (including the speed < 2 m/s windows that carry no brake label and therefore no training signal), decel MAE, path ADE / FDE (m), speed MAE,
  horizon / roll error, object recall + precision at IoU 0.5 (class aware, greedy one-to-one), distance MAE by range, relative-velocity error,
  future position error +0.5/1/1.5 s, latent cosine (against this checkpoint's own encoder on the clip ending +1 s), depth AbsRel / delta<1.25
  (pooled over LiDAR pixels, only shards that carry depth).
BDD val (static keyframes = one image repeated 16x, and 5 fps MOT video windows): seg mIoU (+ per class), drivable IoU, lane F1 / IoU,
  traffic-light colour accuracy, object recall / precision, brake AUC and calibration (static and video separately).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import gt_data as G  # noqa: E402
import world as W  # noqa: E402

SEG_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation", "terrain", "sky", "person",
             "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "cone_barrier"]
DRV_NAMES = ["background", "direct", "alternative"]
LIGHT_NAMES = ["off/none", "red", "green", "yellow"]
BRAKE_NAMES = ["0.5s", "1s", "2s"]
SPEED_BINS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 99)]
DET_THR = 0.3
PRIOR_W = 3.0                                    # BCE pos_weight used in world.head_losses


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- model / inference


def load_ema(ckpt, code_dir, dev):
    """EMA weights of a world_train checkpoint: last.pt (fp32 EMA shadow) or ema_epNN.pt (fp16). -> model, meta"""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    st = ck.get("ema") or ck["model"]
    model = W.World(W.build_encoder(None, code_dir))
    # older checkpoints (v2/v3) predate heads added later (e.g. the Gaussian-splat head): load what exists, pad the Kendall
    # log-variances, and leave new heads at their init (they are not scored for those checkpoints)
    own = model.state_dict()
    has_focal = any(k.startswith("focal.") for k in st)
    if W.V7 and "heat.weight" in st and st["heat.weight"].shape != own["heat.weight"].shape:      # v5 / v6 checkpoint in the v7 model: same remap as the v7 warm start
        import world_train as WT
        st = WT.load_v6_remap(st, own)
        say("load_ema: pre-v7 checkpoint remapped")
    st = {k: v.float() if v.dtype.is_floating_point else v for k, v in st.items() if k in own}
    if "log_var" in st and st["log_var"].shape != own["log_var"].shape:
        lv = own["log_var"].clone(); lv[:len(st["log_var"])] = st["log_var"]; st["log_var"] = lv
    bad = [k for k, v in st.items() if v.shape != own[k].shape]
    for k in bad:
        st.pop(k)
    missing = [k for k in own if k not in st]
    model.load_state_dict(st, strict=False)
    if missing or bad:
        say(f"load_ema: {len(missing)} params not in checkpoint (new heads kept at init), {len(bad)} shape-mismatched dropped:",
            sorted({m.split('.')[0] for m in missing + bad}))
    if "v75" in ck:                                                    # v7.5 bundle: trunk + private design-C heads (v75_heads.attach swaps model.forward)
        import v75_heads
        model = v75_heads.attach(model.to(dev), ck["v75"], dev)
    return model.to(dev).eval(), dict(has_focal_head=has_focal, checkpoint=str(Path(ckpt).name), epoch=ck.get("epoch"), step=ck.get("step"), labels=ck.get("labels"))


@torch.no_grad()
def infer(model, clips, dev, fclips=None):
    """list of [16,H,W,3] uint8 -> (out dict of CPU float tensors, latent targets [B,384] or None)"""
    x = W.prep_video(torch.from_numpy(np.stack(clips)).to(dev), train=False)
    amp = os.environ.get("EVAL_AMP", "bf16")              # bf16 (default) | fp16 | fp32 (T4 has no bf16)
    with torch.autocast(dev, dtype=torch.float16 if amp == "fp16" else torch.bfloat16, enabled=dev == "cuda" and amp != "fp32"):
        out = model(x)
        ft = None
        if fclips is not None:
            xf = W.prep_video(torch.from_numpy(np.stack(fclips)).to(dev), train=False)
            ft = W.tokens(model.net, xf).float().mean((1, 2, 3)).cpu().numpy()
    out = {k: v.float().cpu() for k, v in out.items()}
    for k in ("seg", "drv", "lane", "lane_type"):                          # v7 stride-4 outputs (112x192) -> the 56x96 label grid
        if k in out and out[k].shape[-1] == 192:
            out[k] = out[k][..., ::2, ::2]
    return out, ft


def read_frames(sg):
    with open(sg.jpg, "rb") as f:
        blob = f.read()
    return np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(blob[int(sg.jpg_off[i]):int(sg.jpg_off[i + 1])], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                     for i in range(sg.n)])


# ----------------------------------------------------------------------------- statistics helpers


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def match(dets, gboxes, gcls, thr=0.5):
    """greedy one-to-one (score order, same class). -> {det index: gt index}"""
    used, res = set(), {}
    for i in sorted(range(len(dets)), key=lambda i: -dets[i]["score"]):
        best, bj = thr, None
        for j in range(len(gcls)):
            if j in used or gcls[j] != dets[i]["cls"]:
                continue
            v = box_iou(dets[i]["box"], gboxes[j])
            if v >= best:
                best, bj = v, j
        if bj is not None:
            used.add(bj)
            res[i] = bj
    return res


def average_precision(p, y):
    o = np.argsort(-p, kind="stable")
    yy = y[o]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(yy.sum(), 1))


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    tot, rows = 0.0, []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append(dict(bin=f"{b / bins:.1f}-{(b + 1) / bins:.1f}", n=int(m.sum()), mean_p=round(float(p[m].mean()), 4), freq=round(float(y[m].mean()), 4)))
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot), rows


def brake_stats(p, y, seg, boot=200):
    p, y, seg = np.asarray(p, np.float64), np.asarray(y, np.float64), np.asarray(seg)
    n, npos = len(y), int(y.sum())
    r = dict(n=n, n_pos=npos, n_segments_with_pos=int(len(set(seg[y == 1].tolist()))), pos_rate=round(float(y.mean()), 4) if n else None)
    if not n:
        return r
    r["mean_p"] = round(float(p.mean()), 4)
    r["mean_p_neg"] = round(float(p[y == 0].mean()), 4) if (y == 0).any() else None
    r["mean_p_pos"] = round(float(p[y == 1].mean()), 4) if npos else None
    r["brier"] = round(float(((p - y) ** 2).mean()), 5)
    r["brier_base_rate"] = round(float(((y.mean() - y) ** 2).mean()), 5)
    e, rows = ece(p, y)
    r["ece10"] = round(e, 4)
    pc = p / (p + PRIOR_W * (1 - p) + 1e-12)                          # undo the BCE pos_weight (odds x3)
    r["ece10_pos_weight_corrected"] = round(ece(pc, y)[0], 4)
    r["brier_pos_weight_corrected"] = round(float(((pc - y) ** 2).mean()), 5)
    r["calibration_bins"] = rows
    if npos and npos < n:
        r["auc"] = round(W.auc(p[y == 1], p[y == 0]), 4)
        r["ap"] = round(average_precision(p, y), 4)
        r["ap_base_rate"] = round(float(y.mean()), 4)
        segs = np.unique(seg)
        if r["n_segments_with_pos"] >= 3 and boot:
            ix = {s: np.where(seg == s)[0] for s in segs}
            rng, vals = np.random.default_rng(0), []
            for _ in range(boot):
                pick = np.concatenate([ix[s] for s in rng.choice(segs, len(segs))])
                yy, pp = y[pick], p[pick]
                if 0 < yy.sum() < len(yy):
                    vals.append(W.auc(pp[yy == 1], pp[yy == 0]))
            if vals:
                r["auc_ci95_segment_bootstrap"] = [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]
    return r


def mean(v, nd=4):
    return round(float(np.mean(v)), nd) if len(v) else None


# ----------------------------------------------------------------------------- v7.1 metrics


def se3(m):
    """motion [tx ty tz roll pitch yaw] over 1 s (gt_data.euler convention) -> 4x4"""
    x, y, z, r, p, w = m
    cr, sr, cp, sp, cw, sw = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(w), np.sin(w)
    T = np.eye(4)
    T[:3, :3] = np.array([[cw, -sw, 0], [sw, cw, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    T[:3, 3] = (x, y, z)
    return T


def dead_reckon(ms, n=120):
    """repeat the drive's 1 s steps to n s and compose -> (height m, tilt deg)"""
    T = np.eye(4)
    for i in range(n):
        T = T @ se3(ms[i % len(ms)])
    return float(T[2, 3]), float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))


def v71_report(a):
    r = {}
    dm = {}
    for c, v in a.dims.items():
        if v:
            p, g = np.array([x[0] for x in v]), np.array([x[1] for x in v])
            dm[W.CLASSES[c]] = dict(n=len(v), median_pred_m=np.median(p, 0).round(2).tolist(), median_gt_m=np.median(g, 0).round(2).tolist(),
                                    median_ratio=np.round(np.median(p, 0) / np.median(g, 0), 3).tolist(), mae_m=np.abs(p - g).mean(0).round(3).tolist(),
                                    ratio_iqr=np.percentile(p / np.maximum(g, 0.05), [25, 75], axis=0).round(3).tolist())
    al = np.array(a.dims_all) if a.dims_all else np.zeros((0, 3))
    r["dims_by_class"] = dm
    r["dims_range_all_dets35"] = dict(n=len(al), min_m=round(float(al.min()), 3) if len(al) else None, max_m=round(float(al.max()), 3) if len(al) else None,
                                      frac_outside_0p3_15=round(float(((al < 0.3) | (al > 15)).any(1).mean()), 4) if len(al) else None)
    if a.pos_err:
        pe = np.array(a.pos_err)
        md = lambda m: dict(n=int(m.sum()), mean_m=round(float(pe[m, 2].mean()), 3), median_m=round(float(np.median(pe[m, 2])), 3)) if m.any() else None  # noqa: E731
        r["position_error_matched"] = dict(all=md(pe[:, 0] >= 0), by_class={W.CLASSES[c]: md(pe[:, 0] == c) for c in range(3)},
                                           by_range={f"{lo}-{hi}": md((pe[:, 1] >= lo) & (pe[:, 1] < hi)) for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 1000))})
    cm = a.sub_cm
    if cm.sum():
        r["subtype"] = dict(n=int(cm.sum()), accuracy=round(float(np.trace(cm) / cm.sum()), 4), majority_baseline=round(float(cm.sum(1).max() / cm.sum()), 4),
                            confusion_gt_rows=cm.tolist(), classes=W.SUBS)
    if a.mot:
        lab = [m for m in a.mot if m[4] is not None]
        mo = {}
        if lab:
            p, g = np.array([m[3] for m in lab]), np.array([m[4] for m in lab])
            e = p - g
            mo.update(n=len(lab), trans_err_ms=round(float(np.linalg.norm(e[:, :3], axis=1).mean()), 3), yaw_rate_err_degs=round(float(np.degrees(np.abs(e[:, 5])).mean()), 3),
                      dz_bias_m=round(float(e[:, 2].mean()), 4), pitch_bias_deg=round(float(np.degrees(e[:, 4].mean())), 4))
        drives = {}
        for m in a.mot:
            drives.setdefault(m[0], []).append(m)
        H, T, Hg, Tg = [], [], [], []
        for v in drives.values():
            by = {m[1]: m for m in v}
            t, fps, ch = min(by), v[0][2], []
            while t in by:                                      # contiguous 1 s steps
                ch.append(by[t]); t += fps
            if len(ch) < 8:
                continue
            h, ti = dead_reckon([m[3] for m in ch])
            gt_ = all(m[4] is not None for m in ch)
            hg, tg = dead_reckon([m[4] for m in ch]) if gt_ else (0.0, 0.0)         # no pose (BDD): flat-road reference
            H.append(abs(h - hg)); T.append(abs(ti - tg))
        if H:
            mo["dead_reckon_120s"] = dict(n_drives=len(H), height_drift_m_median=round(float(np.median(H)), 2), tilt_deg_median=round(float(np.median(T)), 2),
                                          height_drift_m_mean=round(float(np.mean(H)), 2), reference="Waymo pose" if lab else "flat road (no GT)",
                                          method="each drive's 1 s predictions repeated to 120 s")
        r["ego_motion"] = mo
    return r


# ----------------------------------------------------------------------------- accumulator


class Acc:
    def __init__(self, name):
        self.name = name
        self.P, self.Y, self.S, self.V = [], [], [], []          # brake probabilities (3), labels (3), segment id, ego speed
        self.decel, self.dec_all = [], []
        self.path_err, self.speed_err, self.hz_err, self.roll_err, self.lat_cos = [], [], [], [], []
        self.gt_n, self.gt_hit, self.det_n, self.det_hit = np.zeros(W.NC), np.zeros(W.NC), np.zeros(W.NC), np.zeros(W.NC)
        self.dist, self.dist_rel, self.vel_err, self.fut = {"0-10": [], "10-20": [], "20-40": [], "40+": []}, [], [], [[], [], []]
        self.dist_rel_by = {k: [] for k in self.dist}
        self.d_abs, self.d_d125, self.d_n, self.d_win, self.d_by = 0.0, 0, 0, 0, {k: [0.0, 0, 0] for k in ("0-10", "10-20", "20-40", "40+")}
        self.win_absrel = []
        self.seg_cm = np.zeros((W.N_SEG, W.N_SEG), np.int64)
        self.drvb_cm = np.zeros((2, 2), np.int64)
        self.ext = dict(sub=[0, 0], scene=[0, 0], acc=[], kp=[])
        self.drv_cm = np.zeros((3, 3), np.int64)
        self.lane_th = {t: np.zeros(3, np.int64) for t in (0.3, 0.5, 0.7, 0.9)}       # tp fp fn (exact pixels)
        self.lane_tol = {t: np.zeros(4, np.int64) for t in (0.3, 0.5, 0.7, 0.9)}      # tp_pred, n_pred, tp_gt, n_gt (+-1 cell tolerance)
        self.light_cm = np.zeros((4, 4), np.int64)
        self.n_win, self.n_seg_ok, self.n_lane, self.n_drv, self.n_seg = 0, 0, 0, 0, 0
        self.n_dets40 = 0
        # v7.1 metrics: object size, camera slot position, sub-type, ego motion
        self.dims = {c: [] for c in range(W.NC)}                 # (pred 3, gt 3) of matched detections
        self.dims_all, self.pos_err, self.sub_cm = [], [], np.zeros((4, 4), np.int64)
        self.mot = []                                            # (segment id, t, fps, pred 6, gt 6 or None, static source has pose)
        self.gr, self.dr, self.n_img_det, self.n_tiny, self.n_over, self.gt_per_img = [], [], 0, 0, 0, []   # v6 detection records

    def add(self, out, b, g, sid, dets, lat_cos=None):
        self.n_win += 1
        if "motion" in out and "_t" in g:
            full = bool(g["motion_ok"]) and ("motion_w" not in g or float(np.min(g["motion_w"])) > 0)
            self.mot.append((sid, g["_t"], g["_fps"], out["motion"][b].numpy().astype(np.float64), np.asarray(g["motion"], np.float64) if full else None))
        pb = torch.sigmoid(out["brake"][b]).numpy()
        self.P.append(pb)
        self.Y.append(g["brake"].copy())
        self.S.append(sid)
        self.V.append(float(g["speed"]) if np.isfinite(g["speed"]) else np.nan)
        if np.isfinite(g["decel"]) and g["brake"][1] >= 0:
            self.decel.append(abs(float(out["decel"][b]) - float(g["decel"])))
        if np.isfinite(g["speed"]):
            self.speed_err.append(abs(float(out["speed"][b]) - float(g["speed"])))
        if np.isfinite(g["horizon"]):
            self.hz_err.append(abs(float(out["horizon"][b]) - float(g["horizon"])) * W.H_IN)
            self.roll_err.append(abs(float(out["roll"][b]) - float(g["roll"])) * 180 / np.pi)
        if g["path3_ok"]:
            self.path_err.append(np.linalg.norm(out["path3"][b].numpy() - g["path3"], axis=-1))
        if lat_cos is not None:
            self.lat_cos.append(lat_cos)
        # depth (pooled log-depth error over LiDAR pixels)
        dg = g["depth"]
        okd = np.isfinite(dg) & (dg > 0.5)
        if okd.any():
            pd_ = np.exp(out["depth"][b].numpy().astype(np.float64))[okd]
            gd = dg[okd].astype(np.float64)
            rel = np.abs(pd_ - gd) / gd
            self.d_abs += rel.sum()
            self.d_n += len(gd)
            self.d_d125 += int((np.maximum(pd_ / gd, gd / pd_) < 1.25).sum())
            self.d_win += 1
            self.win_absrel.append(float(rel.mean()))
            for k, (lo, hi) in zip(self.d_by, ((0, 10), (10, 20), (20, 40), (40, 1e9))):
                m = (gd >= lo) & (gd < hi)
                self.d_by[k][0] += rel[m].sum()
                self.d_by[k][1] += int(m.sum())
                self.d_by[k][2] += int((np.maximum(pd_[m] / gd[m], gd[m] / pd_[m]) < 1.25).sum())
        # seg / drivable / lane / light (BDD static)
        if g["seg_ok"]:
            gs, ps = g["seg"].astype(np.int64), out["seg"][b].argmax(0).numpy()
            m = gs != 255
            self.seg_cm += np.bincount(gs[m] * W.N_SEG + ps[m], minlength=W.N_SEG ** 2).reshape(W.N_SEG, W.N_SEG)
            self.n_seg += 1
        if g["drv_ok"]:
            gs, ps = g["drv"].astype(np.int64), out["drv"][b].argmax(0).numpy()
            m = gs != 255
            self.drv_cm += np.bincount(gs[m] * 3 + ps[m], minlength=9).reshape(3, 3)
            self.n_drv += 1
        if g.get("drvb_ok", False):                                              # v7 Waymo: binary drivable (road + markings) IoU from camera segmentation
            o_ = out["drv"][b]
            pr_ = (torch.logsumexp(o_[1:], 0) > o_[0]).numpy()
            gt_ = g["drv_bin"]
            m_ = gt_ != 255
            self.drvb_cm += np.array([[int((pr_ & (gt_ == 1) & m_).sum()), int((pr_ & (gt_ == 0) & m_).sum())], [int((~pr_ & (gt_ == 1) & m_).sum()), 0]])
        if g["lane_ok"]:
            gl = g["lane"].astype(bool)
            pr = torch.sigmoid(out["lane"][b]).numpy()
            gd_ = cv2.dilate(gl.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            for t in self.lane_th:
                pp = pr > t
                pd2 = cv2.dilate(pp.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                self.lane_th[t] += [int((pp & gl).sum()), int((pp & ~gl).sum()), int((~pp & gl).sum())]
                self.lane_tol[t] += [int((pp & gd_).sum()), int(pp.sum()), int((gl & pd2).sum()), int(gl.sum())]
            self.n_lane += 1
        v = g["obj_valid"]
        for m in np.where(v & (g["obj_attr"] >= 0) & (g["obj_cls"] == W.LIGHT_C))[0]:
            bx = g["obj_box"][m]
            cx = min(max(int(((bx[0] + bx[2]) / 2) * W.GRID_W), 0), W.GRID_W - 1)
            cy = min(max(int(((bx[1] + bx[3]) / 2) * W.GRID_H), 0), W.GRID_H - 1)
            self.light_cm[int(min(max(g["obj_attr"][m], 0), 3)), int(out["light"][b, :, cy, cx].argmax())] += 1
        # objects
        if not g["det_ok"]:
            return
        gi = np.where(v)[0]
        gb, gc = g["obj_box"][gi], g["obj_cls"][gi]
        # v6: all decoded detections (thr 0.05) go to the records; the older statistics below use the detections >= DET_THR only
        ib = g["ign_box"][g["ign_valid"]] if "ign_box" in g else None
        gs_, ga_, dr_ = W.match_dets(dets, gb, gc, ib, g.get("cls_ok"))
        self.n_img_det += 1
        self.n_tiny += int(g.get("n_tiny", 0))
        self.n_over += int(g.get("n_over", 0))
        self.gt_per_img.append(len(gi))
        self.n_dets40 += int(sum(d['score'] >= DET_THR for d in dets) >= 40)
        for k, m in enumerate(gi):
            hpx = float(gb[k, 3] - gb[k, 1]) * W.H_IN
            dist = float(g["obj_dist"][m]) if np.isfinite(g["obj_dist"][m]) else -1.0
            self.gr.append((int(gc[k]), hpx, dist, float(gs_[k]), float(ga_[k]), bool(m < 32 and (gb[k, 3] - gb[k, 1]) >= 0.03), bool(gb[k, 0] <= 0.005 or gb[k, 1] <= 0.005 or gb[k, 2] >= 0.995 or gb[k, 3] >= 0.995)))
        self.dr += [d for d in dr_ if not d[3]]
        self.dims_all += [d["dims"] for d in dets if d["score"] >= 0.35 and d["cls"] < 3 and "dims" in d]
        dets = [d for d in dets if d["score"] >= DET_THR]
        mt = match(dets, gb, gc)
        for c in gc:
            self.gt_n[c] += 1
        for j in mt.values():
            self.gt_hit[gc[j]] += 1
        for i, d in enumerate(dets):
            self.det_n[d["cls"]] += 1
            self.det_hit[d["cls"]] += i in mt
        for i, j in mt.items():
            d, m = dets[i], gi[j]
            if "dims" in d and np.isfinite(g["obj_dims"][m]).all():
                self.dims[int(g["obj_cls"][m])].append((d["dims"], g["obj_dims"][m].copy()))
            if "obj_sub" in g and g["obj_sub"][m] >= 0 and "sub" in d:
                self.sub_cm[int(g["obj_sub"][m]), int(d["sub"])] += 1
            if np.isfinite(g["obj_dist"][m]) and np.isfinite(g["obj_lat"][m]):
                self.pos_err.append((int(g["obj_cls"][m]), float(g["obj_dist"][m]), float(np.hypot(d["dist"] - g["obj_dist"][m], d["lat"] - g["obj_lat"][m]))))
            if d["cls"] >= W.CORE_NC or not np.isfinite(g["obj_dist"][m]):
                continue
            gdist = float(g["obj_dist"][m])
            key = "0-10" if gdist < 10 else "10-20" if gdist < 20 else "20-40" if gdist < 40 else "40+"
            self.dist[key].append(abs(d["dist"] - gdist))
            self.dist_rel_by[key].append(abs(d["dist"] - gdist) / gdist)
            self.dist_rel.append(abs(d["dist"] - gdist) / gdist)
            if np.isfinite(g["obj_vel"][m, :2]).all():
                self.vel_err.append(float(np.linalg.norm(d["vel"][:2] - g["obj_vel"][m, :2])))
            for k in range(3):
                if np.isfinite(g["obj_fut3d"][m, k]).all():
                    self.fut[k].append(float(np.linalg.norm(d["fut3d"][k] - g["obj_fut3d"][m, k])))

    # ------------------------------------------------------------------ v6 detection report
    def det_report(self):
        """recall / precision / AP by class, box size, distance; threshold sweep; counts of tiny / overflow boxes. All numbers at IoU 0.5, class aware, one-to-one."""
        gr, dr = self.gr, self.dr
        gc, hp, gd, gs, ga, leg, trn = (np.array([x[i] for x in gr]) for i in range(7))
        rec = lambda m, t=DET_THR: round(float((gs[m] >= t).sum() / max(m.sum(), 1)), 4) if m.any() else None  # noqa: E731
        dsc, dcl, dtp = (np.array([x[i] for x in dr]) for i in range(3)) if dr else (np.zeros(0), np.zeros(0, int), np.zeros(0, bool))
        prec = lambda m, t=DET_THR: round(float(dtp[m & (dsc >= t)].sum() / max((m & (dsc >= t)).sum(), 1)), 4) if (m & (dsc >= t)).any() else None  # noqa: E731
        allg, alld = np.ones(len(gs), bool), np.ones(len(dsc), bool)
        core = gc < W.CORE_NC
        out = dict(threshold=DET_THR, n_images=self.n_img_det, n_gt=int(len(gs)), n_det=int((dsc >= DET_THR).sum()), recall=rec(allg), precision=prec(alld),
                   recall_core5=rec(core), recall_class_agnostic=round(float((ga >= DET_THR).mean()), 4),
                   recall_legacy_subset=rec(leg), n_legacy_subset=int(leg.sum()),
                   n_ignored_tiny_boxes=self.n_tiny, n_overflow_boxes=self.n_over, mean_gt_per_image=round(float(np.mean(self.gt_per_img)), 2),
                   images_with_more_than_40_gt=int((np.array(self.gt_per_img) > 40).sum()),
                   gt_share_in_images_with_more_than_40_gt=round(float(sum(x for x in self.gt_per_img if x > 40) / max(sum(self.gt_per_img), 1)), 4),
                   images_with_40plus_dets_at_thr=self.n_dets40)
        out["by_class"] = {W.CLASSES[c]: dict(n_gt=int((gc == c).sum()), recall=rec(gc == c), precision=prec(dcl == c),
                                             ap=round(W.ap_from([(a, b) for a, b in zip(dsc[dcl == c], dtp[dcl == c])], int((gc == c).sum())), 4) if (gc == c).any() else None)
                           for c in range(W.NC)}
        aps = [v["ap"] for v in out["by_class"].values() if v["ap"] is not None]
        out["map"] = round(float(np.mean(aps)), 4) if aps else None
        out["recall_by_size"] = {nm: dict(n_gt=int(((hp >= lo) & (hp < hi)).sum()), recall=rec((hp >= lo) & (hp < hi))) for lo, hi, nm in W.SIZE_BINS}
        out["recall_by_size_class"] = {nm: {W.CLASSES[c]: dict(n_gt=int(m.sum()), recall=rec(m)) for c in range(W.NC) if (m := (hp >= lo) & (hp < hi) & (gc == c)).any()}
                                       for lo, hi, nm in W.SIZE_BINS}
        if (gd > 0).any():
            out["recall_by_distance_m"] = {nm: dict(n_gt=int(((gd >= lo) & (gd < hi)).sum()), recall=rec((gd >= lo) & (gd < hi))) for lo, hi, nm in
                                           ((0, 10, "0-10"), (10, 20, "10-20"), (20, 40, "20-40"), (40, 1e9, "40+"))}
        big, nearm, vehm = hp >= 0.4 * W.H_IN, (gd > 0) & (gd < 10), gc == 0                      # Q1 demo (stopped garbage truck filling the frame): near / huge / truncated recall
        out["recall_near_large_truncated"] = {nm: dict(n_gt=int(m.sum()), recall=rec(m)) for nm, m in (
            ("within_10m", nearm), ("box_height_gt_40pct_frame", big), ("truncated_touching_border", trn), ("vehicle_within_10m", nearm & vehm), ("vehicle_box_height_gt_40pct", big & vehm),
            ("vehicle_truncated", trn & vehm))}
        out["threshold_sweep"] = {f"{t:.2f}": dict(recall=rec(allg, t), precision=prec(alld, t),
                                                  f1=round(2 * (rec(allg, t) or 0) * (prec(alld, t) or 0) / max((rec(allg, t) or 0) + (prec(alld, t) or 0), 1e-9), 4))
                                  for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6)}
        return out

    # ------------------------------------------------------------------ report
    def report(self):
        r = dict(n_windows=self.n_win)
        if not self.P:
            return r
        P, Y, S, V = np.array(self.P), np.array(self.Y), np.array(self.S), np.array(self.V)
        r["brake"] = {}
        for k, nm in enumerate(BRAKE_NAMES):
            m = Y[:, k] >= 0
            r["brake"][nm] = brake_stats(P[m, k], Y[m, k], S[m])
        lab, unl = Y[:, 1] >= 0, Y[:, 1] < 0
        r["brake_1s_by_ego_speed"] = {}
        for lo, hi in SPEED_BINS:
            sm = (V >= lo) & (V < hi)
            ent = dict(n=int(sm.sum()), mean_p1s_all=round(float(P[sm, 1].mean()), 4) if sm.any() else None)
            if (sm & lab).any():
                ent.update(n_labelled=int((sm & lab).sum()), pos_rate=round(float(Y[sm & lab, 1].mean()), 4), mean_p1s_labelled=round(float(P[sm & lab, 1].mean()), 4))
            if (sm & unl).any():
                ent.update(n_unlabelled=int((sm & unl).sum()), mean_p1s_unlabelled=round(float(P[sm & unl, 1].mean()), 4))
            r["brake_1s_by_ego_speed"][f"{lo}-{hi} m/s"] = ent
        r["unlabelled_brake_windows"] = dict(n=int(unl.sum()), mean_p1s=round(float(P[unl, 1].mean()), 4) if unl.any() else None,
                                              frac_p1s_gt_0p4=round(float((P[unl, 1] > 0.4).mean()), 4) if unl.any() else None)
        r["decel_mae_ms2"] = mean(self.decel)
        r.update(v71_report(self))
        if self.path_err:
            pe = np.array(self.path_err)
            r["path"] = dict(ade_m=round(float(pe.mean()), 3), fde_m_at_3s=round(float(pe[:, -1].mean()), 3),
                             err_m_by_horizon={f"+{T}s": round(float(pe[:, i].mean()), 3) for i, T in enumerate(W.PATH_T)})
        r["speed_mae_ms"], r["horizon_err_px"], r["roll_err_deg"] = mean(self.speed_err), mean(self.hz_err, 3), mean(self.roll_err, 3)
        gn, gh, dn, dh = self.gt_n, self.gt_hit, self.det_n, self.det_hit
        if gn.sum():
            core = slice(0, W.CORE_NC)
            r["objects"] = dict(recall_iou50=round(float(gh.sum() / max(gn.sum(), 1)), 4), precision_iou50=round(float(dh.sum() / max(dn.sum(), 1)), 4),
                                recall_core=round(float(gh[core].sum() / max(gn[core].sum(), 1)), 4), precision_core=round(float(dh[core].sum() / max(dn[core].sum(), 1)), 4),
                                n_gt=int(gn.sum()), n_det=int(dn.sum()),
                                by_class={W.CLASSES[c]: dict(n_gt=int(gn[c]), recall=round(float(gh[c] / gn[c]), 4) if gn[c] else None, n_det=int(dn[c]),
                                                              precision=round(float(dh[c] / dn[c]), 4) if dn[c] else None) for c in range(W.NC)})
        if self.gr:
            r["detection_v6"] = self.det_report()
        if self.dist_rel:
            r["distance"] = dict(mae_m_by_range={k: mean(v, 3) for k, v in self.dist.items()}, n_by_range={k: len(v) for k, v in self.dist.items()},
                                 absrel_by_range={k: mean(v) for k, v in self.dist_rel_by.items()}, absrel=mean(self.dist_rel))
            r["rel_velocity_err_ms"] = mean(self.vel_err, 3)
            r["future_pos_err_m"] = {f"+{T}s": mean(self.fut[k], 3) for k, T in enumerate(W.FUT_T)}
        if self.lat_cos:
            r["latent_cosine"] = mean(self.lat_cos)
        if self.d_n:
            r["depth"] = dict(absrel=round(self.d_abs / self.d_n, 4), delta125=round(self.d_d125 / self.d_n, 4), n_pixels=self.d_n, n_windows=self.d_win,
                              absrel_window_mean=mean(self.win_absrel),
                              by_range={k: dict(absrel=round(v[0] / v[1], 4), delta125=round(v[2] / v[1], 4), n=v[1]) for k, v in self.d_by.items() if v[1]})
        if self.n_seg:
            cm = self.seg_cm
            iou = np.where(cm.sum(1) + cm.sum(0) > 0, np.diag(cm) / np.maximum(cm.sum(1) + cm.sum(0) - np.diag(cm), 1), np.nan)
            present = cm.sum(1) > 0
            r["seg"] = dict(n_images=self.n_seg, miou=round(float(np.nanmean(iou[present])), 4), pixel_acc=round(float(np.diag(cm).sum() / cm.sum()), 4),
                            iou_by_class={SEG_NAMES[c]: (round(float(iou[c]), 4) if present[c] else None) for c in range(W.N_SEG)},
                            gt_pixels_by_class={SEG_NAMES[c]: int(cm[c].sum()) for c in range(W.N_SEG)})
        if self.n_drv:
            cm = self.drv_cm
            iou = np.diag(cm) / np.maximum(cm.sum(1) + cm.sum(0) - np.diag(cm), 1)
            tp = cm[1:, 1:].sum()
            fp = cm[0, 1:].sum()
            fn = cm[1:, 0].sum()
            r["drivable"] = dict(n_images=self.n_drv, miou_3class=round(float(iou.mean()), 4), iou_by_class={DRV_NAMES[c]: round(float(iou[c]), 4) for c in range(3)},
                                 iou_any_drivable_vs_background=round(float(tp / max(tp + fp + fn, 1)), 4))
        if self.drvb_cm.sum():
            tp, fp, fn = self.drvb_cm[0, 0], self.drvb_cm[0, 1], self.drvb_cm[1, 0]
            r["drivable_binary_waymo"] = dict(iou=round(float(tp / max(tp + fp + fn, 1)), 4), precision=round(float(tp / max(tp + fp, 1)), 4), recall=round(float(tp / max(tp + fn, 1)), 4))
        if self.n_lane:
            lr = {}
            for t, (tp, fp, fn) in self.lane_th.items():
                a, b = self.lane_tol[t][0] / max(self.lane_tol[t][1], 1), self.lane_tol[t][2] / max(self.lane_tol[t][3], 1)
                lr[f"thr{t}"] = dict(iou=round(float(tp / max(tp + fp + fn, 1)), 4), f1=round(float(2 * tp / max(2 * tp + fp + fn, 1)), 4),
                                     precision=round(float(tp / max(tp + fp, 1)), 4), recall=round(float(tp / max(tp + fn, 1)), 4),
                                     f1_tol1cell=round(float(2 * a * b / max(a + b, 1e-9)), 4))
            r["lane"] = dict(n_images=self.n_lane, by_threshold=lr)
        if self.light_cm.sum():
            cm = self.light_cm
            r["traffic_light"] = dict(n=int(cm.sum()), accuracy=round(float(np.diag(cm).sum() / cm.sum()), 4),
                                      recall_by_colour={LIGHT_NAMES[c]: (round(float(cm[c, c] / cm[c].sum()), 4) if cm[c].sum() else None) for c in range(4)},
                                      n_by_colour={LIGHT_NAMES[c]: int(cm[c].sum()) for c in range(4)}, confusion_rows_gt_cols_pred=cm.tolist(),
                                      majority_baseline=round(float(cm.sum(1).max() / cm.sum()), 4))
        return r


# ----------------------------------------------------------------------------- driver


def run_dataset(model, ds, dev, accs_for, windows_for, bs=16, latent=False, limit=None, tag="", max_win=None):
    t0 = time.time()
    done = 0
    for si, sg in enumerate(ds.segs[:limit]):
        ts = windows_for(sg)[:max_win]
        if not ts:
            continue
        acc = accs_for(sg)
        frames = None if sg.static else read_frames(sg)
        for i in range(0, len(ts), bs):
            tt = ts[i:i + bs]
            clips = [ds.read_clip(sg, t) if sg.static else frames[t - W.FRAMES + 1:t + 1] for t in tt]
            fcl = [frames[min(t + sg.fps, sg.n - 1) - W.FRAMES + 1:min(t + sg.fps, sg.n - 1) + 1] for t in tt] if (latent and not sg.static) else None
            out, ft = infer(model, clips, dev, fcl)
            for b, t in enumerate(tt):
                g = ds.build(sg, t, video=clips[b])
                g["_t"], g["_fps"] = int(t), int(sg.fps)
                dets = W.decode_objects(out, b, thr=0.05, topk=100)
                lc = None
                if ft is not None:
                    pl = out["latent"][b].numpy()
                    lc = float(np.dot(pl, ft[b]) / (np.linalg.norm(pl) * np.linalg.norm(ft[b]) + 1e-9))
                acc.add(out, b, g, si, dets, lc)
        done += len(ts)
        if (si + 1) % 10 == 0 or si + 1 == len(ds.segs[:limit]):
            say(f"[{tag}] shard {si + 1}/{len(ds.segs[:limit])} windows {done} ({done / (time.time() - t0):.1f}/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--run", default="run")
    ap.add_argument("--waymo-val")
    ap.add_argument("--bdd-val")
    ap.add_argument("--out")
    ap.add_argument("--code-dir", default="work")
    ap.add_argument("--brake-decel", type=float, default=1.5)
    ap.add_argument("--waymo-stride", type=int, default=5)
    ap.add_argument("--bdd-video-step", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="max shards per dataset (smoke test)")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-win", type=int, default=None, help="max windows per shard (smoke test)")
    ap.add_argument("--compare", nargs="*")
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--md")
    a = ap.parse_args()
    if a.compare:
        Path(a.md).write_text(compare_md([json.loads(Path(p).read_text()) for p in a.compare], a.names or [Path(p).stem for p in a.compare]))
        say("wrote", a.md)
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_ema(a.ckpt, a.code_dir, dev)
    rep = dict(run=a.run, **meta, brake_decel_threshold=a.brake_decel, brake_pos_weight_assumed=PRIOR_W, detection_threshold=0.3)
    say("loaded", rep)
    if a.waymo_val:
        ds = G.GTDataset(a.waymo_val, train=False, thr=a.brake_decel)
        acc = Acc("waymo")
        run_dataset(model, ds, dev, lambda sg: acc, lambda sg: list(range(W.FRAMES - 1, sg.n - 3 * sg.fps - 1, a.waymo_stride)), a.bs, latent=True, limit=a.limit, tag="waymo", max_win=a.max_win)
        rep["waymo"] = dict(n_segments=len(ds.segs[:a.limit]), **acc.report())
    if a.bdd_val:
        ds = G.GTDataset(a.bdd_val, train=False, thr=a.brake_decel)
        st, vi = Acc("bdd_static"), Acc("bdd_video")
        if a.limit:                                                       # keep both kinds in a smoke test
            ds.segs = [s for s in ds.segs if s.static][:a.limit] + [s for s in ds.segs if not s.static][:a.limit]
        run_dataset(model, ds, dev, lambda sg: st if sg.static else vi,
                    lambda sg: list(range(sg.n)) if sg.static else list(range(W.FRAMES - 1, sg.n - 3 * sg.fps - 1, a.bdd_video_step)), a.bs, tag="bdd", max_win=a.max_win)
        rep["bdd"] = dict(n_static_shards=sum(s.static for s in ds.segs), n_video_shards=sum(not s.static for s in ds.segs), static=st.report(), video=vi.report())
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
        say("wrote", a.out)


# ----------------------------------------------------------------------------- comparison table


def get(d, path):
    for k in path.split("/"):
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


ROWS = [
    ("WAYMO val (brake, calibration)", None),
    ("windows / brake positives at 1 s", "waymo/brake/1s/n;waymo/brake/1s/n_pos"),
    ("brake AUC 0.5 s", "waymo/brake/0.5s/auc"), ("brake AUC 1 s", "waymo/brake/1s/auc"), ("brake AUC 1 s, 95% CI (segment bootstrap)", "waymo/brake/1s/auc_ci95_segment_bootstrap"),
    ("brake AUC 2 s", "waymo/brake/2s/auc"),
    ("average precision 1 s (base rate in next row)", "waymo/brake/1s/ap"), ("base rate 1 s", "waymo/brake/1s/pos_rate"),
    ("Brier 1 s (base-rate Brier in next row)", "waymo/brake/1s/brier"), ("Brier of constant base rate", "waymo/brake/1s/brier_base_rate"),
    ("mean P(brake<1s) on negatives", "waymo/brake/1s/mean_p_neg"), ("mean P(brake<1s) on positives", "waymo/brake/1s/mean_p_pos"),
    ("ECE 10-bin 1 s", "waymo/brake/1s/ece10"), ("ECE 1 s after undoing pos_weight 3", "waymo/brake/1s/ece10_pos_weight_corrected"),
    ("ECE 10-bin 0.5 s / 2 s", "waymo/brake/0.5s/ece10;waymo/brake/2s/ece10"),
    ("mean P(brake<1s) when ego < 2 m/s (no label)", "waymo/brake_1s_by_ego_speed/0-2 m/s/mean_p1s_all"),
    ("share of unlabelled windows with P > 0.4", "waymo/unlabelled_brake_windows/frac_p1s_gt_0p4"),
    ("decel MAE (m/s2)", "waymo/decel_mae_ms2"),
    ("WAYMO val (driving)", None),
    ("path ADE (m)", "waymo/path/ade_m"), ("path FDE at 3 s (m)", "waymo/path/fde_m_at_3s"), ("speed MAE (m/s)", "waymo/speed_mae_ms"),
    ("horizon error (px of 224)", "waymo/horizon_err_px"), ("roll error (deg)", "waymo/roll_err_deg"),
    ("WAYMO val (objects)", None),
    ("object recall IoU 0.5 (all classes)", "waymo/objects/recall_iou50"), ("object precision IoU 0.5 (all classes)", "waymo/objects/precision_iou50"),
    ("recall / precision, core 5 classes", "waymo/objects/recall_core;waymo/objects/precision_core"),
    ("distance MAE 0-10 / 10-20 / 20-40 / 40+ m", "waymo/distance/mae_m_by_range/0-10;waymo/distance/mae_m_by_range/10-20;waymo/distance/mae_m_by_range/20-40;waymo/distance/mae_m_by_range/40+"),
    ("distance AbsRel", "waymo/distance/absrel"), ("relative velocity error (m/s)", "waymo/rel_velocity_err_ms"),
    ("future position error +0.5 / +1 / +1.5 s (m)", "waymo/future_pos_err_m/+0.5s;waymo/future_pos_err_m/+1.0s;waymo/future_pos_err_m/+1.5s"),
    ("latent cosine (vs own encoder)", "waymo/latent_cosine"),
    ("depth AbsRel (pooled LiDAR pixels)", "waymo/depth/absrel"), ("depth delta<1.25", "waymo/depth/delta125"), ("depth windows", "waymo/depth/n_windows"),
    ("BDD val (perception)", None),
    ("seg mIoU (19 classes)", "bdd/static/seg/miou"), ("seg pixel accuracy", "bdd/static/seg/pixel_acc"),
    ("drivable IoU (drivable vs background)", "bdd/static/drivable/iou_any_drivable_vs_background"), ("drivable mIoU (3 class)", "bdd/static/drivable/miou_3class"),
    ("lane F1 (thr 0.5, exact pixels)", "bdd/static/lane/by_threshold/thr0.5/f1"), ("lane IoU (thr 0.5)", "bdd/static/lane/by_threshold/thr0.5/iou"),
    ("lane F1 (thr 0.5, 1-cell tolerance)", "bdd/static/lane/by_threshold/thr0.5/f1_tol1cell"), ("lane F1 (thr 0.9, 1-cell tolerance)", "bdd/static/lane/by_threshold/thr0.9/f1_tol1cell"),
    ("traffic-light colour accuracy", "bdd/static/traffic_light/accuracy"), ("traffic-light majority baseline", "bdd/static/traffic_light/majority_baseline"),
    ("BDD object recall / precision (static)", "bdd/static/objects/recall_iou50;bdd/static/objects/precision_iou50"),
    ("BDD val (brake, GPS speed labels)", None),
    ("static keyframes: brake AUC 1 s", "bdd/static/brake/1s/auc"), ("static: positive rate 1 s", "bdd/static/brake/1s/pos_rate"),
    ("static: mean P on negatives / positives", "bdd/static/brake/1s/mean_p_neg;bdd/static/brake/1s/mean_p_pos"), ("static: ECE 1 s", "bdd/static/brake/1s/ece10"),
    ("video windows: brake AUC 1 s", "bdd/video/brake/1s/auc"), ("video: positive rate 1 s", "bdd/video/brake/1s/pos_rate"),
    ("video: mean P on negatives / positives", "bdd/video/brake/1s/mean_p_neg;bdd/video/brake/1s/mean_p_pos"), ("video: ECE 1 s", "bdd/video/brake/1s/ece10"),
]


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def compare_md(reps, names):
    L = ["# Final evaluation, EMA weights", "", "Checkpoints: " + "; ".join(f"{n} = {r.get('checkpoint')} (epoch {r.get('epoch')}, step {r.get('step')})" for n, r in zip(names, reps)), "",
         "| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, spec in ROWS:
        if spec is None:
            L.append(f"| **{label}** |" + " |" * len(names))
            continue
        cells = []
        for r in reps:
            cells.append(" / ".join(fmt(get(r, p)) for p in spec.split(";")))
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L += ["", "Per-class seg IoU and per-class object recall are in the JSON files.", ""]
    for n, r in zip(names, reps):
        sg = get(r, "bdd/static/seg/iou_by_class")
        if sg:
            L.append(f"**{n} seg IoU by class:** " + ", ".join(f"{k} {fmt(v)}" for k, v in sg.items()))
            L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
