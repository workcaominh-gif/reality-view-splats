"""PHASE 0 of the world model: decode every Vietnamese video ONCE, run all teachers, pack shards (world_data.py format) to Drive.
Designed for an L4 / T4 session; resumable per video (skips videos whose .ann.npz exists); hard stop on a STOP file or --hours.

  python world_pack.py --videos-list list.txt --out $D/hydra/world_shards [--det yolo11x.pt] [--depth Large] [--vo flow|dpvo]
  python world_pack.py --selftest        CPU, stub teachers, synthetic video

ONE decode pass per video at the 8 fps grid. Each frame is stored as a 224x384 JPEG (the model input, squashed 16:9) while the teachers see
the same decoded frame at 960x540 (a 224x384 picture is too small for a detector). Teachers run at 4 fps (every 2nd grid frame).

TEACHERS (status of each is written to <out>/status.json; a failed teacher means its labels are NaN / absent, never invented):
  detector  ultralytics YOLO11x (default) or RT-DETR (--det rtdetr-l.pt / rtdetr-x.pt) + BoT-SORT tracking; COCO -> motorbike / car /
            truck_bus / pedestrian / bicycle; riders (person boxes mostly inside a two-wheeler box) are dropped, the rider is part of the bike
  depth     Depth Anything V2 METRIC outdoor (pinned size via --depth Small|Base|Large, HF depth-anything/Depth-Anything-V2-Metric-Outdoor-*-hf).
            Object distance = median depth of the lower-central part of its box; lateral offset = (u - cx) Z / f
  vo        'flow' (default): LK optical flow + essential matrix, metric scale per step from the metric depth of the tracked points, static
            points only (detections masked). 'dpvo' is ACCEPTED BUT NOT WIRED (needs a CUDA build of princeton-vl/DPVO; poses would be rescaled to
            the flow VO's metric step length): the flow VO always runs. Ego path = future camera positions projected back on the current frame (comma-style)
  camera    horizon / roll: RANSAC ground plane on the metric depth of the lower image -> pitch & roll (horizon row = cy - f tan(pitch))
  latent    facebook/vjepa2-vitl-fpc64-256 (HF transformers), mean over tokens of the 16-frame clip ending at every 8th frame
  SAM 2 is NOT wired (BoT-SORT gives the tracks). Camera focal length is ASSUMED (--focal-frac x width, default 0.75 = ~70 deg HFOV, 1.2 m high).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import corridor as CO  # noqa: E402
from world import FPS, H_IN, LAT_DIM, PATH_T, W_IN  # noqa: E402
import world_data as WD  # noqa: E402

ANA_W, ANA_H = 960, 540
DEP_W, DEP_H = 480, 270
COCO2OURS = {3: 0, 2: 1, 5: 2, 7: 2, 0: 3, 1: 4}
CAM_H = 1.2


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- geometry


def ground_plane(depth, f, cx, cy, mask=None, rng=None, iters=80):
    """RANSAC plane on back-projected metric depth, lower 45 % of the picture. -> (normal up in camera coords, height m, inlier ratio) or None."""
    rng = rng or np.random.default_rng(0)
    h, w = depth.shape
    v0 = int(0.55 * h)
    vs, us = np.mgrid[v0:h:2, 0:w:3]
    z = depth[vs, us]
    ok = (z > 1.5) & (z < 40)
    if mask is not None:
        ok &= ~mask[vs, us]
    if ok.sum() < 200:
        return None
    z, u, v = z[ok], us[ok].astype(np.float32), vs[ok].astype(np.float32)
    P = np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1)
    best, bi = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n = n / nn
        if n[1] > 0:
            n = -n
        if n[1] > -0.5:
            continue
        inl = np.abs((P - a) @ n) < 0.15
        if inl.sum() > bi:
            best, bi = inl, int(inl.sum())
    if best is None or bi / len(P) < 0.25:
        return None
    Q = P[best]
    c0 = Q.mean(0)
    n = np.linalg.svd(Q - c0, full_matrices=False)[2][-1]
    if n[1] > 0:
        n = -n
    return n, float(abs(c0 @ n)), bi / len(P)


def horizon_roll(n, f, cy, H):
    pitch = np.arctan2(-n[2], -n[1])                  # + = looking down
    return float((cy - f * np.tan(pitch)) / H), float(np.arctan2(n[0], -n[1]))


class FlowVO:
    """Monocular visual odometry with metric scale from a depth teacher. step() -> (T_c0_c1 4x4, ok, n_inliers)."""

    def __init__(self, f, cx, cy):
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)

    def step(self, g0, g1, depth0, mask):
        m = np.full(g0.shape, 255, np.uint8)
        m[mask] = 0
        p0 = cv2.goodFeaturesToTrack(g0, 500, 0.01, 8, mask=m)
        if p0 is None or len(p0) < 30:
            return None, False, 0
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
        st = st.reshape(-1).astype(bool)
        a, b = p0.reshape(-1, 2)[st], p1.reshape(-1, 2)[st]
        if len(a) < 30:
            return None, False, 0
        E, inl = cv2.findEssentialMat(a, b, self.K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3):
            return None, False, 0
        n_in, R, t, pm = cv2.recoverPose(E, a, b, self.K, mask=inl)
        sel = pm.reshape(-1) > 0
        if n_in < 30:
            return None, False, int(n_in)
        a_, b_ = a[sel].T, b[sel].T
        X = cv2.triangulatePoints(self.K @ np.hstack([np.eye(3), np.zeros((3, 1))]), self.K @ np.hstack([R, t]), a_, b_)
        zu = X[2] / X[3]
        zm = depth0[np.clip(a[sel][:, 1].astype(int), 0, depth0.shape[0] - 1), np.clip(a[sel][:, 0].astype(int), 0, depth0.shape[1] - 1)]
        g = (zu > 1e-3) & (zm > 2) & (zm < 60)
        if g.sum() < 20:
            return None, False, int(n_in)
        ratio = zm[g] / zu[g]
        s = float(np.median(ratio))
        mad = float(np.median(np.abs(ratio - s)) / max(s, 1e-6))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t.reshape(3) * s
        Tinv = np.linalg.inv(T)                          # camera-1 pose expressed in camera-0 frame
        return Tinv, bool(mad < 0.6 and s < 30), int(n_in)


def ego_geometry(poses, ok, i, f, W, H, down, h=CAM_H, half_w=1.0):
    """poses[i]: 4x4 camera-to-world at annotation frame i. -> (path 5 x 2 normalised, corridor polygon N x 2 normalised or None)."""
    Ti = poses[i]
    Ri, pi = Ti[:3, :3], Ti[:3, 3]
    n = len(poses)
    cx, cy = W / 2, H / 2

    def proj(q):
        return None if q[2] < 1.5 else ((cx + f * q[0] / q[2]) / W, (cy + f * q[1] / q[2]) / H)

    pts, chain_ok = {}, True
    for k in range(1, 13):                               # 0.25 s steps to 3 s
        j = i + 2 * k
        chain_ok = chain_ok and j < n and all(ok[x] for x in range(i + 2, j + 1, 2))
        if not chain_ok:
            break
        pts[k] = Ri.T @ (poses[j][:3, 3] - pi) + h * down
    path = np.full((len(PATH_T), 2), np.nan, np.float32)
    for m, T in enumerate(PATH_T):
        k = int(round(T / 0.25))
        if k in pts and proj(pts[k]) is not None:
            path[m] = proj(pts[k])
    seq = [np.array([0.0, 0.0, 3.0]) + h * down] + [pts[k] for k in sorted(pts)]
    left, right = [], []
    for a, b in zip(seq[:-1], seq[1:]):
        tg = b - a
        if np.linalg.norm(tg) < 1e-3:
            continue
        lat = np.cross(down, tg / np.linalg.norm(tg))
        lat = lat / (np.linalg.norm(lat) + 1e-9)
        left.append(a + half_w * lat)
        right.append(a - half_w * lat)
    pl = [proj(q) for q in left]
    pr = [proj(q) for q in right]
    pl, pr = [p for p in pl if p], [p for p in pr if p]
    if len(pl) < 2 or len(pr) < 2:
        return path, None
    return path, np.array(pl + pr[::-1], np.float32)


# ----------------------------------------------------------------------------- teachers


class RealTeachers:
    def __init__(self, a):
        import torch
        self.torch, self.dev, self.a, self.status = torch, ("cuda" if torch.cuda.is_available() else "cpu"), a, {}
        self.det = self.depth_m = self.lat_m = self.dpvo = None
        try:
            if "rtdetr" in a.det:
                from ultralytics import RTDETR
                self.det = RTDETR(a.det)
            else:
                from ultralytics import YOLO
                self.det = YOLO(a.det)
            self.status["detector"] = f"loaded {a.det} + botsort"
        except Exception as e:  # noqa: BLE001
            self.status["detector"] = f"FAILED {type(e).__name__}: {str(e)[:150]}"
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            name = f"depth-anything/Depth-Anything-V2-Metric-Outdoor-{a.depth}-hf"
            self.dproc = AutoImageProcessor.from_pretrained(name)
            self.depth_m = AutoModelForDepthEstimation.from_pretrained(name).to(self.dev).eval().half() if self.dev == "cuda" else \
                AutoModelForDepthEstimation.from_pretrained(name).eval()
            self.status["depth"] = f"loaded {name}"
        except Exception as e:  # noqa: BLE001
            self.status["depth"] = f"FAILED {type(e).__name__}: {str(e)[:150]}"
        try:
            from transformers import AutoModel
            self.lat_m = AutoModel.from_pretrained(a.latent_model).to(self.dev).eval()
            self.lat_m = self.lat_m.half() if self.dev == "cuda" else self.lat_m
            self.status["latent"] = f"loaded {a.latent_model}"
        except Exception as e:  # noqa: BLE001
            self.status["latent"] = f"FAILED {type(e).__name__}: {str(e)[:150]}"
        self.status["vo"] = "flow (LK + essential matrix, metric scale from depth)"
        if a.vo == "dpvo":
            try:
                import dpvo  # noqa: F401
                self.status["vo"] = "dpvo importable but NOT WIRED: using flow VO"
            except Exception as e:  # noqa: BLE001
                self.status["vo"] += f"; DPVO not importable ({type(e).__name__}), using flow"

    def reset(self):
        try:
            self.det.predictor.trackers[0].reset()
        except Exception:  # noqa: BLE001
            pass

    def detect(self, ana):
        if self.det is None:
            return []
        r = self.det.track(ana, persist=True, tracker="botsort.yaml", imgsz=self.a.imgsz, conf=0.25, classes=list(COCO2OURS),
                           device=self.dev, verbose=False)[0]
        out = []
        if r.boxes is not None and r.boxes.id is not None:
            for b, c, s, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.id.cpu().numpy()):
                out.append(dict(tid=int(k), coco=int(c), cls=COCO2OURS[int(c)], conf=float(s), box=[float(v) for v in b]))
        return suppress_riders(out)

    def depth(self, ana):
        if self.depth_m is None:
            return None
        torch = self.torch
        inp = self.dproc(images=cv2.cvtColor(ana, cv2.COLOR_BGR2RGB), return_tensors="pt")["pixel_values"].to(self.dev)
        if self.dev == "cuda":
            inp = inp.half()
        with torch.no_grad():
            d = self.depth_m(pixel_values=inp).predicted_depth[None].float()
        return torch.nn.functional.interpolate(d, size=(DEP_H, DEP_W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    def latent(self, clips):
        """clips: list of 16 x 224 x 384 x 3 uint8 RGB -> [B, 1024] float16 or None."""
        if self.lat_m is None:
            return None
        torch = self.torch
        x = np.stack([[cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in c] for c in clips]).astype(np.float32) / 255
        mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
        x = torch.from_numpy((x - mean) / std).permute(0, 1, 4, 2, 3).to(self.dev)
        if self.dev == "cuda":
            x = x.half()
        with torch.no_grad():
            h = self.lat_m(pixel_values_videos=x).last_hidden_state.float().mean(1)
        return h.cpu().numpy().astype(np.float16)


def suppress_riders(dets):
    """Drop a person whose box is mostly inside a motorbike / bicycle box (the rider belongs to the bike)."""
    bikes = [d for d in dets if d["cls"] in (0, 4)]
    out = []
    for d in dets:
        if d["cls"] == 3:
            x1, y1, x2, y2 = d["box"]
            area = max((x2 - x1) * (y2 - y1), 1e-6)
            if any(max(0, min(x2, b["box"][2]) - max(x1, b["box"][0])) * max(0, min(y2, b["box"][3]) - max(y1, b["box"][1])) / area > 0.35
                   and y2 > b["box"][1] + 0.3 * (b["box"][3] - b["box"][1]) for b in bikes):
                continue
        out.append(d)
    return out


class StubTeachers:
    """CPU test teachers: a motorbike drifting into the lane, constant ground-plane depth, speed profile with a braking event."""

    status = dict(detector="STUB", depth="STUB", latent="STUB", vo="STUB")

    def __init__(self, a=None):
        self.k = 0

    def reset(self):
        self.k = 0

    def detect(self, ana):
        self.k += 1
        x = 700 - 6 * self.k
        return [dict(tid=1, coco=3, cls=0, conf=0.9, box=[x, 250, x + 90, 400]), dict(tid=2, coco=2, cls=1, conf=0.8, box=[300, 280, 420, 380])]

    def depth(self, ana):
        v = np.arange(DEP_H, dtype=np.float32)[:, None].repeat(DEP_W, 1)
        return np.clip(1.2 * 270 * 0.75 / np.maximum(v - DEP_H * 0.42, 2.0), 1, 80) * 0.5 + 0.0 * v

    def latent(self, clips):
        return np.random.default_rng(len(clips)).normal(size=(len(clips), LAT_DIM)).astype(np.float16)

    stub_speed = staticmethod(lambda i: 9.0 if i < 60 else max(1.5, 9.0 - 0.45 * (i - 60)))


def synth_video(path, n=1200, fps=30):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    rng = np.random.default_rng(1)
    for i in range(n):
        f = np.full((360, 640, 3), 90, np.uint8)
        f[150:] = 120
        cv2.rectangle(f, (int(450 - 0.4 * i), 160), (int(500 - 0.4 * i), 230), (40, 40, 200), -1)
        f = cv2.add(f, rng.integers(0, 12, f.shape, dtype=np.uint8))
        w.write(f)
    w.release()


# ----------------------------------------------------------------------------- one video


def should_stop(args, t0):
    return (args.stop_file and os.path.exists(args.stop_file)) or (args.hours and time.time() - t0 > args.hours * 3600)


def process_video(path, T, args, out_dir, t0):
    path = Path(path)
    stem = f"{path.parent.name}__{path.stem}" if args.prefix_dir else path.stem
    ann_p, jpg_p = out_dir / f"{stem}.ann.npz", out_dir / f"{stem}.jpg"
    if ann_p.exists():
        return "skip"
    cap = cv2.VideoCapture(str(path))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n8 = int(n_src / fps_src * FPS)
    if args.max_seconds:
        n8 = min(n8, int(args.max_seconds * FPS))
    f_a = args.focal_frac * DEP_W
    vo = FlowVO(f_a, DEP_W / 2, DEP_H / 2)
    T.reset()
    jb, offs, ring = open(str(jpg_p) + ".tmp", "wb"), [0], []
    pend_clips, pend_idx, lat_idx, lat = [], [], [], []
    rows, row_frames = [], []
    poses, vo_ok, step_len, n_in_l = {}, {}, {}, {}
    ground, hz, rl = {}, {}, {}
    prev_g = prev_d = None
    at = 0
    pose = np.eye(4)
    for i in range(n8):
        want = int(round(i * fps_src / FPS))
        while at < want:
            if not cap.grab():
                break
            at += 1
        ok, fr = cap.read()
        at += 1
        if not ok:
            break
        small = cv2.resize(fr, (W_IN, H_IN), interpolation=cv2.INTER_AREA)
        jb.write(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        offs.append(jb.tell())
        ring.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ring[:] = ring[-16:]
        if i % WD.END_STEP == 0 and i >= 15 and len(ring) == 16:
            pend_clips.append(list(ring))
            pend_idx.append(i)
            if len(pend_clips) >= 8:
                _flush_latent(T, pend_clips, pend_idx, lat_idx, lat)
        if i % WD.ANN_STEP:
            continue
        if i % 200 == 0 and should_stop(args, t0):
            jb.close()
            os.remove(str(jpg_p) + ".tmp")
            return "stop"
        ana = cv2.resize(fr, (ANA_W, ANA_H), interpolation=cv2.INTER_AREA)
        dets = T.detect(ana)
        depth = T.depth(ana)
        sc = DEP_W / ANA_W
        mask = np.zeros((DEP_H, DEP_W), bool)
        for d in dets:
            x1, y1, x2, y2 = [int(v * sc) for v in d["box"]]
            mask[max(y1, 0):y2, max(x1, 0):x2] = True
        small_g = cv2.cvtColor(cv2.resize(ana, (DEP_W, DEP_H)), cv2.COLOR_BGR2GRAY)
        down = np.array([0.0, 1.0, 0.0])
        if depth is not None:
            gp = ground_plane(depth, f_a, DEP_W / 2, DEP_H / 2, mask)
            if gp is not None:
                n, h_cam, _ = gp
                if 0.3 < h_cam < 4.0:
                    ground[i] = (-n, h_cam)
                    hz[i], rl[i] = horizon_roll(n, f_a, DEP_H / 2, DEP_H)
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            z = np.nan
            if depth is not None:
                bx1, bx2 = int((x1 + 0.25 * (x2 - x1)) * sc), int((x1 + 0.75 * (x2 - x1)) * sc)
                by1, by2 = int((y1 + 0.6 * (y2 - y1)) * sc), int(y2 * sc)
                reg = depth[max(by1, 0):max(by2, 1), max(bx1, 0):max(bx2, 1)]
                z = float(np.median(reg)) if reg.size else np.nan
            lat_m = ((x1 + x2) / 2 * sc - DEP_W / 2) / f_a * z if np.isfinite(z) else np.nan
            rows.append([i, d["tid"], d["cls"], x1 / ANA_W, y1 / ANA_H, x2 / ANA_W, y2 / ANA_H, z, lat_m, 0.0, d["conf"], 0.0])
        if prev_g is not None and depth is not None:
            Tr, okv, nin = vo.step(prev_g, small_g, prev_d, prev_mask)
            if Tr is None:
                Tr, okv = np.eye(4), False
                Tr[2, 3] = step_len.get(i - 2, 0.0)       # constant velocity guess, flagged not ok
            pose = pose @ Tr
            step_len[i], vo_ok[i], n_in_l[i] = float(np.linalg.norm(Tr[:3, 3])), okv, nin
        else:
            vo_ok[i] = False
        poses[i] = pose.copy()
        prev_g, prev_d, prev_mask = small_g, depth, mask
    cap.release()
    jb.close()
    if pend_clips:
        _flush_latent(T, pend_clips, pend_idx, lat_idx, lat)
    N = len(offs) - 1
    if N < 40:
        os.remove(str(jpg_p) + ".tmp")
        return "short"
    # --- post: per-frame arrays
    P = np.full((N, len(PATH_T), 2), np.nan, np.float32)
    speed = np.full(N, np.nan, np.float32)
    horizon = np.full(N, np.nan, np.float32)
    roll = np.full(N, np.nan, np.float32)
    ann = [i for i in sorted(poses) if i < N]
    pl = [poses.get(i, np.eye(4)) for i in range(N)]
    okl = [vo_ok.get(i, False) for i in range(N)]
    polys = {}
    last_down, last_h = np.array([0.0, 1.0, 0.0]), CAM_H
    for i in ann:
        if i in ground:
            last_down, last_h = ground[i]
        p, poly = ego_geometry(pl, okl, i, f_a, DEP_W, DEP_H, last_down, last_h)
        P[i], polys[i] = p, poly
        if i in step_len and vo_ok.get(i) and n_in_l.get(i, 0) >= 40:
            speed[i] = step_len[i] / (WD.ANN_STEP / FPS)
    sv = speed.copy()
    for i in ann:                                                      # median-3 over annotation frames, drop implausible
        w = [speed[j] for j in (i - 2, i, i + 2) if 0 <= j < N and np.isfinite(speed[j])]
        sv[i] = np.median(w) if len(w) >= 2 else np.nan
    sv[sv > 40] = np.nan
    speed = sv
    hs = np.array([hz.get(i, np.nan) for i in range(N)], np.float32)
    rs = np.array([rl.get(i, np.nan) for i in range(N)], np.float32)
    for i in ann:
        lo = [x for x in range(max(0, i - 4), min(N, i + 5), 2) if np.isfinite(hs[x])]
        if len(lo) >= 3:
            horizon[i], roll[i] = np.median(hs[lo]), np.median(rs[lo])
    # --- objects: corridor membership
    obj = np.array(rows, np.float32).reshape(-1, 12)
    for r in obj:
        poly = polys.get(int(r[0]))
        r[9] = 1.0 if (poly is not None and CO.inside(poly, ((r[3] + r[5]) / 2, r[6]))) else 0.0
    if len(obj):
        obj = obj[np.argsort(obj[:, 0], kind="stable")]
    obj_off = np.searchsorted(obj[:, 0], np.arange(N + 1)).astype(np.int64) if len(obj) else np.zeros(N + 1, np.int64)
    brake, decel, kind = WD.brake_labels(speed, obj, obj_off)
    lat_idx_a = np.array(lat_idx, np.int64)
    lat_a = np.concatenate(lat).astype(np.float16) if lat else np.zeros((0, LAT_DIM), np.float16)
    meta = dict(video=str(path), fps_src=fps_src, n8=N, focal_frac=args.focal_frac, teachers=T.status, tracks=int(len(set(obj[:, 1]))) if len(obj) else 0)
    os.replace(str(jpg_p) + ".tmp", jpg_p)
    np.savez(str(ann_p) + ".tmp.npz", jpg_off=np.array(offs, np.int64), obj=obj, obj_off=obj_off, path=P, speed=speed, horizon=horizon,
             roll=roll, lat_idx=lat_idx_a, lat=lat_a, brake=brake, decel=decel, brake_kind=kind, meta=json.dumps(meta))
    os.replace(str(ann_p) + ".tmp.npz", ann_p)
    return f"ok N={N} objs={len(obj)} brake+={(brake[:, 1] == 1).sum()} speed_ok={np.isfinite(speed).sum()}"


def _flush_latent(T, clips, idx, lat_idx, lat):
    z = T.latent(clips)
    if z is not None:
        lat_idx += idx
        lat.append(z)
    clips.clear()
    idx.clear()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-list", help="text file, one video path per line (or a directory to glob)")
    ap.add_argument("--out", default="shards")
    ap.add_argument("--det", default="yolo11x.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--depth", default="Base", choices=["Small", "Base", "Large"])
    ap.add_argument("--latent-model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--vo", default="flow", choices=["flow", "dpvo"])
    ap.add_argument("--focal-frac", type=float, default=0.75)
    ap.add_argument("--max-seconds", type=float, default=0, help="cap per video (0 = whole video)")
    ap.add_argument("--hours", type=float, default=0, help="stop cleanly after this wall time (resume later)")
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--prefix-dir", action="store_true")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.videos_list)
    vids = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi", ".webm")) if src.is_dir() else \
        [Path(x.strip()) for x in src.read_text().splitlines() if x.strip()]
    T = StubTeachers() if a.stub else RealTeachers(a)
    say("teachers:", json.dumps(T.status))
    (out / "status.json").write_text(json.dumps(dict(teachers=T.status, args=vars(a)), indent=1))
    t0 = time.time()
    for k, v in enumerate(vids):
        r = process_video(v, T, a, out, t0)
        say(f"[{k + 1}/{len(vids)}] {v.name}: {r}")
        jl = os.environ.get("JOBLOG")                            # "step i/N - task - ETA" for the author's live log tabs
        if jl:
            el = time.time() - t0
            eta = el / (k + 1) * (len(vids) - k - 1) / 60
            with open(jl, "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} step {k + 1}/{len(vids)} - pack {v.name}: {str(r)[:60]} - ETA {eta:.0f} min (labels_v0)\n")
        with open(out / "manifest.jsonl", "a") as f:
            f.write(json.dumps(dict(video=str(v), result=r)) + "\n")
        if r == "stop" or should_stop(a, t0):
            say("STOP requested / time cap: exiting rc=2 (re-run to resume)")
            return 2
    say("pack done")
    return 0


def selftest():
    import tempfile
    d = Path(tempfile.mkdtemp())
    synth_video(d / "synth.mp4")
    a = argparse.Namespace(focal_frac=0.75, max_seconds=0, hours=0, stop_file="", prefix_dir=False)
    T = StubTeachers()
    # speed profile is injected via the VO fallback in the stub: make the stub VO deterministic by patching FlowVO.step
    orig = FlowVO.step
    counter = {"i": 0}

    def fake(self, g0, g1, d0, m):
        counter["i"] += 2
        Tm = np.eye(4)
        Tm[2, 3] = StubTeachers.stub_speed(counter["i"]) * 0.25
        return Tm, True, 120
    FlowVO.step = fake
    try:
        r = process_video(d / "synth.mp4", T, a, d, time.time())
    finally:
        FlowVO.step = orig
    print(r)
    assert r.startswith("ok"), r
    z = np.load(d / "synth.ann.npz")
    assert (z["brake"][:, 1] == 1).any() and (z["brake"][:, 1] == 0).any(), "stub speed profile must give both brake labels"
    assert np.isfinite(z["path"]).any() and len(z["lat_idx"]) > 5 and z["obj"].shape[1] == 12
    print("PACK SELFTEST OK", d)
    return d


if __name__ == "__main__":
    sys.exit(main() or 0)
