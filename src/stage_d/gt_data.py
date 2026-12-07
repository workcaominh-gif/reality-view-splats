"""Dataset for the ground-truth shards of gt_pack_waymo.py (10 Hz, human/LiDAR labels only). Sample dict = world_data.py's plus the 3-D keys.

Window = 16 consecutive frames ending at t (1.6 s). Every label is derived here from the stored vehicle poses and object rows:
  brake [3]  hard brake starts within 0.5/1/2 s: a(t) = (v[t-2]-v[t+2])/0.4 s > BRAKE_DECEL (default 1.5 m/s2 = firm braking; Waymo almost never exceeds 3 m/s2: 0 positives at 3.0, 0.2% at 2.5, see --brake-decel), -1 below 2 m/s
  decel      peak a over the next 2 s            brake_kind  1 = object in the ego corridor (<= 35 m) until the brake onset, 0 = none
  path       ego positions at +0.5/1/1.5/2/3 s projected into the current image (K, ext);  path3 same in the vehicle frame (fwd, right) m
  motion     6-DoF ego motion over the last 1 s (dx, dy, dz in the earlier vehicle frame, roll, pitch, yaw)
  obj_*      2D box, class, camera depth + lateral (m), z, dims, heading, 3-D relative velocity, future 2D box (+0.5/1/1.5 s),
             future 3-D position delta in the current vehicle frame, corridor entry, loom = closing rate / range (1/s)
Augmentation (train): h-flip, zoom 0.9-1 + pitch shift + rotation +-3 deg as ONE affine map; boxes / path / horizon / roll are adjusted.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from world import FRAMES, FUT_T, H_IN, MAXI, MAXO, MIN_POS_PX, NC, PATH_T, W_IN, WAYMO_CLS_OK  # noqa: E402

BRAKE_T = (0.5, 1.0, 2.0)
STRIDE = 5


def euler(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


import os as _os
BDD_BRAKE = _os.environ.get("BDD_BRAKE", "0") == "1"                 # v4: BDD brake labels off by default
LOW_SPEED_MASK = float(_os.environ.get("LOW_SPEED_MASK", "0"))       # v4: 0 = label stopped/slow Waymo windows too (was 2.0)
BRAKE_OVERSAMPLE = float(_os.environ.get("BRAKE_OVERSAMPLE", "1"))   # v4: brake windows sampled 2x (was 5x)
ZOOM_MIN = float(_os.environ.get("ZOOM_MIN", "1"))                    # v7c: < 1 adds zoom-OUT augmentation (smallest image scale, e.g. 0.65 ~ a 70 deg phone lens from Waymo's 50 deg)
ZOOM_MAX = float(_os.environ.get("ZOOM_MAX", str(1.0 / 0.9)))           # v7 focal fine-tune: largest image scale (crop-in = longer lens), e.g. 1.6; default 1.11 = v7c
FOCAL_AUG_FRAC = float(_os.environ.get("FOCAL_AUG_FRAC", "0"))
ZOOM_BORDER = _os.environ.get("ZOOM_BORDER", "black")                   # zoomed-out border fill: black (v7c) | mix (black / replicate / reflect, so a black frame is not the
                                                                         # only cue for a wide lens: phone video has no border and v7c's focal head reads it as Waymo's 1.07)

class Seg:
    def __init__(self, ann_path, thr):
        self.ann_path = Path(ann_path)
        self.jpg = self.ann_path.with_name(self.ann_path.name.replace(".ann.npz", ".jpg"))
        z = np.load(ann_path, allow_pickle=False)
        for k in ("jpg_off", "speed", "obj", "obj_off", "horizon", "roll"):
            setattr(self, k, z[k])
        meta = json.loads(str(z["meta"]))
        self.fps = int(meta.get("fps", 10))
        self.has_pose = "pose" in z.files                      # BDD shards: no 3-D pose / camera -> path, motion and 3-D object heads masked
        self.pose = z["pose"] if self.has_pose else None
        self.ext = z["ext"] if self.has_pose else np.eye(4)
        self.K = z["K"] if self.has_pose else np.array([1, 1, 0, 0], np.float32)
        self.depth = z["depth"] if "depth" in z.files else None   # [N,28,48] float16 sparse LiDAR depth (NaN = no return)
        self.n = len(self.jpg_off) - 1
        self.static = bool(meta.get("static", False))                  # BDD keyframe shards: every 'frame' is an independent image
        self.source = str(meta.get("source", "waymo"))                 # "waymo_v2.0.1" | "bdd100k"
        zf = z.files
        ones = np.ones(self.n, bool)
        self.det_ok = z["det_ok"].astype(bool) if "det_ok" in zf else ones
        self.obj_attr = z["obj_attr"] if "obj_attr" in zf else None
        self.lab = {}
        for k in ("seg", "drv", "lane"):
            self.lab[k] = (z[k], z[k + "_ok"].astype(bool)) if (k in zf and k + "_ok" in zf) else None
        self.brake_pre = z["brake"].astype(np.float32) if (self.static and "brake" in zf) else None
        self.decel_pre = z["decel"].astype(np.float32) if (self.static and "decel" in zf) else None
        self.inv_ext = np.linalg.inv(self.ext)
        v = np.convolve(self.speed, np.ones(3) / 3, mode="same")
        a = np.full(self.n, np.nan, np.float32)
        a[2:-2] = (v[:-4] - v[4:]) / (4.0 / self.fps)
        self.acc = a
        self.rows = {}

    def frame_rows(self, f):
        if f not in self.rows:
            r = self.obj[self.obj_off[f]:self.obj_off[f + 1]] if 0 <= f < self.n else self.obj[:0]
            self.rows[f] = {int(x[1]): x for x in r}
        return self.rows[f]

    def proj(self, q):
        """vehicle-frame point -> normalised crop coordinates or None"""
        pc = self.inv_ext @ np.append(q, 1.0)
        if pc[0] < 2.0:
            return None
        fu, fv, cu, cv = self.K
        return np.array([(cu - fu * pc[1] / pc[0]) / W_IN, (cv - fv * pc[2] / pc[0]) / H_IN], np.float32)


class GTDataset(torch.utils.data.Dataset):
    def __init__(self, dirs, train=True, thr=1.5, flip_p=0.5, latent=False, render=False, **_):
        self.train, self.flip_p, self.thr, self.latent, self.render = train, flip_p, thr, latent, render
        self.segs, self.index, w, grp, bpos = [], [], [], [], []
        for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
            for p in sorted(Path(d).glob("*.ann.npz")):
                self.segs.append(Seg(p, thr))
        for si, sg in enumerate(self.segs):
            rng_t = range(sg.n) if sg.static else range(FRAMES - 1, sg.n - 3 * sg.fps - 1, max(1, STRIDE * sg.fps // 10))
            g = 1 + int(sg.static) if sg.source.startswith("bdd") else 0          # 0 Waymo, 1 BDD video, 2 BDD static keyframes
            for t in rng_t:
                self.index.append((si, t))
                pos = bool((self.brake(sg, t)[0][1:] == 1).any())
                w.append(1.0 + BRAKE_OVERSAMPLE * float(pos))
                grp.append(g)
                bpos.append(pos)
        self.weights = np.array(w, np.float64)
        self.group, self.brake_pos = np.array(grp, np.int64), np.array(bpos, bool)
        mix = np.array([float(v) for v in _os.environ.get("SOURCE_MIX", "0.6,0.2,0.2").split(",")], np.float64)
        present = [g for g in range(3) if (self.group == g).any()]
        for g in present:                                                         # rescale so each source gets its share of the sampling mass
            m = self.group == g
            self.weights[m] *= (mix[g] / sum(mix[q] for q in present)) / self.weights[m].sum()
        self.weights *= len(self.weights)                                         # mean 1 (cosmetic: the sampler normalises)
        names = ("waymo", "bdd_video", "bdd_static")
        self.source_info = {names[g]: dict(windows=int((self.group == g).sum()), mass=round(float(self.weights[self.group == g].sum() / self.weights.sum()), 3),
                                           brake_pos=int(self.brake_pos[self.group == g].sum())) for g in present}

    def __len__(self):
        return len(self.index)

    def sampler(self, n=None):
        return torch.utils.data.WeightedRandomSampler(torch.as_tensor(self.weights), n or len(self), replacement=True)

    def brake(self, sg, t):
        """Brake label fix (v4): (1) BDD brake labels are masked (1 Hz GPS speed; keyframes are one still image repeated, so braking
        cannot be seen) unless BDD_BRAKE=1; (2) Waymo windows below 2 m/s are now labelled from the pose like any other window
        (before: -1, so a stopped car never learned P(brake) ~ 0)."""
        brake = np.full(3, -1, np.float32)
        decel, kind = np.float32("nan"), np.float32(-1)
        if sg.source.startswith("bdd") and not BDD_BRAKE:
            return brake, decel, kind
        if sg.static:
            if sg.brake_pre is not None:
                brake = sg.brake_pre[t].copy()
                decel = sg.decel_pre[t] if sg.decel_pre is not None else decel
            return brake, np.float32(decel), kind
        if sg.speed[t] < LOW_SPEED_MASK:
            return brake, decel, kind
        W2 = 2 * sg.fps + 1
        a = sg.acc[t:t + W2]
        if not np.isfinite(a).all() or len(a) < W2:
            return brake, decel, kind
        decel = np.float32(max(0.0, a.max()))
        idx = np.where(a > self.thr)[0]
        onset = int(idx[0]) if len(idx) else None
        for k, T in enumerate(BRAKE_T):
            brake[k] = 1.0 if (onset is not None and onset <= int(T * sg.fps)) else 0.0
        if onset is not None:
            hit = 0.0
            for f in range(t, t + onset + 1):
                for r in sg.frame_rows(f).values():
                    if r[9] > 0.5 and (r[7] <= 35.0):
                        hit = 1.0
            kind = np.float32(hit) if sg.det_ok[t] else np.float32(-1)
        return brake, decel, kind

    def read_clip(self, sg, t):
        if sg.static:
            with open(sg.jpg, "rb") as f:
                f.seek(int(sg.jpg_off[t]))
                buf = f.read(int(sg.jpg_off[t + 1]) - int(sg.jpg_off[t]))
            im = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            return np.repeat(im[None], FRAMES, 0)
        a, b = int(sg.jpg_off[t - FRAMES + 1]), int(sg.jpg_off[t + 1])
        with open(sg.jpg, "rb") as f:
            f.seek(a)
            buf = f.read(b - a)
        out = []
        for i in range(t - FRAMES + 1, t + 1):
            lo, hi = int(sg.jpg_off[i]) - a, int(sg.jpg_off[i + 1]) - a
            out.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(buf[lo:hi], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        return np.stack(out)

    def build(self, sg, t, video=None):
        nan = np.float32("nan")
        s = dict(video=video if video is not None else self.read_clip(sg, t))
        M = MAXO
        s.update(obj_valid=np.zeros(M, bool), obj_box=np.zeros((M, 4), np.float32), obj_cls=np.zeros(M, np.int64),
                 obj_dist=np.full(M, nan, np.float32), obj_lat=np.full(M, nan, np.float32), obj_fut=np.full((M, len(FUT_T), 4), nan, np.float32),
                 obj_enter=np.full(M, -1, np.float32), obj_loom=np.full(M, nan, np.float32), obj_z=np.full(M, nan, np.float32),
                 obj_dims=np.full((M, 3), nan, np.float32), obj_hd=np.full(M, nan, np.float32), obj_vel=np.full((M, 3), nan, np.float32),
                 obj_fut3d=np.full((M, len(FUT_T), 2), nan, np.float32), obj_tid=np.full(M, -1, np.int64), obj_attr=np.full(M, -1, np.int64))
        s["det_ok"] = np.bool_(sg.det_ok[t])
        s["lat_ok"] = np.bool_(not sg.static)
        F = sg.fps
        Ti = np.linalg.inv(sg.pose[t]) if sg.has_pose else np.eye(4)
        # v6: v5 dropped every box shorter than 0.03 of the frame and kept the 32 biggest, and those objects then became heat-map NEGATIVES.
        # Now: positives = every labelled box with max(w, h) >= MIN_POS_PX (up to MAXO); everything else (tiny, overflow, BDD 'rider' = class 7) is an IGNORE box.
        allr = [i for i in range(int(sg.obj_off[t]), int(sg.obj_off[t + 1]))]
        area = lambda i: -(sg.obj[i][5] - sg.obj[i][3]) * (sg.obj[i][6] - sg.obj[i][4])  # noqa: E731
        big = lambda i: max((sg.obj[i][5] - sg.obj[i][3]) * W_IN, (sg.obj[i][6] - sg.obj[i][4]) * H_IN) >= MIN_POS_PX  # noqa: E731
        cand = sorted([i for i in allr if int(sg.obj[i][2]) < NC and big(i)], key=area)
        ridx, over = cand[:M], cand[M:]
        tiny = [i for i in allr if int(sg.obj[i][2]) < NC and not big(i)]
        ign = sorted(over + tiny + [i for i in allr if int(sg.obj[i][2]) >= NC], key=area)[:MAXI]
        s["ign_box"] = np.zeros((MAXI, 4), np.float32)
        s["ign_valid"] = np.zeros(MAXI, bool)
        for k, i in enumerate(ign):
            s["ign_box"][k], s["ign_valid"][k] = sg.obj[i][3:7], True
        s["cls_ok"] = np.ones(NC, bool) if sg.source.startswith("bdd") else np.array(WAYMO_CLS_OK, bool)
        s["n_tiny"], s["n_over"] = np.int64(len(tiny)), np.int64(len(over))
        rows = [sg.obj[i] for i in ridx]
        kf = [int(round(T * F)) for T in FUT_T]
        for m, r in enumerate(rows):
            tid = int(r[1])
            s["obj_valid"][m], s["obj_box"][m], s["obj_cls"][m], s["obj_tid"][m] = True, r[3:7], int(r[2]), tid
            if sg.obj_attr is not None:
                s["obj_attr"][m] = int(sg.obj_attr[ridx[m]])
            if sg.static:
                s["obj_loom"][m] = nan
                continue
            s["obj_dist"][m], s["obj_lat"][m], s["obj_z"][m] = r[7], r[8], r[11]
            s["obj_dims"][m] = r[14:17]
            s["obj_hd"][m] = r[17]
            s["obj_vel"][m] = (r[12], r[13], r[19])
            rng = max(float(np.hypot(r[20], r[21])), 1.0) if np.isfinite(r[20]) else 1.0
            rr = (r[20] * r[12] + r[21] * (-r[13])) / rng          # range rate (m/s), + = receding
            s["obj_loom"][m] = np.clip(-rr / rng, -3, 3)
            for k, f in enumerate(kf):
                q = sg.frame_rows(t + f).get(tid)
                if q is not None:
                    s["obj_fut"][m, k] = q[3:7]
                    pw = sg.pose[t + f] @ np.array([q[20], q[21], q[11], 1.0])
                    qc = Ti @ pw
                    s["obj_fut3d"][m, k] = (qc[0] - r[20], -qc[1] - (-r[21]))
            if r[9] == 0:
                seen, hits = 0, []
                for f in range(t + 1, t + int(1.5 * F) + 1):
                    q = sg.frame_rows(f).get(tid)
                    if q is not None and q[9] >= 0:
                        seen += 1
                        hits.append(q[9] > 0.5)
                run = any(hits[i] and hits[i + 1] for i in range(len(hits) - 1))
                s["obj_enter"][m] = 1.0 if run else (0.0 if seen >= 8 else -1.0)
        # ego future
        path = np.full((len(PATH_T), 2), np.nan, np.float32)
        p3 = np.full((len(PATH_T), 2), np.nan, np.float32)
        for i, T in enumerate(PATH_T if sg.has_pose else ()):
            q = (Ti @ np.append(sg.pose[t + int(round(T * F))][:3, 3], 1.0))[:3]
            p3[i] = (q[0], -q[1])
            pp = sg.proj(q)
            if pp is not None:
                path[i] = pp
        s["path"] = np.nan_to_num(path, nan=0.5).astype(np.float32)
        s["path_ok"] = np.isfinite(path).all(-1)
        s["path3"], s["path3_ok"] = np.nan_to_num(p3), np.bool_(sg.has_pose)
        if sg.has_pose:
            T0 = np.linalg.inv(sg.pose[t - F]) @ sg.pose[t]
            s["motion"] = np.concatenate([T0[:3, 3], euler(T0[:3, :3])]).astype(np.float32)
        else:
            s["motion"] = np.zeros(6, np.float32)
        s["motion_ok"] = np.bool_(sg.has_pose)
        s["depth"] = sg.depth[t].astype(np.float32) if sg.depth is not None else np.full((28, 48), np.nan, np.float32)
        for k in ("seg", "drv", "lane"):
            lab = sg.lab[k]
            ok = lab is not None and bool(lab[1][t])
            s[k] = lab[0][t].copy() if ok else np.full((56, 96), 255 if k != "lane" else 0, np.uint8)
            s[k + "_ok"] = np.bool_(ok)
        s["speed"], s["horizon"], s["roll"] = np.float32(sg.speed[t]), np.float32(sg.horizon[t]), np.float32(sg.roll[t])
        s["brake"], s["decel"], s["brake_kind"] = self.brake(sg, t)
        s["has_latent"], s["latent"] = False, np.zeros(384, np.float32)
        if self.render:
            s.update(render_targets(sg, t))
        return s

    def __getitem__(self, i):
        si, t = self.index[i]
        sg = self.segs[si]
        s = self.build(sg, t)
        if self.latent:                                      # clip ending +1 s on the real timeline: input of the EMA target encoder
            s["fvideo"] = self.read_clip(sg, min(t + sg.fps, sg.n - 1))
        if self.train:
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 30, (1,))))
            augment(s, rng, self.flip_p)
        s["video"] = np.ascontiguousarray(s["video"])
        s["depth"] = np.ascontiguousarray(s["depth"])
        for k in ("seg", "drv", "lane"):
            s[k] = np.ascontiguousarray(s[k])
        s["path3_ok"] = np.bool_(s["path3_ok"])
        s["motion_ok"] = np.bool_(s["motion_ok"])
        s.pop("obj_tid")
        return s


def augment(s, rng, flip_p=0.5):
    flipped, Ainv = False, np.eye(3)
    if rng.random() < flip_p:
        flipped = True
        s["video"] = s["video"][:, :, ::-1]
        b = s["obj_box"]
        s["obj_box"] = np.stack([1 - b[:, 2], b[:, 1], 1 - b[:, 0], b[:, 3]], -1)
        b = s["ign_box"]
        s["ign_box"] = np.stack([1 - b[:, 2], b[:, 1], 1 - b[:, 0], b[:, 3]], -1)
        f = s["obj_fut"]
        s["obj_fut"] = np.stack([1 - f[..., 2], f[..., 1], 1 - f[..., 0], f[..., 3]], -1)
        s["obj_lat"] = -s["obj_lat"]
        s["obj_hd"] = -s["obj_hd"]
        s["obj_vel"][:, 1] *= -1
        s["obj_fut3d"][..., 1] *= -1
        s["path"][:, 0] = 1 - s["path"][:, 0]
        s["depth"] = s["depth"][:, ::-1]
        if "fdepth" in s:
            s["fdepth"] = s["fdepth"][:, ::-1]
        for k in ("seg", "drv", "lane") + (("lane_cat", "drv_bin") if "lane_cat" in s else ()):
            s[k] = s[k][:, ::-1]
        if "fvideo" in s:                                  # v7: the future-latent target clip is mirrored with the input (spatial grid target)
            s["fvideo"] = s["fvideo"][:, :, ::-1]
        if "obj_acc" in s:
            s["obj_acc"][:, [1, 3]] *= -1
            kp = s["obj_kp"].copy()
            kp[..., 0] = 1 - kp[..., 0]
            s["obj_kp"] = kp[:, [0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 13, 14]]
            s["cam_id"] = np.int64({1: 2, 2: 1}.get(int(s["cam_id"]), int(s["cam_id"])))
        s["path3"][:, 1] *= -1
        s["motion"][[1, 3, 5]] *= -1
        s["roll"] = -s["roll"]
    force = FOCAL_AUG_FRAC > 0 and rng.random() < FOCAL_AUG_FRAC     # v7.1 'focal samples': always zoom-augmented
    if force or rng.random() < 0.8:
        z, ang = float(rng.uniform(0.9, 1.0)), float(rng.uniform(-3, 3))
        if ZOOM_MIN < 1.0:                                 # v7c: zoom OUT too (wider lens, e.g. a phone ~70 deg vs Waymo front ~50 deg): image scale log-uniform in [ZOOM_MIN, 1.11]
            z = 1.0 / float(np.exp(rng.uniform(np.log(ZOOM_MIN), np.log(ZOOM_MAX))))
        if "focal" in s:
            s["focal"] = np.float32(s["focal"] / z)        # focal in px scales with the image
        A = cv2.getRotationMatrix2D((W_IN / 2, H_IN / 2), ang, 1.0 / z)
        A[0, 2] += float(rng.uniform(-0.04, 0.04)) * W_IN
        A[1, 2] += float(rng.uniform(-0.06, 0.06)) * H_IN
        Ainv = np.linalg.inv(np.vstack([A, [0, 0, 1]]))
        A8 = A.copy()
        A8[:, 2] = A[:, :2] @ np.array([0.5, 0.5]) + A[:, 2] / 8.0 - 0.5
        s["depth"] = cv2.warpAffine(np.ascontiguousarray(s["depth"]), A8, (48, 28), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
        if "fdepth" in s:
            s["fdepth"] = cv2.warpAffine(np.ascontiguousarray(s["fdepth"]), A8, (48, 28), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
        A4 = A.copy()
        A4[:, 2] = A[:, :2] @ np.array([0.375, 0.375]) + A[:, 2] / 4.0 - 0.375
        for k, fill in (("seg", 255), ("drv", 255), ("lane", 0)) + ((("lane_cat", 0), ("drv_bin", 255)) if "lane_cat" in s else ()):
            s[k] = cv2.warpAffine(np.ascontiguousarray(s[k]), A4, (96, 56), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        k = s["video"].shape[1] // H_IN                    # 1 = stored 224x384 frame; 2 = v7 HR_IMAGES 448x768 (same affine, translation x2)
        Ak = A * np.array([[1, 1, k]], np.float64) if k > 1 else A
        bm = cv2.BORDER_CONSTANT if z > 1.0 else cv2.BORDER_REPLICATE      # zoomed out: black frame around the picture (no fake content); splats there get zero opacity
        if z > 1.0 and ZOOM_BORDER == "mix":              # focal fine-tune: the border fill varies (splat opacity there is cut by geometry, not by colour)
            bm = (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT_101)[int(rng.integers(3))]
        s["video"] = np.stack([cv2.warpAffine(f, Ak, (W_IN * k, H_IN * k), flags=cv2.INTER_LINEAR, borderMode=bm) for f in s["video"]])
        if z > 1.0 and "fvideo" in s:                      # keep the future-latent target in the same (zoomed-out) view as the input
            kf = s["fvideo"].shape[1] // H_IN
            Af = A * np.array([[1, 1, kf]], np.float64) if kf > 1 else A
            s["fvideo"] = np.stack([cv2.warpAffine(np.ascontiguousarray(f), Af, (W_IN * kf, H_IN * kf), flags=cv2.INTER_LINEAR, borderMode=bm) for f in s["fvideo"]])
        sc = np.array([W_IN, H_IN], np.float32)

        def mp(xy):
            p = xy * sc
            return ((p @ A[:, :2].T + A[:, 2]) / sc).astype(np.float32)

        def mb(b):
            c = np.stack([b[..., [0, 1]], b[..., [2, 1]], b[..., [0, 3]], b[..., [2, 3]]], -2)
            q = mp(c.reshape(-1, 2)).reshape(c.shape)
            return np.concatenate([q.min(-2), q.max(-2)], -1)
        old = s["obj_box"]
        nb = mb(old)
        cl = np.clip(nb, 0, 1)
        a0 = (nb[:, 2] - nb[:, 0]) * (nb[:, 3] - nb[:, 1]) + 1e-9
        a1 = (cl[:, 2] - cl[:, 0]) * (cl[:, 3] - cl[:, 1])
        s["obj_valid"] = s["obj_valid"] & (a1 / a0 > 0.4) & (cl[:, 2] - cl[:, 0] > 0.01) & (cl[:, 3] - cl[:, 1] > 0.01)
        s["obj_box"] = cl.astype(np.float32)
        ni = mb(s["ign_box"])
        ci = np.clip(ni, 0, 1)
        ai0, ai1 = (ni[:, 2] - ni[:, 0]) * (ni[:, 3] - ni[:, 1]) + 1e-9, (ci[:, 2] - ci[:, 0]) * (ci[:, 3] - ci[:, 1])
        s["ign_valid"] = s["ign_valid"] & (ai1 / ai0 > 0.2)
        s["ign_box"] = ci.astype(np.float32)
        fut = s["obj_fut"].copy()
        okf = np.isfinite(fut).all(-1)
        nf = mb(np.nan_to_num(fut))
        s["obj_fut"] = np.where(okf[..., None], np.clip(nf, -0.5, 1.5), np.nan).astype(np.float32)
        s["path"] = mp(s["path"])
        s["horizon"] = np.float32(mp(np.array([[0.5, float(s["horizon"])]], np.float32))[0, 1])
        s["roll"] = np.float32(s["roll"] + np.radians(ang))

    if "rinv" in s:       # render head: augmented source pixel -> original pixel (undo the affine, then the flip); targets stay original frames
        F3 = np.array([[-1, 0, W_IN - 1], [0, 1, 0], [0, 0, 1]], np.float64) if flipped else np.eye(3)
        s["rinv"] = (F3 @ Ainv).astype(np.float32)


# ----------------------------------------------------------------------------- run v5: render-head targets

RT_OFFS = tuple(int(v) for v in _os.environ.get("SPLAT_OFFS", "0,-6,6").split(","))   # target frames vs the source: itself, 0.6 s earlier, 0.6 s later; v7c adds -10,-20 (1-2 s earlier = camera 10-20 m BEHIND, the chase view)
R_H, R_W = (224, 384) if _os.environ.get("SPLAT_RES", "1") == "2" else (112, 192)     # v7c SPLAT_RES=2: render loss at the full 224x384 crop instead of half
CV_FROM_WAYMO = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], np.float64)   # Waymo camera (x fwd, y left, z up) -> OpenCV (x right, y down, z fwd)


def read_frame(sg, i):
    a, b = int(sg.jpg_off[i]), int(sg.jpg_off[i + 1])
    with open(sg.jpg, "rb") as f:
        f.seek(a)
        buf = f.read(b - a)
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def static_mask(sg, frames, shape=(R_H, R_W), v_thr=0.5, grow=0.12):
    """1 = pixel a static scene can explain; 0 inside the (grown) boxes of every object with |v| > v_thr m/s (unknown speed counts as moving) in any of `frames`.
    Signs and lights (classes 5, 6) are static by nature and never masked."""
    m = np.ones(shape, np.uint8)
    for f in frames:
        for r in sg.frame_rows(f).values():
            if int(r[2]) in (5, 6) or (np.isfinite(r[18]) and r[18] <= v_thr):
                continue
            x1, y1, x2, y2 = [float(v) for v in r[3:7]]
            w, h = x2 - x1, y2 - y1
            x1, x2, y1, y2 = x1 - grow * w, x2 + grow * w, y1 - grow * h, y2 + grow * h
            m[max(int(y1 * shape[0]), 0):int(np.ceil(y2 * shape[0])), max(int(x1 * shape[1]), 0):int(np.ceil(x2 * shape[1]))] = 0
    return m


def render_targets(sg, t):
    """keys for the Gaussian render loss. Waymo: target frames (112x192), static-pixel masks, relative camera transforms source -> target (OpenCV axes), K at 112x192.
    BDD (no pose): zeros with rok False."""
    NT = len(RT_OFFS)
    d = dict(rtgt=np.zeros((NT, R_H, R_W, 3), np.uint8), rmask=np.zeros((NT, R_H, R_W), np.uint8), rrel=np.tile(np.eye(4, dtype=np.float32), (NT, 1, 1)),
             rK=np.array([100, 100, R_W / 2, R_H / 2], np.float32), rok=np.bool_(False), rinv=np.eye(3, dtype=np.float32))
    if not sg.has_pose or sg.static:
        return d
    fs = [int(np.clip(t + o, 0, sg.n - 1)) for o in RT_OFFS]
    for k, f in enumerate(fs):
        d["rtgt"][k] = cv2.resize(read_frame(sg, f), (R_W, R_H), interpolation=cv2.INTER_AREA)
        d["rmask"][k] = static_mask(sg, {t, f})
        T = np.linalg.inv(sg.ext) @ np.linalg.inv(sg.pose[f]) @ sg.pose[t] @ sg.ext        # source camera -> target camera (Waymo axes)
        d["rrel"][k] = CV_FROM_WAYMO @ T @ np.linalg.inv(CV_FROM_WAYMO)
    d["rK"] = (np.asarray(sg.K, np.float32) * 0.5).astype(np.float32)
    d["rok"] = np.bool_(True)
    return d
