"""Packed-shard dataset for the world model (phase 2) + hindsight brake labels + sample-level augmentation.

SHARD FORMAT (written by world_pack.py, one pair per video, atomic, resumable):
  <stem>.jpg       concatenated JPEG bytes of every 8 fps frame, squashed to 224 x 384
  <stem>.ann.npz   N = number of 8 fps frames. All labels live on even ("annotation") frames (teachers run at 4 fps):
    jpg_off  [N+1] int64            byte offsets into <stem>.jpg
    obj      [R,12] float32         frame, tid, cls, x1, y1, x2, y2 (0..1), dist_m, lat_m, in_corridor, conf, 0   (sorted by frame)
    obj_off  [N+1] int64            row ranges per frame
    path     [N,5,2] float32        ego future path at +0.5/1/1.5/2/3 s projected onto THAT frame (NaN = unknown)
    speed    [N] float32            m/s (NaN = unreliable)   horizon [N] (0..1 of height)   roll [N] rad
    lat_idx  [K] int64, lat [K,1024] float16   V-JEPA 2 ViT-L embedding of the 16-frame clip ending at frame lat_idx
    meta     json string

BRAKE LABELS (primary output, hindsight): decel(t) = smoothed -dv/dt from the ego speed. A hard brake starts at the first frame in
[t, t+2 s] where decel > 3 m/s2. brake[t, k] = 1 if it starts within BRAKE_T[k], 0 if the speed is valid over that whole span and it does
not, -1 (masked) otherwise or when the car is nearly stopped. decel[t] = peak decel over the next 2 s (NaN if < 70 % of the span is valid).
brake_kind[t] = 1 if an object is inside the ego corridor (<= 35 m, or no depth) during the brake window (threat braking), 0 if not
(red light / traffic stop), -1 when there is no braking.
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
from world import BRAKE_DECEL, BRAKE_T, FPS, FRAMES, FUT_T, H_IN, MAXO, W_IN  # noqa: E402
import corridor as CO  # noqa: E402

ANN_STEP = 2                      # annotation frames are every 2nd 8 fps frame (4 fps)
END_STEP = 8                      # sample windows end on every 8th frame (1 per second)


def smoothed_decel(speed):
    """speed [N] (m/s, NaN gaps) at annotation frames -> decel [N] (m/s2) = (v[i] - v[i+2]) / 0.25 s, mean of 3 neighbours."""
    n = len(speed)
    a = np.full(n, np.nan, np.float32)
    v0, v1 = speed[: n - ANN_STEP], speed[ANN_STEP:]
    a[: n - ANN_STEP] = (v0 - v1) / (ANN_STEP / FPS)
    out = np.full(n, np.nan, np.float32)
    for i in range(0, n):
        w = [a[j] for j in (i - ANN_STEP, i, i + ANN_STEP) if 0 <= j < n and np.isfinite(a[j])]
        if len(w) >= 2:
            out[i] = float(np.mean(w))
    return out


def brake_labels(speed, obj, obj_off, min_speed=2.0, thr=BRAKE_DECEL):
    """-> brake [N,3] float (-1/0/1), decel [N], kind [N] (-1/0/1). See module docstring."""
    n = len(speed)
    a = smoothed_decel(speed)
    brake = np.full((n, len(BRAKE_T)), -1, np.float32)
    decel = np.full(n, np.nan, np.float32)
    kind = np.full(n, -1, np.float32)
    span = int(round(max(BRAKE_T) * FPS))
    for t in range(0, n - span, ANN_STEP):
        if not np.isfinite(speed[t]) or speed[t] < min_speed:
            continue
        idx = list(range(t, t + span + 1, ANN_STEP))
        win = a[idx]
        ok = np.isfinite(win)
        if ok.mean() >= 0.7:
            decel[t] = max(0.0, float(np.nanmax(win)))
        onset = next((i for i, w in zip(idx, win) if np.isfinite(w) and w > thr), None)
        for k, T in enumerate(BRAKE_T):
            lim = int(round(T * FPS))
            sub = ok[: lim // ANN_STEP + 1]
            if onset is not None and onset - t <= lim:
                brake[t, k] = 1.0
            elif sub.all():
                brake[t, k] = 0.0
        if onset is not None:
            hit = 0.0
            for i in range(t, onset + 1, ANN_STEP):
                rows = obj[obj_off[i]:obj_off[i + 1]]
                for r in rows:
                    if r[9] > 0.5 and r[10] >= 0.3 and (not np.isfinite(r[7]) or r[7] <= 35.0):
                        hit = 1.0
            kind[t] = hit
    return brake, decel, kind


# ----------------------------------------------------------------------------- augmentation


def flip_sample(s):
    s["video"] = np.ascontiguousarray(s["video"][:, :, ::-1])
    for k in ("obj_box",):
        b = s[k].copy()
        s[k] = np.stack([1 - b[:, 2], b[:, 1], 1 - b[:, 0], b[:, 3]], -1)
    f = s["obj_fut"].copy()
    s["obj_fut"] = np.stack([1 - f[..., 2], f[..., 1], 1 - f[..., 0], f[..., 3]], -1)
    s["obj_lat"] = -s["obj_lat"]
    p = s["path"].copy()
    p[:, 0] = 1 - p[:, 0]
    s["path"] = p
    s["roll"] = -s["roll"]


def crop_sample(s, z, x0, y0):
    """Zoom-in crop of side z (fraction) at (x0, y0) in frame fractions (y0 may be negative: pitch jitter, border replicated).
    Simulates a different mount pitch / focal length. Boxes, path and horizon are mapped; distances and lateral metres are kept."""
    M = np.array([[1 / z, 0, -x0 * W_IN / z], [0, 1 / z, -y0 * H_IN / z]], np.float32)
    s["video"] = np.stack([cv2.warpAffine(f, M, (W_IN, H_IN), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for f in s["video"]])

    def mp(xy):
        return np.stack([(xy[..., 0] - x0) / z, (xy[..., 1] - y0) / z], -1)

    def mb(b):
        return np.concatenate([mp(b[..., :2]), mp(b[..., 2:])], -1)
    old = s["obj_box"]
    nb = mb(old)
    cl = np.clip(nb, 0, 1)
    a0 = (old[:, 2] - old[:, 0]) * (old[:, 3] - old[:, 1]) / (z * z) + 1e-9
    a1 = (cl[:, 2] - cl[:, 0]) * (cl[:, 3] - cl[:, 1])
    s["obj_valid"] = s["obj_valid"] & (a1 / a0 > 0.4) & (cl[:, 2] - cl[:, 0] > 0.01) & (cl[:, 3] - cl[:, 1] > 0.01)
    s["obj_box"] = cl.astype(np.float32)
    s["obj_fut"] = np.clip(mb(s["obj_fut"]), -0.5, 1.5).astype(np.float32)
    s["path"] = mp(s["path"]).astype(np.float32)
    s["horizon"] = np.float32((s["horizon"] - y0) / z)


# ----------------------------------------------------------------------------- dataset


class Seg:
    def __init__(self, ann_path):
        self.ann_path = Path(ann_path)
        self.jpg = self.ann_path.with_name(self.ann_path.name.replace(".ann.npz", ".jpg"))
        z = np.load(ann_path, allow_pickle=False)
        for k in ("jpg_off", "obj", "obj_off", "path", "speed", "horizon", "roll", "lat_idx", "lat", "brake", "decel", "brake_kind"):
            setattr(self, k, z[k])
        self.n = len(self.jpg_off) - 1
        self.lat_row = {int(i): r for r, i in enumerate(self.lat_idx)}
        self.rows = {}

    def frame_rows(self, f):
        if f not in self.rows:
            r = self.obj[self.obj_off[f]:self.obj_off[f + 1]] if 0 <= f < self.n else self.obj[:0]
            self.rows[f] = {int(x[1]): x for x in r}
        return self.rows[f]


class WorldDataset(torch.utils.data.Dataset):
    def __init__(self, dirs, train=True, flip_p=0.5, seed=0):
        self.train, self.flip_p, self.rng_seed = train, flip_p, seed
        self.segs, self.index, w = [], [], []
        for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
            for p in sorted(Path(d).glob("*.ann.npz")):
                self.segs.append(Seg(p))
        for si, sg in enumerate(self.segs):
            for t in range(2 * END_STEP, sg.n - END_STEP - 1, END_STEP):
                self.index.append((si, t))
                w.append(self.sample_weight(sg, t))
        self.weights = np.array(w, np.float64)

    @staticmethod
    def sample_weight(sg, t):
        """Oversampling: turns, dense two-wheeler scenes, braking windows (the minority) get extra mass."""
        w = 1.0
        p = sg.path[t]
        if np.isfinite(p[[0, 4], 0]).all() and abs(p[4, 0] - p[0, 0]) > 0.15:
            w += 1.5
        rows = sg.obj[sg.obj_off[t]:sg.obj_off[t + 1]]
        if (rows[:, 2] == 0).sum() >= 6:
            w += 1.5
        if (sg.brake[t, 1:] == 1).any():
            w += 4.0
        return w

    def __len__(self):
        return len(self.index)

    def sampler(self, n=None):
        return torch.utils.data.WeightedRandomSampler(torch.as_tensor(self.weights), n or len(self), replacement=True)

    def read_clip(self, sg, t):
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
        """Sample dict for the window ending at 8 fps frame t (no augmentation)."""
        s = dict(video=video if video is not None else self.read_clip(sg, t))
        nan = np.float32("nan")
        M = MAXO
        s.update(obj_valid=np.zeros(M, bool), obj_box=np.zeros((M, 4), np.float32), obj_cls=np.zeros(M, np.int64),
                 obj_dist=np.full(M, nan, np.float32), obj_lat=np.full(M, nan, np.float32), obj_fut=np.full((M, len(FUT_T), 4), nan, np.float32),
                 obj_enter=np.full(M, -1, np.float32), obj_loom=np.full(M, nan, np.float32))
        rows = [r for r in sg.obj[sg.obj_off[t]:sg.obj_off[t + 1]] if r[10] >= 0.3 and r[6] - r[4] >= 0.03]
        rows = sorted(rows, key=lambda r: -(r[5] - r[3]) * (r[6] - r[4]))[:M]
        fut_f = [t + int(round(T * FPS)) for T in FUT_T]
        for m, r in enumerate(rows):
            tid = int(r[1])
            s["obj_valid"][m], s["obj_box"][m], s["obj_cls"][m] = True, r[3:7], int(r[2])
            s["obj_dist"][m], s["obj_lat"][m] = r[7], r[8]
            for k, f in enumerate(fut_f):
                q = sg.frame_rows(f).get(tid) if f < sg.n else None
                if q is not None:
                    s["obj_fut"][m, k] = q[3:7]
            hs, ts = [], []
            for f in range(t - 8, t + 1, ANN_STEP):
                q = sg.frame_rows(f).get(tid)
                if q is not None:
                    hs.append(max(q[6] - q[4], 1e-4))
                    ts.append(f / FPS)
            s["obj_loom"][m] = CO.loom(hs, ts) if len(hs) >= 3 else nan
            if r[9] < 0.5:                                             # entry: hindsight, same rule as corridor.entry_label
                run, seen, hit = 0, 0, False
                for f in range(t + ANN_STEP, t + int(1.5 * FPS) + 1, ANN_STEP):
                    q = sg.frame_rows(f).get(tid) if f < sg.n else None
                    if q is None:
                        continue
                    seen += 1
                    run = run + 1 if q[9] > 0.5 else 0
                    if run >= 2:
                        hit = True
                        break
                s["obj_enter"][m] = 1.0 if hit else (0.0 if seen >= 4 else -1.0)
        s["path"] = np.nan_to_num(sg.path[t], nan=0.5).astype(np.float32)
        s["path_ok"] = np.isfinite(sg.path[t]).all(-1)
        s["speed"], s["horizon"], s["roll"] = np.float32(sg.speed[t]), np.float32(sg.horizon[t]), np.float32(sg.roll[t])
        s["brake"], s["decel"], s["brake_kind"] = sg.brake[t].astype(np.float32), np.float32(sg.decel[t]), np.float32(sg.brake_kind[t])
        r = sg.lat_row.get(t + END_STEP)
        s["has_latent"] = r is not None
        s["latent"] = sg.lat[r].astype(np.float32) if r is not None else np.zeros(sg.lat.shape[-1] if sg.lat.ndim == 2 else 1024, np.float32)
        return s

    def __getitem__(self, i):
        si, t = self.index[i]
        sg = self.segs[si]
        s = self.build(sg, t)
        if self.train:
            rng = np.random.default_rng((self.rng_seed * 1000003 + i + int(torch.randint(0, 2 ** 30, (1,)))) % (2 ** 32))
            if rng.random() < self.flip_p:
                flip_sample(s)
            if rng.random() < 0.8:
                z = float(rng.uniform(0.85, 1.0))
                crop_sample(s, z, float(rng.uniform(0, 1 - z)), float(rng.uniform(-0.06, 1 - z + 0.06)))
        s["path"] = np.where(s["path_ok"][:, None], s["path"], 0.5).astype(np.float32)
        s["horizon"] = np.float32(s["horizon"])
        s["obj_valid"] = s["obj_valid"].astype(bool)
        s["video"] = np.ascontiguousarray(s["video"])
        return s


def seg_meta(ann_path):
    return json.loads(str(np.load(ann_path)["meta"]))
