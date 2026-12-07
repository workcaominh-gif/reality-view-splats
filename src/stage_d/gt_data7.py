"""Run v7 dataset over the 'full1' shards (docs/full_shard_format.md; docs/v7_plan.md). WORLD_V7=1 must be set before world is imported.

Differences to gt_data.GTDataset (v6):
 * every frame with a 16-frame history and 3 s of future is a window (stride 1); the sampler gives every drive (Waymo), video or BDD photo-shard the same mass,
   the source mix is kept (SOURCE_MIX waymo,bdd_video,bdd_static), SIDE_FRAC of the Waymo mass goes to FRONT_LEFT / FRONT_RIGHT windows (train only);
 * Waymo 2-D boxes = human camera_box where there is one (matched to the LiDAR track by tid or IoU), LiDAR box2d otherwise; unmatched human boxes are 2-D-only objects;
 * classes: vehicle (generic) / pedestrian / cyclist / sign / light / cone_barrier; sub-types (car, truck_bus, motorbike, bicycle) only where known (Waymo: LiDAR-segmentation
   votes over the track; BDD: raw category); cone_barrier from camera-seg class 14 (exact) and LiDAR cones (positives only);
 * seg labels for Waymo from camera_segmentation (29 -> 20 classes), BDD seg as before; typed lanes; weather / time of day; object acceleration; pedestrian keypoints;
 * BDD brake from the IMU (BDD_IMU_BRAKE=1, see bdd_imu_check.py); the future latent target clip is frames t+1..t+16 (strictly after the input window).
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("WORLD_V7", "1")
import gt_data as G0  # noqa: E402
from world import FRAMES, FUT_T, H_IN, KP_N, LIGHT_C, MAXI, MAXO, MIN_POS_PX, NC, PATH_T, W_IN, WAYMO_CLS_OK  # noqa: E402

CONE_C = 5
SIDE_FRAC = float(os.environ.get("SIDE_FRAC", "0.25"))
BDD_IMU_BRAKE = os.environ.get("BDD_IMU_BRAKE", "1") == "1"
BDD_MOTION = os.environ.get("BDD_MOTION", "0") == "1"     # v7.1: BDD video forward speed (GPS) and yaw over 1 s (gyro on gravity; sign checked against GPS course)
MOTOR_AS = os.environ.get("MOTOR_AS", "vehicle")          # BDD 'motor' (+ its rider): 'vehicle' (Waymo TYPE_VEHICLE contains motorcycles) | 'cyclist'
LSEG_SEG = os.environ.get("LSEG_SEG", "1") == "1"         # projected LiDAR segmentation as a sparse seg target on frames without camera segmentation
WTYPE2CLS = {1: 0, 2: 1, 3: 3, 4: 2}                       # Waymo raw type -> v7 class: vehicle, pedestrian, sign, cyclist
W2S = np.full(32, 255, np.uint8)                           # Waymo camera-seg class -> our 20 ids (19 = cone)
for _k, _v in {2: 13, 3: 14, 4: 15, 5: 14, 6: 18, 7: 17, 8: 14, 9: 11, 10: 12, 11: 12, 14: 19, 15: 5, 17: 7, 18: 6, 19: 2, 20: 0, 21: 0, 22: 0, 23: 1, 24: 8, 25: 10, 26: 9}.items():
    W2S[_k] = _v
L2S = np.full(32, 255, np.uint8)                           # Waymo LiDAR-seg class -> ours
for _k, _v in {1: 13, 2: 14, 3: 15, 4: 14, 5: 12, 6: 12, 7: 11, 8: 7, 9: 6, 10: 5, 11: 19, 12: 18, 13: 17, 14: 2, 15: 8, 16: 8, 17: 1, 18: 0, 19: 0, 20: 9, 21: 1, 22: 1}.items():
    L2S[_k] = _v
LSUB = {1: 0, 2: 1, 3: 1, 4: 1, 13: 2, 5: 2, 12: 3, 6: 3}  # lidar-seg class -> sub-type (car, truck_bus, motorbike, bicycle)
WEATHER_W = {"sunny": 0, "rain": 2}
TOD_W = {"Day": 0, "Night": 1, "Dawn/Dusk": 2}
WEATHER_B = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 3}            # BDD weather index -> ours (6 undefined -> unknown)
CAMF = (".jpg", ".c2.jpg", ".c3.jpg")
HR_IMAGES = os.environ.get("HR_IMAGES", "0") == "1"       # 448x768 frames: real HR sidecar (<stem>.hr.jpg, gt_hr_images.py) when present, else the 224x384 frame up-sampled 2x (bilinear)
HRF = (".hr.jpg", ".hr.c2.jpg", ".hr.c3.jpg")
KP_OLD2CANON = {0: 0, 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 12, 8: 13, 9: 14}   # canonical slot <- old packed slot (old slot = Waymo type - 1)
HRK = ("jpg_off_hr", "c2_jpg_off_hr", "c3_jpg_off_hr")
_BIG = {}


def big(path, key):
    """lazy per-worker cache of the big npz members (camera / lidar segmentation, per-camera depth)"""
    k = (str(path), key)
    if k not in _BIG:
        if len(_BIG) > 12:
            _BIG.pop(next(iter(_BIG)))
        _BIG[k] = np.load(path, allow_pickle=False)[key]
    return _BIG[k]


def iou1(a, b):
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


DYN_ON = os.environ.get("SPLAT_DYN", "1") == "1"
FUT3D = os.environ.get("FUTURE_3D", "0") == "1"           # v7e targets: future depth (+1 s LiDAR) and top-down occupancy now / +1 s (LiDAR boxes)
F3_STEPS = 10                                              # 1 s at 10 Hz
BEV_N, BEV_M = 50, 1.0                                     # same grid as world.BEV_N / BEV_M (camera frame: rows = forward 0..50 m, cols = lateral -25..25 m)
XCAM_ON = os.environ.get("SPLAT_XCAM", "1") == "1"
DYN_MAX = 16
DYN_V = 0.5                                               # m/s: a box moves when its world speed exceeds this (same threshold as G0.static_mask)
_CV = G0.CV_FROM_WAYMO


def dyn_defaults(NT):
    return dict(dok=np.bool_(False), dinv=np.tile(np.eye(4, dtype=np.float32), (DYN_MAX, 1, 1)), dhalf=np.full((DYN_MAX, 3), -1.0, np.float32),
                dD=np.tile(np.eye(4, dtype=np.float32), (NT, DYN_MAX, 1, 1)), dq=np.tile(np.array([1, 0, 0, 0], np.float32), (NT, DYN_MAX, 1)),
                dvalid=np.zeros((NT, DYN_MAX), bool), dmov=np.zeros(DYN_MAX, bool))


def box_pose(r):
    """objx row -> box-local -> vehicle 4x4 (columns x_v y_v z_v | L W H | heading = 4..10)"""
    c, s_ = np.cos(r[10]), np.sin(r[10])
    return np.array([[c, -s_, 0, r[4]], [s_, c, 0, r[5]], [0, 0, 1, r[6]], [0, 0, 0, 1]], np.float64)


def rot2quat(R):
    """3x3 rotation -> (w, x, y, z)"""
    t = np.trace(R)
    if t > 0:
        sq = np.sqrt(t + 1.0) * 2
        q = [0.25 * sq, (R[2, 1] - R[1, 2]) / sq, (R[0, 2] - R[2, 0]) / sq, (R[1, 0] - R[0, 1]) / sq]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        sq = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0, 0, 0, 0]
        q[0] = (R[k, j] - R[j, k]) / sq
        q[1 + i] = 0.25 * sq
        q[1 + j] = (R[j, i] + R[i, j]) / sq
        q[1 + k] = (R[k, i] + R[i, k]) / sq
    q = np.array(q, np.float64)
    return (q / np.linalg.norm(q)).astype(np.float32)


def box_ok(r):
    return r is not None and int(r[2]) in (1, 2, 4) and np.isfinite(r[4:11]).all() and (r[7:10] > 0.1).all()


def dyn_targets(sg, t, fs, rrel):
    """Boxes of frame t (nearest DYN_MAX, vehicle / pedestrian / cyclist) and, per target frame, the rigid motion of each box between t and f.
    D[k, j] maps a point of the source camera (OpenCV) to the source-camera point that the STATIC view matrix rrel[k] turns into the object's position at frame f:
    T_obj = CV inv(pose_f ext) (B_f B_t^-1) pose_t ext CV^-1, D = rrel^-1 T_obj. Returns the batch keys plus `_valid_tids` (per target the tids moved by a box)."""
    NT = len(fs)
    d = dyn_defaults(NT)
    d["_valid_tids"] = [set() for _ in range(NT)]
    rows = [r for r in sg.objx_rows(t).values() if box_ok(r) and r[4] > -3.0 and np.hypot(r[4], r[5]) < 90.0]
    rows.sort(key=lambda r: float(np.hypot(r[4], r[5])))
    rows = rows[:DYN_MAX]
    if not rows:
        return d
    P_t, ext = sg.pose[t].astype(np.float64), sg.ext.astype(np.float64)
    Pc_t = P_t @ ext
    for j, r in enumerate(rows):
        Bv = box_pose(r)                                                        # box-local -> vehicle_t
        M = _CV @ np.linalg.inv(ext) @ Bv                                       # box-local -> source camera (OpenCV)
        d["dinv"][j] = np.linalg.inv(M)
        d["dhalf"][j] = (r[7] / 2, r[8] / 2, r[9] / 2)
        d["dmov"][j] = np.hypot(r[11], r[12]) > DYN_V
        Bt_w = P_t @ Bv
        for k, f in enumerate(fs):
            rf = sg.objx_rows(f).get(int(r[1]))
            if f == t or not d["dmov"][j]:                                      # parked / static box: its Gaussians stay world-fixed (box jitter would only add noise)
                d["dvalid"][k, j] = True
                continue
            if not box_ok(rf):
                continue
            Bf_w = sg.pose[f].astype(np.float64) @ box_pose(rf)
            if np.linalg.norm(Bf_w[:3, 3] - Bt_w[:3, 3]) > 1.5 * np.hypot(r[11], r[12]) * abs(f - t) / sg.fps + 1.5:      # track jump / id swap: do not move
                continue
            T = _CV @ np.linalg.inv(sg.pose[f].astype(np.float64) @ ext) @ (Bf_w @ np.linalg.inv(Bt_w)) @ Pc_t @ np.linalg.inv(_CV)
            D = np.linalg.inv(rrel[k].astype(np.float64)) @ T
            if not np.isfinite(D).all():
                continue
            d["dD"][k, j], d["dq"][k, j], d["dvalid"][k, j] = D, rot2quat(D[:3, :3]), True
            if d["dmov"][j]:
                d["_valid_tids"][k].add(int(r[1]))
    d["dok"] = np.bool_(True)
    return d


def _grown(r, shape, grow):
    x1, y1, x2, y2 = [float(v) for v in r[3:7]]
    w, h = x2 - x1, y2 - y1
    x1, x2, y1, y2 = x1 - grow * w, x2 + grow * w, y1 - grow * h, y2 + grow * h
    return max(int(y1 * shape[0]), 0), int(np.ceil(y2 * shape[0])), max(int(x1 * shape[1]), 0), int(np.ceil(x2 * shape[1]))


def static_mask_dyn(sg, frames, moved, shape=None, v_thr=0.5, grow=0.12):
    """G0.static_mask, except moving objects whose box moves the Gaussians (tid in `moved`: box in both frames) are not masked out any more"""
    shape = shape or (G0.R_H, G0.R_W)
    m = np.ones(shape, np.uint8)
    for f in frames:
        for tid, r in sg.frame_rows(f).items():
            if int(r[2]) in (5, 6) or (np.isfinite(r[18]) and r[18] <= v_thr) or tid in moved:
                continue
            y1, y2, x1, x2 = _grown(r, shape, grow)
            m[y1:y2, x1:x2] = 0
    return m


def dyn_region(sg, f, moved, shape=None, grow=0.0):
    """1 inside the 2-D boxes (frame f) of the moving objects the Gaussians follow"""
    shape = shape or (G0.R_H, G0.R_W)
    m = np.zeros(shape, np.uint8)
    for tid, r in sg.frame_rows(f).items():
        if tid in moved:
            y1, y2, x1, x2 = _grown(r, shape, grow)
            m[y1:y2, x1:x2] = 1
    return m


class Seg7(G0.Seg):
    def __init__(self, ann_path, thr):
        super().__init__(ann_path, thr)
        z = np.load(ann_path, allow_pickle=False)
        zf = z.files
        meta = json.loads(str(z["meta"]))
        self.name = self.ann_path.name[:-8]
        self.full = "objx" in zf
        self.objx = z["objx"] if self.full else None
        self.objx_off = z["objx_off"] if self.full else None
        self.waymo = self.source.startswith("waymo")
        self.cam_ok = [os.path.exists(str(self.ann_path)[:-8] + e) for e in CAMF] if self.waymo else [True]
        self.joff = [self.jpg_off] + ([z[f"c{c}_jpg_off"] for c in (2, 3)] if (self.waymo and "c2_jpg_off" in zf) else [])
        if self.waymo and self.full:
            self.cam_ext, self.cam_K = z["cam_ext"], z["cam_K"]
            self.b2, self.cb = z["box2d"], z["cbox"]
            self.b2_off = np.searchsorted(self.b2[:, 0], np.arange(self.n + 1)) if len(self.b2) else np.zeros(self.n + 1, np.int64)
            self.cb_off = np.searchsorted(self.cb[:, 0], np.arange(self.n + 1)) if len(self.cb) else np.zeros(self.n + 1, np.int64)
            self.kpm, self.kp = z["kp_cam_meta"], z["kp_cam"]
            if "kp_layout" not in zf and len(self.kp):           # pre-24/11 packs: slot = Waymo type - 1 -> canonical slots (right hip/knee/ankle, forehead, head were dropped: nan)
                old_, self.kp = self.kp, np.full_like(self.kp, np.nan)
                for c_, s_ in KP_OLD2CANON.items():
                    self.kp[:, c_] = old_[:, s_]
            self.cseg_idx = z["cseg_idx"] if len(z["cseg_idx"]) else np.zeros((0, 2), np.int32)
            self.lseg_frames = z["lseg_frames"]
            st = meta.get("stats", {})
            self.scene = np.array([WEATHER_W.get(str(st.get("weather", "")).lower(), -1), TOD_W.get(str(st.get("time_of_day", "")), -1)], np.int64)
            self.ego_acc = np.zeros(self.n, np.float32)
            self.ego_acc[2:] = (self.speed[2:] - self.speed[:-2]) / 0.2
        else:
            self.scene = np.full(2, -1, np.int64)
        self.has_depth_all = "depth_all" in zf
        self.tags = z["tags"] if "tags" in zf else None
        self.lane_cat = z["lane_cat"] if "lane_cat" in zf else None
        self._sub = None
        if self.source.startswith("bdd") and not self.static and BDD_IMU_BRAKE and "vimu_acc" in zf:
            self.acc = self._imu_acc(z)
        self.bdd_mo = self._imu_motion(z) if (BDD_MOTION and self.source.startswith("bdd") and not self.static and "vimu_gyr" in zf) else None

    def _imu_motion(self, z):
        """-> n x 2 (forward m, yaw rad left-positive, over the 1 s ending at each frame); nan where unlabelled. A video whose gyro yaw disagrees with the
        GPS course (|r| < 0.6 on moving, turning stretches) gets forward distance only."""
        acc, gyr, gps, ts = (z[k].astype(np.float64) for k in ("vimu_acc", "vimu_gyr", "vimu_gps", "ts"))
        out = np.full((self.n, 2), np.nan, np.float32)
        if len(gps) < 8 or len(acc) < 200 or len(gyr) < 200:
            return out
        gps = gps[np.isfinite(gps[:, 3]) & (gps[:, 3] >= 0)]
        if len(gps) < 8:
            return out
        tq = ts[:, None] - 1.0 + np.linspace(0, 1, 11)[None]
        inside = (tq[:, 0] >= gps[0, 0] - 0.5) & (ts <= gps[-1, 0] + 0.5)
        out[inside, 0] = np.interp(tq, gps[:, 0], gps[:, 3]).mean(1)[inside]
        g = acc[:, 1:4].mean(0)
        rate = gyr[:, 1:4] @ (g / (np.linalg.norm(g) + 1e-9))
        cum = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(gyr[:, 0]))])
        c = gps[np.isfinite(gps[:, 4]) & (gps[:, 4] >= 0) & (gps[:, 3] > 3)]
        if len(c) < 8:
            return out
        dc = (np.diff(c[:, 4]) + 180) % 360 - 180                      # course: clockwise degrees
        dt = np.diff(c[:, 0])
        m = dt < 2.5
        gy = np.interp(c[1:, 0], gyr[:, 0], cum) - np.interp(c[:-1, 0], gyr[:, 0], cum)
        left = -np.radians(dc)
        if m.sum() < 6 or np.std(left[m]) < 0.02 or np.std(gy[m]) < 1e-6:
            return out
        r = np.corrcoef(gy[m], left[m])[0, 1]
        if abs(r) >= 0.6:
            ok = inside & (ts - 1.0 >= gyr[0, 0]) & (ts <= gyr[-1, 0])
            out[ok, 1] = (np.sign(r) * (np.interp(ts, gyr[:, 0], cum) - np.interp(ts - 1.0, gyr[:, 0], cum)))[ok]
        return out

    # ---- BDD brake from the IMU (the IMU-vs-GPS agreement is in bdd_imu_check.py)
    def _imu_acc(self, z):
        acc, gps, ts = z["vimu_acc"].astype(np.float64), z["vimu_gps"].astype(np.float64), z["ts"].astype(np.float64)
        out = np.full(self.n, np.nan, np.float32)
        if len(acc) < 200 or len(gps) < 8:
            return out
        a = acc[:, 1:4]
        g = a.mean(0)
        a, g = a * (9.80665 if np.linalg.norm(g) < 2 else 1.0), g * (9.80665 if np.linalg.norm(g) < 2 else 1.0)
        gh = g / (np.linalg.norm(g) + 1e-9)
        lin = a - g[None]
        lin = lin - (lin @ gh)[:, None] * gh[None]
        fwd = np.linalg.svd(lin - lin.mean(0), full_matrices=False)[2][0]
        k = max(1, int(round(1.0 / max(np.median(np.diff(acc[:, 0])), 1e-3))))
        lon = np.interp(ts, acc[:, 0], np.convolve(lin @ fwd, np.ones(k) / k, mode="same"))
        v = np.interp(ts, gps[:, 0], gps[:, 3])
        ag = (np.interp(ts + 1.0, gps[:, 0], gps[:, 3]) - np.interp(ts - 1.0, gps[:, 0], gps[:, 3])) / 2.0
        m = v > 2.0
        if m.sum() < 10 or np.corrcoef(lon[m], ag[m])[0, 1] < 0.5:      # sign from GPS; a video whose IMU does not agree is left unlabelled
            if m.sum() >= 10 and np.corrcoef(lon[m], ag[m])[0, 1] < -0.5:
                lon = -lon
            else:
                return out
        out[:] = (-lon).astype(np.float32)                             # decel positive, as Seg.acc
        return out

    def objx_rows(self, f):
        if not self.full or not 0 <= f < self.n:
            return {}
        r = self.objx[self.objx_off[f]:self.objx_off[f + 1]]
        return {int(x[1]): x for x in r}

    def track_sub(self):
        """tid -> sub-type from LiDAR-segmentation votes of the points inside the track's projected boxes (Waymo); only tracks with >= 40 labelled points get one"""
        if self._sub is not None:
            return self._sub
        self._sub = {}
        if not (self.waymo and self.full and len(self.lseg_frames)):
            return self._sub
        ls = big(self.ann_path, "lseg_cls")
        votes = {}
        for k, f in enumerate(self.lseg_frames):
            rows = self.b2[self.b2_off[f]:self.b2_off[f + 1]]
            for r in rows:
                if int(r[8]) not in (1, 4) or r[7] < 0.5:
                    continue
                c = int(r[2]) - 1
                if c > 4:
                    continue
                x1, y1, x2, y2 = (np.clip(r[3:7], 0, 1) * np.array([192, 112, 192, 112])).astype(int)
                cut = ls[k, c, y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)].ravel()
                cut = cut[cut != 255]
                for cl, n in zip(*np.unique(cut, return_counts=True)):
                    if int(cl) in LSUB:
                        votes.setdefault(int(r[1]), {}).setdefault(LSUB[int(cl)], 0)
                        votes[int(r[1])][LSUB[int(cl)]] += int(n)
        for tid, d in votes.items():
            if sum(d.values()) >= 40:
                self._sub[tid] = max(d, key=d.get)
        return self._sub

    def proj_cam(self, q, cam):
        pc = np.linalg.inv(self.cam_ext[cam]) @ np.append(q, 1.0)
        if pc[0] < 2.0:
            return None
        fu, fv, cu, cv = self.cam_K[cam]
        return np.array([(cu - fu * pc[1] / pc[0]) / W_IN, (cv - fv * pc[2] / pc[0]) / H_IN], np.float32)


def comps(mask, min_px=2, grow=0):
    """binary mask -> list of (x1,y1,x2,y2) pixel boxes of connected components"""
    if grow:
        mask = cv2.dilate(mask, np.ones((grow, grow), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(x, y, x + w, y + h) for x, y, w, h, a in st[1:] if w >= min_px and h >= min_px]


class GT7Dataset(torch.utils.data.Dataset):
    def __init__(self, dirs, train=True, thr=1.5, flip_p=0.5, latent=True, render=False, cams=None, **_):
        self.train, self.flip_p, self.thr, self.latent, self.render = train, flip_p, thr, latent, render
        self.segs, self.index = [], []
        for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
            for p in sorted(Path(d).glob("*.ann.npz")):
                jp = p.with_name(p.name.replace(".ann.npz", ".jpg"))
                if not jp.exists():                                            # waterfall: .ann.npz is written last by the packers, but be safe
                    continue
                try:
                    self.segs.append(Seg7(p, thr))
                except Exception as e:  # noqa: BLE001  (half-copied shard: skip, it joins next epoch)
                    print("skip shard", p.name, repr(e), flush=True)
        w, grp, bpos, drive = [], [], [], []
        cams = cams if cams is not None else ((0, 1, 2) if train else (0,))
        self.cam_list = cams
        for si, sg in enumerate(self.segs):
            g = 1 + int(sg.static) if sg.source.startswith("bdd") else 0
            rng_t = range(sg.n) if sg.static else range(FRAMES - 1, sg.n - 3 * sg.fps - 1)
            cl = [c for c in cams if c < len(sg.joff) and sg.cam_ok[min(c, len(sg.cam_ok) - 1)]] if sg.waymo and sg.full else [0]
            for c in cl:
                for t in rng_t:
                    pos = bool((self.brake(sg, t)[0][1:] == 1).any()) if c == 0 else False
                    self.index.append((si, t, c))
                    w.append((1.0 + G0.BRAKE_OVERSAMPLE * float(pos)) * (SIDE_FRAC if c else 1.0 - (SIDE_FRAC if len(cl) > 1 else 0.0)))
                    grp.append(g)
                    bpos.append(pos)
                    drive.append(si)
        self.weights, self.group, self.brake_pos, drive = np.array(w, np.float64), np.array(grp, np.int64), np.array(bpos, bool), np.array(drive, np.int64)
        # equal mass per drive inside each source, then the source mix
        if len(w):
            for si in np.unique(drive):
                m = drive == si
                self.weights[m] /= self.weights[m].sum()
            mix = np.array([float(v) for v in os.environ.get("SOURCE_MIX", "0.5,0.15,0.35").split(",")], np.float64)
            present = [g for g in range(3) if (self.group == g).any()]
            for g in present:
                m = self.group == g
                self.weights[m] *= (mix[g] / sum(mix[q] for q in present)) / self.weights[m].sum()
            self.weights *= len(self.weights)
        names = ("waymo", "bdd_video", "bdd_static")
        self.source_info = {names[g]: dict(windows=int((self.group == g).sum()), mass=round(float(self.weights[self.group == g].sum() / max(self.weights.sum(), 1e-9)), 3),
                                           brake_pos=int(self.brake_pos[self.group == g].sum())) for g in range(3) if (self.group == g).any()}
        self.drawn = np.zeros(len(self.index), bool)

    def brake(self, sg, t):
        if sg.source.startswith("bdd"):
            if sg.static or not (BDD_IMU_BRAKE and np.isfinite(sg.acc[t:t + 2 * sg.fps + 1]).all() and len(sg.acc[t:t + 2 * sg.fps + 1]) == 2 * sg.fps + 1):
                return np.full(3, -1, np.float32), np.float32("nan"), np.float32(-1)
            G0.BDD_BRAKE = True
            try:
                b, d, k = G0.GTDataset.brake(self, sg, t)
            finally:
                G0.BDD_BRAKE = False
            return b, d, np.float32(-1)
        return G0.GTDataset.brake(self, sg, t)

    __len__ = G0.GTDataset.__len__

    def sampler(self, n=None):
        return torch.utils.data.WeightedRandomSampler(torch.as_tensor(self.weights), n or len(self), replacement=True)

    @staticmethod
    def hr_src(sg, cam):
        """-> (path, offsets) of the HR sidecar for this camera, or None (HR_IMAGES off / not backfilled yet)"""
        if not HR_IMAGES:
            return None
        c = sg.__dict__.setdefault("_hr", {})
        if cam not in c:
            base, c[cam] = str(sg.ann_path)[:-8], None
            try:
                z = np.load(base + ".hr.npz", allow_pickle=False)
                if HRK[cam] in z.files and os.path.exists(base + HRF[cam]):
                    c[cam] = (base + HRF[cam], z[HRK[cam]])
            except Exception:  # noqa: BLE001  (no marker yet: fall back to up-sampling)
                pass
        return c[cam]

    @staticmethod
    def _dec(buf, hr):
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if HR_IMAGES and not hr:
            im = cv2.resize(im, (2 * im.shape[1], 2 * im.shape[0]), interpolation=cv2.INTER_LINEAR)   # same as the encoder-side bilinear 2x, so batches have one shape
        return im

    def read_clip(self, sg, t, cam=0):
        src = self.hr_src(sg, cam)
        if sg.static:
            if src is None and not HR_IMAGES:
                return G0.GTDataset.read_clip(self, sg, t)
            path, off = src if src else (str(sg.jpg), sg.jpg_off)
            with open(path, "rb") as f:
                f.seek(int(off[t]))
                buf = f.read(int(off[t + 1]) - int(off[t]))
            return np.repeat(self._dec(buf, src is not None)[None], FRAMES, 0)
        path, off = src if src else (str(sg.ann_path)[:-8] + CAMF[cam], sg.joff[cam])
        a, b = int(off[t - FRAMES + 1]), int(off[t + 1])
        with open(path, "rb") as f:
            f.seek(a)
            buf = f.read(b - a)
        out = []
        for i in range(t - FRAMES + 1, t + 1):
            lo, hi = int(off[i]) - a, int(off[i + 1]) - a
            out.append(self._dec(buf[lo:hi], src is not None))
        return np.stack(out)

    # ------------------------------------------------------------------ objects
    def waymo_objects(self, sg, t, cam):
        """-> list of dict (positives candidates) for one Waymo frame / camera"""
        objs, ox = [], sg.objx_rows(t)
        F = sg.fps
        c1 = cam + 1
        rows2 = sg.b2[sg.b2_off[t]:sg.b2_off[t + 1]]
        rows2 = rows2[rows2[:, 2] == c1]
        crow = sg.cb[sg.cb_off[t]:sg.cb_off[t + 1]]
        crow = crow[crow[:, 1] == c1]
        sub = sg.track_sub()
        Ti = np.linalg.inv(sg.pose[t])
        Rv = sg.pose[t][:3, :3]
        px = lambda b: max((b[2] - b[0]) * W_IN, (b[3] - b[1]) * H_IN)  # noqa: E731
        used_c = set()
        for r2 in rows2:
            tid, wt = int(r2[1]), int(r2[8])
            r = ox.get(tid)
            if wt not in WTYPE2CLS or r is None or r[17] < 3 or r2[7] < 0.3:
                continue
            box = np.clip(r2[3:7], 0, 1)
            if (box[2] - box[0]) * W_IN <= 3 or (box[3] - box[1]) * H_IN <= 3:
                continue
            cls = WTYPE2CLS[wt]
            ci, best = -1, 0.0
            for j, cr in enumerate(crow):                                       # human box of the same object
                if j in used_c or int(cr[4]) != wt:
                    continue
                v = 2.0 if int(cr[3]) == tid else iou1(box, np.clip(cr[5:9], 0, 1))
                if v > best and (v == 2.0 or v > 0.4):
                    best, ci = v, j
            o = dict(tid=tid, cls=cls, box=box.astype(np.float32), cidx=-1)
            if ci >= 0:
                used_c.add(ci)
                o["box"] = np.clip(crow[ci][5:9], 0, 1).astype(np.float32)
                o["cidx"] = int(crow[ci][2])
            o["sub"] = sub.get(tid, -1) if cls in (0, 2) else -1
            pv = np.array([r[4], r[5], r[6]])
            if cam == 0:
                o.update(dist=r[27], lat=r[28], z=r[6], dims=r[7:10], hd=r[10], vel=(r[24], r[25], r[26]))
                rng = max(float(np.hypot(r[4], r[5])), 1.0)
                o["loom"] = float(np.clip(-(r[4] * r[24] + r[5] * (-r[25])) / rng, -3, 3))
                fut, f3, en = np.full((len(FUT_T), 4), np.nan, np.float32), np.full((len(FUT_T), 2), np.nan, np.float32), -1.0
                for k, T in enumerate(FUT_T):
                    f = t + int(round(T * F))
                    q = sg.objx_rows(f).get(tid)
                    if q is None:
                        continue
                    rr = sg.b2[sg.b2_off[f]:sg.b2_off[f + 1]]
                    rr = rr[(rr[:, 2] == 1) & (rr[:, 1] == tid)]
                    if len(rr):
                        fut[k] = np.clip(rr[0][3:7], 0, 1)
                    qc = Ti @ (sg.pose[f] @ np.array([q[4], q[5], q[6], 1.0]))
                    f3[k] = (qc[0] - r[4], -qc[1] + r[5])
                o["fut"], o["fut3d"] = fut, f3
                if r[23] == 0:
                    seen, hits = 0, []
                    for f in range(t + 1, t + int(1.5 * F) + 1):
                        q = sg.objx_rows(f).get(tid)
                        if q is not None and q[23] >= 0:
                            seen += 1
                            hits.append(q[23] > 0.5)
                    en = 1.0 if any(hits[i] and hits[i + 1] for i in range(len(hits) - 1)) else (0.0 if seen >= 8 else -1.0)
                o["enter"] = en
            else:                                                                 # side camera: only camera-frame range / lateral, size, class
                pc = np.linalg.inv(sg.cam_ext[cam]) @ np.append(pv, 1.0)
                o.update(dist=pc[0], lat=-pc[1], dims=r[7:10])
            av = Rv.T @ r[14:17]
            o["acc"] = np.array([av[0], -av[1], av[0] - sg.ego_acc[t], -av[1]], np.float32)
            objs.append(o)
        for j, cr in enumerate(crow):                                           # human boxes with no LiDAR object: 2-D only
            wt = int(cr[4])
            if j in used_c or wt not in WTYPE2CLS or cr[9] < 0.3:
                continue
            box = np.clip(cr[5:9], 0, 1).astype(np.float32)
            if (box[2] - box[0]) * W_IN <= 3 or (box[3] - box[1]) * H_IN <= 3:
                continue
            objs.append(dict(tid=-1, cls=WTYPE2CLS[wt], box=box, cidx=int(cr[2]), sub=-1))
        # keypoints (pedestrians): by camera-object index, else by lidar tid
        if len(sg.kpm):
            sel = np.where((sg.kpm[:, 0] == t) & (sg.kpm[:, 1] == c1))[0]
            for o in objs:
                if o["cls"] != 1:
                    continue
                for i in sel:
                    if (o["cidx"] >= 0 and sg.kpm[i, 2] == o["cidx"]) or (o["tid"] >= 0 and sg.kpm[i, 3] == o["tid"]):
                        k = sg.kp[i]
                        ok = np.isfinite(k[:, 0]) & np.isfinite(k[:, 1]) & (k[:, 2] == 0)
                        b = o["box"]
                        u, v = (k[:, 0] - b[0]) / max(b[2] - b[0], 1e-4), (k[:, 1] - b[1]) / max(b[3] - b[1], 1e-4)
                        o["kp"] = np.where(ok[:, None] & (u > -0.2)[:, None] & (u < 1.2)[:, None], np.stack([u, v], -1), np.nan).astype(np.float32)
                        break
        del px
        return objs

    def cones(self, sg, t, cam):
        """-> (boxes in 0..1, camera-labelled flag). camera class 14 is exact (negatives allowed); LiDAR cones add positives only"""
        c1 = cam + 1
        boxes, cam_lab = [], False
        k = np.where((sg.cseg_idx[:, 0] == t) & (sg.cseg_idx[:, 1] == c1))[0] if len(sg.cseg_idx) else []
        if len(k):
            cam_lab = True
            m = (big(sg.ann_path, "cseg_sem")[int(k[0])] == 14).astype(np.uint8)
            boxes += [(x1 / W_IN, y1 / H_IN, x2 / W_IN, y2 / H_IN) for x1, y1, x2, y2 in comps(m, 2, 5)]
        kf = np.where(sg.lseg_frames == t)[0]
        if len(kf):
            m = (big(sg.ann_path, "lseg_cls")[int(kf[0]), cam] == 11).astype(np.uint8)
            for x1, y1, x2, y2 in comps(m, 2, 5):
                b = (x1 / 192, y1 / 112, x2 / 192, y2 / 112)
                if not any(iou1(b, c) > 0.2 for c in boxes):
                    boxes.append(b)
        return boxes, cam_lab

    def bdd_objects(self, sg, t):
        rows = sg.objx[sg.objx_off[t]:sg.objx_off[t + 1]] if sg.objx is not None else np.zeros((0, 12), np.float32)
        cat = lambda r: int(r[2])  # noqa: E731
        riders = [r for r in rows if cat(r) == 9]
        bikes = [r for r in rows if cat(r) in (5, 6)]
        used, objs, ign = set(), [], []
        for r in riders:
            best, bj = 0.0, None
            for j, b in enumerate(bikes):
                if j in used:
                    continue
                ix, iy = max(0.0, min(r[6], b[6]) - max(r[4], b[4])), max(0.0, min(r[7], b[7]) - max(r[5], b[5]))
                ov = ix * iy / max((b[6] - b[4]) * (b[7] - b[5]), 1e-9)
                if ov > 0.3 and ov > best:
                    best, bj = ov, j
            if bj is None:
                objs.append(dict(cls=2, box=r[4:8].astype(np.float32), sub=-1, tid=-1))
                continue
            used.add(bj)
            b = bikes[bj]
            box = np.array([min(r[4], b[4]), min(r[5], b[5]), max(r[6], b[6]), max(r[7], b[7])], np.float32)
            moto = cat(b) == 6
            objs.append(dict(cls=0 if (moto and MOTOR_AS == "vehicle") else 2, box=box, sub=2 if moto else 3, tid=-1))
        for j, b in enumerate(bikes):
            if j in used:
                continue
            if cat(b) == 6:
                objs.append(dict(cls=0 if MOTOR_AS == "vehicle" else 2, box=b[4:8].astype(np.float32), sub=2, tid=-1))
            else:
                ign.append(b[4:8].astype(np.float32))                                   # a bicycle without a rider: ignore region
        for r in rows:
            c = cat(r)
            if c in (0, 1, 2, 3):
                objs.append(dict(cls=0, box=r[4:8].astype(np.float32), sub={0: 0, 1: 1, 2: 1, 3: -1}[c], tid=-1))
            elif c == 4:
                objs.append(dict(cls=1, box=r[4:8].astype(np.float32), sub=-1, tid=-1))
            elif c == 7:
                objs.append(dict(cls=3, box=r[4:8].astype(np.float32), sub=-1, tid=-1))
            elif c == 8:
                objs.append(dict(cls=LIGHT_C, box=r[4:8].astype(np.float32), sub=-1, tid=-1, attr=int(max(r[11], 0))))
        for o in objs:
            o["box"] = np.clip(o["box"], 0, 1)
        return [o for o in objs if (o["box"][2] - o["box"][0]) * W_IN > 1.5 and (o["box"][3] - o["box"][1]) * H_IN > 1.5], ign

    # ------------------------------------------------------------------ sample
    def build(self, sg, t, cam=0, video=None):
        nan = np.float32("nan")
        M = MAXO
        s = dict(video=video if video is not None else self.read_clip(sg, t, cam))
        s.update(obj_valid=np.zeros(M, bool), obj_box=np.zeros((M, 4), np.float32), obj_cls=np.zeros(M, np.int64),
                 obj_dist=np.full(M, nan, np.float32), obj_lat=np.full(M, nan, np.float32), obj_fut=np.full((M, len(FUT_T), 4), nan, np.float32),
                 obj_enter=np.full(M, -1, np.float32), obj_loom=np.full(M, nan, np.float32), obj_z=np.full(M, nan, np.float32),
                 obj_dims=np.full((M, 3), nan, np.float32), obj_hd=np.full(M, nan, np.float32), obj_vel=np.full((M, 3), nan, np.float32),
                 obj_fut3d=np.full((M, len(FUT_T), 2), nan, np.float32), obj_attr=np.full(M, -1, np.int64), obj_sub=np.full(M, -1, np.int64),
                 obj_acc=np.full((M, 4), nan, np.float32), obj_kp=np.full((M, KP_N, 2), nan, np.float32))
        s["det_ok"] = np.bool_(sg.det_ok[t])
        s["lat_ok"] = np.bool_(not sg.static and t + FRAMES < sg.n)
        s["cam_id"] = np.int64(cam)
        s["scene"] = sg.scene.copy()
        if sg.tags is not None and sg.static and sg.tags[t][0] >= 0:
            s["scene"] = np.array([WEATHER_B.get(int(sg.tags[t][0]), -1), {0: 0, 1: 1, 2: 2}.get(int(sg.tags[t][2]), -1)], np.int64)
        cls_ok = np.ones(NC, bool) if not sg.waymo else np.array(WAYMO_CLS_OK, bool)
        ign = []
        if sg.waymo and sg.full:
            objs = self.waymo_objects(sg, t, cam)
            cb, lab = self.cones(sg, t, cam)
            cls_ok[CONE_C] = lab
            objs += [dict(tid=-1, cls=CONE_C, box=np.clip(np.array(b, np.float32), 0, 1), sub=-1, cidx=-1) for b in cb]
        elif sg.waymo:                                                          # old-format shard: only the compat rows (front)
            objs = []
            for r in sg.obj[sg.obj_off[t]:sg.obj_off[t + 1]]:
                objs.append(dict(tid=int(r[1]), cls={1: 0, 3: 1, 4: 2, 5: 3}.get(int(r[2]), -1), box=r[3:7], sub=-1, dist=r[7], lat=r[8], z=r[11], dims=r[14:17], hd=r[17], vel=(r[12], r[13], r[19])))
            objs = [o for o in objs if o["cls"] >= 0]
        else:
            objs, ign = self.bdd_objects(sg, t) if sg.static else ([], [])
            ign = list(ign)
            cls_ok[CONE_C] = False
        px = lambda b: max((b[2] - b[0]) * W_IN, (b[3] - b[1]) * H_IN)  # noqa: E731
        area = lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1])  # noqa: E731
        pos = sorted([o for o in objs if px(o["box"]) >= MIN_POS_PX], key=area)
        pos, over = pos[:M], pos[M:]
        ign_boxes = sorted([o["box"] for o in over] + [o["box"] for o in objs if px(o["box"]) < MIN_POS_PX] + ign, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:MAXI]
        s["ign_box"], s["ign_valid"] = np.zeros((MAXI, 4), np.float32), np.zeros(MAXI, bool)
        for k, b in enumerate(ign_boxes):
            s["ign_box"][k], s["ign_valid"][k] = b, True
        s["cls_ok"] = cls_ok
        s["n_tiny"], s["n_over"] = np.int64(len(objs) - len(pos) - len(over)), np.int64(len(over))
        for m, o in enumerate(pos):
            s["obj_valid"][m], s["obj_box"][m], s["obj_cls"][m], s["obj_sub"][m] = True, o["box"], o["cls"], o.get("sub", -1)
            if "attr" in o:
                s["obj_attr"][m] = o["attr"]
            if "dist" in o:
                s["obj_dist"][m], s["obj_lat"][m] = o["dist"], o["lat"]
                s["obj_dims"][m] = o["dims"]
            if "z" in o:
                s["obj_z"][m], s["obj_hd"][m], s["obj_vel"][m] = o["z"], o["hd"], o["vel"]
                s["obj_loom"][m] = o["loom"]
                s["obj_fut"][m], s["obj_fut3d"][m], s["obj_enter"][m] = o["fut"], o["fut3d"], o["enter"]
            if "acc" in o:
                s["obj_acc"][m] = o["acc"]
            if "kp" in o:
                s["obj_kp"][m] = o["kp"]
        # ego (vehicle frame; independent of the camera)
        if sg.has_pose:
            F = sg.fps
            Ti = np.linalg.inv(sg.pose[t])
            K, ext = (sg.cam_K[cam], sg.cam_ext[cam]) if (sg.waymo and sg.full) else (sg.K, sg.ext)
            path = np.full((len(PATH_T), 2), np.nan, np.float32)
            p3 = np.full((len(PATH_T), 2), np.nan, np.float32)
            for i, T in enumerate(PATH_T):
                q = (Ti @ np.append(sg.pose[t + int(round(T * F))][:3, 3], 1.0))[:3]
                p3[i] = (q[0], -q[1])
                pc = np.linalg.inv(ext) @ np.append(q, 1.0)
                if pc[0] >= 2.0:
                    path[i] = [(K[2] - K[0] * pc[1] / pc[0]) / W_IN, (K[3] - K[1] * pc[2] / pc[0]) / H_IN]
            s["path"], s["path_ok"] = np.nan_to_num(path, nan=0.5).astype(np.float32), np.isfinite(path).all(-1) & (np.abs(path - 0.5) < 1.5).all(-1)
            s["path3"], s["path3_ok"] = np.nan_to_num(p3), np.bool_(True)
            T0 = np.linalg.inv(sg.pose[t - F]) @ sg.pose[t]
            s["motion"], s["motion_ok"] = np.concatenate([T0[:3, 3], G0.euler(T0[:3, :3])]).astype(np.float32), np.bool_(True)
        else:
            s["path"], s["path_ok"] = np.full((len(PATH_T), 2), 0.5, np.float32), np.zeros(len(PATH_T), bool)
            s["path3"], s["path3_ok"], s["motion"], s["motion_ok"] = np.zeros((len(PATH_T), 2), np.float32), np.bool_(False), np.zeros(6, np.float32), np.bool_(False)
        if BDD_MOTION:                          # per-component motion labels: Waymo pose = all six; BDD video = forward (GPS) + yaw (gyro)
            s["motion_w"] = np.ones(6, np.float32)
            mo = getattr(sg, "bdd_mo", None)
            if not sg.has_pose and mo is not None and t >= sg.fps and np.isfinite(mo[t, 0]):
                w_ = np.array([1, 0, 0, 0, 0, np.isfinite(mo[t, 1])], np.float32)
                s["motion"] = np.array([mo[t, 0], 0, 0, 0, 0, np.nan_to_num(mo[t, 1])], np.float32)
                s["motion_w"], s["motion_ok"] = w_, np.bool_(True)
        # focal (fu / frame width): exact on Waymo (per camera); BDD has no calibration -> nan (not trained)
        s["focal"] = np.float32(sg.cam_K[cam][0] / W_IN) if (sg.waymo and sg.full) else np.float32(nan)
        # depth
        if sg.waymo and sg.full:
            s["depth"] = big(sg.ann_path, "depth_all")[t, cam].astype(np.float32) if sg.has_depth_all else sg.depth[t].astype(np.float32)
        else:
            s["depth"] = sg.depth[t].astype(np.float32) if sg.depth is not None else np.full((28, 48), nan, np.float32)
        if FUT3D:
            self.future3d(sg, t, cam, s)
        # seg / drivable / lane
        for k in ("seg", "drv", "lane"):
            lab = sg.lab[k]
            ok = lab is not None and bool(lab[1][t]) and not (k == "seg" and sg.waymo)
            s[k] = lab[0][t].copy() if ok else np.full((56, 96), 255 if k != "lane" else 0, np.uint8)
            s[k + "_ok"] = np.bool_(ok)
        if sg.waymo and sg.full:
            self.waymo_seg(sg, t, cam, s)
        if "drv_bin" not in s:
            s["drv_bin"], s["drvb_ok"] = np.full((56, 96), 255, np.uint8), np.bool_(False)
        s["lane_cat"] = sg.lane_cat[t].copy() if (sg.lane_cat is not None and s["lane_ok"]) else np.zeros((56, 96), np.uint8)
        hz, rl = (sg.horizon[t], sg.roll[t]) if cam == 0 else (nan, nan)
        s["speed"], s["horizon"], s["roll"] = np.float32(sg.speed[t]), np.float32(hz), np.float32(rl)
        s["brake"], s["decel"], s["brake_kind"] = self.brake(sg, t) if cam == 0 else self.brake(sg, t)
        s["has_latent"], s["latent"] = False, np.zeros(384, np.float32)
        if self.render:                                                           # Gaussian-splat targets: FRONT windows of Waymo only
            s.update(self.splat_pack(sg, t, cam))
        return s

    # ------------------------------------------------------------------ v7b splat targets: dynamic objects + cross-camera
    def read_one(self, sg, t, cam):
        """one frame of camera `cam` at 224x384 RGB (HR sidecar area-downsampled when HR_IMAGES and the sidecar exists, else the canvas jpg)"""
        src = self.hr_src(sg, cam)
        path, off = src if src else (str(sg.ann_path)[:-8] + CAMF[cam], sg.joff[cam])
        with open(path, "rb") as f:
            f.seek(int(off[t]))
            buf = f.read(int(off[t + 1]) - int(off[t]))
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if im.shape[:2] != (H_IN, W_IN):
            im = cv2.resize(im, (W_IN, H_IN), interpolation=cv2.INTER_AREA)
        return im

    def splat_pack(self, sg, t, cam):
        NT = len(G0.RT_OFFS)
        d = dict(rtgt=np.zeros((NT, G0.R_H, G0.R_W, 3), np.uint8), rmask=np.zeros((NT, G0.R_H, G0.R_W), np.uint8), rrel=np.tile(np.eye(4, dtype=np.float32), (NT, 1, 1)),
                 rK=np.array([100, 100, G0.R_W / 2, G0.R_H / 2], np.float32), rok=np.bool_(False), rinv=np.eye(3, dtype=np.float32), **dyn_defaults(NT),
                 xtgt=np.zeros((2, H_IN, W_IN, 3), np.uint8), xrel=np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)), xK=np.zeros((2, 4), np.float32), xok=np.zeros(2, bool),
                 rdyn=np.zeros((NT, G0.R_H, G0.R_W), np.uint8))
        if not (sg.waymo and cam == 0 and sg.has_pose):
            return d
        d.update(G0.render_targets(sg, t))
        if not sg.full:
            return d
        if DYN_ON:
            fs = [int(np.clip(t + o, 0, sg.n - 1)) for o in G0.RT_OFFS]
            d.update(dyn_targets(sg, t, fs, d["rrel"]))
            for k, f in enumerate(fs):
                d["rmask"][k] = static_mask_dyn(sg, {t, f}, d["_valid_tids"][k])
                d["rdyn"][k] = dyn_region(sg, f, d["_valid_tids"][k])
            d["rdyn"] &= d["rmask"]
        d.pop("_valid_tids", None)
        if XCAM_ON:
            for j, c in enumerate((1, 2)):
                if c < len(sg.joff) and sg.cam_ok[c] and t < len(sg.joff[c]) - 1:
                    try:
                        d["xtgt"][j] = self.read_one(sg, t, c)
                    except Exception:  # noqa: BLE001  (unreadable sidecar / jpg: skip this side camera)
                        continue
                    T = np.linalg.inv(sg.cam_ext[c]) @ sg.cam_ext[0]                       # front camera -> side camera at the same timestamp (Waymo axes)
                    d["xrel"][j] = G0.CV_FROM_WAYMO @ T @ np.linalg.inv(G0.CV_FROM_WAYMO)
                    d["xK"][j] = sg.cam_K[c]
                    d["xok"][j] = True
        return d

    def future3d(self, sg, t, cam, s):
        """v7e: s['fdepth'] [28,48] LiDAR depth this camera sees 1 s later (nan = none); s['occ'] [2,BEV_N,BEV_N] footprints of vehicles / pedestrians /
        cyclists at t and t+1 s in the camera frame at t; s['occ_mask'] = cells inside the camera's horizontal field of view; s['occ_ok']."""
        f = t + F3_STEPS
        s["fdepth"] = np.full((28, 48), np.nan, np.float32)
        s["occ"] = np.zeros((2, BEV_N, BEV_N), np.float32)
        s["occ_mask"] = np.zeros((BEV_N, BEV_N), np.uint8)
        s["occ_ok"] = np.bool_(False)
        if not (sg.waymo and sg.full and f < sg.n):
            return
        s["fdepth"] = (big(sg.ann_path, "depth_all")[f, cam] if sg.has_depth_all else sg.depth[f]).astype(np.float32)
        if not sg.has_pose:
            return
        to_cam = G0.CV_FROM_WAYMO @ np.linalg.inv(sg.cam_ext[cam])
        Ti = np.linalg.inv(sg.pose[t])
        for k, fr in enumerate((t, f)):
            T = to_cam @ Ti @ sg.pose[fr]                                         # vehicle(fr) -> camera(t), OpenCV axes
            for r in sg.objx_rows(fr).values():                                   # 3-D LiDAR boxes (objx layout: x y z | L W H | heading at 4..10)
                if not box_ok(r):
                    continue
                L_, W_ = r[7] / 2, r[8] / 2
                loc = np.array([[L_, W_, 0, 1], [L_, -W_, 0, 1], [-L_, -W_, 0, 1], [-L_, W_, 0, 1]], np.float64).T
                c = (T @ box_pose(r) @ loc)[[0, 2]]                                  # x (right), z (forward)
                poly = np.stack([c[1] / BEV_M, c[0] / BEV_M + BEV_N / 2], -1)        # (row, col) in cells
                if (poly[:, 0] < -2).all() or (poly[:, 0] > BEV_N + 2).all():
                    continue
                cv2.fillConvexPoly(s["occ"][k], np.round(poly[:, ::-1] * 8).astype(np.int32), 1.0, cv2.LINE_8, 3)   # cv2 wants (x=col, y=row); 3 fractional bits
        fu, _, cu, _ = [float(v) for v in sg.cam_K[cam]]
        zz, xx = np.meshgrid((np.arange(BEV_N) + 0.5) * BEV_M, (np.arange(BEV_N) + 0.5 - BEV_N / 2) * BEV_M, indexing="ij")
        u = cu + fu * xx / zz
        s["occ_mask"] = ((u > -0.05 * W_IN) & (u < 1.05 * W_IN) & (zz > 1.0)).astype(np.uint8)
        s["occ_ok"] = np.bool_(True)

    def waymo_seg(self, sg, t, cam, s):
        c1 = cam + 1
        k = np.where((sg.cseg_idx[:, 0] == t) & (sg.cseg_idx[:, 1] == c1))[0] if len(sg.cseg_idx) else []
        if len(k):
            sem = big(sg.ann_path, "cseg_sem")[int(k[0])]
            lab = W2S[np.minimum(sem[::4, ::4][:56, :96], 31)]
            cone = cv2.resize((sem == 14).astype(np.float32), (96, 56), interpolation=cv2.INTER_AREA) >= 0.08
            lab = np.where(cone, 19, lab).astype(np.uint8)
            s["seg"], s["seg_ok"] = lab, np.bool_(True)
            raw = sem[::4, ::4][:56, :96]                                           # Waymo drivable / lane-marking supervision from the camera segmentation
            db = np.where(np.isin(raw, (20, 21, 22)), 1, 0).astype(np.uint8)
            db[np.isin(raw, (0, 255, 27, 28))] = 255                                # undefined / padding / dynamic / static: unknown
            s["drv_bin"], s["drvb_ok"] = db, np.bool_(True)
            s["lane"], s["lane_ok"] = np.isin(raw, (21, 22)).astype(np.uint8), np.bool_(True)
        elif LSEG_SEG and (sg.lseg_frames == t).any():                         # sparse LiDAR-projected labels (112x192 -> 56x96 by stride 2)
            ls = big(sg.ann_path, "lseg_cls")[int(np.where(sg.lseg_frames == t)[0][0]), cam]
            sub = ls[::2, ::2]
            lab = np.where(sub == 255, 255, L2S[np.minimum(sub, 31)]).astype(np.uint8)
            if (lab != 255).sum() > 50:
                s["seg"], s["seg_ok"] = lab, np.bool_(True)

    def __getitem__(self, i):
        si, t, cam = self.index[i]
        sg = self.segs[si]
        s = self.build(sg, t, cam)
        if self.latent:                                                           # clip of frames t+1..t+16: strictly AFTER the input window (v6 used t+fps: 6 of 16 frames shared)
            s["fvideo"] = self.read_clip(sg, t + FRAMES, cam) if s["lat_ok"] else s["video"].copy()
        if self.train:
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 30, (1,))))
            G0.augment(s, rng, self.flip_p)
        s["video"] = np.ascontiguousarray(s["video"])
        if "fvideo" in s:
            s["fvideo"] = np.ascontiguousarray(s["fvideo"])
        for k in ("depth", "seg", "drv", "lane", "lane_cat", "drv_bin") + (("fdepth",) if FUT3D else ()):
            s[k] = np.ascontiguousarray(s[k])
        s["path3_ok"], s["motion_ok"] = np.bool_(s["path3_ok"]), np.bool_(s["motion_ok"])
        return s
