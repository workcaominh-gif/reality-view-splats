"""Reality view: a Tesla-FSD-style 3-D scene built ONLY from what the v5 world model already outputs (no new training).

  python reality_view.py --ckpt $G/v5/run/last.pt --waymo-val work/vw5 --seg 9243656068381062947 --tag city --out DIR [--fusions pred off pose]

Per frame (chase camera 8 m behind / 4 m above the car, looking forward; everything is in the Waymo vehicle frame: x forward, y left, z up):
  1  v5 Gaussian splats (one per 4x4 px of the last frame, centre = predicted depth along the ray) rasterised with gsplat from the chase camera;
  2  ego car = 3-D box at the origin;
  3  detected objects = 3-D boxes (predicted distance, lateral, z, L/W/H, heading) coloured by class, arrow = predicted absolute velocity (0.5 s),
     dot = predicted +1 s position;
  4  predicted ego path (path3, metres) as a ribbon on the ground;
  5  drivable area (green direct / orange alternative) and lane markings (white) projected onto the ground plane (camera ray / z = 0 using the
     calibrated mount `ext`, predicted drivable / lane maps, not LiDAR);
  6  text: predicted speed, P(hard brake within 1 s);
  insets: the real camera frame (top right) and a top-down view (orthographic gsplat render of the same splats + the same boxes).
Temporal fusion (--fusions): splats of the previous 1 s of frames (every 2nd frame) that fall OUTSIDE the current camera view are moved into the current
frame with the ego motion and drawn as well, so the street fills in beside / behind the car. `pred` = the model's own 6-DoF `motion` head
(1 s window, scaled linearly in time), `pose` = Waymo vehicle pose (reference only), `off` = current frame only. Splats on detected moving objects are dropped
from the PAST frames so they do not smear.
The first name in --fusions is the main video; the others are written as <tag>_fusion_<name>.mp4 and used for the comparison sheet.
"""
import argparse
import json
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
import gt_eval as E  # noqa: E402
import gt_render as R  # noqa: E402
import splat as S  # noqa: E402
import world as W  # noqa: E402
import pose_draw as PD  # noqa: E402

CV_FROM_WAYMO = G.CV_FROM_WAYMO
if W.V7:   # v7 classes: vehicle, pedestrian, cyclist, sign, light, cone_barrier (signs / lights are not 3-D objects)
    CLS_RGB = {0: (60, 170, 255), 1: (255, 215, 40), 2: (90, 230, 120), 5: (255, 120, 40)}
    OBJ_CLS, PED, MOVERS, CONE = (0, 1, 2, 5), 1, (0, 1, 2), 5
else:      # v5 / v6: motorbike, car, truck_bus, pedestrian, bicycle (+ sign, light)
    CLS_RGB = {0: (255, 150, 30), 1: (60, 170, 255), 2: (170, 120, 255), 3: (255, 215, 40), 4: (90, 230, 120)}
    OBJ_CLS, PED, MOVERS, CONE = (0, 1, 2, 3, 4), 3, (3, 4, 0), None
EGO_BOX = dict(x0=-1.1, x1=3.9, w=2.1, h=1.7)
BEV_X, BEV_Y, BEV_S = (-6.0, 40.0), (-10.0, 10.0), 14.0          # BEV inset: metres behind / ahead, left / right, px per metre
GRID = dict(xmin=-4.0, xmax=64.0, ymin=-24.0, ymax=24.0, res=0.1)    # ground raster (vehicle frame)
STATIC_MOVER_MPS = 1.0


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ geometry
def euler_to_R(e):
    r, p, y = e
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def T_from(t, e):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = euler_to_R(e), t
    return T


def rot_to_quat(R_):
    m = R_
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def qmul(a, b):
    """a [4] (w,x,y,z) times b [N,4]"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def look_at(pos, target):
    """vehicle frame -> OpenCV camera 4x4 (world -> camera)"""
    z = target - pos
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0, 0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.stack([x, y, z])
    V = np.eye(4)
    V[:3, :3], V[:3, 3] = Rm, -Rm @ pos
    return V


class Cam:
    def __init__(self, V, f, W_, H_):
        self.V, self.f, self.W, self.H = V, f, W_, H_
        self.K = np.array([[f, 0, W_ / 2], [0, f, H_ / 2], [0, 0, 1]], np.float64)

    def proj(self, P):
        """[N,3] vehicle-frame -> (uv [N,2], z [N])"""
        pc = P @ self.V[:3, :3].T + self.V[:3, 3]
        z = pc[:, 2]
        uv = np.stack([self.f * pc[:, 0] / np.maximum(z, 1e-3) + self.W / 2, self.f * pc[:, 1] / np.maximum(z, 1e-3) + self.H / 2], -1)
        return uv, z


def box_corners(c, L, Wd, Hh, yaw):
    """centre c [3] (vehicle frame), size L (along heading) W H -> 8 corners; bottom 0-3, top 4-7"""
    cx, sx = np.cos(yaw), np.sin(yaw)
    pts = []
    for dz in (-0.5, 0.5):
        for sl, sw in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            lx, ly = sl * L / 2, sw * Wd / 2
            pts.append([c[0] + cx * lx - sx * ly, c[1] + sx * lx + cx * ly, c[2] + dz * Hh])
    return np.array(pts)


FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


# ------------------------------------------------------------------ model pass
@torch.no_grad()
def infer_drive(model, sg, frames, ts, dev, bs=4):
    """one forward per window with the Gaussian head on: -> per-frame dict (gs on GPU, the rest numpy / lists)"""
    res = []
    for i in range(0, len(ts), bs):
        tb = ts[i:i + bs]
        clips = np.stack([frames[t - W.FRAMES + 1:t + 1] for t in tb])
        x = W.prep_video(torch.from_numpy(clips).to(dev), train=False)
        B = len(tb)
        rinv = torch.eye(3, device=dev)[None].repeat(B, 1, 1)
        Kt = torch.as_tensor(sg.K, dtype=torch.float32, device=dev)[None].repeat(B, 1)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out = model(x, src=torch.from_numpy(clips[:, -1]).to(dev), gcam=(rinv, Kt))
        gs = out.pop("gs")
        oc = {k: v.float().cpu() for k, v in out.items()}
        for b in range(B):
            dets = [d for d in W.decode_objects(oc, b, thr=0.35) if d["cls"] in OBJ_CLS]
            res.append(dict(gs=with_sky({k: v[b].clone() for k, v in gs.items() if k != "depth"}, oc, b), dets=dets, speed=float(oc["speed"][b]), horizon=float(oc["horizon"][b]),
                            brake=torch.sigmoid(oc["brake"][b]).numpy(), path3=oc["path3"][b].numpy(), motion=oc["motion"][b].numpy(),
                            drv=torch.softmax(oc["drv"][b], 0).numpy(), lane=torch.sigmoid(oc["lane"][b]).numpy()))
    return res


SKY_ID = 10            # cityscapes train id of "sky" in the seg head (v5-v7)
SKY_DIST = 250.0       # sky Gaussians are pushed onto a dome this far away
FAR_MAX = 150.0        # non-sky Gaussians between the 60 m cut and this go to the far layer (depth-proportional size, no 0.5 m cap)


def with_sky(gs, oc, b, thr=0.5):
    """adds gs['sky'] [N] bool: Gaussian sits on a pixel the seg head calls sky (seg upsampled to the Gaussian grid)"""
    if "seg" not in oc:
        return gs
    n = gs["means"].shape[0]
    gh = int(round((n * 56 / 96) ** 0.5))
    gw = n // gh
    p = torch.softmax(oc["seg"][b].float(), 0)[SKY_ID][None, None]
    p = torch.nn.functional.interpolate(p, size=(gh, gw), mode="bilinear", align_corners=False)[0, 0].reshape(-1)
    gs["sky"] = (p > thr).to(gs["means"].device)
    return gs


def moving_mask(r):
    """[N] bool: True = splat is on a detected object that moves (or may move): dropped from PAST frames in the fusion"""
    m = np.zeros(S.GS_H * S.GS_W, bool)
    ys, xs = np.divmod(np.arange(S.GS_H * S.GS_W), S.GS_W)
    cx, cy = (xs + 0.5) / S.GS_W, (ys + 0.5) / S.GS_H
    for d in r["dets"]:
        va = np.hypot(d["vel"][0] + r["speed"], d["vel"][1])
        if d["cls"] in MOVERS or va > STATIC_MOVER_MPS:
            b = d["box"]
            pw, ph = (b[2] - b[0]) * 0.1, (b[3] - b[1]) * 0.1
            m |= (cx > b[0] - pw) & (cx < b[2] + pw) & (cy > b[1] - ph) & (cy < b[3] + ph)
    return m


# ------------------------------------------------------------------ fusion
def rel_pred(motion, k):
    """veh(t-k) -> veh(t) from the predicted 1 s motion T0 = inv(P[t-10]) P[t] scaled linearly to k frames"""
    f = k / 10.0
    return np.linalg.inv(T_from(motion[:3] * f, motion[3:] * f))


def rel_pose(sg, t, k):
    return np.linalg.inv(sg.pose[t]) @ sg.pose[t - k]


def fuse(res, ts, i, mode, sg, Tvc, dev, ks=(2, 4, 6, 8, 10), i0=0):
    """-> dict of cat'd Gaussian tensors in the CURRENT source camera frame; n_past kept"""
    cur = res[i]["gs"]
    if mode == "off":
        return cur, 0
    t = ts[i] if ts is not None else None
    iTvc = np.linalg.inv(Tvc)
    parts = {k: [v] for k, v in cur.items()}
    npast = 0
    fu, fv, cu, cv = [float(x) for x in sg.K]
    for k in ks:
        j = i - k
        if j < i0:                                                             # i0 = first frame after the last scene cut (--cuts)
            break
        A = rel_pose(sg, t, k) if mode == "pose" else rel_pred(res[i]["motion"], k)
        C = iTvc @ A @ Tvc                                                     # cam(t-k) -> cam(t)
        g = res[j]["gs"]
        Ct = torch.as_tensor(C, dtype=torch.float32, device=dev)
        pm = g["means"] @ Ct[:3, :3].T + Ct[:3, 3]
        z = pm[:, 2]
        u, v = fu * pm[:, 0] / z.clamp(min=1e-3) + cu, fv * pm[:, 1] / z.clamp(min=1e-3) + cv
        outside = (z < 0.3) | (u < -4) | (u > 388) | (v < -4) | (v > 228)
        keep = outside & (z > -60) & (z < 80) & ~torch.from_numpy(moving_mask(res[j])).to(dev)
        if not keep.any():
            continue
        q = qmul(torch.as_tensor(rot_to_quat(C[:3, :3]), dtype=torch.float32, device=dev), g["quats"])
        for name, val in (("means", pm), ("quats", q), ("scales", g["scales"]), ("opac", g["opac"]), ("colors", g["colors"])):
            parts[name].append(val[keep])
        if "sky" in parts:
            parts["sky"].append(torch.zeros(int(keep.sum()), dtype=torch.bool, device=pm.device))
        npast += int(keep.sum())
    return {k: torch.cat(v, 0) for k, v in parts.items()}, npast


# ------------------------------------------------------------------ ground raster (drivable + lanes on z = 0)
class Ground:
    def __init__(self, sg, Tvc):
        g = GRID
        self.Hr, self.Wr = int((g["xmax"] - g["xmin"]) / g["res"]), int((g["ymax"] - g["ymin"]) / g["res"])
        xs = g["xmax"] - (np.arange(self.Hr) + 0.5) * g["res"]
        ys = g["ymax"] - (np.arange(self.Wr) + 0.5) * g["res"]
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)
        pc = (P - Tvc[:3, 3]) @ Tvc[:3, :3]                                  # vehicle -> OpenCV camera (rotation is orthonormal)
        fu, fv, cu, cv = [float(x) for x in sg.K]
        z = pc[:, 2]
        u, v = fu * pc[:, 0] / np.maximum(z, 1e-3) + cu, fv * pc[:, 1] / np.maximum(z, 1e-3) + cv
        self.zc = z.reshape(self.Hr, self.Wr)
        self.valid = ((z > 2.0) & (z < 55.0) & (u >= 0) & (u < 383.5) & (v >= 0) & (v < 223.5)).reshape(self.Hr, self.Wr)
        self.idx = (np.clip(v, 0, 223).astype(np.int64) * 384 + np.clip(u, 0, 383).astype(np.int64)).reshape(self.Hr, self.Wr)

    def build(self, r):
        """-> RGBA uint8 raster [Hr,Wr,4] (RGB order)"""
        dp = np.stack([cv2.resize(p, (384, 224), interpolation=cv2.INTER_LINEAR) for p in r["drv"]])
        lab = dp.argmax(0).ravel()[self.idx]
        lane = (cv2.resize(r["lane"], (384, 224), interpolation=cv2.INTER_LINEAR) > 0.9).ravel()[self.idx]
        out = np.zeros((self.Hr, self.Wr, 4), np.uint8)
        d1, d2 = self.valid & (lab == 1), self.valid & (lab == 2)
        out[d1] = (40, 210, 110, 45)
        out[d2] = (255, 150, 30, 40)
        ln = self.valid & lane & (self.zc < 32.0)
        ln = cv2.dilate(ln.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out[ln & self.valid] = (255, 255, 255, 230)
        return out


def paste_rgba(dst, src):
    a = src[..., 3:4].astype(np.float32) / 255.0
    return (dst.astype(np.float32) * (1 - a) + src[..., :3].astype(np.float32) * a).astype(np.uint8)


# ------------------------------------------------------------------ renderer
class Reality:
    def __init__(self, sg, dev, out_w=1920, out_h=1080, f_chase=None, scale_mul=1.0, scale_cap=0.5):
        self.scale_cap = scale_cap
        self.far_layer = True        # sky dome + 60-150 m layer (off = the old 60 m cut)
        self.sg, self.dev, self.W, self.H, self.scale_mul = sg, dev, out_w, out_h, scale_mul
        self.ui = out_h / 1080.0                                                          # inset / BEV sizes were laid out for 1080p
        self.bev_s = BEV_S * self.ui
        self.title, self.foot, self.extra = "reality view", "all from the camera-only world model: splats, boxes, path, drivable (green), lanes (white)", []
        self.Tvc = np.asarray(sg.ext, np.float64) @ np.linalg.inv(CV_FROM_WAYMO)          # OpenCV camera -> vehicle
        self.cam = Cam(look_at(np.array([-8.0, 0, 4.0]), np.array([12.0, 0, 0.5])), f_chase or 0.625 * out_w, out_w, out_h)
        self.ground = Ground(sg, self.Tvc)
        g = GRID
        c = self.cam
        gp = np.array([[g["xmax"], g["ymax"], 0], [g["xmax"], g["ymin"], 0], [g["xmin"], g["ymin"], 0], [g["xmin"], g["ymax"], 0]])
        uv, _ = c.proj(gp)
        src = np.array([[0, 0], [self.ground.Wr, 0], [self.ground.Wr, self.ground.Hr], [0, self.ground.Hr]], np.float32)
        self.Hm = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
        # BEV inset
        self.bev_w, self.bev_h = int((BEV_Y[1] - BEV_Y[0]) * self.bev_s), int((BEV_X[1] - BEV_X[0]) * self.bev_s)
        xc = (BEV_X[0] + BEV_X[1]) / 2
        Rb = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])
        pb = np.array([xc, 0, 60.0])
        self.Vb = np.eye(4)
        self.Vb[:3, :3], self.Vb[:3, 3] = Rb, -Rb @ pb
        self.Kb = np.array([[self.bev_s, 0, self.bev_w / 2], [0, self.bev_s, self.bev_h / 2], [0, 0, 1]], np.float32)
        self.bev_ok = True
        self.odo = 0.0
        # static background: sky gradient above the horizon, dark road below
        hor = int(c.H / 2 - c.f * np.tan(np.arctan2(3.5, 20.0)))                       # horizon row (camera pitched down by atan(3.5 / 20))
        bg = np.zeros((c.H, c.W, 3), np.uint8)
        top, hz = np.array([10, 14, 24], np.float32), np.array([58, 68, 84], np.float32)
        for y in range(c.H):
            if y < hor:
                a = y / max(hor, 1)
                bg[y] = top * (1 - a) + hz * a
            else:
                a = min((y - hor) / max(c.H - hor, 1), 1.0)
                bg[y] = np.array([34, 37, 44], np.float32) * (1 - a) + np.array([20, 22, 27], np.float32) * a
        self.bg, self.hor = bg, hor

    # -- splats
    def splat_view(self, g, V, K, W_, H_, ortho=False, scale_mul=None):
        from gsplat import rasterization
        pm = g["means"]
        sky = g["sky"] if "sky" in g else torch.zeros(pm.shape[0], dtype=torch.bool, device=pm.device)
        keep = (pm[:, 2] < 60.0) & ~sky
        VM = torch.as_tensor(V @ self.Tvc, dtype=torch.float32, device=self.dev)[None]
        Kt = torch.as_tensor(K, dtype=torch.float32, device=self.dev)[None]
        kw = dict(camera_model="ortho") if ortho else {}
        rgb, al, _ = rasterization(pm[keep], g["quats"][keep], (g["scales"][keep] * (scale_mul or self.scale_mul)).clamp(max=self.scale_cap), g["opac"][keep].clamp(min=0.5), g["colors"][keep], VM,
                                   Kt, W_, H_, near_plane=0.3, far_plane=400.0, render_mode="RGB", packed=False, **kw)
        rgb, al = rgb[0].clamp(0, 1), al[0, :, :, :1].clamp(0, 1)
        far = (sky | ((pm[:, 2] >= 60.0) & (pm[:, 2] < FAR_MAX))) & (pm[:, 2] > 0.3)
        if self.far_layer and not ortho and bool(far.any()):
            # far layer: sky pushed onto a 250 m dome, far buildings / trees kept where they are; no 0.5 m size cap
            d = torch.where(sky[far], torch.full_like(pm[far, 2], SKY_DIST), pm[far, 2])
            push = d / pm[far, 2]
            mf = pm[far] * push[:, None]
            r = (g["scales"][far].mean(-1) * push).clamp(min=0.02)[:, None].expand(-1, 3) * 1.2   # predicted size, scaled with the push (keeps the same angular size)
            rq = torch.tensor([1.0, 0, 0, 0], device=pm.device).expand(int(far.sum()), 4)
            frgb, fal, _ = rasterization(mf, rq, r, torch.ones_like(d), g["colors"][far], VM, Kt, W_, H_, near_plane=0.3, far_plane=600.0, render_mode="RGB", packed=False)
            frgb, fal = frgb[0].clamp(0, 1), fal[0, :, :, :1].clamp(0, 1)
            rgb = rgb + frgb * (1 - al)                                                   # near over far (both premultiplied by their alpha)
            al = al + fal * (1 - al)
        return rgb.cpu().numpy(), al[..., 0].cpu().numpy()

    # -- drawing helpers
    def seg3(self, img, a, b, col, th=2):
        uv, z = self.cam.proj(np.array([a, b]))
        if (z < 0.3).any():
            return
        cv2.line(img, tuple(int(x) for x in uv[0]), tuple(int(x) for x in uv[1]), col, th, cv2.LINE_AA)

    def poly3(self, img, pts, col):
        uv, z = self.cam.proj(np.asarray(pts, np.float64))
        if (z < 0.3).any():
            return
        cv2.fillConvexPoly(img, uv.astype(np.int32), col, cv2.LINE_AA)

    def draw_box(self, img, ov, corners, col, fill_a=0.3, th=2):
        uv, z = self.cam.proj(corners)
        if (z < 0.5).any():
            return False
        order = sorted(FACES, key=lambda f: -np.mean(z[list(f)]))
        for f in order:
            cv2.fillConvexPoly(ov, uv[list(f)].astype(np.int32), col, cv2.LINE_AA)
        for a, b in EDGES:
            cv2.line(img, tuple(int(x) for x in uv[a]), tuple(int(x) for x in uv[b]), col, th, cv2.LINE_AA)
        return True

    def world_objects(self, r):
        """-> list of dict(cls, c, dims, yaw, vabs, fut1, dist, score) in the vehicle frame"""
        ext = np.asarray(self.sg.ext, np.float64)
        objs = []
        for d in r["dets"]:
            if not (2.0 < d["dist"] < 75.0):
                continue
            L, Wd, Hh = [float(np.clip(x, 0.3, 14.0)) for x in d["dims"]]
            if d["cls"] == PED:
                L, Wd, Hh = min(L, 1.0), min(Wd, 1.0), float(np.clip(Hh, 1.0, 2.1))
            elif d["cls"] == CONE:
                L, Wd, Hh = min(L, 0.8), min(Wd, 0.8), float(np.clip(Hh, 0.4, 1.3))
            zc = d["z3"] - ext[2, 3]
            p = ext[:3, :3] @ np.array([d["dist"], -d["lat"], zc]) + ext[:3, 3]
            c = np.array([p[0], p[1], d["z3"]])
            vabs = np.array([d["vel"][0] + r["speed"], -d["vel"][1]])
            f1 = d["fut3d"][1]
            objs.append(dict(cls=d["cls"], c=c, dims=(L, Wd, Hh), yaw=d["hd"], vabs=vabs, fut1=np.array([c[0] + f1[0], c[1] - f1[1], d["z3"] - Hh / 2 + 0.05]),
                             dist=d["dist"], score=d["score"]))
        return sorted(objs, key=lambda o: -o["dist"])

    def path_poly(self, r, width=1.7):
        p = r["path3"]
        pts = np.vstack([[0, 0], np.stack([p[:, 0], -p[:, 1]], -1)])
        seglen = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        if seglen[-1] < 1.5:
            return None
        deg = 3 if len(pts) > 4 else 2
        cx, cy = np.polyfit(seglen, pts[:, 0], deg), np.polyfit(seglen, pts[:, 1], deg)
        s = np.linspace(0, seglen[-1], 40)
        c = np.stack([np.polyval(cx, s), np.polyval(cy, s)], -1)
        tg = np.gradient(c, axis=0)
        tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-6)
        nrm = np.stack([-tg[:, 1], tg[:, 0]], -1) * width / 2
        return c, nrm

    def draw_path(self, img, r):
        pp = self.path_poly(r)
        if pp is None:
            return
        c, nrm = pp
        layer = np.zeros(img.shape[:2], np.uint8)
        for i in range(len(c) - 1):
            q = np.array([[*(c[i] + nrm[i]), 0.03], [*(c[i + 1] + nrm[i + 1]), 0.03], [*(c[i + 1] - nrm[i + 1]), 0.03], [*(c[i] - nrm[i]), 0.03]])
            uv, z = self.cam.proj(q)
            if (z < 0.3).any():
                continue
            cv2.fillConvexPoly(layer, uv.astype(np.int32), int(215 * (1 - i / len(c) * 0.75)), cv2.LINE_AA)
        a = (layer.astype(np.float32) / 255 * 0.8)[..., None]
        col = np.array([40, 190, 255], np.float32)
        img[:] = (img.astype(np.float32) * (1 - a) + col * a).astype(np.uint8)

    # -- views
    def chase(self, g, r, ground_rgba, objs, mode_label):
        c = self.cam
        img = self.bg.copy()
        # scrolling grid (ground plane, every 5 m) so speed is visible
        for xg in np.arange(-5 + (-self.odo % 5.0), 70, 5.0):
            self.seg3(img, np.array([xg, -30, 0]), np.array([xg, 30, 0]), (46, 52, 64), 1)
        rgb, al = self.splat_view(g, c.V, c.K, c.W, c.H)
        img = (img.astype(np.float32) * (1 - al[..., None]) + rgb * 255).clip(0, 255).astype(np.uint8)
        gr = cv2.warpPerspective(ground_rgba, self.Hm, (c.W, c.H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        img = paste_rgba(img, gr)
        self.draw_path(img, r)
        if any("cov" in o for o in objs):                       # tracked objects: soft ground footprint = 2-sigma position uncertainty
            fp = img.copy()
            for o in objs:
                if "cov" not in o:
                    continue
                w_, V_ = np.linalg.eigh(o["cov"] + np.eye(2) * 1e-4)
                ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                ell = (V_ @ (np.sqrt(np.maximum(w_, 1e-4))[:, None] * 2.0 * np.stack([np.cos(ang), np.sin(ang)])) ).T
                ell = ell + np.array([o["dims"][0] / 2, o["dims"][1] / 2]) * 0.0
                pts = np.c_[o["c"][0] + ell[:, 0], o["c"][1] + ell[:, 1], np.zeros(len(ell))]
                uv, z = c.proj(pts)
                if (z > 0.5).all():
                    cv2.fillPoly(fp, [uv.astype(np.int32)], CLS_RGB[o["cls"]], cv2.LINE_AA)
            img = cv2.addWeighted(fp, 0.22, img, 0.78, 0)
        ov = img.copy()
        for o in objs:
            col = CLS_RGB[o["cls"]]
            if "alpha" in o and o["alpha"] < 1.0:                # fading (new or coasting through an occlusion) -> toward grey
                col = tuple(int(v * o["alpha"] + 120 * (1 - o["alpha"])) for v in col)
            cs = box_corners(o["c"], *o["dims"], o["yaw"])
            self.draw_box(img, ov, cs, col, th=1 if o.get("coasting") else 2)
        # ego car
        e = EGO_BOX
        ec = np.array([(e["x0"] + e["x1"]) / 2, 0, e["h"] / 2])
        self.draw_box(img, ov, box_corners(ec, e["x1"] - e["x0"], e["w"], e["h"], 0.0), (235, 238, 245), fill_a=0.5, th=2)
        img = cv2.addWeighted(ov, 0.32, img, 0.68, 0)
        for o in objs:                                        # arrows / future dots / labels on top
            col = CLS_RGB[o["cls"]]
            g0 = np.array([o["c"][0], o["c"][1], o["c"][2] - o["dims"][2] / 2 + 0.05])
            sp = float(np.hypot(*o["vabs"]))
            if sp > 0.8:
                tip = g0 + np.array([*o["vabs"], 0]) * 0.5 + np.array([*(o["vabs"] / sp * 0.4), 0])
                uv, z = c.proj(np.array([g0, tip]))
                if (z > 0.5).all():
                    cv2.arrowedLine(img, tuple(int(x) for x in uv[0]), tuple(int(x) for x in uv[1]), (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.35)
                    cv2.arrowedLine(img, tuple(int(x) for x in uv[0]), tuple(int(x) for x in uv[1]), col, 2, cv2.LINE_AA, tipLength=0.35)
            uv, z = c.proj(o["fut1"][None])
            if z[0] > 0.5:
                p = (int(uv[0, 0]), int(uv[0, 1]))
                cv2.circle(img, p, 9, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, p, 6, col, -1, cv2.LINE_AA)
            top = o["c"] + np.array([0, 0, o["dims"][2] / 2 + 0.3])
            uv, z = c.proj(top[None])
            if z[0] > 1 and o["dist"] < 45:
                R.txt(img, f"{W.CLASSES[o['cls']]} {o['dist']:.0f}m", (int(uv[0, 0]) - 34, int(uv[0, 1])), 0.5, col)
        return img

    def bev(self, g, r, ground_rgba, objs):
        w, h = self.bev_w, self.bev_h
        gx0, gx1 = int((GRID["xmax"] - BEV_X[1]) / GRID["res"]), int((GRID["xmax"] - BEV_X[0]) / GRID["res"])
        gy0, gy1 = int((GRID["ymax"] - BEV_Y[1]) / GRID["res"]), int((GRID["ymax"] - BEV_Y[0]) / GRID["res"])
        img = np.full((h, w, 3), (18, 20, 26), np.uint8)
        try:
            rgb, al = self.splat_view(g, self.Vb, self.Kb, w, h, ortho=True, scale_mul=self.scale_mul)
            img = (img.astype(np.float32) * (1 - al[..., None]) + rgb * 255 * 0.9).clip(0, 255).astype(np.uint8)
        except Exception as ex:                                # noqa: BLE001  ortho unsupported -> ground layers only
            if self.bev_ok:
                say("BEV splat render failed:", repr(ex)[:200])
            self.bev_ok = False
        sub = ground_rgba[max(gx0, 0):gx1, gy0:gy1]
        img = paste_rgba(img, cv2.resize(sub, (w, h), interpolation=cv2.INTER_AREA))

        def bp(x, y):
            return int((BEV_Y[1] - y) * self.bev_s), int((BEV_X[1] - x) * self.bev_s)

        for xg in range(0, int(BEV_X[1]) + 1, 10):
            cv2.line(img, bp(xg, BEV_Y[0]), bp(xg, BEV_Y[1]), (60, 66, 80), 1)
            R.txt(img, f"{xg}m", (4, bp(xg, 0)[1] - 3), 0.36, (170, 175, 190))
        pp = self.path_poly(r, 1.6)
        if pp is not None:
            c, nrm = pp
            poly = np.array([bp(*(c[i] + nrm[i])) for i in range(len(c))] + [bp(*(c[i] - nrm[i])) for i in range(len(c) - 1, -1, -1)], np.int32)
            ov = img.copy()
            cv2.fillPoly(ov, [poly], (40, 190, 255), cv2.LINE_AA)
            img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
        for o in objs:
            col = CLS_RGB[o["cls"]]
            cs = box_corners(o["c"], *o["dims"], o["yaw"])[:4]
            poly = np.array([bp(p[0], p[1]) for p in cs], np.int32)
            ov = img.copy()
            cv2.fillConvexPoly(ov, poly, col, cv2.LINE_AA)
            img = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
            cv2.polylines(img, [poly], True, col, 2, cv2.LINE_AA)
            sp = float(np.hypot(*o["vabs"]))
            if sp > 0.8:
                cv2.arrowedLine(img, bp(o["c"][0], o["c"][1]), bp(o["c"][0] + o["vabs"][0] * 0.5, o["c"][1] + o["vabs"][1] * 0.5), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.4)
            cv2.circle(img, bp(o["fut1"][0], o["fut1"][1]), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, bp(o["fut1"][0], o["fut1"][1]), 3, col, -1, cv2.LINE_AA)
        e = EGO_BOX
        ep = np.array([bp(x, y) for x, y in ((e["x0"], e["w"] / 2), (e["x0"], -e["w"] / 2), (e["x1"], -e["w"] / 2), (e["x1"], e["w"] / 2))], np.int32)
        cv2.fillConvexPoly(img, ep, (235, 238, 245), cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (200, 205, 215), 2)
        R.txt(img, "top view (splats + boxes)", (8, 18), 0.45)
        return img

    def compose(self, frame_rgb, r, g, ground_rgba, mode_label, i, n, objs=None):
        objs = self.world_objects(r) if objs is None else objs
        img = self.chase(g, r, ground_rgba, objs, mode_label)
        bev = self.bev(g, r, ground_rgba, objs)
        Wc, Hc = int(480 * self.ui), int(280 * self.ui)
        cam = np.ascontiguousarray(cv2.resize(frame_rgb, (Wc, Hc), interpolation=cv2.INTER_AREA))
        for d in r["dets"]:                                   # v7 pedestrian skeletons (keypoint head) on the camera inset
            if d["cls"] == PED and "kp" in d and d["score"] >= 0.4:
                PD.draw_skeleton(cam, d["box"], d["kp"], th=2, r=2)
        x0, y0 = self.W - Wc - 24, 24
        img[y0:y0 + Hc, x0:x0 + Wc] = cam
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + Wc, y0 + Hc), (230, 232, 240), 2)
        R.txt(img, "camera", (x0 + 8, y0 + 22), 0.55)
        by0 = self.H - self.bev_h - 24
        img[by0:by0 + self.bev_h, 24:24 + self.bev_w] = bev
        # HUD
        kmh = r["speed"] * 3.6
        pb = float(r["brake"][1])
        cv2.rectangle(img, (self.W // 2 - 190, 18), (self.W // 2 + 190, 98), (16, 18, 24), -1)
        R.txt(img, f"{kmh:3.0f} km/h", (self.W // 2 - 175, 62), 1.1, (255, 255, 255), 2)
        R.txt(img, "predicted speed", (self.W // 2 - 175, 86), 0.45, (190, 195, 205))
        bx, by = self.W // 2 + 20, 38
        cv2.rectangle(img, (bx, by), (bx + 150, by + 20), (60, 64, 74), -1)
        col = (60, 200, 90) if pb < 0.3 else ((255, 190, 40) if pb < 0.6 else (255, 60, 60))
        cv2.rectangle(img, (bx, by), (bx + int(150 * min(pb, 1)), by + 20), col, -1)
        R.txt(img, f"P(hard brake <1 s) {pb:.2f}", (bx - 6, by + 44), 0.5)
        R.txt(img, f"{self.title} | splat fusion: {mode_label} | t={i / 10:.1f}s", (24, 34), 0.6)
        for k, line in enumerate(self.extra):
            R.txt(img, line, (24, 60 + 22 * k), 0.5, (255, 220, 120))
        R.txt(img, self.foot, (24, self.H - self.bev_h - 44), 0.45, (200, 205, 215))
        if pb > 0.5:
            cv2.rectangle(img, (0, 0), (self.W - 1, self.H - 1), (255, 40, 40), 6)
        return img


def sheet_png(imgs_by_drive, path, per=4):
    rows = []
    for imgs in imgs_by_drive:
        sel = [cv2.resize(imgs[int(k)], (640, 360), interpolation=cv2.INTER_AREA) for k in np.linspace(5, len(imgs) - 5, per)]
        rows.append(np.hstack(sel))
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def encode_rgb(imgs, path, fps=10, size=None, crf=20):
    import subprocess
    w, h = size or (imgs[0].shape[1], imgs[0].shape[0])
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{imgs[0].shape[1]}x{imgs[0].shape[0]}", "-r", str(fps), "-i", "-",
                          "-vf", f"scale={w}:{h}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", str(crf), str(path)], stdin=subprocess.PIPE)
    for f in imgs:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def run_drive(model, ds, name_sub, tag, out, dev, fusions, args):
    hits = [i for i, s in enumerate(ds.segs) if name_sub in s.ann_path.name]
    if not hits:
        print(f"skip {tag}: drive {name_sub} not in this val set", flush=True)
        return None, None
    si = hits[0]
    sg = ds.segs[si]
    frames = E.read_frames(sg)
    ts = list(range(W.FRAMES - 1, min(sg.n, args.seconds * 10 + W.FRAMES - 1)))
    t0 = time.time()
    res = infer_drive(model, sg, frames, ts, dev)
    say(tag, "inference", len(ts), "windows", round(time.time() - t0, 1), "s")
    rv = Reality(sg, dev, args.width, args.height, scale_mul=args.splat_scale, scale_cap=args.scale_cap)
    rv.far_layer = not getattr(args, "no_far", False)
    if getattr(args, "title", None):
        rv.title = args.title
    dt = np.array([r["speed"] for r in res]) * 0.1
    odo = np.cumsum(dt)
    # predicted vs pose ego motion (1 s windows)
    perr = []
    for i, t in enumerate(ts):
        if t >= 10:
            T = np.linalg.inv(sg.pose[t - 10]) @ sg.pose[t]
            m = res[i]["motion"]
            perr.append([abs(m[0] - T[0, 3]), abs(m[1] - T[1, 3]), abs(m[5] - G.euler(T[:3, :3])[2]), T[0, 3]])
    perr = np.array(perr)
    allv, info = {}, dict(tag=tag, segment=sg.ann_path.name[:-8], frames=len(ts), mean_speed_mps=float(np.mean([r["speed"] for r in res])))
    info["motion_1s_error"] = dict(forward_m_mae=round(float(perr[:, 0].mean()), 3), lateral_m_mae=round(float(perr[:, 1].mean()), 3), yaw_rad_mae=round(float(perr[:, 2].mean()), 4),
                                   forward_m_mean_true=round(float(perr[:, 3].mean()), 2))
    info["objects_per_frame"] = round(float(np.mean([len([o for o in rv.world_objects(r)]) for r in res])), 2)
    tobjs = None
    if getattr(args, "tracks", False):                       # stabilised objects: tracker v2-B over the whole drive (ego motion: Waymo poses)
        import track_rt
        trk = track_rt.SceneTracker(np.asarray(sg.ext, np.float64)[:3, 3])
        p0 = np.linalg.inv(sg.pose[ts[0]])                        # anchor the world frame at the first frame: Waymo world z is far from 0, and dropping it
        tobjs = [trk.step(t, rv.world_objects(r), p0 @ sg.pose[t]) for t, r in zip(ts, res)]   # (planar tracking) shifted every box by metres
        dump = []                                             # debug: raw vs tracked objects per frame (vehicle frame)
        for i, r in enumerate(res):
            for o in rv.world_objects(r):
                dump.append([i, 0, o["cls"], o["c"][0], o["c"][1], o["score"], -1, 0, 0])
            for o in tobjs[i]:
                dump.append([i, 1, o["cls"], o["c"][0], o["c"][1], o["score"], o["tid"], float(o["static"]), float(o["coasting"])])
        np.save(Path(out) / f"{tag}_objects_raw_vs_tracked.npy", np.array(dump, np.float32))
        rv.extra = list(rv.extra) + ["objects: tracked (parked cars locked; ego motion from Waymo poses)"]
        info["tracked_objects_per_frame"] = round(float(np.mean([len(o) for o in tobjs])), 2)
    fsd, mobjs = None, None
    if getattr(args, "style", "reality15") == "fsd":         # experimental, non-default: low-poly 3-D style (author rejected it; kept behind this flag)
        import fsd_view
        fsd = fsd_view.FSDView(rv)
    elif getattr(args, "style", "reality15") == "reality15":  # default: splat scene from a higher / farther / wider chase camera, blue path ribbon, no object drawing
        import fsd_view
        fsd = fsd_view.Reality15(rv)
    if getattr(args, "mem", None):                           # memory mode works with either style
        import fsd_view
        if True:                       # learned v8 object memory replaces the raw detections (no hand-made tracker)
            tm = time.time()
            ms = fsd_view.MemStream(args.mem, model, dev)
            mobjs = ms.run(sg, frames, ts)
            ms.close()
            say(tag, "memory streamed", len(ts), "frames, epoch", ms.epoch, round(time.time() - tm, 1), "s; objects/frame", round(float(np.mean([len(o) for o in mobjs])), 2))
            info["memory_objects_per_frame"], info["memory_epoch"] = round(float(np.mean([len(o) for o in mobjs])), 2), ms.epoch
    for mode in fusions:
        imgs, npast, tr = [], [], time.time()
        for i, t in enumerate(ts):
            rv.odo = float(odo[i])
            sb = getattr(args, "splat_bg", 0.25)
            if fsd is not None:
                g, n_p = fuse(res, ts, i, mode, sg, rv.Tvc, dev) if (sb > 0 or fsd.always_splat) else (None, 0)
                npast.append(n_p)
                imgs.append(fsd.render(res[i], g, mobjs[i] if mobjs is not None else (tobjs[i] if tobjs is not None else rv.world_objects(res[i])), sb))
                if getattr(args, "dump_raw", None) and hasattr(fsd, "raw") and mode == fusions[0]:
                    dd = Path(args.dump_raw) / tag
                    dd.mkdir(parents=True, exist_ok=True)
                    sz = (1280, 720)
                    cv2.imwrite(str(dd / f"rgb_{i:04d}.png"), cv2.cvtColor(cv2.resize(fsd.raw["rgb"], sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(dd / f"path_{i:04d}.png"), cv2.resize(fsd.raw["path"], sz, interpolation=cv2.INTER_AREA))
                    cv2.imwrite(str(dd / f"alpha_{i:04d}.png"), cv2.resize(fsd.raw["alpha"], sz, interpolation=cv2.INTER_AREA))
                continue
            g, n_p = fuse(res, ts, i, mode, sg, rv.Tvc, dev)
            npast.append(n_p)
            ground = rv.ground.build(res[i])
            full = np.zeros((rv.ground.Hr, rv.ground.Wr, 4), np.uint8)
            full[:] = ground
            imgs.append(rv.compose(frames[t], res[i], g, full, {"pred": "predicted ego motion", "pose": "Waymo pose (reference)", "off": "off (current frame only)"}[mode], i, len(ts),
                                   objs=mobjs[i] if mobjs is not None else (tobjs[i] if tobjs is not None else None)))
        say(tag, mode, "rendered", len(imgs), "frames", round(time.time() - tr, 1), "s")
        allv[mode] = imgs
        nm = f"{tag}_reality_20s" if mode == fusions[0] else f"{tag}_fusion_{mode}"
        if fsd is not None:
            nm = f"{tag}_{fsd.name}_mem" if mobjs is not None else f"{tag}_{fsd.name}"
        elif mobjs is not None:
            nm = f"{tag}_reality_mem"
        encode_rgb(imgs, out / f"{nm}.mp4", 10, crf=19)
        if mode == fusions[0]:
            for crf in (27, 31, 35):                                   # small copy must stay under 25 MB
                encode_rgb(imgs, out / f"{nm if (fsd is not None or mobjs is not None) else tag + '_reality_20s'}_small.mp4", 10, size=(1280, 720), crf=crf)
                if (out / f"{nm if (fsd is not None or mobjs is not None) else tag + '_reality_20s'}_small.mp4").stat().st_size < 25e6:
                    break
        info.setdefault("fusion", {})[mode] = dict(mean_past_splats_added=round(float(np.mean(npast)), 0), mean_total_splats=int(S.GS_H * S.GS_W + np.mean(npast)),
                                                   render_s_per_frame=round((time.time() - tr) / len(ts), 3))
    return allv, info


# ------------------------------------------------------------------ --video mode: an arbitrary mp4 (no calibration, no labels)
def video_frames(path, fit, start=0.0, seconds=None):
    """ffmpeg -> 10 fps RGB frames of 224x384, same crop / resize as gt_pack_waymo (384x256 then rows 16..240). fit=crop: centre-crop to 3:2 first (what the
    Waymo packer sees); fit=pad: keep the whole 16:9 field of view (384x216) and replicate 4 rows at the top and the bottom."""
    import subprocess
    if fit == "crop":
        vf = "fps=10,crop='min(iw,ih*3/2)':ih,scale=384:256:flags=area,crop=384:224:0:16"
    else:
        vf = "fps=10,scale=384:216:flags=area,pad=384:224:0:4:color=black"
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(start)] + (["-t", str(seconds)] if seconds else []) + ["-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    n = 224 * 384 * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(224, 384, 3)
    p.wait()


def assumed_camera(f1280, fit, src_w, src_h, pitch_down_rad, height, cam_x):
    """pinhole of the 224x384 model input + the mount (Waymo camera axes: x fwd, y left, z up). K = fu, fv, cu, cv"""
    f_src = f1280 * src_w / 1280.0
    if fit == "crop":
        sc, cv_ = 384.0 / min(src_w, src_h * 1.5), 128.0 - 16
    else:
        sc, cv_ = 384.0 / src_w, 112.0
    f = f_src * sc
    K = np.array([f, f, 192.0, cv_], np.float32)
    ext = T_from(np.array([cam_x, 0.0, height]), (0.0, pitch_down_rad, 0.0))
    return K, ext


class VideoSeg:
    def __init__(self, K, ext):
        self.K, self.ext, self.pose = K, ext, None


def run_video(model, dev, a, out):
    import collections
    import subprocess
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "csv=p=0:s=x", a.video], capture_output=True, text=True).stdout.split()
    src_w, src_h = [int(x) for x in pr[0].split("x")]
    dur = float(pr[1]) - a.start
    if a.seconds:
        dur = min(dur, a.seconds)
    n_total = int(dur * 10) - W.FRAMES + 1
    say("video", a.video, f"{src_w}x{src_h}", f"{dur:.1f}s", "windows", n_total)
    # ---- 1. pitch from the model's own horizon head (median over a sparse sample of windows)
    auto_f = str(a.focal1280).lower() == "auto"
    a.focal1280 = 888.0 if auto_f else float(a.focal1280)
    K0, ext0 = assumed_camera(a.focal1280, a.fit, src_w, src_h, 0.0, a.cam_height, a.cam_x)
    sg0 = VideoSeg(K0, ext0)
    fo = []
    if a.pitch_deg is None or auto_f:
        buf, hz, k = collections.deque(maxlen=W.FRAMES), [], 0
        for fr in video_frames(a.video, a.fit, a.start, a.seconds):
            buf.append(fr)
            k += 1
            if len(buf) == W.FRAMES and k % a.pitch_stride == 0:
                clips = np.stack([np.stack(list(buf))])
                x = W.prep_video(torch.from_numpy(clips).to(dev), train=False)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    o = model(x)
                hz.append(float(o["horizon"][0].float()))
                if "focal" in o:
                    fo.append(float(o["focal"][0].float()))
        hz = np.array(hz)
        if auto_f and fo:                                                     # focal head -> fu at 384 wide -> the equivalent focal at 1280 wide
            k1 = assumed_camera(1.0, a.fit, src_w, src_h, 0.0, a.cam_height, a.cam_x)[0][0]
            a.focal1280 = float(np.median(fo) * 384.0 / k1)
            say(f"focal head: median fu/W {np.median(fo):.3f} (p10 {np.percentile(fo, 10):.3f}, p90 {np.percentile(fo, 90):.3f}) -> f = {a.focal1280:.0f} px @1280w")
            K0, ext0 = assumed_camera(a.focal1280, a.fit, src_w, src_h, 0.0, a.cam_height, a.cam_x)
        elif auto_f:
            say("focal head: not in this checkpoint, using 888 px @1280w")
    if a.pitch_deg is None:
        tan_p = (K0[3] - np.median(hz) * 224.0) / K0[0]
        pitch = float(np.arctan(tan_p))
        say(f"horizon head: median {np.median(hz):.3f} of height (p10 {np.percentile(hz, 10):.3f}, p90 {np.percentile(hz, 90):.3f}) over {len(hz)} windows -> pitch down {np.degrees(pitch):.2f} deg")
        if abs(np.degrees(pitch)) > a.max_pitch_deg:
            pitch = float(np.clip(pitch, -np.radians(a.max_pitch_deg), np.radians(a.max_pitch_deg)))
            say(f"pitch clamped to +-{a.max_pitch_deg} deg")
    else:
        pitch = float(np.radians(a.pitch_deg))
    K, ext = assumed_camera(a.focal1280, a.fit, src_w, src_h, pitch, a.cam_height, a.cam_x)
    sg = VideoSeg(K, ext)
    cam_txt = f"{'model' if (auto_f and fo) else 'assumed'} cam: f={a.focal1280:.0f}px, h={a.cam_height:g} m (assumed), pitch {np.degrees(pitch):.1f} deg"
    say(cam_txt)
    rv = Reality(sg, dev, a.width, a.height, scale_mul=a.splat_scale, scale_cap=a.scale_cap)
    rv.far_layer = not a.no_far
    rv.title, rv.foot = a.title or f"reality view: {a.tag}", "inference only, never trained on this video: splats, boxes, path, drivable (green), lanes (white)"
    rv.extra = [cam_txt]
    mode = a.fusions[0]
    label = {"pred": "predicted ego motion", "off": "off (current frame only)"}[mode]
    full_mp4 = out / f"{a.tag}_reality_full_raw.mp4"
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}", "-r", "10", "-i", "-",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(full_mp4)], stdin=subprocess.PIPE)
    # ---- 2. stream: 16-frame windows, v6 forward, render, encode
    buf, res, stats, sheet, odo, i, t0 = collections.deque(maxlen=W.FRAMES), {}, [], [], 0.0, 0, time.time()
    sheet_every = max(1, n_total // 24)
    pend = []                                                                   # frames waiting for a batch of windows
    cut_i0, cuts, prev_g, diffs = [0], [], None, collections.deque(maxlen=30)

    def flush():
        nonlocal odo, i
        if not pend:
            return
        clips = np.stack([c for c, _ in pend])
        x = W.prep_video(torch.from_numpy(clips).to(dev), train=False)
        B = len(pend)
        rinv = torch.eye(3, device=dev)[None].repeat(B, 1, 1)
        Kt = torch.as_tensor(sg.K, dtype=torch.float32, device=dev)[None].repeat(B, 1)
        with torch.no_grad():
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                out_ = model(x, src=torch.from_numpy(clips[:, -1]).to(dev), gcam=(rinv, Kt))
            gs = out_.pop("gs")
            oc = {k: v.float().cpu() for k, v in out_.items()}
            for b in range(B):
                dets = [d for d in W.decode_objects(oc, b, thr=0.35) if d["cls"] in OBJ_CLS]
                res[i] = dict(gs=with_sky({k: v[b].clone() for k, v in gs.items() if k != "depth"}, oc, b), dets=dets, speed=float(oc["speed"][b]), horizon=float(oc["horizon"][b]),
                              brake=torch.sigmoid(oc["brake"][b]).numpy(), path3=oc["path3"][b].numpy(), motion=oc["motion"][b].numpy(),
                              drv=torch.softmax(oc["drv"][b], 0).numpy(), lane=torch.sigmoid(oc["lane"][b]).numpy())
                odo += res[i]["speed"] * 0.1
                rv.odo = odo
                g, n_p = fuse(res, None, i, mode, sg, rv.Tvc, dev, i0=cut_i0[0])
                full = rv.ground.build(res[i])
                img = rv.compose(pend[b][1], res[i], g, full, label, i, n_total)
                enc.stdin.write(np.ascontiguousarray(img).tobytes())
                cls_n = np.bincount([d["cls"] for d in res[i]["dets"]], minlength=6)[:5]
                stats.append([i, len(res[i]["dets"]), *cls_n.tolist(), res[i]["speed"], float(res[i]["brake"][1]), res[i]["horizon"], n_p])
                if i % sheet_every == 0:
                    sheet.append(cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA))
                res.pop(i - 12, None)
                i += 1
                if i % 50 == 0 or i == n_total:
                    el = time.time() - t0
                    say(f"[frame {i}/{n_total}] {i / el:.2f} fps, elapsed {el / 60:.1f} min, ETA {(n_total - i) / max(i / el, 1e-6) / 60:.1f} min, speed {res[i - 1]['speed'] * 3.6:.0f} km/h, objects {len(res[i - 1]['dets'])}")
                if i % 1000 == 0:
                    np.save(out / f"{a.tag}_stats.npy", np.array(stats, np.float32))
        pend.clear()

    for fr in video_frames(a.video, a.fit, a.start, a.seconds):
        if a.cuts:                                                               # scene cut: mean abs gray diff jumps -> drop the 16-frame buffer + fusion history
            g_now = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), (96, 56), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev_g is not None:
                d = float(np.abs(g_now - prev_g).mean())
                if d > a.cut_thr and d > 3.0 * (np.median(diffs) if len(diffs) else 0.0):
                    flush()
                    buf.clear()
                    cut_i0[0] = i
                    cuts.append(i)
                    say(f"scene cut after output frame {i}, diff {d:.1f}: temporal buffer + fusion reset")
                else:
                    diffs.append(d)
            prev_g = g_now
        buf.append(fr)
        if len(buf) == W.FRAMES:
            pend.append((np.stack(list(buf)), fr))
            if len(pend) == a.bs:
                flush()
    flush()
    enc.stdin.close()
    enc.wait()
    st = np.array(stats, np.float32)
    np.save(out / f"{a.tag}_stats.npy", st)                                      # cols: frame, n_dets, n_motorbike, n_car, n_truck_bus, n_ped, n_bicycle, speed, p_brake1s, horizon, n_past_splats
    rows = [np.hstack(sheet[r * 4:(r + 1) * 4]) for r in range(len(sheet) // 4)]
    cv2.imwrite(str(out / f"{a.tag}_reality_contact_sheet.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    notes = dict(video=a.video, windows=int(i), render_s=round(time.time() - t0, 1), camera=cam_txt, cuts=cuts, focal_px_at_1280=a.focal1280, cam_height_m=a.cam_height,
                 pitch_down_deg=float(np.degrees(pitch)), fit=a.fit, fusion=mode, mean_objects=float(st[:, 1].mean()), mean_motorbikes=float(st[:, 2].mean()),
                 mean_speed_kmh=float(st[:, 7].mean() * 3.6), frames_with_zero_objects=float((st[:, 1] == 0).mean()))
    (out / f"{a.tag}_notes.json").write_text(json.dumps(notes, indent=1))
    say("render done", notes)
    return st, full_mp4


def make_highlight(st, full_mp4, out, tag, total_s=120, clip_s=10):
    """busiest stretches: mean (objects + 0.5 x motorbikes) over each clip_s window, greedy non-overlapping top clips, shown in time order"""
    import subprocess
    score = st[:, 1] + 0.5 * st[:, 2]
    k = clip_s * 10
    cs = np.r_[0, np.cumsum(score)]
    win = (cs[k:] - cs[:-k]) / k
    chosen = []
    for s in np.argsort(-win):
        if all(abs(int(s) - c) >= k for c in chosen):
            chosen.append(int(s))
        if len(chosen) == total_s // clip_s:
            break
    chosen.sort()
    import tempfile
    tmp = Path(tempfile.mkdtemp(dir=out))
    parts = []
    for j, s_ in enumerate(chosen):                                           # one cut per clip (a single trim/concat graph would buffer the whole video)
        pth = tmp / f"c{j:02d}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{s_ / 10:.1f}", "-i", str(full_mp4), "-t", str(clip_s), "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                        "-pix_fmt", "yuv420p", "-r", "10", str(pth)], check=True)
        parts.append(pth)
    (tmp / "list.txt").write_text("".join(f"file '{q}'\n" for q in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-c", "copy", "-movflags", "+faststart",
                    str(out / f"{tag}_reality_highlight.mp4")], check=True)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    info = [dict(start_s=s / 10, end_s=(s + k) / 10, mean_objects=float(st[s:s + k, 1].mean()), mean_motorbikes=float(st[s:s + k, 2].mean())) for s in chosen]
    (out / f"{tag}_highlight_clips.json").write_text(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--waymo-val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-dir", default="work")
    ap.add_argument("--drives", nargs="+", help="tag=substring-of-segment-name, e.g. city=9243656068381062947")
    ap.add_argument("--video", help="any mp4: decode at 10 fps, run the model + reality view over the whole thing (no labels, assumed camera)")
    ap.add_argument("--tag", default="vn_q1_tanbinh")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--crf", type=int, default=22)
    ap.add_argument("--fit", choices=["crop", "pad"], default="crop", help="crop = centre 3:2 crop like the Waymo packer; pad = keep the 16:9 field of view")
    ap.add_argument("--focal1280", default="888", help="focal length in px for a 1280-px-wide frame, or 'auto' = the model's focal head (v7c+; falls back to 888)")
    ap.add_argument("--title", default=None, help="video title (video mode); default from --tag")
    ap.add_argument("--no-far", action="store_true", help="old renderer: drop every splat past 60 m, no sky dome")
    ap.add_argument("--cuts", action="store_true", help="video mode: detect scene cuts (crash compilations) and reset the temporal buffer + fusion history")
    ap.add_argument("--cut-thr", type=float, default=30.0)
    ap.add_argument("--tracks", action="store_true", help="draw tracked objects (tracker v2-B: parked cars locked, smoothed size / heading, soft footprints) instead of raw detections (Waymo mode)")
    ap.add_argument("--style", choices=["reality15", "classic", "fsd"], default="reality15", help="reality15 (default) = splat scene from a high drone-like chase camera + blue path ribbon (fsd_view.py); classic = old splat view with boxes / BEV; fsd = low-poly 3-D cars (rejected, experimental)")
    ap.add_argument("--mem", default=None, help="v8 MemNet checkpoint: objects come from the learned object memory streamed over the drive (fsd style, Waymo mode)")
    ap.add_argument("--dump-raw", default=None, help="reality15 style, Waymo mode: save DIR/<tag>/rgb_%%04d.png (clean splat render, 1280x720, no overlays), path_%%04d.png (ribbon mask), alpha_%%04d.png (splat coverage) per frame")
    ap.add_argument("--splat-bg", type=float, default=0.25, help="fsd style: how strongly the Gaussian-splat render shows through as a faded background (0..1)")
    ap.add_argument("--cam-height", type=float, default=1.3)
    ap.add_argument("--cam-x", type=float, default=1.5, help="camera position forward of the vehicle origin (m)")
    ap.add_argument("--pitch-deg", type=float, default=None, help="camera pitch down; default = median of the model's horizon head")
    ap.add_argument("--pitch-stride", type=int, default=20)
    ap.add_argument("--max-pitch-deg", type=float, default=8.0)
    ap.add_argument("--fusions", nargs="+", default=["pred", "off", "pose"])
    ap.add_argument("--seconds", type=int, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--splat-scale", type=float, default=1.3)
    ap.add_argument("--scale-cap", type=float, default=0.3, help="max splat std-dev in metres (the head learns some huge blobs)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = E.load_ema(a.ckpt, a.code_dir, dev)
    say("loaded", meta)
    if a.video:
        a.fusions = [f for f in a.fusions if f != "pose"] or ["pred"]
        st, full_mp4 = run_video(model, dev, a, out)
        info = make_highlight(st, full_mp4, out, a.tag)
        say("highlight", info)
        say("done")
        return
    a.seconds = a.seconds or 20
    ds = G.GTDataset(a.waymo_val, train=False)
    infos, sheets = [], []
    for d in a.drives:
        tag, sub = d.split("=")
        allv, info = run_drive(model, ds, sub, tag, out, dev, a.fusions, a)
        if allv is None:
            continue
        infos.append(info)
        sheets.append(allv[a.fusions[0]])
        if len(allv) > 1:                                                     # fusion comparison: same frame, one row per mode
            k = len(allv[a.fusions[0]]) // 2
            row = [cv2.resize(allv[m][k], (640, 360), interpolation=cv2.INTER_AREA) for m in a.fusions]
            cv2.putText(row[0], "", (0, 0), 0, 1, (0, 0, 0))
            cv2.imwrite(str(out / f"{tag}_fusion_compare.png"), cv2.cvtColor(np.hstack(row), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / f"{tag}_frame_full.png"), cv2.cvtColor(allv[a.fusions[0]][len(allv[a.fusions[0]]) // 2], cv2.COLOR_RGB2BGR))
    sheet_png(sheets, out / "reality_view_sheet.png")
    (out / "reality_view_notes.json").write_text(json.dumps(dict(model=meta, fusions=a.fusions, main_video_fusion=a.fusions[0], drives=infos, bev=f"{BEV_X} m ahead, {BEV_Y} m lateral"), indent=1, default=str))
    say("done")


if __name__ == "__main__":
    main()
