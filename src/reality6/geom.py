"""Camera geometry for the Phase 6 prototype.

Frames
  ego/world : x forward, y left, z up (metres). World = ego frame of the first processed video frame, ground z = 0.
  camera    : OpenCV (x right, y down, z forward). The dashcam sits at CAM_X metres ahead of the ego origin, CAM_H above the road, pitched down by `pitch`.
Working image: 288 x 512 (H x W), the full 16:9 video frame. The v7.5 model sees the centred 3:2 crop of it, scaled to 224 x 384 (rows 16..240 of 256),
exactly as eval/fcw/hydra/reality_view.py video_frames(fit="crop") does. CROP_* below map between the two.
"""
import math

import numpy as np

H, W = 288, 512
CAM_X, CAM_H = 1.5, 1.3                    # same assumed mount as reality_view.py
# model frame (224 x 384) -> working frame (288 x 512): x = CROP_X0 + S * u ; y = S * (v + 16),  S = 432/384 = 1.125
CROP_S = 1.125
CROP_X0 = (W - 432) / 2.0                  # 40


def model_to_work_K(f_model):
    """focal in px of the 384-wide model frame -> intrinsics of the 512x288 working frame (principal point at the centre of the crop)."""
    f = f_model * CROP_S
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]], np.float32)


def pitch_from_horizon(horizon_frac, f_model, max_deg=8.0):
    """horizon head = row of the horizon as a fraction of the 224-row model frame. Camera pitched down => horizon above the centre."""
    tan_p = (112.0 - horizon_frac * 224.0) / f_model
    p = math.atan(tan_p)
    return float(np.clip(p, -math.radians(max_deg), math.radians(max_deg)))


def cam_to_ego_R(pitch):
    """columns = camera right, down, forward expressed in the ego frame (x fwd, y left, z up); camera pitched down by `pitch`."""
    fwd = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.cross(fwd, right)            # right x down = fwd  =>  down = fwd x right
    return np.stack([right, down, fwd], 1)


def se2_to_T(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


def dashcam_T_world_cam(pose, pitch):
    """4x4 camera-to-world for the real camera at ego pose (x, y, yaw)."""
    T_ego = se2_to_T(*pose)
    T_c = np.eye(4)
    T_c[:3, :3] = cam_to_ego_R(pitch)
    T_c[:3, 3] = [CAM_X, 0.0, CAM_H]
    return T_ego @ T_c


def chase_T_world_cam(pose, az_deg=0.0, back=7.0, up=3.5, ahead=15.0, el_extra_deg=0.0):
    """camera-to-world (OpenCV axes) of the chase / drone camera: `back` m behind and `up` m above the ego, looking at a point `ahead` m in front of
    the ego. az_deg orbits the camera around the ego-ahead target (0 = straight behind, + = towards the vehicle's left)."""
    x, y, yaw = pose
    tgt = np.array([x + ahead * math.cos(yaw), y + ahead * math.sin(yaw), 0.6])
    r0 = math.hypot(back + ahead, 0.0)                     # horizontal radius from the target to the camera at az = 0
    a = yaw + math.pi + math.radians(az_deg)               # direction target -> camera
    el = math.atan2(up, back + ahead) + math.radians(el_extra_deg)
    rr = math.hypot(back + ahead, up)
    pos = tgt + rr * np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
    return look_at(pos, tgt)


def look_at(pos, tgt, up=(0, 0, 1.0)):
    f = tgt - pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.array(up))                          # camera right (world); f x up
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)                                     # camera down = f x right
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = r, d, f, pos
    return T


def chase_K(width=W, height=H, vfov_deg=60.0):
    f = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]], np.float32)


def unproject(depth, K, T_c2w, rgb=None, stride=4, zmax=70.0, zmin=0.5, foot_mul=0.45):
    """depth [H,W] (m, along the optical axis, NaN/<=0 invalid) -> world points [N,3], colours [N,3] (0..1), footprint radius [N] (m), pixel index [N,2]."""
    h, w = depth.shape
    vs, us = np.meshgrid(np.arange(stride // 2, h, stride), np.arange(stride // 2, w, stride), indexing="ij")
    z = depth[vs, us]
    ok = np.isfinite(z) & (z > zmin) & (z < zmax)
    us, vs, z = us[ok], vs[ok], z[ok]
    xc = (us - K[0, 2]) * z / K[0, 0]
    yc = (vs - K[1, 2]) * z / K[1, 1]
    P = np.stack([xc, yc, z, np.ones_like(z)], 0)
    Pw = (T_c2w @ P)[:3].T
    col = rgb[vs, us] / 255.0 if rgb is not None else None
    foot = z * stride / K[0, 0] * foot_mul      # Gaussian std-dev = foot_mul x the pixel-grid spacing at that depth
    return Pw.astype(np.float32), (col.astype(np.float32) if col is not None else None), foot.astype(np.float32), np.stack([us, vs], 1)


def project(P, K, T_c2w):
    """world points [N,3] -> pixel uv [N,2], camera z [N]"""
    Tw2c = np.linalg.inv(T_c2w)
    pc = P @ Tw2c[:3, :3].T + Tw2c[:3, 3]
    z = pc[:, 2]
    uv = pc[:, :2] / np.maximum(z[:, None], 1e-6) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    return uv, z


def ribbon_world(path3, pose, width=1.7):
    """v7.5 path3 (5 points at +0.5/1/1.5/2/3 s, vehicle frame: forward, RIGHT, metres) -> smooth centre line + left/right edges in the WORLD frame, [40,3] each.
    Same smoothing as reality_view.Reality.path_poly (cubic fit vs arclength). Returns None if the vehicle barely moves."""
    p = np.asarray(path3, np.float64)
    pts = np.vstack([[0.0, 0.0], np.stack([p[:, 0], -p[:, 1]], -1)])
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if seg[-1] < 1.5:
        return None
    deg = 3 if len(pts) > 4 else 2
    cx, cy = np.polyfit(seg, pts[:, 0], deg), np.polyfit(seg, pts[:, 1], deg)
    s = np.linspace(0, seg[-1], 40)
    c = np.stack([np.polyval(cx, s), np.polyval(cy, s)], -1)
    tg = np.gradient(c, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-6)
    nrm = np.stack([-tg[:, 1], tg[:, 0]], -1) * width / 2
    x, y, yaw = pose
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    out = []
    for q in (c, c + nrm, c - nrm):
        w = q @ R.T + np.array([x, y])
        out.append(np.concatenate([w, np.full((len(w), 1), 0.02)], 1))
    return out                                             # centre, left, right


def draw_ribbon(img, ribbon, K, T_c2w, color=(40, 120, 255), alpha=0.55):
    """overlay the blue path ribbon (triangle strip on the road) on an RGB uint8 image. Drawn with cv2 (imported lazily)."""
    import cv2
    if ribbon is None:
        return img
    c, l, r = ribbon
    uvl, zl = project(l, K, T_c2w)
    uvr, zr = project(r, K, T_c2w)
    uvc, zc = project(c, K, T_c2w)
    lay = np.zeros(img.shape, np.uint8)
    img = np.ascontiguousarray(img)
    for i in range(len(c) - 1):
        if min(zl[i], zl[i + 1], zr[i], zr[i + 1]) < 0.3:
            continue
        q = np.array([uvl[i], uvl[i + 1], uvr[i + 1], uvr[i]], np.float32)
        if not np.all(np.isfinite(q)) or np.abs(q).max() > 1e5:
            continue
        cv2.fillConvexPoly(lay, q.astype(np.int32), color, lineType=cv2.LINE_AA)
    m = lay.sum(-1, keepdims=True) > 0
    out = np.where(m, (img * (1 - alpha) + lay * alpha), img).astype(np.uint8)
    return out


class VisualOdometry:
    """Yaw from monocular 2-view geometry on KLT tracks (essential matrix + RANSAC, camera intrinsics K). Forward distance = the v7.5 speed head x dt.
    A small-angle sanity clamp and EMA smoothing keep RANSAC failures (few inliers, dynamic scenes) from kicking the pose."""

    def __init__(self, K, max_rate_deg_s=45.0):
        import cv2
        self.cv2, self.K, self.prev, self.max_rate = cv2, K, None, max_rate_deg_s
        self.yaw_rate = 0.0
        self.stats = []

    def step(self, rgb, dt):
        cv2 = self.cv2
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        dyaw = 0.0
        if self.prev is not None:
            p0 = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 8)
            if p0 is not None and len(p0) > 30:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(21, 21), maxLevel=3)
                ok = st[:, 0] == 1
                a, b = p0[ok, 0], p1[ok, 0]
                if len(a) > 30:
                    E, inl = cv2.findEssentialMat(a, b, self.K, cv2.RANSAC, 0.999, 1.0)
                    if E is not None and E.shape == (3, 3):
                        n, R, t, inl2 = cv2.recoverPose(E, a, b, self.K, mask=inl)
                        if n >= 25:
                            dyaw = math.atan2(R[0, 2], R[2, 2])          # camera turned left (ccw seen from above) > 0
                            lim = math.radians(self.max_rate) * dt
                            dyaw = float(np.clip(dyaw, -lim, lim))
                        self.stats.append(int(n))
        self.prev = g
        self.yaw_rate = 0.5 * self.yaw_rate + 0.5 * dyaw / max(dt, 1e-3)
        return self.yaw_rate * dt                                       # smoothed yaw increment (rad)


def advance_pose(pose, speed, dyaw, dt):
    """SE(2) constant-curvature step in the ego frame."""
    x, y, yaw = pose
    d = max(speed, 0.0) * dt
    ym = yaw + 0.5 * dyaw
    return (x + d * math.cos(ym), y + d * math.sin(ym), yaw + dyaw)
