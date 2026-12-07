"""Camera geometry for the painter: rig, Plucker ray maps, FOV-overlap retrieval.

CONVENTIONS (all nuScenes-native, nothing re-derived):
* Camera frame = OpenCV: x right, y down, z forward. nuScenes `calibrated_sensor` = camera -> ego (rotation quaternion (w,x,y,z) + translation), `ego_pose` = ego -> global.
* `cam2glob = ego2glob @ cam2ego` of the sample_data's own ego pose (same as eval/fcw/e2e/data.py c2g).
* "Current ego frame" = ego frame of the CAM_FRONT sample_data at the target time t (E_t). A pose in it is `T = inv(E_t) @ cam2glob`, shape 4x4, camera -> ego_t.
* Ego frame is x forward, y left, z up (nuScenes). Metres.
* K is a 3x3 pinhole matrix in IMAGE pixels of the painter resolution (H x W). Pixel (u, v) = continuous coordinates, pixel centre of column j is u = j + 0.5.
  Latent-resolution K (`latent_K`) divides fx, fy, cx, cy by 8 (latent cell j covers image columns 8j..8j+7, centre 8j+4 = 8 (j + 0.5) / 8 * ... consistent with the same +0.5 rule).
* PLUCKER map of a camera: for each latent cell, unit direction d (in ego_t axes) and moment m = (o x d) * MOMENT_SCALE where o = camera centre in ego_t. 6 channels (d, m).
  MOMENT_SCALE = 0.1 so that the moment of a camera 10 m from the origin is O(1). A point P lies on the ray iff P x d == o x d (unscaled).
ORACLE-POSE ASSUMPTION (v0): the poses of memory frames in the current ego frame come from the dataset ego poses (ground truth), not from an estimator.
"""
import math

import numpy as np
import torch

CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK"]
SRC_H, SRC_W = 900, 1600                 # nuScenes native image size
MOMENT_SCALE = 0.1
DEPTHS = (5.0, 15.0, 40.0)
ZMAX = 60.0                              # a point only counts as seen when it is closer than this to the memory camera (a far-away, tiny view of it is no memory)


def quat_to_R(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float64)


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def resize_crop_params(H, W):
    """image 900x1600 -> (H, W): isotropic scale s, then centre crop. Returns s, x0, y0 of the crop in resized pixels. 288x512 -> s = 0.32, no crop."""
    s = max(H / SRC_H, W / SRC_W)
    nh, nw = int(round(SRC_H * s)), int(round(SRC_W * s))
    return s, (nw - W) / 2.0, (nh - H) / 2.0


def scale_K(K, H, W):
    """native 3x3 K -> K of the (H, W) painter image (resize + centre crop)"""
    s, x0, y0 = resize_crop_params(H, W)
    K = np.array(K, np.float64).copy()
    K[0, :] *= s
    K[1, :] *= s
    K[0, 2] -= x0
    K[1, 2] -= y0
    return K


def latent_K(K):
    """image-resolution K [...,3,3] (torch) -> latent-resolution K (cells of 8 px)"""
    S = torch.tensor([[1 / 8, 0, 0], [0, 1 / 8, 0], [0, 0, 1.0]], dtype=K.dtype, device=K.device)
    return S @ K


def plucker_map(K, T, h, w):
    """K [B,3,3] at the resolution of an h x w map, T [B,4,4] camera -> ego_t. Returns [B,6,h,w] = (unit direction, moment * MOMENT_SCALE)."""
    B = K.shape[0]
    dev, dt = K.device, torch.float32
    K, T = K.float(), T.float()
    v, u = torch.meshgrid(torch.arange(h, device=dev, dtype=dt) + 0.5, torch.arange(w, device=dev, dtype=dt) + 0.5, indexing="ij")
    pix = torch.stack([u, v, torch.ones_like(u)], 0).reshape(1, 3, -1)          # [1,3,hw]
    dc = torch.linalg.solve(K, pix.expand(B, -1, -1))                            # camera-frame direction [B,3,hw]
    d = T[:, :3, :3] @ dc
    d = d / d.norm(dim=1, keepdim=True)
    o = T[:, :3, 3:4].expand(-1, -1, d.shape[-1])
    m = torch.cross(o, d, dim=1) * MOMENT_SCALE
    return torch.cat([d, m], 1).reshape(B, 6, h, w)


def project(P, T, K, H, W, zmin=0.5, zmax=ZMAX):
    """P [B,N,3] points in ego_t, T [B,M,4,4] camera -> ego_t, K [B,3,3] image K shared by the M cameras. -> inside mask [B,M,N] (in front of the camera and inside the image)"""
    R, o = T[..., :3, :3], T[..., :3, 3]
    pc = torch.einsum("bmji,bmnj->bmni", R, P[:, None] - o[:, :, None])       # R^T (P - o)
    z = pc[..., 2]
    u = (K[:, None, None, 0, 0] * pc[..., 0] + K[:, None, None, 0, 2] * z) / z.clamp(min=1e-6)
    v = (K[:, None, None, 1, 1] * pc[..., 1] + K[:, None, None, 1, 2] * z) / z.clamp(min=1e-6)
    return (z > zmin) & (z < zmax) & (u >= 0) & (u < W) & (v >= 0) & (v < H)


def target_points(Kt, Tt, H, W, gh=6, gw=10, depths=DEPTHS):
    """points on the target camera's rays: a gh x gw grid of pixels x depths along the ray (distance from the camera centre). -> [B, gh*gw*len(depths), 3] in ego_t"""
    B = Kt.shape[0]
    dev = Kt.device
    vv, uu = torch.meshgrid((torch.arange(gh, device=dev, dtype=torch.float32) + 0.5) * H / gh, (torch.arange(gw, device=dev, dtype=torch.float32) + 0.5) * W / gw, indexing="ij")
    pix = torch.stack([uu, vv, torch.ones_like(uu)], 0).reshape(1, 3, -1).expand(B, -1, -1)
    d = Tt[:, :3, :3] @ torch.linalg.solve(Kt.float(), pix)
    d = d / d.norm(dim=1, keepdim=True)                                         # [B,3,n]
    dep = torch.tensor(depths, device=dev, dtype=torch.float32).view(1, 1, -1, 1)
    P = Tt[:, :3, 3].view(B, 1, 1, 3) + dep * d.permute(0, 2, 1)[:, :, None, :]  # [B,n,D,3]
    return P.reshape(B, -1, 3)


def fov_overlap(Kt, Tt, Tb, Kb, H, W):
    """Fraction of the target view's sample points (5/15/40 m along a pixel grid of rays) that fall inside each memory frame's image. -> [B,M] in 0..1.
    Tb [B,M,4,4] memory camera poses in ego_t, Kb [B,3,3] their (shared, front) intrinsics."""
    P = target_points(Kt, Tt, H, W)
    return project(P, Tb, Kb.float(), H, W).float().mean(-1)


def retrieve(score, valid, k, mode, gen=None):
    """score [B,M] (index 0 = newest frame), valid [B,M] bool -> idx [B,k] long, ok [B,k] bool.
    fov: highest overlap; ties broken by recency (newest first). random: uniformly among valid frames. Invalid frames only fill up when fewer than k are valid (ok = False)."""
    B, M = score.shape
    if mode == "fov":
        rec = torch.arange(M, device=score.device, dtype=torch.float32).view(1, M) / (M * 1000.0)     # < 1 count step even for the finest overlap fraction
        s = score - rec
    elif mode == "random":
        s = torch.rand(B, M, device=score.device, generator=gen)
    else:
        raise ValueError(mode)
    s = torch.where(valid, s + 10.0, s - 10.0)
    idx = s.topk(min(k, M), dim=1).indices
    return idx, torch.gather(valid, 1, idx)


def yaw_rotation(deg):
    """rotation about the ego z axis (ego_t frame), counter-clockwise seen from above"""
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def synthetic_rig():
    """a nuScenes-like rig for tests: camera -> ego 4x4 per camera (position ~ on the roof, yaw of the optical axis), order CAMS"""
    yaws = [0, 55, -55, 110, -110, 180]
    out = []
    for y in yaws:
        a = math.radians(y)
        zc = np.array([math.cos(a), math.sin(a), 0.0])           # optical axis in ego
        xc = np.array([math.sin(a), -math.cos(a), 0.0])           # right
        yc = np.array([0.0, 0.0, -1.0])                           # down
        out.append(make_T(np.stack([xc, yc, zc], 1), [1.5 * math.cos(a), 1.5 * math.sin(a), 1.5]))
    return np.stack(out)


# ----------------------------------------------------------------------------- reprojection canvas
GROUND_Z = 0.0           # ego-frame height of the road (nuScenes ego origin = on the ground under the rear axle, z up): default of cfg.ground_z
GROUND_MAX = 80.0        # a below-horizon ray counts as hitting the ground only within this distance (m, along the unit ray)
FAR_DIST = 200.0         # rays that do not hit the ground in range: point at this distance (rotation-only reprojection)


def canvas_points(Kt, Tt, h, w, ground_z=GROUND_Z, ground_max=GROUND_MAX, far=FAR_DIST, tgt=None):
    """3-D point hypothesis per latent cell of the target camera. Kt [B,3,3] latent K, Tt [B,4,4] camera -> ego_t. -> P [B,3,h*w] in ego_t.
    Ray below the horizon and hitting the plane z = ground_z within ground_max: that intersection; otherwise o + far * d."""
    if tgt is not None:                                                         # panorama target (panoimg.PanoTarget): its own ray grid
        d, o = tgt.rays()
    else:
        d = plucker_map(Kt, Tt, h, w)[:, :3].reshape(Kt.shape[0], 3, -1)        # unit directions in ego_t
        o = Tt.float()[:, :3, 3:4]
    dz = d[:, 2:3]
    s = (ground_z - o[:, 2:3]) / torch.where(dz.abs() < 1e-9, torch.full_like(dz, -1e-9), dz)
    hit = (dz < 0) & (s > 0) & (s <= ground_max)
    return o + torch.where(hit, s, torch.full_like(s, far)) * d, hit



def safe_grid(g):
    """grid_sample coordinates made safe: NaN / inf / huge values are moved to -2 (outside [-1, 1], so the padding mode applies).
    The CPU kernel of torch reads out of bounds (SIGBUS) on such coordinates instead of raising; the callers' validity masks already exclude these cells."""
    return torch.nan_to_num(g, nan=-2.0, posinf=-2.0, neginf=-2.0).clamp(-2.0, 2.0)


def sample_source(P, T, K, lat, h, w, zmin=0.1):
    """P [B,3,n] ego_t points, source camera pose T [B,4,4] (camera -> ego_t), source LATENT K [B,3,3], lat [B,C,h,w] source latent.
    -> sampled [B,C,n] (bilinear, zeros padding), valid [B,n] (in front of the camera and inside the image).
    Pixel (u, v) is continuous with the centre of cell (i, j) at (j + 0.5, i + 0.5); grid_sample(align_corners=False) wants x = 2 u / w - 1, y = 2 v / h - 1 (-1 = left edge of cell 0, +1 = right edge of cell w-1)."""
    R, o = T[:, :3, :3], T[:, :3, 3:4]
    pc = R.transpose(1, 2) @ (P - o)
    z = pc[:, 2]
    zs = z.clamp(min=1e-6)
    u = (K[:, 0, 0, None] * pc[:, 0] + K[:, 0, 2, None] * z) / zs
    v = (K[:, 1, 1, None] * pc[:, 1] + K[:, 1, 2, None] * z) / zs
    valid = (z > zmin) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    grid = torch.stack([2 * u / w - 1, 2 * v / h - 1], -1)[:, None].clamp(-4.0, 4.0)   # [B,1,n,2]; clamped: points behind / beside the camera give huge coordinates (valid excludes them) that crash grid_sample on CPU (SIGBUS seen with elevated poses)
    out = torch.nn.functional.grid_sample(lat, safe_grid(grid), mode="bilinear", padding_mode="zeros", align_corners=False)[:, :, 0]
    return out, valid


def rot_canvas(Kt, Tt, lat, T, K, ok, h, w, far=FAR_DIST, exact=False):
    """ROTATION-ONLY reprojection of N sources into the target view: every target ray is sent to the point o_t + far * d (d unit ray in ego_t) and projected into each source (far-point hypothesis, no depth, no ground).
    exact=True: the sources are assumed to share the target's camera centre (same-centre panorama): the point is o_src + d, so the result is exactly the homography K_s R_s^T R_t K_t^-1 (no parallax term, no 'far' dependence).
    Kt [B,3,3] target LATENT K, Tt [B,4,4]; lat [B,N,C,h,w], T [B,N,4,4], K [B,N,3,3] source LATENT K, ok [B,N] bool. -> sampled [B,N,C,h,w] (0 where invalid), valid [B,N,1,h,w] (in front of the source camera, inside its image, ok)"""
    B, N, C = lat.shape[:3]
    Kt, Tt = Kt.float(), Tt.float()
    d = plucker_map(Kt, Tt, h, w)[:, :3].reshape(B, 3, -1)
    o = Tt[:, :3, 3:4]
    outs, vs = [], []
    for n in range(N):
        Tn = T[:, n].float()
        P = (Tn[:, :3, 3:4] + d) if exact else (o + far * d)
        s, v = sample_source(P, Tn, K[:, n].float(), lat[:, n].float(), h, w)
        v = v & ok[:, n, None]
        outs.append(s * v[:, None])
        vs.append(v)
    return torch.stack(outs, 1).reshape(B, N, C, h, w), torch.stack(vs, 1).float().reshape(B, N, 1, h, w)


# ----------------------------------------------------------------------------- v3: canvas confidence (all constants UNVERIFIED design choices, see README "v3")
AGE_TAU = 4.0        # s: age factor 1 / (1 + age / AGE_TAU)
FILL_CONF = 0.4      # cap of the confidence of a pinhole-filled cell
NBR_CONF = 0.3       # confidence of a cell filled from a neighbour / generated view (model.add_neighbours)


def src_stretch(P, T, K, h, w):
    """local scale of the flat (homography-like) warp target cell -> source pixel: s = sqrt(|det d(u, v) / d(j, i)|) of the source pixel coordinates of the points P [B,3,h*w] (ego_t) seen by a source camera (pose T, latent K), taken over the target latent grid
    (central differences). s < 1: one target cell covers less than one source cell = the source content is magnified (stretched) by 1 / s. -> [B,h*w]"""
    R, o = T[:, :3, :3], T[:, :3, 3:4]
    pc = R.transpose(1, 2) @ (P - o)
    zs = pc[:, 2].clamp(min=1e-6)
    u = ((K[:, 0, 0, None] * pc[:, 0] + K[:, 0, 2, None] * pc[:, 2]) / zs).reshape(-1, h, w)
    v = ((K[:, 1, 1, None] * pc[:, 1] + K[:, 1, 2, None] * pc[:, 2]) / zs).reshape(-1, h, w)
    uj, ui = torch.gradient(u, dim=(2, 1))
    vj, vi = torch.gradient(v, dim=(2, 1))
    return (uj * vi - ui * vj).abs().clamp(min=1e-12).sqrt().reshape(-1, h * w)


def conf_age(age_s):
    return 1.0 / (1.0 + age_s / AGE_TAU)


def reproject_canvas(Kt, Tt, lat, T, K, age, ok, h, w, ground_z=GROUND_Z, ground_max=GROUND_MAX, far=FAR_DIST, far_ok=None, conf=False, tgt=None):
    """(tgt: optional panoimg.PanoTarget = cylindrical panorama target instead of the pinhole Kt / Tt; Tt must then be tgt.T. Everything else unchanged.)
    Composite the source frames into the target view. Kt [B,3,3] target latent K, Tt [B,4,4]; sources in PRIORITY order (first valid wins):
    lat [B,N,C,h,w], T [B,N,4,4], K [B,N,3,3] latent K, age [B,N] seconds, ok [B,N] bool (False = contributes nothing).
    far_ok [B,N] bool or None: a source with far_ok False only fills target cells whose ray hits the ground plane (the far-point hypothesis is not used for it); None = all sources may use it.
    -> canvas [B,C,h,w] (0 where nothing), valid [B,1,h,w], age map [B,1,h,w] (= age / 8, 0 where invalid).
    conf=True: a 4th output, the GEOMETRIC confidence of the winning source [B,1,h,w] (0 where invalid) = min(1, s) / (1 + baseline / dist), s = src_stretch (< 1 = magnified), baseline = distance between the source and target camera centres,
    dist = distance of the hypothesis point from the source camera (>= 1 m). Exactly 1 for target == source. The age factor is applied by the caller (conf_age)."""
    B, N, C = lat.shape[:3]
    P, hit = canvas_points(Kt.float(), Tt.float(), h, w, ground_z, ground_max, far, tgt=tgt)
    cmap = torch.zeros(B, h * w, device=lat.device, dtype=torch.float32)
    canvas = torch.zeros(B, C, h * w, device=lat.device, dtype=torch.float32)
    filled = torch.zeros(B, h * w, dtype=torch.bool, device=lat.device)
    am = torch.zeros(B, h * w, device=lat.device, dtype=torch.float32)
    for n in range(N):
        s, v = sample_source(P, T[:, n].float(), K[:, n].float(), lat[:, n].float(), lat.shape[-2], lat.shape[-1])      # source grid = lat's own size (= h x w for a pinhole target; a panorama target has its own size)
        v = v & ok[:, n, None] & ~filled
        if far_ok is not None:
            v = v & (far_ok[:, n, None] | hit[:, 0])
        if conf:
            Tn = T[:, n].float()
            bl = (Tn[:, :3, 3] - Tt.float()[:, :3, 3]).norm(dim=1)[:, None]
            dist = (P - Tn[:, :3, 3:4]).norm(dim=1).clamp(min=1.0)
            cn = src_stretch(P, Tn, K[:, n].float(), h, w).clamp(max=1.0) / (1.0 + bl / dist)
            cmap = torch.where(v, cn, cmap)
        canvas = torch.where(v[:, None], s, canvas)
        am = torch.where(v, age[:, n, None].float() / 8.0, am)
        filled = filled | v
    out = (canvas.reshape(B, C, h, w), filled.float().reshape(B, 1, h, w), am.reshape(B, 1, h, w))
    return out + (cmap.reshape(B, 1, h, w),) if conf else out


# ----------------------------------------------------------------------------- depth: G2 grid <-> painter latent grid, forward-splat canvas
# G2 (eval/fcw/e2e) predicts forward depth z (m, along the optical axis) on a gh x gw grid (56 x 96 or 112 x 192) covering its 224 x 384 "hr frame"
# = native 900 x 1600 image resized to 224 rows (s_e = 224 / 900; width round(1600 s_e) = 398) and centre-cropped to 384 columns (x0_e = (398 - 384) // 2 = 7, no vertical crop).
# Grid cell (i, j) covers hr pixels [j W/gw, (j+1) W/gw) x [i H/gh, (i+1) H/gh); its centre is ((j + 0.5) 384 / gw, (i + 0.5) 224 / gh)   [e2e/geom.py ray_grid, e2e/model.py decode_gaussians].
# Painter latent cell (i, j) of an H x W painter image: centre at image pixel (8 (j + 0.5), 8 (i + 0.5)) = native ((8 (j + 0.5) + x0_p) / s_p, (8 (i + 0.5) + y0_p) / s_p) with resize_crop_params(H, W).
# Both are the SAME camera, so a latent cell centre maps to the hr-frame point u_hr = native_u * s_e - x0_e, v_hr = native_v * s_e. Cells with u_hr outside [0, 384) (the 1.6 % each side that G2 crops) have no depth.
DEPTH_MIN, DEPTH_MAX = 1.0, 80.0         # source cells with a depth outside this range are ignored by the splat canvas
G2_H, G2_W = 224, 384
CUR_PREF = 0.05                          # a memory point must be > 5 % nearer than the current frame's point to occlude it
SEC_PEN = 1.05                           # key penalty of the extra (non-primary) footprint cells
MAG_SEC = 1.25                           # a source cell is spread to a 2 x 2 footprint only when it is magnified by more than this in the target view
FILL_MIN = 6                             # an empty cell with >= this many of its 8 neighbours filled is a pinhole and is filled


def g2_crop(native_h=SRC_H, native_w=SRC_W):
    """-> s_e, x0_e of the G2 hr frame (exactly eval/fcw/e2e/data.py NuscDS.load_img)"""
    s = 224.0 / native_h
    nw = int(round(native_w * s))
    return s, (nw - G2_W) // 2


def g2_K4(K_native):
    """native 3x3 K -> (fu, fv, cu, cv) of the 224 x 384 hr frame (e2e/data.py NuscDS.K_of)"""
    s, x0 = g2_crop()
    K = np.asarray(K_native, np.float64)
    return np.array([K[0, 0] * s, K[1, 1] * s, K[0, 2] * s - x0, K[1, 2] * s], np.float32)


def latent_to_g2(H, W, h=None, w=None):
    """for every latent cell centre of an H x W painter image: (u_hr, v_hr) [h,w] in the 224 x 384 G2 frame, grid_sample coordinates [h,w,2] over that frame, inside mask [h,w]"""
    h, w = h or H // 8, w or W // 8
    s_p, x0_p, y0_p = resize_crop_params(H, W)
    s_e, x0_e = g2_crop()
    jj = (torch.arange(w, dtype=torch.float64) + 0.5) * 8
    ii = (torch.arange(h, dtype=torch.float64) + 0.5) * 8
    u_nat = (jj + x0_p) / s_p
    v_nat = (ii + y0_p) / s_p
    u_hr = (u_nat * s_e - x0_e)[None, :].expand(h, w)
    v_hr = (v_nat * s_e)[:, None].expand(h, w)
    grid = torch.stack([2 * u_hr / G2_W - 1, 2 * v_hr / G2_H - 1], -1)
    inside = (u_hr >= 0) & (u_hr < G2_W) & (v_hr >= 0) & (v_hr < G2_H)
    return u_hr.float(), v_hr.float(), grid.float(), inside


def depth_to_latent(depth, H, W):
    """G2 depth grids [N,gh,gw] (m, float; nan / <= 0 = invalid) -> [N,h,w] metres on the painter latent grid, 0 where there is no depth.
    Bilinear in log-depth at the geometric position of each latent cell centre (grid_sample, align_corners=False); a cell is invalid when its centre is outside the G2 frame or any of the 4 grid cells it blends is invalid."""
    d = torch.as_tensor(depth, dtype=torch.float32)
    if d.ndim == 2:
        d = d[None]
    N = d.shape[0]
    h, w = H // 8, W // 8
    _, _, grid, inside = latent_to_g2(H, W, h, w)
    good = torch.isfinite(d) & (d > 0)
    ld = torch.where(good, d.clamp(min=1e-3).log(), torch.zeros_like(d))
    g = grid[None].expand(N, -1, -1, -1)
    F = torch.nn.functional
    s = F.grid_sample(ld[:, None], safe_grid(g), mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    gv = F.grid_sample(good[:, None].float(), safe_grid(g), mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    return torch.where(inside[None] & (gv > 0.999), s.exp(), torch.zeros_like(s))


def splat_canvas(Kt, Tt, lat, depth, dok, T, K, age, prefer, h, w, dmin=DEPTH_MIN, dmax=DEPTH_MAX, cur_pref=CUR_PREF, mag_sec=MAG_SEC, sec_pen=SEC_PEN, fill_min=FILL_MIN, conf=False, tgt=None):
    """(tgt: optional panoimg.PanoTarget: the target is a cylindrical panorama of h x w cells; projection, magnification and key (= range from the panorama centre) come from it, columns wrap around.)
    Depth-based forward splat with ONE z-buffer over all sources. Kt [B,3,3] target latent K, Tt [B,4,4] camera -> ego_t; sources: lat [B,N,C,h,w], depth [B,N,h,w] (m, forward z in the source camera, 0 = none),
    dok [B,N] bool (source has a usable depth map and is valid), T [B,N,4,4] camera -> ego_t, K [B,N,3,3] latent K, age [B,N] s, prefer [N] bool (True = current frame: wins when within cur_pref of the nearest other point).
    Every source cell (centre (j + .5, i + .5)) is unprojected with its depth to ego_t, projected into the target; the cell containing the projection receives the latent (key = target z); if the cell is magnified by more than mag_sec in the
    target, the other 3 cells of the 2 x 2 footprint are candidates too (key x sec_pen, so a primary point of the same cell wins). Nearest key per target cell wins (scatter amin, ties -> lowest point id).
    Empty cells with >= fill_min of 8 neighbours filled are filled from the FARTHEST neighbour (pinhole, background side). -> canvas [B,C,h,w], valid [B,1,h,w], age/8 [B,1,h,w], target z [B,1,h,w] (m, 0 where invalid)
    conf=True: a 5th output, the GEOMETRIC confidence [B,1,h,w] = min(1, 1 / mag) of the winning source cell (mag = linear magnification of that source cell in the target view, = 1 for target == source; 0 where invalid),
    capped at FILL_CONF for pinhole-filled cells. The age factor is applied by the caller."""
    B, N, C = lat.shape[:3]
    dev = lat.device
    hs, ws = lat.shape[-2:]                                                                   # source grid (== target grid h x w for a pinhole target)
    hwt, hws = h * w, hs * ws
    Kt, Tt, K, T = Kt.float(), Tt.float(), K.float(), T.float()
    v_, u_ = torch.meshgrid(torch.arange(hs, device=dev, dtype=torch.float32) + 0.5, torch.arange(ws, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
    pix = torch.stack([u_, v_, torch.ones_like(u_)], 0).reshape(1, 1, 3, hws)
    ray = torch.linalg.inv(K) @ pix                                                         # [B,N,3,hw], z = 1
    d = depth.float().reshape(B, N, hws)
    Pe = T[:, :, :3, :3] @ (ray * d[:, :, None]) + T[:, :, :3, 3:4]                         # ego_t points [B,N,3,hw]
    if tgt is None:
        pt = Tt[:, None, :3, :3].transpose(-1, -2) @ (Pe - Tt[:, None, :3, 3:4])                # target camera frame
        zt = pt[:, :, 2]
        zs = zt.clamp(min=1e-6)
        ut = Kt[:, None, 0, 0, None] * pt[:, :, 0] / zs + Kt[:, None, 0, 2, None]
        vt = Kt[:, None, 1, 1, None] * pt[:, :, 1] / zs + Kt[:, None, 1, 2, None]
        mag = d * Kt[:, None, 0, 0, None] / (K[:, :, 0, 0, None] * zs)
    else:
        ut, vt, zt, ks = tgt.project(Pe)                                                         # zt = range from the panorama centre (the z-buffer key), ks = cells per metre at that range
        mag = d * ks / K[:, :, 0, 0, None]
    good = dok[:, :, None] & torch.isfinite(d) & (d >= dmin) & (d <= dmax) & (zt > 0.1) & torch.isfinite(ut) & torch.isfinite(vt)
    ui, vi = torch.floor(ut.clamp(-1e4, 1e4)), torch.floor(vt.clamp(-1e4, 1e4))             # primary cell
    j0, i0 = torch.floor(ut.clamp(-1e4, 1e4) - 0.5), torch.floor(vt.clamp(-1e4, 1e4) - 0.5)  # top-left cell of the 2 x 2 footprint
    rank = (1.0 + cur_pref * (~prefer.to(dev))[None, :, None].float() + 1e-4 * torch.arange(N, device=dev).view(1, N, 1).float())
    key0 = zt * rank
    bidx = torch.arange(B, device=dev).view(B, 1, 1)
    big = B * N * hws
    pid0 = (bidx * N + torch.arange(N, device=dev).view(1, N, 1)) * hws + torch.arange(hws, device=dev).view(1, 1, hws)
    lins, keys, pids = [], [], []
    for di in (0, 1):
        for dj in (0, 1):
            ci, cj = i0 + di, j0 + dj
            prim = (ci == vi) & (cj == ui)
            if tgt is not None and tgt.wrap:
                cj = torch.remainder(cj, w)                                                      # columns wrap around
            allow = good & (ci >= 0) & (ci < h) & (cj >= 0) & (cj < w) & (prim | (mag > mag_sec))
            lin = bidx * hwt + ci.long().clamp(0, h - 1) * w + cj.long().clamp(0, w - 1)
            lins.append(torch.where(allow, lin, torch.full_like(lin, B * hwt)))
            keys.append(torch.where(allow, key0 * torch.where(prim, torch.ones_like(key0), torch.full_like(key0, sec_pen)), torch.full_like(key0, float("inf"))))
            pids.append(pid0)
    lin, key, pid = torch.cat(lins, 1).reshape(-1), torch.cat(keys, 1).reshape(-1), torch.cat(pids, 1).reshape(-1)
    zb = torch.full((B * hwt + 1,), float("inf"), device=dev)
    zb.scatter_reduce_(0, lin, key, "amin", include_self=True)
    win = torch.isfinite(key) & (key == zb[lin])
    pb = torch.full((B * hwt + 1,), big, device=dev, dtype=torch.long)
    pb.scatter_reduce_(0, lin, torch.where(win, pid, torch.full_like(pid, big)), "amin", include_self=True)
    pb = pb[:B * hwt]
    filled = pb < big
    wid = pb.clamp(max=big - 1)
    canvas = lat.float().permute(0, 1, 3, 4, 2).reshape(big, C)[wid] * filled[:, None]
    amap = (age.float() / 8.0)[:, :, None].expand(B, N, hws).reshape(big)[wid] * filled
    zmap = zt.reshape(big)[wid] * filled
    cmap = (1.0 / mag.clamp(min=1e-6)).clamp(max=1.0).reshape(big)[wid] * filled
    canvas, amap, zmap, filled = canvas.reshape(B, h, w, C).permute(0, 3, 1, 2), amap.reshape(B, 1, h, w), zmap.reshape(B, 1, h, w), filled.reshape(B, 1, h, w)
    cmap = cmap.reshape(B, 1, h, w)
    if fill_min > 0:                                                                          # pinhole fill from the farthest filled neighbour
        F = torch.nn.functional
        feat = torch.cat([canvas, amap, zmap, filled.float(), cmap], 1)
        if tgt is not None and tgt.wrap:
            nb = F.unfold(F.pad(feat, (1, 1, 0, 0), mode="circular"), 3, padding=(1, 0)).reshape(B, C + 4, 9, hwt)
        else:
            nb = F.unfold(feat, 3, padding=1).reshape(B, C + 4, 9, hwt)
        nv = nb[:, C + 2]                                                                     # neighbour valid [B,9,hw]
        nz = torch.where(nv > 0, nb[:, C + 1], torch.full_like(nb[:, C + 1], -1.0))
        k = nz.argmax(1)                                                                      # farthest valid neighbour
        pick = torch.gather(nb, 2, k[:, None, None, :].expand(-1, C + 4, 1, -1))[:, :, 0]     # [B,C+4,hw]
        hole = (~filled.reshape(B, hwt)) & (nv.sum(1) >= fill_min)
        canvas = torch.where(hole.reshape(B, 1, h, w), pick[:, :C].reshape(B, C, h, w), canvas)
        amap = torch.where(hole.reshape(B, 1, h, w), pick[:, C:C + 1].reshape(B, 1, h, w), amap)
        zmap = torch.where(hole.reshape(B, 1, h, w), pick[:, C + 1:C + 2].reshape(B, 1, h, w), zmap)
        cmap = torch.where(hole.reshape(B, 1, h, w), pick[:, C + 3:C + 4].reshape(B, 1, h, w).clamp(max=FILL_CONF), cmap)
        filled = filled | hole.reshape(B, 1, h, w)
    return (canvas, filled.float(), amap, zmap, cmap) if conf else (canvas, filled.float(), amap, zmap)


def depth_canvas(Kt, Tt, lat, depth, dok, T, K, age, ok, prefer, far_ok, h, w, ground_z=GROUND_Z, ground_max=GROUND_MAX, far=FAR_DIST, conf=False, tgt=None):
    """(tgt: optional panoimg.PanoTarget, see splat_canvas; pass Kt = tgt.K, Tt = tgt.T; the target z of the ground fallback is then the range from the panorama centre.)
    Depth canvas = splat_canvas, then the flat-ground hypothesis (reproject_canvas, priority order of the sources) for target cells the splat left empty, ONLY for rays that hit the ground plane
    (far-point hypothesis only for sources with far_ok, i.e. the current frame). Sources with dok False (no depth, e.g. the oracle frame) take part in the fallback only.
    -> [B,C+3,h,w] = latent (C), valid (1), age / 8 (1), target z / 80 (1, clipped to 1; 0 where invalid). conf=True: (that, confidence [B,1,h,w]) with confidence = geometric (splat: min(1, 1/mag); fallback: reproject_canvas conf) x conf_age(age), 0 where invalid"""
    B, N, C = lat.shape[:3]
    # Sources are composited in PRIORITY order (current frame first, then memory newest -> oldest), each with its own z-buffer; a later source only
    # fills cells that are still empty. (One z-buffer over all frames let memory points with noisy depth overwrite the live frame: 2026-12-02 probe,
    # front-target canvas differed from the current latent on ~80 % of the cells while driving.)
    order = [int(i) for i in torch.nonzero(prefer).flatten().tolist()] + [i for i in range(N) if not bool(prefer[i])]
    c = v = a = z = cg = None
    one = torch.ones(1, dtype=torch.bool, device=lat.device)
    for i in order:
        ci, vi, ai, zi, gi = splat_canvas(Kt, Tt, lat[:, i:i + 1], depth[:, i:i + 1], (dok & ok)[:, i:i + 1], T[:, i:i + 1], K[:, i:i + 1], age[:, i:i + 1], one, h, w, conf=True, tgt=tgt)
        if c is None:
            c, v, a, z, cg = ci, vi, ai, zi, gi
            # the live frame also gets its flat / far-point fallback BEFORE any memory frame (its far cells, depth > 80 m or missing, are exact under pure rotation)
            fc0, fv0, fa0, fg0 = reproject_canvas(Kt, Tt, lat[:, i:i + 1], T[:, i:i + 1], K[:, i:i + 1], age[:, i:i + 1], ok[:, i:i + 1], h, w, ground_z, ground_max, far, far_ok=far_ok[:, i:i + 1], conf=True, tgt=tgt)
            t0 = (v == 0) & (fv0 > 0)
            c, a, z, cg = torch.where(t0, fc0, c), torch.where(t0, fa0, a), torch.where(t0, torch.full_like(z, DEPTH_MAX), z), torch.where(t0, fg0, cg)
            v = torch.maximum(v, fv0 * t0.float())
        else:
            take = (v == 0) & (vi > 0)
            c, a, z, cg = torch.where(take, ci, c), torch.where(take, ai, a), torch.where(take, zi, z), torch.where(take, gi, cg)
            v = torch.maximum(v, vi * take.float())
    fc, fv, fa, fg = reproject_canvas(Kt, Tt, lat, T, K, age, ok, h, w, ground_z, ground_max, far, far_ok=far_ok, conf=True, tgt=tgt)
    P, hit = canvas_points(Kt.float(), Tt.float(), h, w, ground_z, ground_max, far, tgt=tgt)
    if tgt is None:
        zg = (Tt.float()[:, None, :3, :3].transpose(-1, -2) @ (P - Tt.float()[:, :3, 3:4]).unsqueeze(1))[:, 0, 2]      # target z of the hypothesis point [B,hw]
    else:
        zg = (P - Tt.float()[:, :3, 3:4]).norm(dim=1)
    zf = torch.where(hit[:, 0], zg.clamp(0.0, DEPTH_MAX), torch.full_like(zg, DEPTH_MAX)).reshape(B, 1, h, w)
    use = (v == 0) & (fv > 0)
    c = torch.where(use, fc, c)
    a = torch.where(use, fa, a)
    z = torch.where(use, zf, z)
    cg = torch.where(use, fg, cg)
    v = torch.maximum(v, fv * use.float())
    out = torch.cat([c, v, a, (z.clamp(max=DEPTH_MAX) / DEPTH_MAX) * v], 1)
    return (out, cg * conf_age(a * 8.0) * v) if conf else out
