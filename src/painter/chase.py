"""Tesla-Reality-View-style CHASE camera for the painter (INFERENCE ONLY, the model is not retrained; it only ever saw car-height cameras, so this is OUT OF DISTRIBUTION on purpose).

chase_pose(): virtual camera -> ego_t (OpenCV axes, ego x forward / y left / z up, origin on the ground under the rear axle, see geom.py). Orbit yaw 0 = behind the car looking forward, positive = counter-clockwise seen from above
(yaw 90 puts the camera on the car's RIGHT side, looking along +y, i.e. towards the car's left). Camera and look-at point are both rotated about the car centre (pivot).
Overlays (drawn AFTER decoding, image space, chase projection): shaded 3-D box model of the ego car (faces back-face culled and painter-sorted), translucent blue path ribbon on the ground from GROUND-TRUTH future ego poses (demo).
Car dimensions are config values (cfg.car_*), UNVERIFIED: Renault Zoe numbers from memory, rear bumper 0.9 m behind the ego origin."""
import numpy as np
import torch
import cv2

from . import geom as G

BLUE = np.array([30, 120, 255], np.float32)
LIGHT = np.array([-0.35, 0.45, 0.82]); LIGHT = LIGHT / np.linalg.norm(LIGHT)         # fixed in the ego frame


def pivot_x(cfg):
    """x of the car centre in the ego frame (orbit centre)"""
    return cfg.car_len / 2 - cfg.car_rear


def _rz(deg):
    return G.yaw_rotation(deg)


def chase_pose(yaw=0.0, dist=7.0, height=3.2, look=12.0, pivot=0.0):
    """-> T [4,4] float64 camera -> ego_t. yaw = orbit angle (deg) about the vertical axis through (pivot, 0): 0 = behind the car looking forward.
    camera at (-dist, 0, height) and look-at (look, 0, 0) at yaw 0, both rotated by yaw about the pivot."""
    p = np.array([pivot, 0.0, 0.0])
    R = _rz(yaw)
    cam = p + R @ (np.array([-dist, 0.0, 0.0]) - p) + np.array([0, 0, height])
    la = p + R @ (np.array([look, 0.0, 0.0]) - p)
    z = la - cam; z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x = x / np.linalg.norm(x)          # right
    y = np.cross(z, x)                                                # down
    return G.make_T(np.stack([x, y, z], 1), cam)


def chase_K(K, fov=1.0):
    """front camera K (3x3, image pixels), optionally wider: focal lengths / fov (fov 1.0 = identical)"""
    K = np.array(K, np.float64).copy()
    K[0, 0] /= fov; K[1, 1] /= fov
    return K


def chase_from_cfg(cfg, yaw, K):
    return chase_pose(yaw, cfg.chase_dist, cfg.chase_height, cfg.chase_look, pivot_x(cfg)), chase_K(K, cfg.chase_fov)


def project_np(P, T, K):
    """P [N,3] ego_t points -> (u, v, z_cam) arrays; K at the resolution of the image you draw on"""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    pc = (P - T[:3, 3]) @ T[:3, :3]
    z = pc[:, 2]
    zz = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return K[0, 0] * pc[:, 0] / zz + K[0, 2], K[1, 1] * pc[:, 1] / zz + K[1, 2], z


# ------------------------------------------------------------------ ego car model
def car_faces(cfg):
    """list of (corners [4,3] ego_t, rgb, centre of the solid it belongs to, depth bias). Body box + tapered cabin + light strips."""
    L, W, Hh, r = cfg.car_len, cfg.car_wid, cfg.car_hgt, cfg.car_rear
    x0, x1 = -r, L - r
    z0, z1, zr = 0.12, 0.95 * Hh * 0.6, Hh                                    # body bottom, body top (belt line), roof
    body = (214, 216, 222); roof = (58, 62, 72); glass = (28, 36, 52); tail = (200, 30, 30); head = (255, 240, 190)
    faces = []

    def box(xa, xb, ya, yb, za, zb):
        c = [(xa, ya, za), (xb, ya, za), (xb, yb, za), (xa, yb, za), (xa, ya, zb), (xb, ya, zb), (xb, yb, zb), (xa, yb, zb)]
        return np.array(c, float)

    b = box(x0, x1, -W / 2, W / 2, z0, z1)
    cen = b.mean(0)
    quads = {"bottom": (0, 1, 2, 3), "top": (4, 5, 6, 7), "rear": (0, 3, 7, 4), "front": (1, 2, 6, 5), "right": (0, 1, 5, 4), "left": (3, 2, 6, 7)}
    for k, q in quads.items():
        faces.append((b[list(q)], body, cen, 0.0))
    # lights on the front (yellow-white) and rear (red) faces, slightly outside
    for xx, col in ((x1 + 0.01, head), (x0 - 0.01, tail)):
        for sy in (-1, 1):
            ya, yb = sorted((sy * W * 0.42, sy * W * 0.22))
            faces.append((np.array([(xx, ya, z1 - 0.28), (xx, yb, z1 - 0.28), (xx, yb, z1 - 0.10), (xx, ya, z1 - 0.10)]), col, cen, -0.05))
    # cabin: bottom rectangle at z1, top (roof) rectangle shorter and slightly narrower
    cl, cr = x0 + 0.26 * L, x0 + 0.80 * L                                     # bottom rear / front x
    tl, tr = x0 + 0.34 * L, x0 + 0.62 * L                                     # roof rear / front x
    wb, wt = 0.44 * W, 0.38 * W
    cb = np.array([(cl, -wb, z1), (cr, -wb, z1), (cr, wb, z1), (cl, wb, z1), (tl, -wt, zr), (tr, -wt, zr), (tr, wt, zr), (tl, wt, zr)], float)
    cc = cb.mean(0)
    faces.append((cb[[4, 5, 6, 7]], roof, cc, 0.0))
    for k in ("rear", "front", "right", "left"):
        faces.append((cb[list(quads[k])], glass, cc, 0.0))
    return faces


def _shade(n, col, amb=0.5):
    f = amb + (1 - amb) * max(0.0, float(n @ LIGHT))
    return tuple(int(min(255, c * f)) for c in col)


def draw_car(img, T, K, cfg):
    """img uint8 RGB [H,W,3] (modified in place); T camera -> ego_t, K at the image resolution. Returns the list of (u,v,z) of the 8 body-box corners projected (for checks)."""
    cam = T[:3, 3]
    items = []
    for cor, col, cen, bias in car_faces(cfg):
        n = np.cross(cor[1] - cor[0], cor[2] - cor[0]); n = n / (np.linalg.norm(n) + 1e-12)
        if n @ (cor.mean(0) - cen) < 0:
            n = -n                                                           # outward
        if n @ (cam - cor.mean(0)) <= 0:
            continue                                                         # back face
        u, v, z = project_np(cor, T, K)
        if (z < 0.2).any():
            continue
        items.append((np.linalg.norm(cor.mean(0) - cam) + bias, np.stack([u, v], 1), _shade(n, col)))
    for _d, pts, col in sorted(items, key=lambda a: -a[0]):                  # far first
        cv2.fillConvexPoly(img, np.round(pts * 16).astype(np.int32), col, cv2.LINE_AA, shift=4)
    return items


def car_box_corners(cfg):
    L, W, Hh, r = cfg.car_len, cfg.car_wid, cfg.car_hgt, cfg.car_rear
    return np.array([(x, y, z) for x in (-r, L - r) for y in (-W / 2, W / 2) for z in (0.0, Hh)])


# ------------------------------------------------------------------ path ribbon
def ribbon_centerline(path, cfg, ds_m=0.5):
    """path [m,4] rows (t, x, y, z) in ego_t (GROUND-TRUTH dataset ego poses) -> (xy [n,2], s [n] arclength from the ego origin), only the part from the front bumper on, t <= horizon.
    Time interpolation of the 2 Hz keyframes, light smoothing. Empty when the car barely moves (< 2 m beyond the bumper)."""
    path = np.asarray(path, float)
    tt = np.arange(0, cfg.chase_horizon + 1e-6, 0.1)
    tt = tt[tt <= path[-1, 0] + 1e-9]
    if len(tt) < 2:
        return np.zeros((0, 2)), np.zeros(0)
    xy = np.stack([np.interp(tt, path[:, 0], path[:, 1]), np.interp(tt, path[:, 0], path[:, 2])], 1)
    if len(xy) > 4:
        k = np.pad(xy, ((1, 1), (0, 0)), mode="edge")
        xy = np.concatenate([xy[:1], ((k[:-2] + k[1:-1] + k[2:]) / 3)[1:-1], xy[-1:]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    s0 = cfg.car_len - cfg.car_rear                                           # front bumper arclength from the ego origin
    if s[-1] - s0 < 2.0:
        return np.zeros((0, 2)), np.zeros(0)
    ss = np.arange(s0, s[-1], ds_m)
    return np.stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])], 1), ss


def ribbon_quads(path, cfg):
    """-> list of (corners [4,3] ego_t, alpha) quads on the ground, alpha fades linearly with arclength (0.45 -> ~0.12)"""
    c, s = ribbon_centerline(path, cfg)
    if len(c) < 2:
        return []
    tg = np.gradient(c, axis=0); tg = tg / (np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9)
    nl = np.stack([-tg[:, 1], tg[:, 0]], 1) * cfg.ribbon_width / 2
    z = 0.02 + cfg.ground_z
    L = c + nl; R = c - nl
    out = []
    for i in range(len(c) - 1):
        q = np.array([[*L[i], z], [*L[i + 1], z], [*R[i + 1], z], [*R[i], z]])
        a = cfg.ribbon_alpha * (1 - 0.75 * (s[i] - s[0]) / max(s[-1] - s[0], 1e-6))
        out.append((q, a))
    return out


def draw_ribbon(img, T, K, path, cfg):
    quads = ribbon_quads(path, cfg)
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for q, a in quads:
        u, v, z = project_np(q, T, K)
        if (z < 0.3).any():
            continue
        cv2.fillConvexPoly(mask, np.round(np.stack([u, v], 1)).astype(np.int32), int(round(a * 255)))
    m = (mask.astype(np.float32) / 255.0)[..., None]
    img[:] = np.clip(img.astype(np.float32) * (1 - m) + BLUE * m, 0, 255).astype(np.uint8)
    return len(quads)


def overlay(img, T, K, path, cfg):
    """ribbon first (ground), then the car on top; img uint8 RGB in place"""
    draw_ribbon(img, T, K, path, cfg)
    if getattr(cfg, "chase_car", False):
        draw_car(img, T, K, cfg)
    return img


# ------------------------------------------------------------------ rendering through the normal generate path
def chase_batch(b0, cfg, yaw, device):
    """copy of the collated batch with Ttgt / Ktgt = chase camera at the current keyframe (everything else, incl. memory and canvas sources, untouched). -> batch, T [4,4] np, K [3,3] np (painter resolution)"""
    T, K = chase_from_cfg(cfg, yaw, b0["Ktgt"][0].cpu().numpy())
    b = dict(b0)
    b["Ttgt"] = torch.from_numpy(T).float()[None].to(device)
    b["Ktgt"] = torch.from_numpy(K).float()[None].to(device)
    return b, T, K


def render_frame(net, vae, cfg, b0, yaw, device, seed=5):
    """generated (no overlay) uint8 [H,W,3] + the pose / K used"""
    from .evaluate import generate, to_u8
    b, T, K = chase_batch(b0, cfg, yaw, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        img, _ = generate(net, vae, cfg, b, gen, device)
    return to_u8(img)[0], T, K


def compose(frame, T, K, path, cfg, caption, size=(1024, 576)):
    """upscale to size, draw overlays at that resolution (K scaled), caption lines. uint8 RGB"""
    Wo, Ho = size
    f = cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
    sc = Wo / frame.shape[1]
    Ks = K.copy(); Ks[:2] *= sc
    overlay(f, T, Ks, path, cfg)
    cv2.putText(f, caption, (8, Ho - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(f, "path: dataset ego poses (GT demo)  |  chase camera = out of distribution", (8, Ho - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 190, 255), 1, cv2.LINE_AA)
    return f


def still_grid(net, vae, cfg, b0, path, device, out_png, yaws=(0, 60, 120, 180, 240, 300), size=(512, 288)):
    """2 x 3 PNG of chase views at the given orbit yaws for one sample"""
    tiles = []
    for y in yaws:
        fr, T, K = render_frame(net, vae, cfg, b0, y, device)
        tiles.append(compose(fr, T, K, path, cfg, f"orbit yaw {y}", size))
    rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, 6, 3)]
    cv2.imwrite(str(out_png), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    return out_png
