"""Tesla-FSD-style chase view for the reality view + the memory-mode object stream (v8 learned object memory).

FSDView(rv).render(...)   clean calm scene: dark gradient, matte road from the drivable head, crisp white lanes, soft blue
                          planned-path ribbon, low-poly 3-D cars (Lambert, one light, soft ground shadow), simple grey
                          pedestrian / cyclist figures, tiny HUD. No wireframes, arrows or ID text.
MemStream(ckpt, model, dev).run(sg, frames, ts) -> per-frame object dicts (same keys as Reality.world_objects)
                          from the learned MemNet streamed at 5 Hz over the drive (odd frames: MemNet.warp). No hand-made tracker.
"""
import cv2
import numpy as np
import torch

GRID_XMAX, GRID_YMAX, GRID_RES = 64.0, 24.0, 0.1   # = reality_view.GRID
LIGHT = np.array([-0.35, 0.25, 0.90])
LIGHT /= np.linalg.norm(LIGHT)
FOG = np.array([40.0, 44.0, 54.0])
CAR_COL = np.array([196.0, 199.0, 206.0])
EGO_COL = np.array([236.0, 238.0, 244.0])
GLASS = np.array([70.0, 78.0, 94.0])
PED_COL = np.array([168.0, 171.0, 178.0])
EGO_DIMS = (4.9, 2.0, 1.5)
EGO_CX = 1.4

# ---- low-poly car: stations along the length (x frac, roof/top height frac, half-width frac); ring of 6 points per station
STATIONS = [(-0.50, .36, .90), (-0.46, .50, .96), (-0.32, .54, 1.0), (-0.19, .58, 1.0), (-0.08, .92, 1.0),
            (0.16, .92, 1.0), (0.27, .60, 1.0), (0.40, .52, .98), (0.48, .46, .94), (0.50, .34, .90)]
GLASS_FACES = {(3, 2), (3, 3), (3, 4), (4, 2), (4, 4), (5, 2), (5, 3), (5, 4)}      # (station pair, ring edge)


def _build_car():
    ring = []
    for xf, zt, w in STATIONS:
        zb = 0.10
        zs = min(zt * 0.92, 0.52)
        tw = 0.74 if zt > zs + 0.05 else 0.94
        ring.append([(xf, -w, zb), (xf, w, zb), (xf, w, zs), (xf, tw * w, zt), (xf, -tw * w, zt), (xf, -w, zs)])
    V = np.array(ring, np.float64).reshape(-1, 3)          # [S*6,3] unit coords (x in L, y in W/2, z in H)
    V[:, 1] *= 0.5                                         # -> fraction of W
    faces, glass = [], []
    cen = np.array([0, 0, 0.5])
    for s in range(len(STATIONS) - 1):
        for k in range(1, 6):                              # edge 0 (bottom) is never seen
            a, b = s * 6 + k, s * 6 + (k + 1) % 6
            q = [a, b, b + 6, a + 6]
            faces.append(q)
            glass.append((s, k) in GLASS_FACES)
    for s in (0, len(STATIONS) - 1):
        faces.append([s * 6 + j for j in range(6)])
        glass.append(False)
    out = []
    for q in faces:                                        # winding so that the normal points away from the body centre
        p = V[q]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(n, p.mean(0) - cen) < 0:
            q = q[::-1]
        out.append(q)
    return V, out, glass


CAR_V, CAR_F, CAR_GLASS = _build_car()


class FSDView:
    name = "fsd"
    always_splat = False

    def __init__(self, rv, cam=None, Hm=None, hor=None):
        self.rv, self.c = rv, (cam or rv.cam)
        self.Hm = rv.Hm if Hm is None else Hm
        c = self.c
        self.W, self.H = c.W, c.H
        self.s = c.H / 1080.0
        self.cam_pos = -c.V[:3, :3].T @ c.V[:3, 3]
        # background: calm dark gradient (sky above the horizon, darker below) + vignette
        hor = rv.hor if hor is None else hor
        y = np.arange(c.H, dtype=np.float32)[:, None]
        top, hz, bot = np.array([12, 15, 23], np.float32), np.array([44, 50, 64], np.float32), np.array([20, 22, 28], np.float32)
        a = np.clip(y / max(hor, 1), 0, 1)
        sky = top * (1 - a[..., None]) + hz * a[..., None]
        b = np.clip((y - hor) / max(c.H - hor, 1), 0, 1)
        bb = np.sqrt(b)[..., None]
        gnd = hz * (1 - bb) + bot * bb
        bg = np.where(y[..., None] < hor, sky, gnd)
        bg = np.repeat(bg, c.W, 1)
        xx = (np.arange(c.W, dtype=np.float32)[None] - c.W / 2) / (c.W / 2)
        bg *= (1 - 0.18 * xx ** 2)[..., None]
        self.bg = bg.clip(0, 255).astype(np.uint8)
        self.hor = hor
        # ground raster -> screen: per-row distance shading (row 0 is the far edge x = xmax)
        gr = rv.ground
        xs = np.linspace(0, 1, gr.Hr, dtype=np.float32)[:, None]               # 0 far .. 1 near
        near, far = np.array([60, 62, 69], np.float32), np.array([30, 32, 39], np.float32)
        self.road_rgb = (far * (1 - xs[..., None]) + near * xs[..., None]) * np.ones((1, gr.Wr, 1), np.float32)
        far_a = np.clip((xs - 0.0) / 0.22, 0, 1)                                  # fade out over the last ~15 m
        self.far_a = np.repeat(far_a, gr.Wr, 1)
        self.shadow_buf = None

    # ---------------------------------------------------------------- ground layers
    def ground_layers(self, r):
        rv, gr = self.rv, self.rv.ground
        dp = np.stack([cv2.resize(p, (384, 224), interpolation=cv2.INTER_LINEAR) for p in r["drv"]])
        lab = dp.argmax(0).ravel()[gr.idx].reshape(gr.Hr, gr.Wr)
        road = (gr.valid & ((lab == 1) | (lab == 2))).astype(np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        road = cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        road = self.corridor(road, r)
        alpha = cv2.GaussianBlur(road.astype(np.float32), (0, 0), 3.0) * self.far_a
        lane = (cv2.resize(r["lane"], (384, 224), interpolation=cv2.INTER_LINEAR) > 0.9).ravel()[gr.idx].reshape(gr.Hr, gr.Wr)
        lane = (lane & gr.valid & (gr.zc < 40.0)).astype(np.uint8)
        lane = cv2.dilate(lane, np.ones((2, 2), np.uint8))
        lane = cv2.GaussianBlur(lane.astype(np.float32), (0, 0), 1.0).clip(0, 1) * np.clip(1.4 - gr.zc / 40.0, 0, 1)
        out = np.dstack([self.road_rgb, alpha * 255.0, lane * 255.0, ]).astype(np.uint8)       # [Hr,Wr,5]: rgb, road alpha, lane alpha
        sz = (self.W, self.H)
        w1 = cv2.warpPerspective(np.ascontiguousarray(out[..., :4]), self.Hm, sz, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        w2 = cv2.warpPerspective(np.ascontiguousarray(out[..., 4]), self.Hm, sz, flags=cv2.INTER_LINEAR, borderValue=0)
        return w1, w2

    def corridor(self, road, r):
        """clean road surface: per raster row take the lateral extent of the drivable area (smoothed over rows), fill between, and
        union the planned-path corridor so the ground under / just ahead of the ego car is always road"""
        Hr, Wr = road.shape
        cols = np.arange(Wr)
        has = road.any(1)
        lo = np.where(has, np.argmax(road > 0, 1), np.nan).astype(np.float64)
        hi = np.where(has, Wr - 1 - np.argmax(road[:, ::-1] > 0, 1), np.nan).astype(np.float64)
        ok = has & ((hi - lo) > 15)                                     # at least 1.5 m wide
        out = np.zeros_like(road)
        if ok.sum() > 10:
            rows = np.arange(Hr)
            lo_i, hi_i = np.interp(rows, rows[ok], lo[ok]), np.interp(rows, rows[ok], hi[ok])   # rows without road: nearest valid extent
            k = np.ones(31) / 31.0
            lo_s, hi_s = np.convolve(np.pad(lo_i, 15, mode="edge"), k, "valid"), np.convolve(np.pad(hi_i, 15, mode="edge"), k, "valid")
            first, last = rows[ok][0], rows[ok][-1]
            band = (cols[None] >= lo_s[:, None]) & (cols[None] <= hi_s[:, None]) & (rows[:, None] >= first) & (rows[:, None] <= last + 0)
            band[(rows > last)] = (cols[None] >= lo_s[last]) & (cols[None] <= hi_s[last])        # nearer than the first valid camera row: extend
            out = band.astype(np.uint8)
        pp = self.rv.path_poly(r, 3.4)
        if pp is not None:
            c, nrm = pp
            for i in range(len(c) - 1):
                q = np.array([c[i] + nrm[i], c[i + 1] + nrm[i + 1], c[i + 1] - nrm[i + 1], c[i] - nrm[i]])
                px = np.stack([(GRID_YMAX - q[:, 1]) / GRID_RES, (GRID_XMAX - q[:, 0]) / GRID_RES], -1)
                cv2.fillConvexPoly(out, px.astype(np.int32), 1)
        # keep the foreground band (behind / under the ego car) as road too
        xr = int((GRID_XMAX - 4.0) / GRID_RES)
        out[xr:] = np.maximum(out[xr:], out[max(xr - 1, 0)][None])
        return out

    def path_layer(self, r, width=1.5):
        pp = self.rv.path_poly(r, width)
        lay = np.zeros((self.H, self.W), np.uint8)
        if pp is None:
            return lay
        c, nrm = pp
        n = len(c)
        for i in range(n - 1):
            q = np.array([[*(c[i] + nrm[i]), 0.02], [*(c[i + 1] + nrm[i + 1]), 0.02], [*(c[i + 1] - nrm[i + 1]), 0.02], [*(c[i] - nrm[i]), 0.02]])
            uv, z = self.c.proj(q)
            if (z < 0.3).any():
                continue
            cv2.fillConvexPoly(lay, (uv * 1.0).astype(np.int32), int(235 * (1 - i / n * 0.8)), cv2.LINE_AA)
        return cv2.GaussianBlur(lay, (0, 0), 2.0 * self.s)

    # ---------------------------------------------------------------- objects
    def _rot(self, yaw):
        cx, sx = np.cos(yaw), np.sin(yaw)
        return np.array([[cx, -sx, 0], [sx, cx, 0], [0, 0, 1.0]])

    def _fog(self, col, dist):
        t = float(np.clip((dist - 22.0) / 60.0, 0, 0.55))
        return col * (1 - t) + FOG * t

    def shadow_pts(self, o):
        L, Wd, _ = o["dims"]
        if o["cls"] == 0:
            hx, hy = L * 0.55, Wd * 0.58
            pts = np.array([[hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy]])
        else:
            ang = np.linspace(0, 2 * np.pi, 14, endpoint=False)
            rr = 0.38 if o["cls"] == 1 else 0.6
            pts = np.stack([rr * np.cos(ang) * (1.0 if o["cls"] == 1 else 1.6), rr * np.sin(ang)], -1)
        R = self._rot(o["yaw"])[:2, :2]
        p = pts @ R.T + np.array(o["c"][:2]) + np.array([-0.18, 0.12])
        return np.c_[p, np.full(len(p), 0.01)]

    def draw_shadows(self, img, objs, ego):
        sh = np.zeros((self.H, self.W), np.uint8)
        for o in objs + [ego]:
            uv, z = self.c.proj(self.shadow_pts(o))
            if (z > 0.5).all():
                cv2.fillConvexPoly(sh, uv.astype(np.int32), int(255 * o.get("alpha", 1.0)), cv2.LINE_AA)
        sh = cv2.GaussianBlur(sh, (0, 0), 9 * self.s).astype(np.float32) / 255.0 * 0.42
        img[:] = (img.astype(np.float32) * (1 - sh[..., None])).astype(np.uint8)

    def draw_car(self, img, o, base):
        L, Wd, Hh = o["dims"]
        L, Wd, Hh = float(np.clip(L, 2.5, 13.0)), float(np.clip(Wd, 1.5, 3.0)), float(np.clip(Hh, 1.2, 4.0))
        P = CAR_V * np.array([L, Wd, Hh])
        P = P @ self._rot(o["yaw"]).T + np.array([o["c"][0], o["c"][1], 0.0])
        uv, z = self.c.proj(P)
        if (z < 0.4).any():
            return
        uv = uv.astype(np.float32)
        Rm = self._rot(o["yaw"])
        faces = []
        for f, gl in zip(CAR_F, CAR_GLASS):
            p = P[f]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            cen = p.mean(0)
            if np.dot(self.cam_pos - cen, n) <= 0:
                continue
            faces.append((float(np.linalg.norm(cen - self.cam_pos)), f, n, gl))
        faces.sort(key=lambda t: -t[0])
        for _, f, n, gl in faces:
            lam = max(float(np.dot(n, LIGHT)), 0.0)
            shade = 0.30 + 0.70 * lam + 0.10 * max(n[2], 0)
            col = (GLASS * (0.8 + 0.5 * lam) + 14 * lam) if gl else base * shade
            col = self._fog(col, o["dist"] if "dist" in o else float(np.hypot(*o["c"][:2])))
            c3 = tuple(int(v) for v in np.clip(col, 0, 255))
            pts = uv[f].astype(np.int32)
            cv2.fillConvexPoly(img, pts, c3, cv2.LINE_AA)
            cv2.polylines(img, [pts], True, c3, 1, cv2.LINE_AA)

    def capsule(self, img, p0, p1, rad, col):
        uv, z = self.c.proj(np.array([p0, p1], np.float64))
        if (z < 0.4).any():
            return
        f = self.c.f
        th = max(int(2 * rad * f / z.mean()), 1)
        cv2.line(img, tuple(int(v) for v in uv[0]), tuple(int(v) for v in uv[1]), col, th, cv2.LINE_AA)
        for k in range(2):
            cv2.circle(img, tuple(int(v) for v in uv[k]), max(th // 2, 1), col, -1, cv2.LINE_AA)

    def draw_ped(self, img, o, base, bike=False):
        x, y = o["c"][0], o["c"][1]
        d = float(np.hypot(x, y))
        col = tuple(int(v) for v in self._fog(base, d))
        lit = tuple(int(min(v + 28, 255)) for v in col)
        Hh = float(np.clip(o["dims"][2], 1.4, 2.0)) if not bike else 1.75
        ch, sh = np.cos(o["yaw"]), np.sin(o["yaw"])
        fwd, lat = np.array([ch, sh, 0.0]), np.array([-sh, ch, 0.0])
        g = np.array([x, y, 0.0])
        if bike:
            Lb = 1.7
            pts = []
            for cx_ in (-Lb * 0.33, Lb * 0.33):                 # wheels: 3-D circles in the plane of travel, thin tyres
                ang = np.linspace(0, 2 * np.pi, 18)
                pts.append(np.stack([g + fwd * (cx_ + 0.33 * np.cos(a)) + np.array([0, 0, 0.34 + 0.33 * np.sin(a)]) for a in ang]))
            for w_ in pts:
                uv, z = self.c.proj(w_)
                if (z > 0.4).all():
                    cv2.polylines(img, [uv.astype(np.int32)], False, col, max(int(2 * self.s), 1), cv2.LINE_AA)
            bb, hb, sd = g + fwd * (-Lb * 0.05) + [0, 0, 0.38], g + fwd * (Lb * 0.30) + [0, 0, 0.95], g + fwd * (-Lb * 0.18) + [0, 0, 0.95]
            for a_, b_ in ((bb, hb), (bb, sd), (bb, g + fwd * (-Lb * 0.33) + [0, 0, 0.34]), (bb, g + fwd * (Lb * 0.33) + [0, 0, 0.34])):
                self.capsule(img, a_, b_, 0.018, col)
            hip, sho = sd + [0, 0, 0.0], g + fwd * (Lb * 0.02) + [0, 0, 1.45]
            self.capsule(img, hip, sho, 0.16, col)
            self.capsule(img, hip, g + fwd * (Lb * 0.14) + [0, 0, 0.55], 0.07, col)
            self.capsule(img, sho, hb + [0, 0, 0.05], 0.05, col)
            head = g + fwd * (Lb * 0.04) + [0, 0, 1.62]
            self.capsule(img, head, head + [0, 0, 0.02], 0.12, lit)
        else:
            sc = Hh / 1.75
            hipz, shz = 0.92 * sc, 1.45 * sc
            self.capsule(img, g + lat * 0.09 + [0, 0, 0.1], g + lat * 0.08 + [0, 0, hipz], 0.075 * sc, col)
            self.capsule(img, g - lat * 0.09 + [0, 0, 0.1], g - lat * 0.08 + [0, 0, hipz], 0.075 * sc, col)
            self.capsule(img, g + [0, 0, hipz], g + [0, 0, shz], 0.17 * sc, col)
            self.capsule(img, g + lat * 0.2 + [0, 0, shz - 0.05], g + lat * 0.22 + [0, 0, hipz + 0.1], 0.05 * sc, col)
            self.capsule(img, g - lat * 0.2 + [0, 0, shz - 0.05], g - lat * 0.22 + [0, 0, hipz + 0.1], 0.05 * sc, col)
            hp = g + [0, 0, 1.64 * sc]
            self.capsule(img, hp, hp + [0, 0, 0.02], 0.115 * sc, lit)

    def draw_cone(self, img, o):
        x, y = o["c"][0], o["c"][1]
        h = float(np.clip(o["dims"][2], 0.4, 1.1))
        pts = np.array([[x, y - 0.17, 0], [x, y + 0.17, 0], [x, y, h]])
        uv, z = self.c.proj(pts)
        if (z > 0.4).all():
            col = tuple(int(v) for v in self._fog(np.array([226.0, 146.0, 70.0]), float(np.hypot(x, y))))
            cv2.fillConvexPoly(img, uv.astype(np.int32), col, cv2.LINE_AA)

    def draw_obj(self, img, o):
        a = float(o.get("alpha", 1.0))
        roi = None
        if a < 0.98:
            L, Wd, Hh = o["dims"]
            P = np.array([[o["c"][0] + dx, o["c"][1] + dy, dz] for dx in (-L / 2, L / 2) for dy in (-Wd / 2, Wd / 2) for dz in (0, Hh)])
            uv, z = self.c.proj(P)
            if (z > 0.4).all():
                x0, y0 = np.floor(uv.min(0)).astype(int) - 12
                x1, y1 = np.ceil(uv.max(0)).astype(int) + 12
                x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
                if x1 > x0 and y1 > y0:
                    roi = (x0, y0, x1, y1, img[y0:y1, x0:x1].copy())
        if o["cls"] == 0:
            self.draw_car(img, o, o.get("col", CAR_COL))
        elif o["cls"] == 1:
            self.draw_ped(img, o, PED_COL)
        elif o["cls"] == 2:
            self.draw_ped(img, o, PED_COL, bike=True)
        else:
            self.draw_cone(img, o)
        if roi is not None:
            x0, y0, x1, y1, old = roi
            img[y0:y1, x0:x1] = (old.astype(np.float32) * (1 - a) + img[y0:y1, x0:x1].astype(np.float32) * a).astype(np.uint8)

    # ---------------------------------------------------------------- frame
    def render(self, r, g, objs, splat_bg=0.25):
        rv, c = self.rv, self.c
        img = self.bg.copy()
        if splat_bg > 0 and g is not None:
            rgb, al = rv.splat_view(g, c.V, c.K, c.W, c.H)
            k = float(splat_bg)
            img = (img.astype(np.float32) * (1 - k * al[..., None]) + k * rgb * 255).clip(0, 255).astype(np.uint8)
        road, lane = self.ground_layers(r)
        a = road[..., 3:4].astype(np.float32) / 255.0
        img = (img.astype(np.float32) * (1 - a) + road[..., :3].astype(np.float32) * a).astype(np.uint8)
        la = (lane.astype(np.float32) / 255.0 * 0.92)[..., None]
        img = (img.astype(np.float32) * (1 - la) + 238.0 * la).astype(np.uint8)
        pa = (self.path_layer(r).astype(np.float32) / 255.0 * 0.62)[..., None]
        img = (img.astype(np.float32) * (1 - pa) + np.array([70, 140, 255], np.float32) * pa).astype(np.uint8)
        ego = dict(cls=0, c=np.array([EGO_CX, 0.0, 0.7]), dims=EGO_DIMS, yaw=0.0, dist=0.0, col=EGO_COL)
        vis = [o for o in objs if o["c"][0] > -3.0 and o["cls"] in (0, 1, 2, 5)]
        self.draw_shadows(img, vis, ego)
        allo = sorted(vis + [ego], key=lambda o: -float(np.linalg.norm(np.array([o["c"][0], o["c"][1], 0.5]) - self.cam_pos)))
        for o in allo:
            o.setdefault("dist", float(np.hypot(o["c"][0], o["c"][1])))
            self.draw_obj(img, o)
        # minimal HUD: speed, top-left
        s = self.s
        cv2.putText(img, f"{r['speed'] * 3.6:.0f}", (int(56 * s), int(104 * s)), cv2.FONT_HERSHEY_DUPLEX, 2.2 * s, (232, 235, 242), max(int(2 * s), 1), cv2.LINE_AA)
        cv2.putText(img, "km/h", (int(60 * s), int(138 * s)), cv2.FONT_HERSHEY_DUPLEX, 0.8 * s, (140, 146, 158), 1, cv2.LINE_AA)
        return img


def _look_at(pos, target):
    z = target - pos
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0, 0, 1.0]))
    x /= np.linalg.norm(x)
    Rm = np.stack([x, np.cross(z, x), z])
    V = np.eye(4)
    V[:3, :3], V[:3, 3] = Rm, -Rm @ pos
    return V


class Reality15(FSDView):
    """default style: the Gaussian-splat scene itself (sky dome + far layer) seen from a higher, farther, wider drone-like chase camera
    (Tesla FSD v15 reality-view look). Translucent blue path ribbon (+ chevrons when the path curves), tiny speed readout. No object
    boxes / models / arrows: objects exist only as splats (memory objects are not drawn)."""
    name = "reality15"
    always_splat = True

    def __init__(self, rv, pitch_deg=22.0, back=12.0, up=6.5, f_frac=0.5):
        p = np.deg2rad(pitch_deg)
        pos = np.array([-back, 0.0, up])
        c = rv.cam.__class__(_look_at(pos, pos + 30 * np.array([np.cos(p), 0.0, -np.sin(p)])), f_frac * rv.W, rv.W, rv.H)
        gp = np.array([[GRID_XMAX, GRID_YMAX, 0], [GRID_XMAX, -GRID_YMAX, 0], [-4.0, -GRID_YMAX, 0], [-4.0, GRID_YMAX, 0]])
        uv, _ = c.proj(gp)
        gr = rv.ground
        src = np.array([[0, 0], [gr.Wr, 0], [gr.Wr, gr.Hr], [0, gr.Hr]], np.float32)
        hor = int(c.H / 2 - c.f * np.tan(p))
        super().__init__(rv, cam=c, Hm=cv2.getPerspectiveTransform(src, uv.astype(np.float32)), hor=hor)
        y = np.arange(c.H, dtype=np.float32)[:, None]
        a = np.clip(y / max(hor, 1), 0, 1)[..., None]
        sky = np.array([88, 118, 158], np.float32) * (1 - a) + np.array([176, 190, 206], np.float32) * a
        b = np.clip((y - hor) / (220.0 * self.s), 0, 1)[..., None] ** 0.6              # haze at the horizon fading into dark ground
        gnd = np.array([150, 160, 176], np.float32) * (1 - b) + np.array([30, 32, 37], np.float32) * b
        self.bg = np.repeat(np.where(y[..., None] < hor, sky, gnd), c.W, 1).clip(0, 255).astype(np.uint8)

    def chevrons(self, r):
        pp = self.rv.path_poly(r, 1.9)
        lay = np.zeros((self.H, self.W), np.uint8)
        if pp is None:
            return lay
        c, _ = pp
        ang = np.arctan2(np.diff(c[:, 1]), np.diff(c[:, 0]))
        if len(ang) < 8 or abs(np.unwrap(ang)[-1] - np.unwrap(ang)[2]) < 0.2:                 # straight path: no chevrons
            return lay
        seg = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        for sd in np.arange(5.0, seg[-1] - 1.0, 3.2):
            i = min(int(np.searchsorted(seg, sd)), len(ang) - 1)
            th = ang[i]
            fw, lt = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
            for sgn in (1, -1):
                q = np.array([c[i] + fw * 0.7, c[i] + fw * 0.3 + lt * sgn * 0.75, c[i] - fw * 0.1 + lt * sgn * 0.75, c[i] + fw * 0.4])
                uv, z = self.c.proj(np.c_[q, np.full(4, 0.04)])
                if (z > 0.5).all():
                    cv2.fillConvexPoly(lay, uv.astype(np.int32), int(235 * (1 - sd / (seg[-1] + 3) * 0.6)), cv2.LINE_AA)
        return cv2.GaussianBlur(lay, (0, 0), 1.2 * self.s)

    def render(self, r, g, objs=None, splat_bg=None):
        rv, c = self.rv, self.c
        img = self.bg.copy()
        road, lane = self.ground_layers(r)                                    # faint underlay: the splats only cover the camera's own field of view
        a = road[..., 3:4].astype(np.float32) / 255.0 * 0.95
        img = (img.astype(np.float32) * (1 - a) + road[..., :3].astype(np.float32) * a).astype(np.uint8)
        la = (lane.astype(np.float32) / 255.0 * 0.7)[..., None]
        img = (img.astype(np.float32) * (1 - la) + 235.0 * la).astype(np.uint8)
        rgb, al = rv.splat_view(g, c.V, c.K, c.W, c.H)
        img = (img.astype(np.float32) * (1 - al[..., None]) + rgb * 255).clip(0, 255).astype(np.uint8)
        pl = self.path_layer(r, 1.9)
        self.raw = dict(rgb=img.copy(), path=pl, alpha=(al * 255).astype(np.uint8))        # clean frame (no path / HUD) for --dump-raw
        pa = (pl.astype(np.float32) / 255.0 * 0.50)[..., None]
        img = (img.astype(np.float32) * (1 - pa) + np.array([40, 130, 255], np.float32) * pa).astype(np.uint8)
        ca = (self.chevrons(r).astype(np.float32) / 255.0 * 0.85)[..., None]
        img = (img.astype(np.float32) * (1 - ca) + np.array([225, 238, 255], np.float32) * ca).astype(np.uint8)
        s = self.s
        cv2.putText(img, f"{r['speed'] * 3.6:.0f}", (int(56 * s), int(100 * s)), cv2.FONT_HERSHEY_DUPLEX, 1.6 * s, (245, 247, 250), max(int(2 * s), 1), cv2.LINE_AA)
        cv2.putText(img, "km/h", (int(58 * s), int(128 * s)), cv2.FONT_HERSHEY_DUPLEX, 0.65 * s, (225, 230, 238), 1, cv2.LINE_AA)
        return img


# ====================================================================== learned object memory, streamed over a drive
class MemStream:
    def __init__(self, ckpt, model, dev, thr=None):
        import os
        thr = float(os.environ.get("FSD_MEM_THR", 0.2)) if thr is None else thr   # 0.2: epoch-2 calibration (0.35 hid most objects)   # env override is for smoke tests only
        import v8_mem as M
        self.M, self.model, self.dev, self.thr = M, model, dev, thr
        self.net = M.MemNet().to(dev).eval()
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net.load_state_dict(ck["net"])
        self.epoch = ck.get("epoch")
        self.feats = {}
        self.hook = model.tower.register_forward_hook(lambda m, i, o: self.feats.__setitem__("d", o))

    def close(self):
        self.hook.remove()

    def _objs(self, a, sc, cls, uids, i, first):
        out = []
        for k in range(a.shape[0]):
            if sc[k] < self.thr:
                continue
            x = a[k]
            if not np.isfinite(x).all():
                continue
            u = int(uids[k])
            first.setdefault(u, i)
            dims = tuple(float(v) for v in np.exp(np.clip(x[3:6], -2, 3)))
            yaw = float(np.arctan2(x[6], x[7]))
            c = np.array([x[0], x[1], x[2]], np.float64)
            dist = float(np.hypot(x[0], x[1]))
            if not (2.0 < dist < 80.0):
                continue
            out.append(dict(cls=int(cls[k]), c=c, dims=dims, yaw=yaw, vabs=np.array([x[8], x[9]]), fut1=c.copy(), dist=dist, score=float(sc[k]),
                            uid=u, alpha=min(1.0, (i - first[u] + 1) / 3.0)))
        return sorted(out, key=lambda o: -o["dist"])

    @torch.no_grad()
    def run(self, sg, frames, ts):
        M, dev, net = self.M, self.dev, self.net
        p0 = np.linalg.inv(sg.pose[ts[0]])
        K0 = sg.cam_K[0] if hasattr(sg, "cam_K") else sg.K                       # front camera (single-camera shards only have K / ext)
        E0 = sg.cam_ext[0] if hasattr(sg, "cam_ext") else sg.ext
        K = torch.tensor(np.asarray(K0, np.float32), device=dev)[None]
        ext = torch.tensor(np.asarray(E0, np.float32), device=dev)[None]
        cam = torch.zeros(1, dtype=torch.long, device=dev)
        state, uid, next_uid, prev_pose = None, None, 0, None
        last = None                                                 # (pose, a, sc, cls, uids) of the last memory step
        first, res = {}, []
        for i, t in enumerate(ts):
            pose = torch.tensor((p0 @ sg.pose[t]).astype(np.float32), device=dev)[None]
            if i % 2 == 0:
                clip = torch.from_numpy(np.ascontiguousarray(frames[t - 15:t + 1]))[None].to(dev)
                feat = M.encode(self.model, clip, cam, self.feats)
                Trel = torch.linalg.inv(pose) @ prev_pose if prev_pose is not None else torch.eye(4, device=dev)[None]
                q, a, lg = net.step(state, feat, K, ext, Trel, 0.2 if prev_pose is not None else 0.0)
                n_car = 0 if state is None else state["q"].shape[1]
                nu = torch.arange(q.shape[1] - n_car) + next_uid
                next_uid += q.shape[1] - n_car
                uid = nu if uid is None else torch.cat([uid, nu])
                sc = lg.sigmoid().max(-1).values[0]
                top = sc.topk(min(net.K_carry, q.shape[1])).indices
                state = dict(q=q[:, top], a=a[:, top])
                uid = uid[top.cpu()]
                prev_pose = pose
                cl = lg[0, top].argmax(-1)
                last = (pose, state["a"], sc[top], cl, uid)
                a_np, sc_np = state["a"][0].float().cpu().numpy(), sc[top].float().cpu().numpy()
            else:
                lp, la, lsc, lcl, luid = last
                Trel = torch.linalg.inv(pose) @ lp
                a_np, sc_np = M.MemNet.warp(la, Trel, 0.1)[0].float().cpu().numpy(), lsc.float().cpu().numpy()
            res.append(self._objs(a_np, sc_np, last[3].cpu().numpy(), last[4].numpy(), i, first))
        return res
