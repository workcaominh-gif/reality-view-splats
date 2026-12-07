"""Plain 2-D view on the REAL video frame: blue path ribbon (ground-plane exact) + Tesla-style HUD (speed, Brake pill, border glow).

One forward per 16-frame window at 10 Hz (batched, fp16). Everything on screen is a raw model output of the window ending at that frame:
speed head, brake head P(hard brake within 1 s) = sigmoid(brake[1]), path3 head. No tracking, no smoothing of any output.

Ribbon geometry (ribbon is NOT drawn by projecting a polygon, it is solved per pixel):
  * camera = the model's own: v6 focal 888 px @1280w, v7.5 focal head (median over sampled windows); pitch from the horizon head (median, clipped +-8 deg);
    mount 1.5 m forward / 1.3 m up of the vehicle origin; K lives on the 384x224 model grid (a 768x448 input has the same normalised geometry).
  * the model input is a centred 3:2 crop of the source, scaled to 384x256, rows 16..240. Every OUTPUT pixel (full frame, 1280 wide) is mapped back
    to that grid (u = (X/k - W/2)*s + 192, v = Y/k*s - 16, s = 384/min(W, 1.5H), k = 1280/W), cast as a ray, and intersected with the ground plane z=0.
  * per pixel, d = signed perpendicular distance (m) from the ground point to the path polyline y(x) (PCHIP *interpolation* through the origin + the 5 raw
    path3 waypoints, passing exactly through them); coverage = clip(0.5 + (0.9 - |d|) / footprint_m, 0, 1) -> exactly anti-aliased 1.8 m band, perspective-correct,
    starting at the bottom frame edge, clipped at the last waypoint. Alpha fades with distance; a thin brighter centre line.
  python hud2d.py --video V --ckpt C --model v6|v75 --out O.mp4 [--start S --seconds N] [--cuts] [--footer-extra "5-min cut"] [--png t1,t2]
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, "work"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OW = 1280
BLUE = np.array([45.0, 130.0, 255.0], np.float32)
BLUE_C = np.array([200.0, 230.0, 255.0], np.float32)
AMBER = np.array([255.0, 176.0, 0.0])
RED = np.array([255.0, 45.0, 45.0])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def probe(path):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "csv=p=0:s=x", path],
                       capture_output=True, text=True).stdout.split()
    w, h = [int(v) for v in o[0].split("x")]
    return w, h, float(o[1])


def model_frames(path, start, seconds, res):
    """EXACT crop of reality_view.video_frames (res=1: 384x224) / rv_ff_demo.frames (res=2: 768x448)"""
    W_, H_ = 384 * res, 224 * res
    vf = f"fps=10,crop='min(iw,ih*3/2)':ih,scale={W_}:{256 * res}:flags=area,crop={W_}:{H_}:0:{16 * res}"
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(start)] + (["-t", str(seconds)] if seconds else []) + ["-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    n = W_ * H_ * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H_, W_, 3).copy()
    p.wait()


def disp_frames(path, start, seconds, oh):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(start)] + (["-t", str(seconds)] if seconds else []) + ["-i", path, "-vf", f"fps=10,scale={OW}:{oh}:flags=bicubic",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    n = OW * oh * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(oh, OW, 3).copy()
    p.wait()


# ------------------------------------------------------------------ geometry
def euler_R(r, p, y):
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class Ground:
    """Ground-plane geometry for a camera with zero roll/yaw: a pixel row maps to one ground distance, so everything is built from row/column vectors.
    The camera (focal fu on the 384 grid, pitch) is given PER WINDOW (model's own focal / horizon heads), not once per video."""

    def __init__(self, src_w, src_h, oh, cam_x=1.5, cam_h=1.3, xcap=150.0):
        s = 384.0 / min(src_w, src_h * 1.5)
        k = OW / src_w
        self.s, self.k, self.oh, self.cam_x, self.cam_h, self.xcap = s, k, oh, cam_x, cam_h, xcap
        self.du = ((np.arange(OW) + 0.5) / k - src_w / 2.0) * s            # u - 192 per column
        self.dv = ((np.arange(oh) + 0.5) / k) * s - 16.0 - 112.0           # v - cv per row
        self.dudx = s / k

    def horizon_row(self, fu, pitch):
        """output-frame row of the horizon of a camera pitched `pitch` rad down (v_h = cv - fu*tan(pitch))"""
        return ((112.0 - fu * np.tan(pitch)) + 16.0) / self.s * self.k

    def maps(self, fu, pitch):
        b = -self.dv / fu
        dz = -np.sin(pitch) + np.cos(pitch) * b
        dx = np.cos(pitch) + np.sin(pitch) * b
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = -self.cam_h / dz
        gx = self.cam_x + lam * dx
        ok = (dz < -1e-4) & (gx > 0) & (gx < self.xcap)
        ok &= np.arange(self.oh) > np.ceil(self.horizon_row(fu, pitch))      # display rule: never draw on or above the predicted horizon row
        if not ok.any():
            return None
        y0 = int(np.where(ok)[0].min())
        sl = slice(y0, self.oh)
        gx_r, lam_r, ok_r = np.where(ok, gx, 0.0)[sl], np.where(ok, lam, 0.0)[sl], ok[sl]
        a = -self.du / fu
        dgx = np.gradient(gx_r)
        dlam = np.gradient(lam_r)
        return dict(y0=y0, gx=gx_r.astype(np.float32)[:, None], ok=ok_r[:, None], gy=(lam_r[:, None] * a[None, :]).astype(np.float32),
                    gxy=dgx.astype(np.float32)[:, None], gyx=(lam_r * (-self.dudx / fu)).astype(np.float32)[:, None],
                    gyy=(dlam[:, None] * a[None, :]).astype(np.float32), xnear=float(gx_r[-1]))

    def ribbon(self, path3, fu, pitch, width=1.8):
        """-> (y0, alpha band, alpha centre) over rows y0..H, or None"""
        p = np.asarray(path3, np.float64)
        if not np.isfinite(p).all():
            return None
        m_ = self.maps(fu, pitch)
        if m_ is None:
            return None
        # path_poly-style LSQ fit (reality_view.RealityView.path_poly) with a DISPLAY RULE: only the first 2.0 s of path3 (waypoints +0.5..+2 s) are used, the drawn
        # curve is cut at min(arc length to the +2 s waypoint, 35 m), the fit is degree 2 (degree 1 below 4 m of path); the far, noisiest part of path3 is not drawn.
        pts = np.vstack([[0, 0], np.stack([p[:4, 0], -p[:4, 1]], -1)])        # origin + waypoints at +0.5, 1, 1.5, 2 s; path3 y is right-positive -> vehicle y left
        seglen = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        if seglen[-1] < 1.5:
            return None
        deg = 2 if seglen[-1] >= 4.0 else 1
        cx, cy = np.polyfit(seglen, pts[:, 0], deg), np.polyfit(seglen, pts[:, 1], deg)
        send = min(float(seglen[-1]), 35.0)
        sg = np.linspace(0, send, 300)
        cxs, cys = np.polyval(cx, sg), np.polyval(cy, sg)
        xs = np.maximum.accumulate(cxs) + np.arange(300) * 1e-4              # path as y(x) for the per-pixel ground solve
        xend = float(xs[-1])
        if xend < m_["xnear"] + 0.5:
            return None
        g = xs
        gx = m_["gx"]
        dy = np.gradient(cys, xs)
        F = np.interp(gx[:, 0], g, cys).astype(np.float32)[:, None]
        D = np.interp(gx[:, 0], g, dy).astype(np.float32)[:, None]
        n = np.sqrt(1.0 + D * D)
        dist = (m_["gy"] - F) / n
        foot = np.sqrt(((m_["gyx"] - 0.0) / n) ** 2 + ((m_["gyy"] - D * m_["gxy"]) / n) ** 2) + 1e-6
        msk = m_["ok"] & (gx < xend)
        cap = np.clip((xend - gx) / (0.35 * xend), 0, 1)                  # alpha -> 0 over the last 35 % of the drawn length
        fade = 1.0 - 0.5 * np.clip(gx / xend, 0, 1)
        cov = np.clip(0.5 + (width / 2 - np.abs(dist)) / foot, 0, 1)
        cc = np.clip(0.5 + (0.07 - np.abs(dist)) / foot, 0, 1)
        base = msk * cap * fade
        return m_["y0"], 0.55 * base * cov, 0.75 * base * cc


def apply_ribbon(img, y0, ab, ac):
    reg = img[y0:].astype(np.float32)
    a = ab[..., None]
    reg = reg * (1 - a) + BLUE * a
    a = ac[..., None]
    reg = reg * (1 - a) + BLUE_C * a
    img[y0:] = np.clip(reg + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ HUD (rv_ff_tesla look, no PiP)
def brake_colour(p):
    if p <= 0.3:
        return AMBER
    k = min((p - 0.3) / 0.3, 1.0)
    return AMBER * (1 - k) + RED * k


def border_glow(img, dist, p, t):
    """none <=0.15, amber at 0.3, red >=0.6, gentle pulse above 0.6"""
    if p <= 0.15:
        return img
    s = min((p - 0.15) / 0.75, 1.0)
    op = 0.95 * s ** 0.7
    th = 8.0 + 70.0 * s
    m = float(np.clip((p - 0.6) / 0.1, 0.0, 1.0))
    if m > 0:
        ph = np.sin(2 * np.pi * 1.6 * t)
        op = min(1.0, op * (1 + 0.22 * m * ph))
        th *= 1 + 0.18 * m * ph
    a = np.clip(op * (0.85 * np.exp(-dist / th) + 0.30 * np.exp(-dist / 2.5)), 0, 1)[..., None]
    return img * (1 - a) + brake_colour(p).astype(np.float32) * a


def find_font(bold):
    cands = []
    try:
        import matplotlib
        cands.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    except Exception:
        pass
    cands += ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"]
    return next((c for c in cands if os.path.exists(c)), None)


class Hud:
    def __init__(self, oh, footer):
        from PIL import ImageFont
        self.oh, self.footer = oh, footer
        fb, fr = find_font(True), find_font(False)
        ld = (lambda f, s: ImageFont.truetype(f, s)) if fb else (lambda f, s: ImageFont.load_default())   # noqa: E731
        self.f_speed, self.f_unit = ld(fb, 104), ld(fr, 26)
        self.f_pill, self.f_pct, self.f_foot = ld(fr, 22), ld(fb, 26), ld(fr, 15)
        self.pill_w, self.pill_h = 264, 66
        self.pill_x, self.pill_y = OW - self.pill_w - 28, 28
        yy, xx = np.mgrid[0:oh, 0:OW]
        self.dist = np.minimum(np.minimum(xx, OW - 1 - xx), np.minimum(yy, oh - 1 - yy)).astype(np.float32)
        self.scrim = (1.0 - 0.34 * (1 - np.clip(yy / 190.0, 0, 1)) ** 2 - 0.25 * (1 - np.clip((oh - 1 - yy) / 110.0, 0, 1)) ** 2).astype(np.float32)[..., None]

    def text(self, base, xy, s, font, fill=(255, 255, 255), alpha=255, shadow=True):
        from PIL import Image, ImageDraw
        bb = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), s, font=font)
        ov = Image.new("RGBA", (bb[2] + 8, bb[3] + 8), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        if shadow:
            d.text((2, 3), s, font=font, fill=(0, 0, 0, int(alpha * 0.45)))
        d.text((0, 1), s, font=font, fill=tuple(fill) + (alpha,))
        base.alpha_composite(ov, (int(xy[0]), int(xy[1])))

    def pill(self, base, p):
        from PIL import Image, ImageDraw
        ss, w, h = 2, self.pill_w, self.pill_h
        ov = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        d.rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), h * ss // 2, fill=(14, 16, 20, 170), outline=(255, 255, 255, 60), width=ss)
        bx0, bx1, by = 26 * ss, (w - 26) * ss, 49 * ss
        d.rounded_rectangle((bx0, by - ss, bx1, by + ss), ss, fill=(255, 255, 255, 55))
        col = tuple(int(c) for c in (np.array([205.0, 215.0, 230.0]) if p < 0.15 else brake_colour(p)))
        if p > 0.01:
            d.rounded_rectangle((bx0, by - ss, bx0 + max(2 * ss, int((bx1 - bx0) * min(p, 1.0))), by + ss), ss, fill=col + (255,))
        base.alpha_composite(ov.resize((w, h), Image.LANCZOS), (self.pill_x, self.pill_y))
        self.text(base, (self.pill_x + 26, self.pill_y + 9), "Brake", self.f_pill, (225, 230, 238), 235, shadow=False)
        s = f"{int(round(p * 100))}%"
        bb = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), s, font=self.f_pct)
        self.text(base, (self.pill_x + w - 26 - bb[2], self.pill_y + 6), s, self.f_pct, col, 255, shadow=False)

    def draw(self, img_u8, speed_kmh, p, t):
        from PIL import Image
        img = img_u8.astype(np.float32) * self.scrim
        if p is not None:
            img = border_glow(img, self.dist, p, t)
        base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
        if p is not None:
            self.text(base, (40, 18), f"{int(round(speed_kmh))}", self.f_speed, (255, 255, 255), 255)
            self.text(base, (46, 128), "km/h", self.f_unit, (255, 255, 255), 175)
            self.pill(base, p)
        self.text(base, (28, self.oh - 40), self.footer, self.f_foot, (255, 255, 255), 140, shadow=False)
        return np.asarray(base.convert("RGB"))


# ------------------------------------------------------------------ model
def fit_horizon(dep, road, rmin=150, imin=60):
    """Per-window flat-road fit on LEARNED outputs (depth head + road seg): on a flat road 1/Z = (v - v_h) / (f*h), v on the 224 grid.
    RANSAC + least squares on the inliers. Returns (v_h, f) with h = 1.3 m, or None when degenerate (caller falls back to the horizon head).
    Geometric fit on learned outputs, not a learned head."""
    Z = np.exp(dep)
    rr = (np.arange(dep.shape[0])[:, None] + 0.5) * (224.0 / dep.shape[0]) * np.ones((1, dep.shape[1]))
    m = (road > 0.5) & (rr >= 100) & (Z > 2) & (Z < 100)
    if m.sum() < rmin:
        return None
    v, iz = rr[m], 1.0 / Z[m]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(200):
        i, j = rng.integers(0, len(v), 2)
        if abs(v[i] - v[j]) < 3:
            continue
        a = (iz[i] - iz[j]) / (v[i] - v[j])
        b = iz[i] - a * v[i]
        inl = np.abs(iz - (a * v + b)) < 0.15 * np.maximum(iz, 0.02) + 0.005
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < imin:
        return None
    a, b = np.linalg.lstsq(np.stack([v[best], np.ones(best.sum())], 1), iz[best], rcond=None)[0]
    if a <= 0:
        return None
    vh, f = -b / a, 1.0 / a / 1.3
    if not (40 < vh < 200 and 200 < f < 1200):
        return None
    return float(vh), float(f)


def calibrate(model, a, src_w, src_h, dur, dev):
    import torch
    import world as Wd
    ts = np.linspace(a.start, max(a.start, a.start + (a.seconds or dur) - 3.0), a.cal_n) if (a.seconds or dur) > 8 else [a.start]
    fo, hz = [], []
    for t in ts:
        fr = []
        for f in model_frames(a.video, float(t), 1.8, a.res):
            fr.append(f)
            if len(fr) == Wd.FRAMES:
                break
        if len(fr) < Wd.FRAMES:
            continue
        x = Wd.prep_video(torch.from_numpy(np.stack(fr)[None]).to(dev), train=False)
        with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16):
            o = model(x)
        hz.append(float(o["horizon"][0].float()))
        if "focal" in o:
            fo.append(float(o["focal"][0].float()))
    s = 384.0 / min(src_w, src_h * 1.5)
    if a.model == "v75" and fo:
        fu, src = float(np.median(fo)) * 384.0, "model focal head"
    else:
        fu, src = 888.0 * src_w / 1280.0 * s, "assumed 888 px @1280w"
    pitch = float(np.clip(np.arctan((112.0 - np.median(hz) * 224.0) / fu), -np.radians(8.0), np.radians(8.0)))
    log(f"camera: {src}: fu={fu:.1f}px @384w ({fu / s * 1280 / src_w:.0f}px @1280w), pitch {np.degrees(pitch):.2f} deg down, h 1.3 m, {len(hz)} windows")
    return fu, pitch, dict(source=src, fu384=round(fu, 1), f_at_1280=round(fu / s * 1280 / src_w, 1), pitch_down_deg=round(float(np.degrees(pitch)), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", choices=["v6", "v75"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--cuts", action="store_true")
    ap.add_argument("--cut-thr", type=float, default=30.0)
    ap.add_argument("--footer-extra", default="")
    ap.add_argument("--cal-n", type=int, default=40)
    ap.add_argument("--png", default="", help="comma list of seconds-into-render to save as PNG next to --out")
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--cam", choices=["global", "fit"], default="global", help="global: one horizon-head median per video (Q1); fit: per-window depth+road fit (crash compilations)")
    ap.add_argument("--align", choices=["end", "start"], default="end", help="end: window ending at a frame is shown on it (causal); start: window k is shown on frame k (what the 24/11 reality_view video mode did; non-causal, needs --cuts off)")
    ap.add_argument("--road-clip", action="store_true", help="display rule: clip the ribbon to the dilated road mask")
    a = ap.parse_args()
    import cv2
    import torch
    import gt_eval as E
    import world as Wd
    a.res = 2 if a.model == "v75" else 1
    assert not (a.align == "start" and a.cuts), "--align start needs --cuts off"
    dev = "cuda"
    src_w, src_h, dur = probe(a.video)
    oh = int(round(OW * src_h / src_w / 2) * 2)
    model, meta = E.load_ema(a.ckpt, "work", dev)
    model.eval()
    G = Ground(src_w, src_h, oh)
    fu_v6 = 888.0 * src_w / 1280.0 * 384.0 / min(src_w, src_h * 1.5)
    if a.cam == "global":
        fu_g, pit_g, cam = calibrate(model, a, src_w, src_h, dur - a.start, dev)
    else:
        cam = dict(source="per window: depth+road flat-ground fit (fallback: horizon head" + (" + focal head)" if a.model == "v75" else "; assumed 888 px)"), pitch_clip_deg=12.0)
    log("camera:", cam)
    stat = dict(fit=0, fallback=0)
    kx = OW / src_w
    sc_ = 384.0 / min(src_w, src_h * 1.5)
    Maff = np.array([[kx / sc_, 0, (-192.0 / sc_ + src_w / 2.0) * kx], [0, kx / sc_, (16.0 / sc_) * kx]], np.float32)
    footer = ("v7.5" if a.model == "v75" else "v6") + (f"  ·  {a.footer_extra}" if a.footer_extra else "")
    hud = Hud(oh, footer)
    small = a.out[:-4] + "_small.mp4"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{oh}", "-r", "10", "-i", "-", "-filter_complex", "[0:v]split[a][b];[b]scale=960:-2[s]",
                            "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out,
                            "-map", "[s]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-maxrate", "650k", "-bufsize", "1300k", "-pix_fmt", "yuv420p", "-movflags", "+faststart", small],
                           stdin=subprocess.PIPE)
    pngs = {int(round(float(s) * 10)) for s in a.png.split(",") if s}
    q, fail = queue.Queue(64), []

    def encode_loop():
        try:
            while True:
                it = q.get()
                if it is None:
                    return
                idx, img, r = it
                if r is not None:
                    rb = G.ribbon(r["path3"], r["fu"], r["pitch"])
                    if rb is not None:
                        y0_, ab_, ac_ = rb
                        if r.get("road") is not None:                                # display rule: ribbon only on the (dilated) road mask
                            rm = cv2.warpAffine(r["road"], Maff, (OW, oh), flags=cv2.INTER_LINEAR)
                            rm = cv2.dilate(rm, np.ones((9, 9), np.uint8))
                            rm = cv2.GaussianBlur(np.clip((rm - 0.25) / 0.35, 0, 1), (0, 0), 3)[y0_:]
                            ab_, ac_ = ab_ * rm, ac_ * rm
                        apply_ribbon(img, y0_, ab_, ac_)
                out = hud.draw(img, r["speed"] * 3.6 if r else 0, r["p"] if r else None, a.start + idx / 10.0)
                if idx in pngs:
                    cv2.imwrite(a.out[:-4] + f"_f{idx:05d}.png", out[..., ::-1])
                enc.stdin.write(np.ascontiguousarray(out).tobytes())
        except Exception as e:                                                    # noqa: BLE001
            import traceback
            traceback.print_exc()
            fail.append(repr(e))
            while q.get() is not None:
                pass
    et = threading.Thread(target=encode_loop, daemon=True)
    et.start()

    buf, pend, rows, cuts, prev_g, diffs, ring = [], [], [], [], None, [], []
    n_done, t0, clipped = 0, time.time(), [0]

    def flush():
        nonlocal n_done
        clips = [c for _, c, _ in pend if c is not None]
        outs = []
        if clips:
            x = Wd.prep_video(torch.from_numpy(np.stack(clips)).to(dev), train=False)
            with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16):
                o = model(x)
            sp, br, p3 = o["speed"].float().reshape(len(clips)).cpu().numpy(), torch.sigmoid(o["brake"][:, 1].float()).cpu().numpy(), o["path3"].float().cpu().numpy()
            hz = o["horizon"].float().reshape(len(clips)).cpu().numpy()
            fo = o["focal"].float().reshape(len(clips)).cpu().numpy() * 384.0 if (a.model == "v75" and "focal" in o) else np.full(len(clips), fu_v6)
            if a.cam == "fit":
                seg0 = o["seg"].float().softmax(1)[:, 0:1]
                dsh = o["depth"].shape[-2:]
                road_s = torch.nn.functional.interpolate(seg0, size=dsh, mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
                road_g = torch.nn.functional.interpolate(seg0, size=(224, 384), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
                dep_ = o["depth"].float().cpu().numpy()
                for j in range(len(clips)):
                    ft = fit_horizon(dep_[j], road_s[j])
                    if ft is None:
                        stat["fallback"] += 1
                    else:
                        stat["fit"] += 1
                        fo[j] = ft[1]
                        hz[j] = ft[0] / 224.0                                       # v_h on the 224 grid -> same units as the head
            else:
                road_g = None
            pit = np.arctan((112.0 - hz * 224.0) / fo)
            if a.cam == "global":
                fo[:], pit[:] = fu_g, pit_g
            clipped[0] += int((np.abs(pit) > np.radians(12.0)).sum())
            pit = np.clip(pit, -np.radians(12.0), np.radians(12.0))
            outs = [dict(speed=float(sp[j]), p=float(br[j]), path3=p3[j], fu=float(fo[j]), pitch=float(pit[j]), hz=float(hz[j]),
                         road=(road_g[j].astype(np.float32) if (road_g is not None and a.road_clip) else None)) for j in range(len(clips))]
        it = iter(outs)
        for idx, c, img in pend:
            r = next(it) if c is not None else None
            if r is not None:
                rows.append([idx, r["speed"], r["p"], r["hz"], r["fu"], np.degrees(r["pitch"])])
            q.put((idx, img, r))
            if fail:
                raise RuntimeError(fail[0])
        n_done += len(clips)
        pend.clear()

    for idx, (lo, hi) in enumerate(zip(model_frames(a.video, a.start, a.seconds, a.res), disp_frames(a.video, a.start, a.seconds, oh))):
        if a.cuts:
            g = cv2.resize(cv2.cvtColor(hi, cv2.COLOR_RGB2GRAY), (48, 28), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev_g is not None:
                d = float(np.abs(g - prev_g).mean())
                if d > a.cut_thr and d > 3.0 * (np.median(diffs[-30:]) if diffs else 0.0):
                    cuts.append(idx)
                    buf.clear()
                else:
                    diffs.append(d)
            prev_g = g
        buf.append(lo)
        del buf[:-Wd.FRAMES]
        if a.align == "start":                                   # 24/11 reality_view video mode: window k (frames k..k+15) is shown on frame k
            ring.append(hi)
            del ring[:-Wd.FRAMES]
            if len(buf) == Wd.FRAMES:
                pend.append((idx - Wd.FRAMES + 1, np.stack(buf), ring[0]))
        else:
            pend.append((idx, np.stack(buf) if len(buf) == Wd.FRAMES else None, hi))
        if len(pend) >= a.batch:
            flush()
        if idx % 300 == 299:
            log(f"frame {idx + 1} windows {n_done} {n_done / (time.time() - t0):.2f} win/s cuts {len(cuts)}")
    flush()
    if a.align == "start":                                       # the last 15 frames have no window starting on them: plain frames
        for k, img in enumerate(ring[1:]):
            q.put((idx - len(ring) + 2 + k, img, None))
    q.put(None)
    et.join()
    enc.stdin.close()
    enc.wait()
    wall = time.time() - t0
    s = np.array(rows)
    rep = dict(video=a.video, ckpt=a.ckpt, model=a.model, frames=idx + 1, windows=n_done, wall_s=round(wall, 1), windows_per_s=round(n_done / wall, 3), cuts=cuts,
               gpu=torch.cuda.get_device_name(0), camera=cam, mean_speed_kmh=float(s[:, 1].mean() * 3.6) if len(s) else None, mean_p_brake=float(s[:, 2].mean()) if len(s) else None,
               frac_p_over_0p3=float((s[:, 2] > 0.3).mean()) if len(s) else None, smoothing="none", cam_mode=a.cam, road_clip=a.road_clip, fit_windows=stat["fit"], fit_fallback_to_head=stat["fallback"], pitch_clip_hits=clipped[0], mean_pitch_deg=float(s[:, 5].mean()) if len(s) else None, mean_f_at_1280=float((s[:, 4] / (384.0 / min(src_w, src_h * 1.5)) * 1280 / src_w).mean()) if len(s) else None)
    np.save(a.out[:-4] + "_heads.npy", s.astype(np.float32))
    json.dump(rep, open(a.out[:-4] + "_notes.json", "w"), indent=1)
    log("DONE", json.dumps(rep))


if __name__ == "__main__":
    main()
