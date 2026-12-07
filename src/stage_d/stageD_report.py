"""Stage D reality view: final videos, 3-way side by side, flicker metrics and the README table.

Per drive (run on Colab or locally; needs ffmpeg):
  python stageD_report.py drive --tag dense_city --seg 9243656068381062947 \
      --splat DIR|MP4 --photo DIR|MP4 --real DIR|MP4 [--real_start 15] [--fit_json FIT.json] --out OUT [--backup DRIVE_DIR]
    DIR = folder of frames (rgb_%04d.png, or any *.png / *.jpg sorted by name); MP4 = a video, read frame by frame.
    writes OUT/{tag}_stageD.mp4 (1280x720, 10 fps), {tag}_stageD_small.mp4 (640x360), {tag}_stageD_3way.mp4
    (splats | Stage D photoreal | real front camera, 640x360 each), {tag}_stageD_mid.png, {tag}_stageD_metrics.json.
  python stageD_report.py readme --out OUT        -> OUT/README.md table from every *_stageD_metrics.json

Flicker = mean absolute difference of consecutive frames (RGB levels 0-255), all streams measured at 640x360 so they compare.
The real front camera moves with the car while the chase camera trails it, so the real-camera number is a reference level,
not an identical-motion baseline. held-out PSNR comes from the splat fit's json (key psnr_heldout, optional psnr_train).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

FPS = 10
W1, H1 = 1280, 720
WS, HS = 640, 360
DRIVES = [("dense_city", "9243656068381062947"), ("highway", "2506799708748258165"), ("hard_brake", "902001779062034993"),
          ("cut_in", "7799643635310185714"), ("night", "11901761444769610243")]


def read_frames(src, start=0, n=None):
    """list of BGR uint8 frames from a frame folder or a video file."""
    p = Path(src)
    out = []
    if p.is_dir():
        fs = sorted(glob.glob(str(p / "rgb_*.png"))) or sorted(glob.glob(str(p / "*.png"))) or sorted(glob.glob(str(p / "*.jpg")))
        fs = fs[start:]
        if n:
            fs = fs[:n]
        for f in fs:
            im = cv2.imread(f, cv2.IMREAD_COLOR)
            if im is not None:
                out.append(im)
        return out
    cap = cv2.VideoCapture(str(p))
    k = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if k >= start:
            out.append(im)
            if n and len(out) >= n:
                break
        k += 1
    cap.release()
    return out


def fit16x9(im, w, h):
    """center-crop to the target aspect, then resize."""
    H, W = im.shape[:2]
    ta = w / h
    if W / H > ta:
        nw = int(round(H * ta))
        x0 = (W - nw) // 2
        im = im[:, x0:x0 + nw]
    elif W / H < ta:
        nh = int(round(W / ta))
        y0 = (H - nh) // 2
        im = im[y0:y0 + nh]
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)


def flicker(frames):
    if len(frames) < 2:
        return float("nan")
    s = [np.abs(frames[k].astype(np.float32) - frames[k - 1].astype(np.float32)).mean() for k in range(1, len(frames))]
    return float(np.mean(s))


def flicker_comp(frames):
    """motion-compensated flicker: previous frame warped onto the current one with DIS optical flow (forward-backward checked),
    mean abs difference on the consistent pixels; measures temporal instability rather than camera motion"""
    if len(frames) < 2:
        return float("nan")
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    H, W = frames[0].shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    vals = []
    for k in range(1, len(frames)):
        a = cv2.cvtColor(frames[k - 1], cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(frames[k], cv2.COLOR_BGR2GRAY)
        fb = dis.calc(b, a, None)                                     # current -> previous
        fa = dis.calc(a, b, None)                                     # previous -> current
        mx, my = gx + fb[..., 0], gy + fb[..., 1]
        back = cv2.remap(fa, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e3)
        ok = (np.hypot(fb[..., 0] + back[..., 0], fb[..., 1] + back[..., 1]) < 1.0) & (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
        if ok.mean() < 0.05:
            continue
        wp = cv2.remap(frames[k - 1], mx, my, cv2.INTER_LINEAR)
        vals.append(float(np.abs(wp.astype(np.float32) - frames[k].astype(np.float32)).mean(-1)[ok].mean()))
    return float(np.mean(vals)) if vals else float("nan")


def encode(frames, path, crf=20):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", "-movflags", "+faststart", str(path)]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        pr.stdin.write(np.ascontiguousarray(f).tobytes())
    pr.stdin.close()
    pr.wait()


def label(im, text):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (8 + 9 * len(text), 24), (0, 0, 0), -1)
    cv2.putText(im, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def cmd_drive(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    photo = read_frames(a.photo, n=a.n)
    n = len(photo)
    assert n > 1, f"no Stage D frames in {a.photo}"
    splat = read_frames(a.splat, n=n) if a.splat else []
    real = read_frames(a.real, start=a.real_start, n=n) if a.real else []
    p1 = [fit16x9(f, W1, H1) for f in photo]
    ps = [cv2.resize(f, (WS, HS), interpolation=cv2.INTER_AREA) for f in p1]
    ss = [fit16x9(f, WS, HS) for f in splat]
    rs = [fit16x9(f, WS, HS) for f in real]
    m = dict(tag=a.tag, seg=a.seg, frames=n, seconds=n / FPS, fps=FPS,
             flicker_stageD=flicker(ps), flicker_splat=flicker(ss), flicker_real_front=flicker(rs),
             flicker_comp_stageD=flicker_comp(ps), flicker_comp_splat=flicker_comp(ss), flicker_comp_real_front=flicker_comp(rs))
    if a.fit_json and os.path.exists(a.fit_json):
        fj = json.load(open(a.fit_json))
        for k in ("psnr_heldout", "psnr_train", "heldout_cam", "n_gauss", "fit_sec"):
            if k in fj:
                m[k] = fj[k]
    if a.extra:
        m.update(json.loads(a.extra))
    m["flicker_raw_ok"] = bool(rs) and m["flicker_stageD"] <= m["flicker_real_front"]
    m["flicker_ok"] = bool(rs) and m["flicker_comp_stageD"] <= m["flicker_comp_real_front"]
    base = out / f"{a.tag}_stageD"
    encode(p1, f"{base}.mp4")
    encode(ps, f"{base}_small.mp4", crf=23)
    k = min(len(ps), len(ss) or len(ps), len(rs) or len(ps))
    blank = np.zeros((HS, WS, 3), np.uint8)
    tri = []
    for i in range(k):
        a_ = label(ss[i] if ss else blank, "fitted splats")
        b_ = label(ps[i], "Stage D photoreal")
        c_ = label(rs[i] if rs else blank, "real front camera")
        tri.append(np.concatenate([a_, b_, c_], 1))
    encode(tri, f"{base}_3way.mp4", crf=22)
    cv2.imwrite(f"{base}_mid.png", tri[k // 2] if tri else p1[n // 2])
    json.dump(m, open(f"{base}_metrics.json", "w"), indent=1)
    print(json.dumps(m))
    if a.backup:
        Path(a.backup).mkdir(parents=True, exist_ok=True)
        for suf in (".mp4", "_small.mp4", "_3way.mp4", "_mid.png", "_metrics.json"):
            shutil.copy(f"{base}{suf}", Path(a.backup) / f"{a.tag}_stageD{suf}")
        print("backed up to", a.backup)


def describe(n):
    import re
    if n.startswith("all_drives"):
        return "the 5 published 3-ways in a row (dense_city, highway, hard_brake, cut_in, night)"
    if n.startswith("bank_final_t"):
        return "final learned bank / bank + Difix-ref t149 + flow-warped temporal blend (stopgap) / Stage D per-drive fit, dense_city" if n.endswith(".mp4") and "3way" in n else "final learned bank + Difix-ref t149 + flow blend" if n.endswith(".mp4") else "still"
    if n.startswith("bank_"):
        ck = n.split("_")[1]
        if n.endswith("_3way.mp4"):
            return f"learned v8 splat bank ({ck}) / bank + Difix-ref / Stage D v2 per-drive fit, dense_city, flicker per panel"
        if n.endswith("_difix.mp4"):
            return f"learned v8 splat bank ({ck}) redrawn by Difix-ref (real front reference), dense_city"
        return f"learned v8 splat bank ({ck}) still"
    if n.startswith("stageD_") and n.endswith(".mp4"):
        return "Part 1 raw chase render of the per-drive splat fit (no Difix), drive frames 15..197"
    m = re.match(r"(.+?)_stageD(_small|_3way|_mid)?\.(mp4|png)$", n)
    if m:
        tag, suf = m.group(1), m.group(2) or ""
        return {"": f"{tag}: Stage D photoreal chase view, 1280x720, 10 fps",
                "_small": f"{tag}: Stage D photoreal, 640x360 copy",
                "_3way": f"{tag}: fitted splats / Stage D photoreal / real front camera",
                "_mid": f"{tag}: middle frame of the 3-way"}[suf]
    return ""


def cmd_readme(a):
    out = Path(a.out)
    rows = {}
    for f in sorted(out.glob("*_stageD_metrics.json")):
        m = json.load(open(f))
        rows[m["tag"]] = m

    def fmt(v, d=2):
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))

    L = ["# Stage D reality view (per-drive splat fit + Difix-ref + path ribbon)", "",
         "Chase camera 12 m behind, 6.5 m up, 22 deg down; 20 s at 10 fps; 1280x720 (`*_stageD.mp4`), 640x360 (`*_small.mp4`),",
         "3-way side by side: fitted splats | Stage D photoreal | real front camera (`*_3way.mp4`).",
         "Flicker raw = mean abs difference of consecutive frames (RGB levels, 640x360); it is dominated by camera motion, which differs",
         "between the chase view (looking down at the road) and the forward front camera. Flicker comp = the same after warping the previous",
         "frame onto the current one with DIS optical flow (forward-backward consistent pixels): temporal instability. Pass = comp Stage D <= comp real.",
         "PSNR = splat fit on held-out FRONT frames (every 10th), non-sky, with movers.", "",
         "| drive | segment | frames | flicker comp Stage D | comp splats | comp real front | pass | flicker raw Stage D | raw splats | raw real front | held-out PSNR (dB) |",
         "|---|---|---:|---:|---:|---:|:-:|---:|---:|---:|---:|"]
    for tag, seg in DRIVES:
        m = rows.get(tag)
        if not m:
            L.append(f"| {tag} | {seg} | not yet | | | | | | | | |")
            continue
        L.append(f"| {tag} | {seg} | {m['frames']} | {fmt(m.get('flicker_comp_stageD'))} | {fmt(m.get('flicker_comp_splat'))} | "
                 f"{fmt(m.get('flicker_comp_real_front'))} | {'yes' if m.get('flicker_ok') else 'no'} | {fmt(m.get('flicker_stageD'))} | "
                 f"{fmt(m.get('flicker_splat'))} | {fmt(m.get('flicker_real_front'))} | {fmt(m.get('psnr_heldout'))} |")
    L += ["", "## Videos", "", "Every video is on Drive under `data/world_gt/v8/stageD/` with the same file name (local copies here; mp4s are git-ignored).", "",
          "| file | what it shows |", "|---|---|"]
    for f in sorted(list(out.glob("*.mp4")) + list(out.glob("*.png"))):
        L.append(f"| `{f.name}` | {describe(f.name)} |")
    if a.notes and os.path.exists(a.notes):
        L += ["", open(a.notes).read().strip()]
    (out / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("drive")
    d.add_argument("--tag", required=True); d.add_argument("--seg", default="")
    d.add_argument("--splat"); d.add_argument("--photo", required=True); d.add_argument("--real")
    d.add_argument("--real_start", type=int, default=0, help="first real frame (chase frame i = drive frame real_start+i)")
    d.add_argument("--n", type=int, default=200); d.add_argument("--fit_json"); d.add_argument("--extra", help="json dict merged into metrics")
    d.add_argument("--out", required=True); d.add_argument("--backup")
    r = sp.add_parser("readme")
    r.add_argument("--out", required=True); r.add_argument("--notes", help="markdown appended under the table")
    a = ap.parse_args()
    cmd_drive(a) if a.cmd == "drive" else cmd_readme(a)


if __name__ == "__main__":
    main()
