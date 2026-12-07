"""Inference + validation + 20 s demo video for the ground-truth world model (gt_data shards, no teachers).

  python gt_render.py --ckpt run/ema_ep03.pt --val-shards $D/world_gt/val_shards --out DIR [--vn-video a.mp4 --vn-start 600] [--report report.json]
Writes: DIR/waymo_val_20s.mp4 (+ contact sheet PNG), DIR/vn_20s.mp4 (if --vn-video), report.json (per-head Waymo-val numbers).
Overlay (prediction thick, ground truth thin): 3-D object boxes with distance / relative speed, future centres +0.5/1/1.5 s, ego path
(pred red-orange, GT cyan), horizon + roll, brake probability bars + timeline with GT brake ticks, red border when P(brake<1 s) > 0.5.
"""
import argparse
import json
import subprocess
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
import world as W  # noqa: E402

OW, OH = 1280, 720
COL = [(0, 165, 255), (255, 160, 60), (200, 120, 255), (80, 220, 80), (255, 255, 80), (180, 180, 180), (60, 220, 255)]
RED = (40, 40, 235)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_model(ckpt, code_dir, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    st = ck.get("ema") or ck["model"]
    model = W.World(W.build_encoder(None, code_dir))
    model.load_state_dict({k: v.float() if v.dtype.is_floating_point else v for k, v in st.items()})
    return model.to(dev).eval()


@torch.no_grad()
def run_windows(model, frames, ts, dev, bs=8):
    """frames [N,H,W,3] uint8 RGB; ts = window end indices -> list of (out dict on cpu for batch index) as per-window dicts"""
    res = []
    for i in range(0, len(ts), bs):
        clips = np.stack([frames[t - W.FRAMES + 1:t + 1] for t in ts[i:i + bs]])
        x = W.prep_video(torch.from_numpy(clips).to(dev), train=False)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out = model(x)
        out = {k: v.float() for k, v in out.items()}
        for b in range(x.shape[0]):
            dets = W.decode_objects(out, b, thr=0.25)
            res.append(dict(dets=dets, brake=torch.sigmoid(out["brake"][b]).cpu().numpy(), decel=float(out["decel"][b]),
                            speed=float(out["speed"][b]), path=out["path"][b].cpu().numpy(), path3=out["path3"][b].cpu().numpy(),
                            latent=out["latent"][b].cpu().numpy(), depth=out["depth"][b].cpu().numpy(), horizon=float(out["horizon"][b]), roll=float(out["roll"][b]), motion=out["motion"][b].cpu().numpy()))
    return res


def px(p):
    return int(p[0] * OW), int(p[1] * OH)


def txt(img, s, org, scale=0.6, col=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def draw(frame, r, gt, i, n, tl_p, tl_gt):
    img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (OW, OH))
    if gt is not None:                                              # ground truth, thin
        for m in np.where(gt["obj_valid"])[0]:
            b = gt["obj_box"][m]
            cv2.rectangle(img, px(b[:2]), px(b[2:]), (0, 200, 0), 1)
            txt(img, f"GT {gt['obj_dist'][m]:.0f}m {gt['obj_vel'][m, 0] * 3.6:+.0f}km/h", (px(b[:2])[0], px(b[3:] if False else (b[0], b[3]))[1] + 14), 0.4, (0, 220, 0))
        if gt["path_ok"].any():
            pts = [px(p) for p, k in zip(gt["path"], gt["path_ok"]) if k]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, a, b, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.line(img, (0, int(gt["horizon"] * OH)), (OW, int(gt["horizon"] * OH)), (0, 200, 0), 1)
    for d in r["dets"]:
        c = COL[d["cls"]]
        b = d["box"]
        cv2.rectangle(img, px(b[:2]), px(b[2:]), c, 2)
        if d["cls"] in (5, 6):
            continue
        txt(img, f"{W.CLASSES[d['cls']]} {d['dist']:.0f}m  rel {d['vel'][0] * 3.6:+.0f}km/h", (px(b[:2])[0], max(px(b[:2])[1] - 6, 14)), 0.5, c)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        prev = (cx, cy)
        for k in range(3):                                          # future centres from the 2-D future boxes
            f = d["fut"][k]
            q = ((f[0] + f[2]) / 2, (f[1] + f[3]) / 2)
            cv2.circle(img, px(q), 4, c, -1)
            cv2.line(img, px(prev), px(q), c, 1, cv2.LINE_AA)
            prev = q
        if d["enter"] > 0.5:
            cv2.rectangle(img, px((b[0] - 0.004, b[1] - 0.008)), px((b[2] + 0.004, b[3] + 0.008)), RED, 3)
    pts = [px(p) for p in r["path"]]
    for a, b in zip([px((0.5, 1.0))] + pts[:-1], pts):
        cv2.line(img, a, b, (40, 120, 255), 6, cv2.LINE_AA)
    h = r["horizon"] * OH
    dy = np.tan(r["roll"]) * OW / 2
    cv2.line(img, (0, int(h - dy)), (OW, int(h + dy)), (255, 255, 255), 1, cv2.LINE_AA)
    pb = r["brake"]
    if pb[1] > 0.5:
        cv2.rectangle(img, (0, 0), (OW - 1, OH - 1), RED, 10)
    for k, (T, p) in enumerate(zip(("0.5s", "1s", "2s"), pb)):
        cv2.rectangle(img, (20, 20 + 26 * k), (20 + int(200 * p), 40 + 26 * k), RED if p > 0.5 else (200, 160, 40), -1)
        cv2.rectangle(img, (20, 20 + 26 * k), (220, 40 + 26 * k), (255, 255, 255), 1)
        txt(img, f"brake<{T} {p:.2f}", (228, 37 + 26 * k), 0.5)
    txt(img, f"pred decel {r['decel']:.1f} m/s2  speed {r['speed'] * 3.6:.0f} km/h", (20, 112), 0.5)
    # timeline
    y0, hh = OH - 70, 50
    cv2.rectangle(img, (20, y0), (OW - 20, y0 + hh), (30, 30, 30), -1)
    L = OW - 40
    for j, p in enumerate(tl_p):
        x = 20 + int(L * j / max(n - 1, 1))
        cv2.line(img, (x, y0 + hh), (x, y0 + hh - int(hh * p)), (60, 140, 255), 2)
    if tl_gt is not None:
        for j, g in enumerate(tl_gt):
            if g == 1:
                cv2.line(img, (20 + int(L * j / max(n - 1, 1)), y0), (20 + int(L * j / max(n - 1, 1)), y0 + 8), (0, 0, 255), 2)
    x = 20 + int(L * i / max(n - 1, 1))
    cv2.line(img, (x, y0 - 4), (x, y0 + hh + 4), (255, 255, 255), 2)
    txt(img, "P(brake<1s) blue, GT brake onset red ticks" if tl_gt is not None else "P(brake<1s)", (20, y0 - 8), 0.45)
    return img


def encode(frames, path, fps, size=None):
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}" if size else f"{OW}x{OH}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def sheet(imgs, path):
    sel = [imgs[int(i)] for i in np.linspace(0, len(imgs) - 1, 6)]
    sm = [cv2.resize(x, (640, 360)) for x in sel]
    cv2.imwrite(str(path), np.vstack([np.hstack(sm[:3]), np.hstack(sm[3:])]))


def waymo_video(model, ds, si, dev, out_dir, seconds=20, name=None):
    sg = ds.segs[si]
    frames = ds.read_clip.__func__  # noqa: F841
    allf = []
    for i in range(sg.n):
        a, b = int(sg.jpg_off[i]), int(sg.jpg_off[i + 1])
        with open(sg.jpg, "rb") as f:
            f.seek(a)
            allf.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(f.read(b - a), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    allf = np.stack(allf)
    ts = list(range(W.FRAMES - 1, min(sg.n, seconds * 10 + W.FRAMES - 1)))
    res = run_windows(model, allf, ts, dev)
    tl_p = [r["brake"][1] for r in res]
    tl_gt = [ds.brake(sg, t)[0][1] if t < sg.n - 31 else -1 for t in ts]
    imgs = []
    for i, (t, r) in enumerate(zip(ts, res)):
        gt = ds.build(sg, t, video=allf[t - 15:t + 1]) if t < sg.n - 31 else None
        imgs.append(draw(allf[t], r, gt, i, len(ts), tl_p, tl_gt))
    name = name or f"waymo_val_{Path(sg.ann_path).name.split('.')[0][:20]}_20s.mp4"
    encode(imgs, out_dir / name, 10)
    sheet(imgs, out_dir / name.replace(".mp4", "_sheet.png"))
    say("wrote", name)
    return name


def vn_video(model, path, start, dev, out_dir, seconds=20):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps / 10)))
    fr, k = [], 0
    while len(fr) < seconds * 10 + 16:
        ok, im = cap.read()
        if not ok:
            break
        if k % step == 0:
            fr.append(cv2.cvtColor(cv2.resize(im, (W.W_IN, W.H_IN), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        k += 1
    fr = np.stack(fr)
    ts = list(range(W.FRAMES - 1, len(fr)))
    res = run_windows(model, fr, ts, dev)
    tl_p = [r["brake"][1] for r in res]
    imgs = [draw(fr[t], r, None, i, len(ts), tl_p, None) for i, (t, r) in enumerate(zip(ts, res))]
    encode(imgs, out_dir / "vn_20s.mp4", 10)
    sheet(imgs, out_dir / "vn_20s_sheet.png")
    say("wrote vn_20s.mp4")


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    v = np.concatenate([pos, neg])
    r = v.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(model, ds, dev, stride=5, max_segs=None):
    """per-head numbers on the val shards (ground truth only)"""
    bp, by, ade_px, ade_m, spd, hz, dec = [], [], [], [], [], [], []
    dist_err = {"0-10": [], "10-20": [], "20-40": [], "40+": []}
    vel_err, f3, rec, latc, absrel = [], {0: [], 1: [], 2: []}, [], [], []
    for si, sg in enumerate(ds.segs[:max_segs]):
        allf = np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(open(sg.jpg, "rb").read()[int(sg.jpg_off[i]):int(sg.jpg_off[i + 1])], np.uint8), 1), cv2.COLOR_BGR2RGB) for i in range(sg.n)])
        ts = list(range(W.FRAMES - 1, sg.n - 31, stride))
        res = run_windows(model, allf, ts, dev)
        tf = [min(t + sg.fps, sg.n - 1) for t in ts]
        fres = []
        with torch.no_grad():                                        # latent target = this checkpoint's own encoder on the clip ending +1 s
            for i in range(0, len(tf), 8):
                x = W.prep_video(torch.from_numpy(np.stack([allf[t - 15:t + 1] for t in tf[i:i + 8]])).to(dev), train=False)
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    fres.append(W.tokens(model.net, x).float().mean((1, 2, 3)).cpu().numpy())
        fres = np.concatenate(fres)
        for (t, r), ft in zip(zip(ts, res), fres):
            g = ds.build(sg, t, video=allf[t - 15:t + 1])
            latc.append(float(np.dot(r["latent"], ft) / (np.linalg.norm(r["latent"]) * np.linalg.norm(ft) + 1e-9)))
            dg = g["depth"]
            okd = np.isfinite(dg) & (dg > 0.5)
            if okd.any():
                absrel.append(float((np.abs(np.exp(r["depth"][okd]) - dg[okd]) / dg[okd]).mean()))
            if g["brake"][1] >= 0:
                bp.append(r["brake"][1]); by.append(g["brake"][1])
                if g["decel"] == g["decel"]:
                    dec.append(abs(r["decel"] - g["decel"]))
            ok = g["path3_ok"]
            if ok:
                ade_m.append(np.linalg.norm(r["path3"] - g["path3"], axis=-1).mean())
            if g["path_ok"].any():
                ade_px.append((np.linalg.norm((r["path"] - g["path"]) * [384, 224], axis=-1)[g["path_ok"]]).mean())
            spd.append(abs(r["speed"] - g["speed"]))
            hz.append(abs(r["horizon"] - g["horizon"]) * 224)
            for m in np.where(g["obj_valid"])[0]:
                gb = torch.tensor(g["obj_box"][m])[None]
                best, bi = None, 0.5
                for d in r["dets"]:
                    if d["cls"] != g["obj_cls"][m]:
                        continue
                    iou = float(W.iou_mat(torch.tensor(d["box"])[None], gb)[0, 0])
                    if iou >= bi:
                        best, bi = d, iou
                rec.append(best is not None)
                if best is None or g["obj_cls"][m] in (5, 6):
                    continue
                dg = float(g["obj_dist"][m])
                key = "0-10" if dg < 10 else "10-20" if dg < 20 else "20-40" if dg < 40 else "40+"
                dist_err[key].append(abs(best["dist"] - dg))
                vel_err.append(np.linalg.norm(best["vel"][:2] - g["obj_vel"][m, :2]))
                for k in range(3):
                    if np.isfinite(g["obj_fut3d"][m, k]).all():
                        f3[k].append(np.linalg.norm(best["fut3d"][k] - g["obj_fut3d"][m, k]))
    mean = lambda v: round(float(np.mean(v)), 3) if len(v) else None  # noqa: E731
    return dict(n_windows=len(bp), brake_pos_rate=mean(by), brake_auc_1s=auc(np.array(bp)[np.array(by) == 1], np.array(bp)[np.array(by) == 0]) if len(by) else None,
                decel_mae_ms2=mean(dec), path_ade_px=mean(ade_px), path_ade_m=mean(ade_m), speed_mae_ms=mean(spd), horizon_err_px=mean(hz),
                object_recall_iou50=mean(rec), dist_mae_m_by_range={k: mean(v) for k, v in dist_err.items()}, dist_n_by_range={k: len(v) for k, v in dist_err.items()},
                rel_velocity_err_ms=mean(vel_err), latent_cosine=mean(latc), depth_absrel=mean(absrel), depth_windows=len(absrel), future_pos_err_m_id_consistent={f"+{T}s": mean(f3[k]) for k, T in enumerate(W.FUT_T)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vn-video")
    ap.add_argument("--vn-start", type=float, default=600)
    ap.add_argument("--report")
    ap.add_argument("--code-dir", default="work")
    ap.add_argument("--brake-decel", type=float, default=1.5)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--seg", type=int, default=0)
    ap.add_argument("--name")
    ap.add_argument("--metrics-jsonl")
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--max-eval-segs", type=int, default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(a.ckpt, a.code_dir, dev)
    ds = G.GTDataset(a.val_shards, train=False, thr=a.brake_decel)
    waymo_video(model, ds, a.seg, dev, out, name=a.name)
    if a.vn_video:
        try:
            vn_video(model, a.vn_video, a.vn_start, dev, out)
        except Exception as e:  # noqa: BLE001
            say("VN video failed:", repr(e))
    if not a.no_eval:
        rep = evaluate(model, ds, dev, stride=10 if a.max_eval_segs else 5, max_segs=a.max_eval_segs)
        rep.update(epoch=a.epoch, checkpoint=Path(a.ckpt).name, val_segments=min(len(ds.segs), a.max_eval_segs or 10 ** 6), brake_decel_threshold=a.brake_decel)
        if a.metrics_jsonl:
            with open(a.metrics_jsonl, "a") as f:
                f.write(json.dumps(rep) + "\n")
        if a.report or not a.metrics_jsonl:
            Path(a.report or out / "report.json").write_text(json.dumps(rep, indent=1))
        say(json.dumps(rep))


if __name__ == "__main__":
    main()
