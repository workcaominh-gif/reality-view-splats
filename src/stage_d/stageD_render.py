"""Stage D part 1, chase render: static + movers from the Tesla-FSD-v15-style camera (12 m behind, 6.5 m above, pitched down 22 deg, 90 deg hFOV) at 1280x720, 10 fps.

  PYTHONPATH=work/hydra7c python stageD_render.py --stem <stem> --work work/stageD/work --raw DIR --mp4 FILE [--first 15] [--max-frames 200]

Writes rgb_%04d.png (splat over the Reality15 sky / dark-ground background) and alpha_%04d.png (splat coverage), frame i = drive frame first+i. No path ribbon.
"""
import argparse, json, os, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import stageD_fit as S


def look_at(pos, target):
    z = target - pos
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0, 0, 1.0]))
    x /= np.linalg.norm(x)
    Rm = np.stack([x, np.cross(z, x), z])
    V = np.eye(4)
    V[:3, :3], V[:3, 3] = Rm, -Rm @ pos
    return V


def background(W, H, f, pitch_deg):
    s = H / 1080.0
    hor = int(H / 2 - f * np.tan(np.deg2rad(pitch_deg)))
    y = np.arange(H, dtype=np.float32)[:, None]
    a = np.clip(y / max(hor, 1), 0, 1)[..., None]
    sky = np.array([88, 118, 158], np.float32) * (1 - a) + np.array([176, 190, 206], np.float32) * a
    b = np.clip((y - hor) / (220.0 * s), 0, 1)[..., None] ** 0.6
    gnd = np.array([150, 160, 176], np.float32) * (1 - b) + np.array([30, 32, 37], np.float32) * b
    return np.repeat(np.where(y[..., None] < hor, sky, gnd), W, 1).clip(0, 255).astype(np.float32)


def smooth(x, sig):
    if sig <= 0:
        return x
    k = np.exp(-0.5 * (np.arange(-int(3 * sig), int(3 * sig) + 1) / sig) ** 2)
    k /= k.sum()
    xp = np.pad(x, [(len(k) // 2, len(k) // 2)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.stack([np.convolve(xp[:, i], k, "valid") for i in range(x.shape[1])], 1) if x.ndim > 1 else np.convolve(xp, k, "valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--mp4", required=True)
    ap.add_argument("--first", type=int, default=15)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--back", type=float, default=12.0)
    ap.add_argument("--up", type=float, default=6.5)
    ap.add_argument("--pitch", type=float, default=22.0)
    ap.add_argument("--f-frac", type=float, default=0.5)
    a = ap.parse_args()
    dev = "cuda"
    D = S.Drive(a.stem, dev, use_hr=False)
    sp = torch.load(os.path.join(a.work, "static.pt"), map_location=dev)
    Gs = {k: v.detach() for k, v in S.static_gauss(sp).items()}
    M = S.load_movers(os.path.join(a.work, "movers.pt"), D, dev)
    W, H = 1280, 720
    f = a.f_frac * W
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    p = np.deg2rad(a.pitch)
    pos_l = np.array([-a.back, 0.0, a.up])
    V_l = look_at(pos_l, pos_l + 30 * np.array([np.cos(p), 0.0, -np.sin(p)]))        # vehicle-yaw frame -> cv camera (same as fsd_view.Reality15)
    frames = list(range(a.first, min(D.N, a.first + a.max_frames)))
    yaw = np.unwrap(np.arctan2(D.Pw[:, 1, 0], D.Pw[:, 0, 0]))
    yaw_s = smooth(yaw, 2.0)
    pos_s = smooth(D.Pw[:, :3, 3], 1.0)
    bg = background(W, H, f, a.pitch)
    os.makedirs(a.raw, exist_ok=True)
    os.makedirs(os.path.dirname(a.mp4), exist_ok=True)
    prev, flick, t0 = None, [], time.time()
    out_frames = []
    with torch.no_grad():
        for i, fr in enumerate(frames):
            Ty = np.eye(4)
            Ty[:3, :3], Ty[:3, 3] = S.rz(yaw_s[fr]), pos_s[fr]
            V = torch.as_tensor(V_l @ np.linalg.inv(Ty), dtype=torch.float32, device=dev)
            G = S.cat_gauss(Gs, M.gauss(fr))
            rgb, al, _, _ = S.render(G, V, K, W, H, "RGB")
            al_ = al.clamp(0, 1)[..., None]
            img = (rgb.clamp(0, 1) * 255 + torch.as_tensor(bg, device=dev) * (1 - al_)).clamp(0, 255).round().byte().cpu().numpy()
            alpha = (al_[..., 0] * 255).round().byte().cpu().numpy()
            cv2.imwrite(os.path.join(a.raw, f"rgb_{i:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(a.raw, f"alpha_{i:04d}.png"), alpha)
            if prev is not None:
                flick.append(float(np.abs(img.astype(np.float32) - prev.astype(np.float32)).mean()))
            prev = img
            out_frames.append(img)
            if i % 20 == 0:
                print(f"render {i}/{len(frames)} {time.time() - t0:.0f}s", flush=True)
    import subprocess
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", a.mp4]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for im in out_frames:
        pr.stdin.write(im.tobytes())
    pr.stdin.close()
    pr.wait()
    rep = dict(frames=len(frames), first_frame=a.first, render_s=round(time.time() - t0, 1), flicker_mean_abs_diff_0_255=round(float(np.mean(flick)), 3),
               flicker_p95=round(float(np.percentile(flick, 95)), 3), size=[W, H])
    json.dump(rep, open(os.path.join(a.work, "render_report.json"), "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
