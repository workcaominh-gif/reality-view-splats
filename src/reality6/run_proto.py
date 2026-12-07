#!/usr/bin/env python
"""Phase 6 prototype driver: dashcam video -> Gaussian scene memory -> chase/drone render (splat-only) -> photoreal one-step generative fixer -> 3 panels.

  python run_proto.py --video q1.mp4 --tag q1 --out out --seconds 16 --show-from 3 --n-export 8

Per 10 fps frame: visual-odometry yaw + v7.5 speed -> ego pose; every 2nd frame (5 Hz keyframe) the pre-computed depth (v7.5 + Depth Anything V2 Small, scale-aligned)
is lifted into the memory; then the chase camera renders the memory twice (RAW colours = the splat-only baseline, FIXED colours = photoreal write-back),
the fixer (fixer.py) turns the second render into a photoreal frame (skipped when the view barely changed) and its pixels are written back into the memory.
Colours are camera back-projections (a baseline, NOT learned). Outputs in --out: <tag>_{real,splat,photoreal}.mp4, <tag>_metrics.json, <tag>_poses.json,
<tag>_kfNN_{raw,fix}.splat (+ _ribbon in poses json), heldout/<tag>_*.npz (renders at the ORIGINAL viewpoint for eval_realism.py).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_src as DS  # noqa: E402
import geom as G  # noqa: E402
from render import render_gs, warp_prev  # noqa: E402
from scene_memory import GaussianMemory, write_splat  # noqa: E402

DT = 0.1
HIST = 16                                                  # frames of history the v7.5 model needs


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        tm = self

        class C:
            def __enter__(s):
                sync()
                s.t0 = time.perf_counter()

            def __exit__(s, *a):
                sync()
                tm.t.setdefault(name, []).append((time.perf_counter() - s.t0) * 1000)
        return C()


def read_frames(video, start, seconds):
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(start), "-t", str(seconds), "-i", str(video), "-an", "-vf", "fps=10,scale=1280:720:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    n, out = 1280 * 720 * 3, []
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        out.append(np.frombuffer(b, np.uint8).reshape(720, 1280, 3).copy())
    p.wait()
    return out


def to_u8(t):
    return (t.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()


def flicker(frames):
    """mean absolute difference (0..1 of full scale) between consecutive frames"""
    a = np.asarray(frames, np.float32) / 255.0
    return float(np.abs(np.diff(a, axis=0)).mean()) if len(a) > 1 else float("nan")


def encode(frames, path, fps=10, crf=12):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                          "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=16.0)
    ap.add_argument("--show-from", type=float, default=3.0, help="seconds after the first processed frame where the shown video starts (earlier frames only warm the memory)")
    ap.add_argument("--ckpt", default="work/r6/ckpt/v7_5.pt")
    ap.add_argument("--hydra", default="work/r6/hydra")
    ap.add_argument("--strength", type=float, default=0.2)
    ap.add_argument("--cfg", type=float, default=1.0, help=">1 enables the negative prompt (classifier-free guidance, 2x UNet cost)")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--up", type=int, default=2, help="fixer internal resolution factor (2 = 576x1024 working size, delivered 288x512)")
    ap.add_argument("--prev-mix", type=float, default=0.5)
    ap.add_argument("--skip-thr", type=float, default=0.03, help="skip the fixer when the warped previous output differs from the new render by less than this (0..1)")
    ap.add_argument("--debug", action="store_true", help="write the path ribbon projected onto the REAL frame (alignment check)")
    ap.add_argument("--no-fixer", action="store_true", help="smoke tests: skip the diffusion stage")
    ap.add_argument("--max-frames", type=int, default=0, help="smoke tests: stop after this many processed frames")
    ap.add_argument("--n-export", type=int, default=0)
    ap.add_argument("--export-max", type=int, default=80000)
    ap.add_argument("--kf-withhold", type=int, default=5, help="every Nth keyframe is NOT integrated into the memory and used as a held-out view")
    ap.add_argument("--stride", type=int, default=2, help="pixel stride of the depth lifting")
    ap.add_argument("--foot-mul", type=float, default=0.5)
    ap.add_argument("--blend", type=float, default=0.8, help="weight of the NEW observation when it lands in an occupied voxel with a similar colour")
    ap.add_argument("--voxel", type=float, default=0.06)
    ap.add_argument("--write-back", type=float, default=0.5)
    ap.add_argument("--orbit-deg", type=float, default=20.0)
    ap.add_argument("--orbit-el", type=float, default=5.0, help="extra camera elevation (deg) at the orbit peak, to look over roadside objects")
    ap.add_argument("--chase-near", type=float, default=1.5, help="near plane (m) of the chase camera: hides close-up blobs")
    ap.add_argument("--bottom-mask", type=float, default=0.90, help="ignore pixels below this fraction of the height (dashcam bonnet)")
    a = ap.parse_args()
    dev = "cuda"
    out = Path(a.out)
    (out / "heldout").mkdir(parents=True, exist_ok=True)
    tm = Timer()

    # ---------------- 1. frames
    raw = read_frames(a.video, a.start, a.seconds)
    work = [cv2.resize(f, (G.W, G.H), interpolation=cv2.INTER_AREA) for f in raw]
    mfr = np.stack([DS.model_frame(f) for f in raw])
    n = len(raw)
    i0 = HIST - 1
    last = n if not a.max_frames else min(n, i0 + a.max_frames)
    print(f"[run] {a.tag}: {n} frames at 10 fps, processing {i0}..{last - 1}", flush=True)

    # ---------------- 2. models + pre-pass over keyframes (5 Hz): v7.5 heads + Depth Anything V2 Small, aligned
    model, W = DS.load_v75(a.ckpt, a.hydra, dev)
    da = DS.DepthAnything(dev)
    kfs = list(range(i0, last, 2))
    pre = {}
    for k, i in enumerate(kfs):
        with tm("v75_heads"):
            o = DS.run_v75(model, W, mfr[i - HIST + 1:i + 1], dev)
        with tm("dav2"):
            rel = da(work[i])
        with tm("depth_align"):
            d75 = DS.v75_depth_on_work(o["depth"])
            z, info = DS.align(rel, d75)
        o.update(z=z, info=info, d75=d75)
        pre[i] = o
    f_model = float(np.median([pre[i]["focal"] for i in kfs]) * 384.0)                 # fu / W of the model frame -> px of the 384-wide frame
    hor = float(np.median([pre[i]["horizon"] for i in kfs]))
    pitch = G.pitch_from_horizon(hor, f_model)
    Kw = G.model_to_work_K(f_model)
    print(f"[run] focal head -> f={Kw[0, 0]:.0f}px (512 wide), horizon {hor:.3f} -> pitch {math.degrees(pitch):.2f} deg; DAV2 aligned in "
          f"{np.mean([pre[i]['info']['used'] == 'dav2+v75scale' for i in kfs]):.0%} of keyframes", flush=True)

    fixer = None
    if not a.no_fixer:
        with tm("fixer_load"):
            from fixer import Fixer
            fixer = Fixer(dev, strength=a.strength, steps=a.steps, control=not a.no_control, prev_mix=a.prev_mix, cfg=a.cfg, up=a.up)
    mem = GaussianMemory(dev, voxel=a.voxel, blend=a.blend)
    Kc = G.chase_K()
    vo = G.VisualOdometry(Kw)
    pose, prev_pose = (0.0, 0.0, 0.0), None
    ribbon, speed, spd_hist = None, pre[kfs[0]]["speed"], []
    prev_out = prev_T = None
    i_show0 = i0 + int(round(a.show_from / DT))
    show_idx = [i for i in kfs if i >= i_show0]
    export_at = set(show_idx[int(round(j))] for j in np.linspace(0, len(show_idx) - 1, a.n_export)) if a.n_export and show_idx else set()
    panels = dict(real=[], splat=[], photo=[])
    az_log, poses_log, ribbons_log, exports, skipped, nfix, held = [], [], {}, [], 0, 0, 0
    bg = np.array([0.62, 0.70, 0.80], np.float32)
    kcount = 0

    def orbit(j):
        total = max(last - i_show0, 1)
        u = (j / total - 0.35) / 0.45
        if 0 < u < 1:
            s = math.sin(math.pi * u)
            return a.orbit_deg * s, a.orbit_el * s
        return 0.0, 0.0

    # ---------------- 3. stream
    for i in range(i0, last):
        with tm("odometry"):
            if i in pre:
                speed = pre[i]["speed"]
            if i > i0:
                dyaw = vo.step(work[i], DT)
                pose = G.advance_pose(pose, speed, dyaw, DT)
            else:
                vo.step(work[i], DT)
        T_cam = G.dashcam_T_world_cam(pose, pitch)
        is_kf = i in pre
        withheld = is_kf and (kcount % a.kf_withhold == a.kf_withhold - 1)
        if is_kf:
            ribbon = G.ribbon_world(pre[i]["path3"], pose) or ribbon
            if not withheld:
                with tm("memory_update"):
                    zmap = pre[i]["z"].copy()
                    zmap[int(a.bottom_mask * G.H):] = np.nan
                    P, col, foot, _ = G.unproject(zmap, Kw, T_cam, work[i], stride=a.stride, foot_mul=a.foot_mul)
                    st = mem.update(P, col, foot, kcount, pose[:2], cam=dict(K=Kw, T_c2w=T_cam, depth=np.nan_to_num(pre[i]["z"], nan=1e4)))
            kcount += 1
        # held-out view: the memory rendered at the ORIGINAL camera pose for a frame that was not integrated (odd frames and withheld keyframes)
        if i >= i0 + 12 and (not is_kf or withheld) and len(mem) > 1000:
            rr, dd, aa = render_gs(mem, "raw", Kw, T_cam, G.H, G.W, None)
            np.savez_compressed(out / "heldout" / f"{a.tag}_{i:04d}.npz", real=work[i], splat=to_u8(rr), depth=dd.half().cpu().numpy(), alpha=aa.half().cpu().numpy())
            held += 1
        if a.debug and ribbon is not None and (i - i0) % 5 == 0:
            cv2.imwrite(str(out / f"dbg_real_ribbon_{i:04d}.png"), cv2.cvtColor(G.draw_ribbon(work[i].copy(), ribbon, Kw, T_cam), cv2.COLOR_RGB2BGR))
        # chase / drone render
        j = i - i_show0
        az, el = orbit(max(j, 0)) if j >= 0 else (0.0, 0.0)
        T_ch = G.chase_T_world_cam(pose, az, el_extra_deg=el)
        with tm("render_raw"):
            rgb_raw, d_raw, a_raw = render_gs(mem, "raw", Kc, T_ch, G.H, G.W, None, near=a.chase_near)
        if abs(az) > 15 and j % 2 == 0:                                   # novel-view renders for eval_realism.py (KID vs real frames)
            (out / "orbit").mkdir(exist_ok=True)
            np.savez_compressed(out / "orbit" / f"{a.tag}_{i:04d}.npz", splat=to_u8(rgb_raw), depth=d_raw.half().cpu().numpy(), alpha=a_raw.half().cpu().numpy())
        with tm("render_fix"):
            rgb_fix, dep, alp = render_gs(mem, "fix", Kc, T_ch, G.H, G.W, None, near=a.chase_near)
        if fixer is not None:
            with tm("warp_prev"):
                if prev_out is not None:
                    pw, pv = warp_prev(prev_out, prev_T, T_ch, Kc, dep, alp)
                    diff = float((pw - rgb_fix).abs().mean(-1)[pv].mean()) if pv.sum() > 500 else 1.0
                    hole = float((alp < 0.5).float().mean())
                else:
                    pw = pv = None
                    diff, hole = 1.0, 1.0
            if prev_out is not None and diff < a.skip_thr and hole < 0.02:
                out_t = rgb_fix
                skipped += 1
            else:
                with tm("fixer"):
                    out_t = fixer(rgb_fix, dep, alp, pw, pv)
                nfix += 1
                with tm("write_back"):
                    vis, u, v = mem.project_visible(Kc, T_ch, dep, alp, G.H, G.W)
                    if vis.any():
                        grid = torch.stack([u[vis] / G.W * 2 - 1, v[vis] / G.H * 2 - 1], -1).view(1, 1, -1, 2)
                        smp = torch.nn.functional.grid_sample(out_t.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False)[0, :, 0].T
                        wb = a.write_back
                        mem.fix[vis] = (1 - wb) * mem.fix[vis] + wb * smp
            prev_out, prev_T = out_t.detach(), T_ch
        else:
            out_t = rgb_fix
        with tm("post"):
            ur, uo = to_u8(rgb_raw), to_u8(out_t)
            ur = G.draw_ribbon(ur, ribbon, Kc, T_ch)
            uo = G.draw_ribbon(uo, ribbon, Kc, T_ch)
        if j >= 0:
            panels["real"].append(work[i])
            panels["splat"].append(ur)
            panels["photo"].append(uo)
            az_log.append(az)
        poses_log.append([i, round(pose[0], 3), round(pose[1], 3), round(pose[2], 4), round(speed, 3)])
        if is_kf and ribbon is not None and not withheld:
            ribbons_log[i] = dict(centre=np.round(ribbon[0][:, :2], 2).tolist(), left=np.round(ribbon[1][:, :2], 2).tolist(), right=np.round(ribbon[2][:, :2], 2).tolist())
        if i in export_at:
            ex = len(exports)
            Pn, rad, c0, c1 = mem.export_arrays(a.export_max)
            f0, f1 = out / f"{a.tag}_kf{ex:02d}_raw.splat", out / f"{a.tag}_kf{ex:02d}_fix.splat"
            write_splat(f0, Pn, rad, c0)
            write_splat(f1, Pn, rad, c1)
            exports.append(dict(index=ex, frame=i, t_s=round((i - i0) * DT, 2), n=int(len(Pn)), pose=list(pose), raw=f0.name, fixed=f1.name,
                                chase_T_c2w=G.chase_T_world_cam(pose, 0.0).tolist(), ribbon=ribbons_log.get(i)))
        if (i - i0) % 10 == 0:
            print(f"[run] frame {i}/{last - 1} mem={len(mem)} pose=({pose[0]:.1f},{pose[1]:.1f},{math.degrees(pose[2]):.1f}deg) speed={speed:.1f} fixer_calls={nfix} skipped={skipped}", flush=True)

    # ---------------- 4. outputs
    st = lambda k: dict(mean=float(np.mean(tm.t[k])), p50=float(np.median(tm.t[k])), n=len(tm.t[k])) if k in tm.t else None
    ms = {k: st(k) for k in tm.t}
    nfr = last - i0
    per_frame = {k: float(np.sum(tm.t[k]) / nfr) for k in tm.t if k not in ("fixer_load",)}
    depth_ms = sum(per_frame.get(k, 0) for k in ("v75_heads", "dav2", "depth_align"))
    core_ms = sum(per_frame.get(k, 0) for k in ("odometry", "memory_update", "render_raw", "render_fix", "warp_prev", "fixer", "write_back"))
    fl = {}
    # static-chase flicker: consecutive pairs where both frames have no orbit
    for nm, fr in panels.items():
        pairs = [(k, k + 1) for k in range(len(fr) - 1) if az_log[k] == 0.0 and az_log[k + 1] == 0.0]
        if pairs:
            d = np.mean([np.abs(fr[p].astype(np.float32) - fr[q].astype(np.float32)).mean() / 255 for p, q in pairs])
            fl.setdefault(nm, {})["static_chase"] = float(d)
        fl.setdefault(nm, {})["all"] = flicker(fr)
    metrics = dict(tag=a.tag, video=str(a.video), frames_processed=nfr, strength=a.strength, steps=a.steps, control=not a.no_control, prev_mix=a.prev_mix,
                   gpu=torch.cuda.get_device_name(0), stage_ms=ms, per_frame_ms=per_frame, depth_ms_per_frame_amortised=depth_ms, pipeline_ms_per_frame=core_ms,
                   fps_without_depth=1000 / core_ms if core_ms else None, fps_with_depth=1000 / (core_ms + depth_ms) if core_ms else None,
                   fixer_calls=nfix, fixer_skipped=skipped, memory_gaussians=len(mem), flicker=fl, heldout_saved=held,
                   focal_px_512=float(Kw[0, 0]), pitch_deg=math.degrees(pitch), horizon=hor,
                   depth_align=dict(dav2_fraction=float(np.mean([pre[i]["info"]["used"] == "dav2+v75scale" for i in kfs])),
                                    corr_inv_mean=float(np.mean([pre[i]["info"]["corr_inv"] for i in kfs])),
                                    absrel_vs_v75_mean=float(np.mean([pre[i]["info"]["absrel_vs_v75"] for i in kfs]))),
                   vo_inliers_median=float(np.median(vo.stats)) if vo.stats else None, last_memory_stats=mem.last_stats)
    (out / f"{a.tag}_metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / f"{a.tag}_poses.json").write_text(json.dumps(dict(frames=poses_log, dt=DT, K_chase=Kc.tolist(), K_cam=Kw.tolist(), pitch=pitch, exports=exports,
                                                             ribbons={str(k): v for k, v in ribbons_log.items()}), separators=(",", ":")))
    if a.max_frames == 0 or panels["real"]:
        for nm, fr in panels.items():
            if fr:
                encode(fr, out / f"{a.tag}_{nm}.mp4")
    print("[run] done", json.dumps(dict(fps_without_depth=metrics["fps_without_depth"], fps_with_depth=metrics["fps_with_depth"], flicker=fl)), flush=True)


if __name__ == "__main__":
    main()
