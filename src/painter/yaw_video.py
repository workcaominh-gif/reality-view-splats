"""THROWAWAY: 360 sweep video from a painter checkpoint.
python -m painter.yaw_video [--chase true: chase camera orbit + driving clip + still grid, see chase.py] <same flags as evaluate: --arm fov --mem fov --k-mem 4 --r3h ... --nusc-root ... --nusc-split ... --cache ...> --ckpt X.pt --out DIR --vid-name fov_early [--pano true] [--compass true]
3 val samples from different scenes, front intrinsics, yaw 0..355 in 5 deg steps, real front frame as small inset, 12 fps mp4, 1024x576.
--pano false (default): the old mode, one generator call per yaw (same noise seed for every yaw).
--pano true: build the 8-anchor ring once per sample (pano.py) and render every frame from it (rotation-only reprojection + TAESD decode, no generator call). Needs a model trained with --nbr-p > 0.
Writes DIR/<name>_sweep<j>.mp4 and DIR/<name>_log.json (ring build seconds, per-frame render + decode milliseconds, per-anchor canvas fractions)."""
import json
import sys
import time
from pathlib import Path
import numpy as np, torch, cv2
from . import chase as CH, data as D, geom as G, model as M, pano as P, runtime as RT
from .config import parse
from .evaluate import generate, to_u8


def compass(f, yaw, cx, cy, r=34):
    """top-down mini compass: circle, the car (arrow pointing up = front), a wedge for the viewing direction (yaw CCW from above = turn left)"""
    cv2.circle(f, (cx, cy), r, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(f, (cx, cy), r, (255, 255, 255), 1, cv2.LINE_AA)
    a = np.radians(yaw)
    for s in (-32, 32):
        b = a + np.radians(s)
        cv2.line(f, (cx, cy), (int(cx - r * 0.95 * np.sin(b)), int(cy - r * 0.95 * np.cos(b))), (255, 200, 0), 1, cv2.LINE_AA)
    cv2.line(f, (cx, cy), (int(cx - r * 0.95 * np.sin(a)), int(cy - r * 0.95 * np.cos(a))), (255, 200, 0), 2, cv2.LINE_AA)
    cv2.rectangle(f, (cx - 4, cy - 8), (cx + 4, cy + 8), (255, 255, 255), -1)
    cv2.putText(f, "F", (cx - 4, cy - r - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)


def write_mp4(p, frames, fps, size=(1024, 576)):
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for f in frames: vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release(); print("wrote", p, flush=True)


def chase_main(cfg, net, vae, ds, picks, out, name, device, step, yaws):
    """--chase true: (i) orbit the chase camera 360 deg around the car (keyframe fixed), (ii) yaw 0 chase camera over consecutive keyframes (the car drives). Overlays after decoding; ribbon = GT dataset ego poses."""
    log = dict(name=name, chase=True, step=step, samples=[])
    pairs_by_scene = {}
    for (si, kf, _c) in ds.index:
        pairs_by_scene.setdefault(si, set()).add(kf)
    for j, (si, kf) in enumerate(picks):
        b0 = D.to_device(torch.utils.data.default_collate([ds.item(si, kf, 0)]), device)
        path = ds.future_path(si, kf, cfg.chase_horizon)
        real = ds.front_rgb(si, kf)
        if j == 0:
            CH.still_grid(net, vae, cfg, b0, path, device, out / f"{name}_chase_grid.png"); print("wrote", out / f"{name}_chase_grid.png", flush=True)
        frames, ms = [], []
        for y in yaws:
            t0 = time.time()
            fr, T, K = CH.render_frame(net, vae, cfg, b0, y, device)
            ms.append(1000 * (time.time() - t0))
            f = CH.compose(fr, T, K, path, cfg, f"orbit yaw {y:3d}  step {step}  scene {si} kf {kf}")
            ins = cv2.resize(real, (160, 90), interpolation=cv2.INTER_AREA)
            f[6:96, 1024 - 166:1024 - 6] = ins; cv2.rectangle(f, (1024 - 167, 5), (1024 - 5, 96), (255, 255, 255), 1)
            cv2.putText(f, "real front", (1024 - 160, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            if cfg.compass: compass(f, y, 1024 - 46, 576 - 46)
            frames.append(f)
        write_mp4(out / f"{name}_chase_orbit{j}.mp4", frames, 12)
        # driving clip: consecutive keyframes of the same scene, orbit yaw 0
        ks = sorted(pairs_by_scene[si]); ks = [k for k in ks if k >= kf][:cfg.chase_drive_n] if len(ks) else [kf]
        dframes = []
        for k in ks:
            bk = D.to_device(torch.utils.data.default_collate([ds.item(si, k, 0)]), device)
            pk = ds.future_path(si, k, cfg.chase_horizon)
            fr, T, K = CH.render_frame(net, vae, cfg, bk, 0, device)
            f = CH.compose(fr, T, K, pk, cfg, f"drive  keyframe {k} (t+{0.5 * (k - ks[0]):.1f} s, 2 Hz, no interpolation)  step {step}  scene {si}")
            rk = cv2.resize(ds.front_rgb(si, k), (160, 90), interpolation=cv2.INTER_AREA)
            f[6:96, 1024 - 166:1024 - 6] = rk; cv2.rectangle(f, (1024 - 167, 5), (1024 - 5, 96), (255, 255, 255), 1)
            dframes.append(f)
        write_mp4(out / f"{name}_chase_drive{j}.mp4", dframes, cfg.chase_drive_fps)
        log["samples"].append(dict(scene=si, kf=kf, orbit_frames=len(frames), orbit_ms_mean=round(float(np.mean(ms)), 1), drive_keyframes=ks, ribbon_quads=len(CH.ribbon_quads(path, cfg)), device=device))
    (out / f"{name}_chase_log.json").write_text(json.dumps(log, indent=1)); print("wrote", out / f"{name}_chase_log.json", flush=True)


def pano_gen_main(cfg, net, vae, ds, picks, out, name, device, step, yaws):
    """--pano-gen true: paint the whole panorama ONCE per sample (one generator pass + one TAESD decode), then every sweep frame is a pinhole re-projection of the decoded panorama (front K, yaw about the pano centre). Also saves the whole strip as PNG."""
    from . import panogen as PG, panoimg as PI
    log = dict(name=name, pano_gen=True, step=step, pano_lat_hw=list(cfg.pano_lat_hw), samples=[])
    for j, (si, kf) in enumerate(picks):
        b0 = D.to_device(torch.utils.data.default_collate([ds[[t[:2] for t in ds.index].index((si, kf))]]), device)
        real = ds.front_rgb(si, kf)
        img, _z, _cond, secs = PG.paint_pano(net, vae, cfg, b0, device)
        strip = to_u8(img)[0]
        cv2.imwrite(str(out / f"{name}_pano{j}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)); print("wrote", out / f"{name}_pano{j}.png", flush=True)
        H, W = cfg.hw
        Kf = b0["Kf"].float()
        Rf = b0["Tcur"][:, :3, :3].float()
        frames, ms = [], []
        for y in yaws:
            t0 = time.time()
            R = torch.from_numpy(G.yaw_rotation(y)).float().to(device)[None] @ Rf
            v, _ = PI.sample_pano(img, Kf, R, H, W)
            if device == "cuda":
                torch.cuda.synchronize()
            ms.append(1000 * (time.time() - t0))
            f = cv2.resize(to_u8(v)[0], (1024, 576), interpolation=cv2.INTER_CUBIC)
            ins = cv2.resize(real, (160, 90), interpolation=cv2.INTER_AREA)
            f[6:96, 1024 - 166:1024 - 6] = ins; cv2.rectangle(f, (1024 - 167, 5), (1024 - 5, 96), (255, 255, 255), 1)
            cv2.putText(f, f"yaw {y:3d}  single pano  step {step}", (8, 566), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            if cfg.compass:
                compass(f, y, 1024 - 46, 576 - 46)
            frames.append(f)
        print(f"sample {j}: pano painted in {secs:.2f}s (generator + decode); per frame re-projection {np.mean(ms):.1f} ms mean", flush=True)
        log["samples"].append(dict(scene=si, kf=kf, paint_seconds=round(secs, 3), frame_ms_mean=round(float(np.mean(ms)), 2), frames=len(ms), device=device))
        write_mp4(out / f"{name}_sweep{j}.mp4", frames, 12)
    (out / f"{name}_log.json").write_text(json.dumps(log, indent=1)); print("wrote", out / f"{name}_log.json", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    name = "sweep"
    if "--vid-name" in argv:
        i = argv.index("--vid-name"); name = argv[i + 1]; del argv[i:i + 2]
    cfg, extra = parse(argv)
    if cfg.drive:
        from . import drive_video as DV
        return DV.run_cfg(cfg, extra, name)
    device = RT.pick_device()
    net = M.build_net(cfg, device).to(device).eval()
    ck = RT.load_ckpt(extra["ckpt"]); RT.load_into(net, ck["ema"] or ck["model"], ck.get("cfg"), cfg, extra["ckpt"])
    print("loaded step", ck["step"], flush=True)
    vae = RT.build_vae(cfg, device)
    object.__setattr__(net, "codec", vae)
    ds = D.build(cfg, "val")
    out = Path(cfg.out); out.mkdir(parents=True, exist_ok=True)
    pairs_by_scene = {}
    for t_ in ds.index:
        pairs_by_scene.setdefault(t_[0], []).append(t_[1])
    scenes = sorted(pairs_by_scene)
    picks = []
    for si in scenes[::max(len(scenes) // 3, 1)][:3]:
        ks = sorted(set(pairs_by_scene[si])); picks.append((si, ks[len(ks) // 2]))
    yaws = list(range(0, 360, 5))
    if cfg.pano_gen:
        pano_gen_main(cfg, net, vae, ds, picks, out, name, device, ck["step"], yaws)
        return 0
    if cfg.chase:
        if cfg.pano:
            raise SystemExit("FATAL: --chase true needs --pano false (the same-centre ring does not apply to an orbiting camera)")
        chase_main(cfg, net, vae, ds, picks, out, name, device, ck["step"], yaws)
        return 0
    log = dict(name=name, pano=cfg.pano, step=ck["step"], samples=[])
    for j, (si, kf) in enumerate(picks):
        b0 = D.to_device(torch.utils.data.default_collate([ds.item(si, kf, 0)]), device)
        real = ds.front_rgb(si, kf)
        entry = dict(scene=si, kf=kf)
        ring = None
        if cfg.pano:
            with torch.no_grad():
                ring = P.build_ring(net, vae, cfg, b0, device)
            entry.update(ring_build_seconds=round(ring["seconds"], 3), ring_info=ring["info"])
            print(f"sample {j}: ring of {len(ring['yaws'])} anchors built in {ring['seconds']:.2f}s; canvas fractions (observed / neighbour): " + ", ".join(f"{i['yaw']}: {i['frac_observed']:.2f}/{i['frac_neighbour']:.2f}" for i in ring["info"]), flush=True)
        frames, ms = [], []
        for y in yaws:
            t0 = time.time()
            if cfg.pano:
                with torch.no_grad():
                    z, _ = P.render_ring(ring, y, 0.0, cfg.pano_fade_deg, cfg.pano_feather)
                    img = vae.decode(z)
            else:
                b = dict(b0)
                R = torch.from_numpy(G.yaw_rotation(y)).float().to(device)
                T = b0["Ttgt"].clone(); T[:, :3, :3] = R @ T[:, :3, :3]; b["Ttgt"] = T
                gen = torch.Generator(device=device).manual_seed(5)        # same noise for every yaw
                with torch.no_grad():
                    img, _ = generate(net, vae, cfg, b, gen, device)
            if device == "cuda":
                torch.cuda.synchronize()
            ms.append(1000 * (time.time() - t0))
            f = to_u8(img)[0]
            f = cv2.resize(f, (1024, 576), interpolation=cv2.INTER_CUBIC)
            ins = cv2.resize(real, (160, 90), interpolation=cv2.INTER_AREA)         # small inset, top-right corner
            f[6:96, 1024 - 166:1024 - 6] = ins; cv2.rectangle(f, (1024 - 167, 5), (1024 - 5, 96), (255, 255, 255), 1)
            cv2.putText(f, "real front", (1024 - 160, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(f, f"yaw {y:3d}  {'pano' if cfg.pano else 'per-yaw'}  step {ck['step']}", (8, 566), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            if cfg.compass:
                compass(f, y, 1024 - 46, 576 - 46)
            frames.append(f)
        entry.update(frame_ms_mean=round(float(np.mean(ms)), 2), frame_ms_median=round(float(np.median(ms)), 2), frames=len(ms), device=device)
        print(f"sample {j}: {'ring render + decode' if cfg.pano else 'generate + decode'} per frame: mean {np.mean(ms):.1f} ms, median {np.median(ms):.1f} ms ({len(ms)} frames)", flush=True)
        log["samples"].append(entry)
        p = out / f"{name}_sweep{j}.mp4"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 12, (1024, 576))
        for f in frames: vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release(); print("wrote", p, flush=True)
    (out / f"{name}_log.json").write_text(json.dumps(log, indent=1))
    print("wrote", out / f"{name}_log.json", flush=True)

if __name__ == "__main__":
    main()
