"""DRIVING VIDEO from the panorama painter:  python -m painter.drive_video <evaluate flags of the run> --pano-gen true --ckpt latest.pt --out DIR [--prev-cond true] [--reader-ckpt R.pt] [--vid-name NAME] [--drive-scene SI]
(same thing: yaw_video --drive true).  Paints EVERY keyframe of one val scene in order.  With --prev-cond true the rollout is truly autoregressive: frame k gets the model's OWN previous painted latent (warped, noised at --prev-noise-infer); everything else
(live front frame, history bank, depth, layout) is the dataset's real input for that moment, as on the road.  nuScenes keyframes are 0.5 s apart: the true video rate is 2 fps (a slideshow). The optional 12 fps file is ffmpeg `minterpolate`
of the 2 fps video and is LABELLED interpolated in the file name and in the picture: its in-between frames are not painted by the model.
Writes DIR/<name>_drive_strip.mp4 (the 360 deg panorama over time), _drive_2x2.mp4 (forward / left / right / rear + real-front inset + timestamps), _drive_fwd_vs_real.mp4 (painted forward | real front), the same two as _interpolated12fps.mp4,
and DIR/<name>_drive_metrics.json: per frame LPIPS (alex) of the forward crop vs the real front frame, flicker (mean |difference| between consecutive painted frames after warping the later one back to the earlier pose, on cells that are inside the pano
and static [no movable object in the layout when --occ-cond is on]; pixel space 0..1), the same for the real stitched panoramas (reference floor), critic agreement when a reader checkpoint is given, drift (LPIPS first third vs last third of the rollout),
the share of cells whose range came from far / ground / canvas / occ (temporal.SRC_NAMES) and the same metrics for INDEPENDENT painting (no previous output) when the model uses --prev-cond."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import geom as G
from . import model as M
from . import occ_cond as OC
from . import panogen as PG
from . import panoimg as PI
from . import runtime as RT
from . import temporal as TM
from .config import parse


def _u8(x):
    return (x.detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def side_stats(img, thr=0.8, real=None):
    """colour-runaway diagnostics of the SIDE regions (|yaw| 45 .. 135 deg) of a painted pano img [1,3,H,W]: mean YCbCr chroma, the share of pixels whose HSV saturation exceeds `thr`, and (with `real` = the real stitched pano [1,3,H,W]) the HUE SHIFT in degrees:
    angle between the mean (Cb, Cr) vector of the painted sides and that of the real sides (None without a reference)"""
    import math
    from .paintcache import chroma
    W = img.shape[-1]
    yaw = 180.0 - 360.0 * (torch.arange(W, device=img.device) + 0.5) / W
    m = ((yaw.abs() >= 45) & (yaw.abs() <= 135))
    x = img.clamp(0, 1)[..., m]
    c, _, cb, cr = chroma(x)
    sat = (x.max(1)[0] - x.min(1)[0]) / x.max(1)[0].clamp(min=1e-3)
    hue = None
    if real is not None:
        from .paintcache import mean_hue
        _, _, rb, rr = chroma(real.clamp(0, 1)[..., m])
        d = mean_hue(cb, cr)[0] - mean_hue(rb, rr)[0]
        hue = abs(math.degrees((d + math.pi) % (2 * math.pi) - math.pi))
    return float(c.mean()), float((sat > thr).float().mean()), hue


def _lat_flicker(b_cur, z_prev, z_cur, rho_prev, mob_prev, mob_cur):
    """latent-space twin of _flicker: mean |z_prev - warp_back(z_cur)| over inside & static cells (normalised latent units, all 4 channels)"""
    w_, inside = TM.warp_cur_to_prev(b_cur, torch.cat([z_cur, mob_cur], 1), rho_prev)
    m = inside * (w_[:, 4:5] < 0.05).float() * (1 - mob_prev)
    n = float(m.sum())
    return None if n < 4 else float(((w_[:, :4] - z_prev).abs() * m).sum() / (4 * n))


def _flicker(cfg, b_cur, img_prev, img_cur, rho_prev, mob_prev, mob_cur, em_prev=None, em_cur=None):
    """mean |img_prev - warp_back(img_cur)| over inside & static (& valid) pixels. img [1,3,8h,8w]; rho / mob at latent resolution (nearest-upsampled x8)"""
    up = lambda x: F.interpolate(x.float(), scale_factor=8, mode="nearest")  # noqa: E731
    ext = [img_cur, up(mob_cur)] + ([up(em_cur)] if em_cur is not None else [])
    w_, inside = TM.warp_cur_to_prev(b_cur, torch.cat(ext, 1), up(rho_prev))
    m = inside * (w_[:, 3:4] < 0.05).float() * (1 - up(mob_prev))
    if em_prev is not None:
        m = m * up(em_prev) * (w_[:, 4:5] > 0.99).float()
    n = float(m.sum())
    return None if n < 16 else float(((w_[:, :3] - img_prev).abs() * m).sum() / (3 * n)), float(m.mean())


@torch.no_grad()
def paint_sequence(cfg, net, vae, ds, si, kfs, device, autoregressive, reader=None, lp=None, seed=5, pc=None):
    """-> list of per-frame dicts (img [1,3,H,W], z, metrics...). pc: paintcache.PaintCache (--paint-cache true) or None = every frame painted independently of what was painted before (apart from --prev-cond)"""
    out, prev = [], None
    net.pc = pc
    if pc is not None:
        pc.reset()
    Kcrop = G.scale_K(np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]]), *cfg.hw)
    for n, kf in enumerate(kfs):
        b = D.to_device(torch.utils.data.default_collate([ds.get(si, kf)]), device)
        if autoregressive and prev is not None:
            b["prev_lat"], b["prev_valid"], b["prev_ok"] = prev, torch.ones_like(b["emask"]), torch.ones(1, dtype=torch.bool, device=device)
        t0 = time.time()
        if pc is not None:
            pc.t = ds.kf_time(si, kf)
        img, z, cond, _ = PG.paint_pano(net, vae, cfg, b, device)
        sec = time.time() - t0
        prev = z
        fr = dict(kf=kf, img=img.clamp(0, 1), z=z, b=b, cond=cond, sec=sec, t=ds.kf_time(si, kf))
        if "rho_src" in cond:
            fr["src_share"] = {nm: float((cond["rho_src"] == c).float().mean()) for c, nm in enumerate(TM.SRC_NAMES)}
        if "prev" in cond:
            fr["prev_valid_frac"] = float(cond["prev"][:, 4].mean())
        fr["mob"] = OC.mobile_mask(cond["occ"]) if "occ" in cond else torch.zeros_like(z[:, :1])
        if pc is not None:
            fr["pc_stats"] = pc.stats[-1]
            fr["pc_filled"] = pc.pending["filled"]
        out.append(fr)
    net.pc = None
    return out


def front_view(cfg, fr, yaw=0.0):
    H, W = cfg.hw
    b = fr["b"]
    R = torch.from_numpy(G.yaw_rotation(yaw)).float().to(b["Tcur"].device)[None] @ b["Tcur"][:, :3, :3].float()
    v, _ = PI.sample_pano(fr["img"], b["Kf"].float(), R, H, W)
    return v


@torch.no_grad()
def metrics(cfg, frames, ds, si, device, reader, lp):
    res = dict(lpips_forward=[], flicker=[], flicker_cells=[], real_flicker=[], critic=[], lat_flicker=[], side_chroma=[], side_sat_share=[], side_hue_shift_deg=[])
    for i, fr in enumerate(frames):
        real = torch.from_numpy(ds.front_rgb(si, fr["kf"])).permute(2, 0, 1)[None].float().to(device) / 255.0
        res["lpips_forward"].append(float(lp(front_view(cfg, fr) * 2 - 1, real * 2 - 1).mean()))
        realp = fr["b"]["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0 if "tgt_rgb" in fr["b"] else None
        sc, ss, sh = side_stats(fr["img"], real=realp)
        res["side_chroma"].append(sc); res["side_sat_share"].append(ss); res["side_hue_shift_deg"].append(sh)
        if reader is not None and "occ" in fr["cond"]:
            lg, dist = reader(fr["img"])
            ce, l1, acc = RD_losses(lg, dist, fr["cond"]["occ"])
            r = dict(acc=acc, ce=ce, dist_l1=l1)
            if "tgt_rgb" in fr["b"]:
                lg, dist = reader(fr["b"]["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0)
                ce, l1, acc = RD_losses(lg, dist, fr["cond"]["occ"], fr["b"]["emask"][:, None].float())
                r["real_acc"] = acc
            res["critic"].append(r)
        if i > 0:
            p = frames[i - 1]
            f, frac = _flicker(cfg, fr["b"], p["img"], fr["img"], p["cond"]["rho"] if "rho" in p["cond"] else _rho(cfg, p), p["mob"], fr["mob"])
            res["flicker"].append(f); res["flicker_cells"].append(frac)
            res["lat_flicker"].append(_lat_flicker(fr["b"], p["z"], fr["z"], p["cond"]["rho"] if "rho" in p["cond"] else _rho(cfg, p), p["mob"], fr["mob"]))
            if "tgt_rgb" in fr["b"] and "tgt_rgb" in p["b"]:
                a, c = (x["b"]["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0 for x in (p, fr))
                rf, _ = _flicker(cfg, fr["b"], a, c, p["cond"]["rho"] if "rho" in p["cond"] else _rho(cfg, p), p["mob"], fr["mob"], p["b"]["emask"][:, None].float(), fr["b"]["emask"][:, None].float())
                res["real_flicker"].append(rf)
    return res


def _rho(cfg, fr):
    return TM.range_hypothesis(cfg, fr["b"]["Tcur"][:, 2, 3], fr["cond"]["canvas"], fr["cond"].get("occ"))[0]


def RD_losses(lg, dist, occ, extra=None):
    from . import reader as RD
    ce, l1, acc = RD.reader_losses(lg, dist, occ, extra)
    return float(ce), float(l1), float(acc)


def _mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def summarise(m):
    L = m["lpips_forward"]
    k = max(len(L) // 3, 1)
    s = dict(lpips_forward_mean=_mean(L), lpips_first_third=_mean(L[:k]), lpips_last_third=_mean(L[-k:]), drift_last_minus_first_third=(_mean(L[-k:]) - _mean(L[:k])) if len(L) >= 3 else None,
             flicker_mean=_mean(m["flicker"]), real_flicker_mean=_mean(m["real_flicker"]), flicker_static_cells_mean_frac=_mean(m["flicker_cells"]), latent_flicker_mean=_mean(m["lat_flicker"]), side_chroma_mean=_mean(m["side_chroma"]), side_chroma_first_third=_mean(m["side_chroma"][:max(len(m["side_chroma"]) // 3, 1)]), side_chroma_last_third=_mean(m["side_chroma"][-max(len(m["side_chroma"]) // 3, 1):]), side_sat_share_mean=_mean(m["side_sat_share"]), side_hue_shift_mean_deg=_mean(m["side_hue_shift_deg"]), side_hue_shift_first_third_deg=_mean(m["side_hue_shift_deg"][:max(len(m["side_hue_shift_deg"]) // 3, 1)]), side_hue_shift_last_third_deg=_mean(m["side_hue_shift_deg"][-max(len(m["side_hue_shift_deg"]) // 3, 1):]))
    if m["critic"]:
        s["critic_acc_mean"] = _mean([c["acc"] for c in m["critic"]]); s["critic_dist_l1_mean"] = _mean([c["dist_l1"] for c in m["critic"]]); s["critic_real_acc_mean"] = _mean([c.get("real_acc") for c in m["critic"]])
    return s


def _label(f, text, y):
    cv2.putText(f, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(f, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return f


def build_videos(cfg, frames, ds, si, interp=False):
    """-> dict name -> list of RGB uint8 frames (2 fps)"""
    H, W = cfg.hw
    strips, grids, sbs = [], [], []
    for fr in frames:
        tag = f"t = {fr['t']:.1f} s  keyframe {fr['kf']}" + ("   INTERPOLATED 12 fps (in-betweens not painted)" if interp else "   2 fps painted")
        real = ds.front_rgb(si, fr["kf"])
        strips.append(_label(_u8(fr["img"]).copy(), tag, 14))
        tiles = []
        for nm, y in (("forward", 0.0), ("left", 90.0), ("right", -90.0), ("rear", 180.0)):
            t = _u8(front_view(cfg, fr, y)).copy()
            tiles.append(_label(t, nm, 14))
        ins = cv2.resize(real, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        tiles[0][22:22 + H // 4, W - W // 4 - 6:W - 6] = ins
        cv2.rectangle(tiles[0], (W - W // 4 - 7, 21), (W - 5, 22 + H // 4), (255, 255, 255), 1)
        g = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
        grids.append(_label(g, tag, 2 * H - 6))
        pa = _u8(front_view(cfg, fr)).copy()
        sbs.append(_label(np.concatenate([_label(pa, "painted", 14), _label(real.copy(), "real front", 14)], 1), tag, H - 6))
    return dict(strip=strips, grid2x2=grids, fwd_vs_real=sbs)


def write_mp4(p, frames, fps):
    h, w = frames[0].shape[:2]
    w2, h2 = w - w % 2, h - h % 2
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
    for f in frames:
        vw.write(cv2.cvtColor(f[:h2, :w2], cv2.COLOR_RGB2BGR))
    vw.release()
    print("wrote", p, flush=True)


def interpolate(src, dst, fps):
    if not shutil.which("ffmpeg"):
        return "ffmpeg not found: no interpolated file"
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", f"minterpolate=fps={fps}:mi_mode=mci", str(dst)], capture_output=True, text=True)
    if r.returncode != 0:
        return f"ffmpeg failed: {r.stderr[-300:]}"
    print("wrote", dst, flush=True)
    return "ok"


def drive_main(cfg, net, vae, ds, out, name, device, step, si=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    lp = RT.build_lpips("alex", device, cfg.smoke)
    reader = None
    if cfg.reader_ckpt:
        from . import reader as RD
        reader, _ = RD.load_reader(cfg.reader_ckpt, device)
    if si is None:
        si = cfg.drive_scene
    scenes = sorted({t[0] for t in ds.index}) if hasattr(ds, "index") else [0]
    if si < 0:
        si = scenes[len(scenes) // 2]
    kfs = ds.scene_kfs(si)
    print(f"[drive] scene {si}: {len(kfs)} keyframes, autoregressive = {cfg.prev_cond}", flush=True)
    pc = None
    if cfg.paint_cache:
        from .paintcache import PaintCache
        pc = PaintCache(cfg, codec=vae)
        print(f"[drive] PAINT CACHE on: keep {cfg.pc_keep}, noise {cfg.pc_noise}, conf {cfg.pc_conf}, frames {cfg.pc_frames}, feather {cfg.pc_feather}, compare {cfg.pc_compare}", flush=True)
    frames = paint_sequence(cfg, net, vae, ds, si, kfs, device, autoregressive=cfg.prev_cond, reader=reader, lp=lp, pc=pc)
    m = metrics(cfg, frames, ds, si, device, reader, lp)
    log = dict(name=name, step=step, scene=si, keyframes=kfs, keyframe_period_s=0.5, autoregressive=bool(cfg.prev_cond), prev_noise_infer=cfg.prev_noise_infer, per_frame=m, summary=summarise(m),
               range_source_share_mean={nm: _mean([f["src_share"][nm] for f in frames if "src_share" in f]) for nm in TM.SRC_NAMES} if "src_share" in frames[0] else None,
               prev_valid_frac_mean=_mean([f.get("prev_valid_frac") for f in frames]), paint_seconds_mean=_mean([f["sec"] for f in frames]))
    if cfg.prev_cond:
        base = paint_sequence(cfg, net, vae, ds, si, kfs, device, autoregressive=False, reader=reader, lp=lp)
        mb = metrics(cfg, base, ds, si, device, reader, lp)
        log["independent_paint_no_previous_output"] = dict(per_frame=mb, summary=summarise(mb))
    if pc is not None:
        log["paint_cache"] = dict(keep=cfg.pc_keep, noise=cfg.pc_noise, prio=cfg.pc_prio, conf=cfg.pc_conf, frames=cfg.pc_frames, feather=cfg.pc_feather, per_frame=[f["pc_stats"] for f in frames],
                                  share_mean={k: _mean([f["pc_stats"][k] for f in frames]) for k in ("live", "cache", "old_memory", "new")}, cache_age_mean_s=_mean([f["pc_stats"]["cache_age_mean"] for f in frames]), cache_dist_mean_m=_mean([f["pc_stats"]["cache_dist_mean_m"] for f in frames]), gen_hist_per_frame=[f["pc_stats"].get("gen_hist") for f in frames], anchor_gain_per_frame=[f["pc_stats"].get("anchor_gain") for f in frames],
                                  warp_space=cfg.warp_space, max_dist=cfg.pc_max_dist, far_mode=cfg.pc_far_mode)
        if cfg.pc_compare:
            ind = paint_sequence(cfg, net, vae, ds, si, kfs, device, autoregressive=cfg.prev_cond, reader=reader, lp=lp, pc=None)
            mi = metrics(cfg, ind, ds, si, device, reader, lp)
            sc, si_ = summarise(m), summarise(mi)
            log["paint_cache"]["independent"] = dict(per_frame=mi, summary=si_)
            log["paint_cache"]["headline"] = dict(static_change_pixel_cached=sc["flicker_mean"], static_change_pixel_independent=si_["flicker_mean"], static_change_latent_cached=sc["latent_flicker_mean"],
                                                  static_change_latent_independent=si_["latent_flicker_mean"], side_chroma_first_last_cached=[sc["side_chroma_first_third"], sc["side_chroma_last_third"]], side_chroma_first_last_independent=[si_["side_chroma_first_third"], si_["side_chroma_last_third"]], side_hue_shift_first_last_cached_deg=[sc["side_hue_shift_first_third_deg"], sc["side_hue_shift_last_third_deg"]], side_hue_shift_first_last_independent_deg=[si_["side_hue_shift_first_third_deg"], si_["side_hue_shift_last_third_deg"]], side_sat_share_cached=sc["side_sat_share_mean"], side_sat_share_independent=si_["side_sat_share_mean"], lpips_forward_cached=sc["lpips_forward_mean"], lpips_forward_independent=si_["lpips_forward_mean"],
                                                  note="static change = mean |difference| between consecutive painted frames after warping the later one back, on inside & static cells (pixel 0..1 / normalised latent); lower = more stable. Independent = same checkpoint, same flags, --paint-cache off.")
            for key, fn in (("cmp_forward", lambda fr: front_view(cfg, fr)), ("cmp_strip", lambda fr: fr["img"])):
                fl = []
                for a, c in zip(ind, frames):
                    ia, ic = _label(_u8(fn(a)).copy(), "independent", 14), _label(_u8(fn(c)).copy(), "cached", 14)
                    fl.append(_label(np.concatenate([ia, ic], 1 if key == "cmp_forward" else 0), f"t = {c['t']:.1f} s  keyframe {c['kf']}", ia.shape[0] - 6))
                write_mp4(out / f"{name}_drive_{key}.mp4", fl, 2)
            for i_, f_ in enumerate(frames):
                print(f"[drive] frame {i_}: side chroma cached {m['side_chroma'][i_]:.4f} vs independent {mi['side_chroma'][i_]:.4f}, saturated share {m['side_sat_share'][i_]:.4f} vs {mi['side_sat_share'][i_]:.4f}, gen hist {f_['pc_stats'].get('gen_hist')}, anchor gain {f_['pc_stats'].get('anchor_gain')}, side hue shift {m['side_hue_shift_deg'][i_]} vs {mi['side_hue_shift_deg'][i_]} deg", flush=True)
            print("[drive] PAINT CACHE headline:", json.dumps(log["paint_cache"]["headline"]), flush=True)
    vids = build_videos(cfg, frames, ds, si)
    notes = {}
    for key, fl in vids.items():
        p = out / f"{name}_drive_{key}.mp4"
        write_mp4(p, fl, 2)
        if cfg.drive_interp_fps > 0 and len(fl) > 1:
            lab = build_videos(cfg, frames, ds, si, interp=True)[key]
            tmp = out / f"{name}_drive_{key}_tmp2fps.mp4"
            write_mp4(tmp, lab, 2)
            notes[key] = interpolate(tmp, out / f"{name}_drive_{key}_interpolated{cfg.drive_interp_fps}fps.mp4", cfg.drive_interp_fps)
            tmp.unlink(missing_ok=True)
    log["interpolation"] = notes
    (out / f"{name}_drive_metrics.json").write_text(json.dumps(log, indent=1))
    print("wrote", out / f"{name}_drive_metrics.json", json.dumps(log["summary"]), flush=True)
    return log


def run_cfg(cfg, extra, name="drive"):
    device = RT.pick_device()
    net = M.build_net(cfg, device).to(device).eval()
    ck = RT.load_ckpt(extra["ckpt"]); RT.load_into(net, ck["ema"] or ck["model"], ck.get("cfg"), cfg, extra["ckpt"])
    vae = RT.build_vae(cfg, device)
    ds = D.build(cfg, "val")
    drive_main(cfg, net, vae, ds, cfg.out, name, device, ck["step"])
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    name = "drive"
    if "--vid-name" in argv:
        i = argv.index("--vid-name"); name = argv[i + 1]; del argv[i:i + 2]
    cfg, extra = parse(argv)
    if not cfg.pano_gen:
        raise SystemExit("FATAL: drive video needs --pano-gen true")
    return run_cfg(cfg, extra, name)


if __name__ == "__main__":
    sys.exit(main())
