"""Instrumented replay (no training) of the 3-7 s chase-view coverage collapse (reviewer fix 1).

  python v8_collapse_diag.py phone --video q1_5min.mp4 --ckpt EMA --scene ep07.pt --mem run1.pt --out DIR [--log_from 1150] [--end 1360]
      replays vn_q1_tanbinh_5min_v2 exactly (--objects det, same focal / pitch as its notes) from frame 0; output frame n of the full video.
      The clip measured is output frames 1200-1399.
  python v8_collapse_diag.py waymo --data DIR --drive 9243656068381062947 --ckpt EMA --scene ep07.pt --out DIR
      the v8_scene.demo path (ground-truth poses and boxes) with the same instrumentation.

Two banks run side by side on identical inputs: the real one (cap MAXB = 100k) and a shadow without the cap (300k). Per logged frame (diag.jsonl):
pose step / speed, sky share, usable frozen-v7 Gaussians, share handed to objects, bank rows before / after, rows removed by confidence or distance,
rows removed by the cap (and how many of those were observed in this very step), confidence quantiles, rows ahead of the ego, and the share of the
lower two thirds of the chase view with alpha < 0.5 for: real bank, uncapped shadow, static rows only, this frame's Gaussians only (no memory).
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np
import torch

import gt_data7 as D7
import v8_scene as VS

CAP, BIG = 100_000, 300_000


def q(x, ps=(0.1, 0.5, 0.9)):
    return [round(float(v), 3) for v in torch.quantile(x.float()[:: max(1, x.numel() // 200000)], torch.tensor(ps, device=x.device))] if x.numel() else []


def ahead(pos_w, static, P):
    """mask: static rows 2..30 m ahead of the ego, within 10 m left / right"""
    Ti = torch.linalg.inv(P)
    v = pos_w @ Ti[:3, :3].T + Ti[:3, 3]
    return static & (v[:, 0] > 2) & (v[:, 0] < 30) & (v[:, 1].abs() < 10)


def near_zone(pos_w, P):
    """rows the lower part of the chase view looks at: -3..20 m ahead of the ego, within 8 m left / right"""
    Ti = torch.linalg.inv(P)
    v = pos_w @ Ti[:3, :3].T + Ti[:3, 3]
    return (v[:, 0] > -3) & (v[:, 0] < 20) & (v[:, 1].abs() < 8)


class Banks:
    """the real capped bank and a control (same cap, near rows evicted last) instead of an uncapped shadow, fused from the same new Gaussians"""

    def __init__(self, net):
        self.net, self.b, self.sh, self.info = net, None, None, {}

    @torch.no_grad()
    def fuse(self, nw, P):
        ego = P[:3, 3]
        old = self.b
        VS.MAXB = 10 ** 9
        u = self.net.fuse(old, nw, ego)                                              # confidence / distance filtering, no cap
        obs = torch.isin(u["key"], nw["key"])
        info = dict(rows_before=0 if old is None else int(old["key"].numel()), rows_uncapped=int(u["key"].numel()), new_keys=int(torch.unique(nw["key"]).numel()))
        if old is not None:
            gone = ~torch.isin(old["key"], u["key"])
            far = (old["oid"] < 0) & ((old["pos"][:, :2] - ego[None, :2]).norm(dim=-1) > VS.CULL)
            info.update(removed_far=int((gone & far).sum()), removed_lowconf=int((gone & ~far).sum()))
        if u["key"].numel() > CAP:
            top = u["conf"].topk(CAP).indices
            keep = torch.zeros(u["key"].numel(), dtype=torch.bool, device=obs.device)
            keep[top] = True
            ah = ahead(u["pos"], u["oid"] < 0, P)
            info.update(cap_removed=int((~keep).sum()), cap_removed_observed_now=int((~keep & obs).sum()), observed_now=int(obs.sum()),
                        cap_removed_ahead=int((~keep & ah).sum()), ahead_before_cap=int(ah.sum()),
                        cap_threshold=round(float(u["conf"][top].min()), 3), conf_observed=q(u["conf"][obs]), conf_old=q(u["conf"][~obs]))
            self.b = {k: v[top] for k, v in u.items()}
        else:
            info.update(cap_removed=0, observed_now=int(obs.sum()), conf_observed=q(u["conf"][obs]), conf_old=q(u["conf"][~obs]))
            self.b = u
        near = near_zone(u["pos"], P) & (u["oid"] < 0)
        if u["key"].numel() > CAP:
            info.update(near_before_cap=int(near.sum()), near_removed=int((near & ~keep).sum()), near_conf=q(u["conf"][near]))
        else:
            info.update(near_before_cap=int(near.sum()), near_removed=0, near_conf=q(u["conf"][near]))
        # control (diagnostic only, not a fix): the same 100k cap, but rows next to the ego are evicted last
        VS.MAXB = 10 ** 9
        s_ = self.net.fuse(self.sh, nw, ego)
        VS.MAXB = CAP
        if s_["key"].numel() > CAP:
            top2 = (s_["conf"] + 2.0 * near_zone(s_["pos"], P).float() * (s_["oid"] < 0)).topk(CAP).indices
            s_ = {k: v[top2] for k, v in s_.items()}
        self.sh = s_
        st = self.b["oid"] < 0
        info.update(rows=int(self.b["key"].numel()), rows_control=int(self.sh["key"].numel()), conf_all=q(self.b["conf"]),
                    rows_drawable=int(((self.b["conf"] > 0.2) & (torch.sigmoid(self.b["op"]) > 0.1)).sum()), rows_ahead=int(ahead(self.b["pos"], st, P).sum()),
                    rows_ahead_control=int(ahead(self.sh["pos"], self.sh["oid"] < 0, P).sum()))
        self.info = info


def frame_stats(gs, sky, nw):
    z, op = gs["means"][:, 2], gs["opac"]
    good = (z > 1.0) & (z < VS.ZMAX) & (op > 0.05) & (sky.reshape(-1) < 0.5)
    half = good.numel() // 2
    return dict(sky_share=round(float(sky.mean()), 3), sky_share_lower_half=round(float(sky[sky.shape[0] // 2:].mean()), 3), v7_usable=int(good.sum()),
                v7_usable_lower_half=round(float(good[half:].float().mean()), 3), v7_depth_lower_med=round(float(z[half:].median()), 2), v7_opac_med=round(float(op.median()), 3),
                new_rows=int(nw["key"].numel()), new_rows_object_share=round(float((nw["oid"] >= 0).float().mean()) if nw["key"].numel() else 0.0, 3))


def uncovered(al):
    return round(float((al[al.shape[0] // 3:] < 0.5).mean()), 3)


def sheet(path, imgs, text):
    row = [cv2.resize(im, (480, 270)) for im in imgs]
    out = np.concatenate(row, 1)
    cv2.putText(out, text, (8, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 85])


def phone(a):
    import fsd_view
    import reality_view as RV
    import v8_scene_video as V
    import world as W
    import gt_eval as E
    import collections
    dev = "cuda"
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", a.video], capture_output=True, text=True).stdout.split()
    sw, sh = [int(x) for x in pr[0].split("x")]
    model, _ = E.load_ema(a.ckpt, "work", dev)
    model.eval().requires_grad_(False)
    K, ext = RV.assumed_camera(1149.0928, "crop", sw, sh, float(np.radians(0.18416)), 1.3, 1.5)       # the values in vn_q1_tanbinh_5min_v2_notes.json
    net = VS.SceneNet().to(dev).eval()
    net.load_state_dict(torch.load(a.scene, map_location="cpu", weights_only=False)["net"])
    ms = fsd_view.MemStream(a.mem, model, dev)
    sg = RV.VideoSeg(K, ext)
    rv = RV.Reality(sg, dev, 1280, 720, scale_mul=1.3, scale_cap=0.3)
    fsd = fsd_view.Reality15(rv)
    Tvc = np.asarray(ext, np.float64) @ np.linalg.inv(RV.CV_FROM_WAYMO)
    K4 = torch.tensor(np.asarray(K, np.float32), device=dev)[None]
    banks, P, idmap, n = Banks(net), np.eye(4), {}, 0
    buf = collections.deque(maxlen=W.FRAMES)
    log = open(os.path.join(a.out, "diag.jsonl"), "w")
    snap = None                                                                      # the real bank frozen at --snap (pose test vs eviction test)
    for fr in RV.video_frames(a.video, "crop", 0.0, None):
        buf.append(fr)
        if len(buf) < W.FRAMES:
            continue
        gs, r, sky = V.forward_full(model, np.stack(list(buf)), K4, dev)
        m = r["motion"]
        if n > 0:
            P = P @ RV.T_from(m[:3] * 0.1, m[3:] * 0.1)
        with torch.no_grad():
            objs = rv.world_objects(r)
            for k, o in enumerate(objs):
                o["uid"] = k
            pk = V.make_pk(P, Tvc, V.tab_arrays(objs, P, idmap), dev)
            tab = dict(ids=pk["ids"][0], T=pk["Tt"][0], q=pk["qt"][0], h=pk["ht"][0])
            nw = VS.make_new(net, gs, ms.feats["d"].float(), pk, sky)
            ob = nw["oid"] >= 0
            if n % 2 == 0:
                banks.fuse({k: v[~ob] for k, v in nw.items()}, pk["Pf"])
            if n >= a.log_from and n % a.every == 0:
                Go = VS.bank_world(VS.raw_bank({k: v[ob] for k, v in nw.items()}), tab)

                def draw(parts):
                    G = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
                    return rv.splat_view(V.bank_to_cam(G, P @ Tvc, dev), fsd.c.V, fsd.c.K, fsd.c.W, fsd.c.H)
                static = VS.bank_world(banks.b, None, True)
                full = draw([static, Go])
                shadow = draw([VS.bank_world(banks.sh, None, True), Go])
                single = draw([VS.bank_world(VS.raw_bank(nw), tab)])
                cls = {}
                for o in objs:
                    cls[str(o.get("cls"))] = cls.get(str(o.get("cls")), 0) + 1
                rec = dict(n=n, t=round(n / 10, 1), speed_kmh=round(r["speed"] * 3.6, 1), motion_fwd=round(float(m[0]), 2), yaw_rate=round(float(m[5]), 3),
                           pose_xy=[round(float(P[0, 3]), 2), round(float(P[1, 3]), 2)], pose_z=round(float(P[2, 3]), 2),
                           pose_tilt_deg=round(float(np.degrees(np.arccos(np.clip(P[2, 2], -1, 1)))), 2), detections=len(objs), det_classes=cls,
                           uncovered_real=uncovered(full[1]), uncovered_nearkeep=uncovered(shadow[1]), uncovered_static_only=uncovered(draw([static])[1]),
                           uncovered_single_frame=uncovered(single[1]), object_rows_drawn=int(Go["means"].shape[0]), **frame_stats(gs, sky, nw), **banks.info)
                if n == a.snap:
                    snap = {k: v.clone() for k, v in banks.b.items()}
                if snap is not None:
                    alive = torch.isin(snap["key"], banks.b["key"])
                    rec.update(uncovered_snapshot_all=uncovered(draw([VS.bank_world(snap, None, True)])[1]),
                               uncovered_snapshot_survivors=uncovered(draw([VS.bank_world({k: v[alive] for k, v in snap.items()}, None, True)])[1]),
                               snapshot_alive_share=round(float(alive.float().mean()), 3))
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if n % 10 == 0:
                    bg = (fsd.bg if fsd.bg.shape[:2] == (720, 1280) else cv2.resize(fsd.bg, (1280, 720))).astype(np.float32)
                    comp = lambda x: cv2.cvtColor((bg * (1 - x[1][..., None]) + x[0] * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)  # noqa: E731
                    sheet(os.path.join(a.out, f"s_{n:05d}.jpg"), [cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), comp(full), comp(shadow), comp(single)],
                          f"n {n}  input | capped bank (real) | same cap, near rows kept | single frame")
        n += 1
        if n % 200 == 0:
            print("frame", n, flush=True)
        if n > a.end:
            break
    print("DIAG DONE phone", flush=True)


def waymo(a):
    dev = "cuda"
    model, feats, _ = VS.load_frozen(a.ckpt, dev)
    net = VS.SceneNet().to(dev).eval()
    net.load_state_dict(torch.load(a.scene, map_location="cpu", weights_only=False)["net"])
    ds = D7.GT7Dataset([a.data], train=False, thr=1.5, latent=False, render=False)
    sg = [s for s in ds.segs if a.drive in s.ann_path.name][0]
    ts = list(range(15, sg.n))
    p0 = np.linalg.inv(sg.pose[ts[0]])
    K4 = torch.tensor(np.asarray(sg.cam_K[0], np.float32), device=dev)[None]
    W_, H = 1280, 720
    bg = torch.as_tensor(VS.bg_image(W_, H), device=dev)
    Ks = torch.as_tensor(VS.chase_K(W_, H, **VS.CHASE), device=dev)[None]
    Vc = torch.as_tensor(VS.chase_V(**VS.CHASE), dtype=torch.float32, device=dev)
    banks, idmap = Banks(net), {}
    log = open(os.path.join(a.out, "diag.jsonl"), "w")
    last = None
    with torch.no_grad():
        for i, t in enumerate(ts):
            pk = VS.to_dev(VS.step_pack(ds, sg, p0, t, idmap, targets=False), dev)
            clip = ds.read_clip(sg, t, 0)
            gs, fmap, sky = VS.v7_forward(model, feats, torch.from_numpy(clip), K4, dev)
            nw = VS.make_new(net, gs, fmap, pk, sky)
            if i % 2 == 0:
                banks.fuse(nw, pk["Pf"])
            if i % a.every:
                continue
            tab = dict(ids=pk["ids"][0], T=pk["Tt"][0], q=pk["qt"][0], h=pk["ht"][0])
            view = (Vc @ torch.linalg.inv(pk["Pf"]))[None]
            draw = lambda g: VS.chase_render(g, view, Ks, H, W_, bg)  # noqa: E731
            full, shadow = draw(VS.bank_world(banks.b, tab)), draw(VS.bank_world(banks.sh, tab))
            static = draw(VS.bank_world(banks.b, None, True))
            single = draw(VS.bank_world(VS.raw_bank(nw), tab))
            xy = sg.pose[t][:2, 3]
            speed = 0.0 if last is None else float(np.linalg.norm(xy - last[1])) / ((t - last[0]) / 10) * 3.6
            last = (t, xy.copy())
            un = lambda x: uncovered(x[1].cpu().numpy())  # noqa: E731
            rec = dict(n=i, t=round(i / 10, 1), speed_kmh=round(speed, 1), uncovered_real=un(full), uncovered_nearkeep=un(shadow), uncovered_static_only=un(static),
                       uncovered_single_frame=un(single), **frame_stats(gs, sky, nw), **banks.info)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if i % 20 == 0:
                u8 = lambda x: cv2.cvtColor((x[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)  # noqa: E731
                sheet(os.path.join(a.out, f"s_{i:05d}.jpg"), [cv2.cvtColor(clip[-1], cv2.COLOR_RGB2BGR), u8(full), u8(shadow), u8(single)],
                      f"n {i}  input | capped bank (real) | same cap, near rows kept | single frame")
    print("DIAG DONE waymo", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["phone", "waymo"])
    ap.add_argument("--video"); ap.add_argument("--data"); ap.add_argument("--drive", default="9243656068381062947")
    ap.add_argument("--ckpt", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--mem"); ap.add_argument("--out", required=True)
    ap.add_argument("--log_from", type=int, default=1150); ap.add_argument("--end", type=int, default=1360); ap.add_argument("--every", type=int, default=2); ap.add_argument("--snap", type=int, default=1228)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"phone": phone, "waymo": waymo}[a.mode](a)


if __name__ == "__main__":
    main()
