"""v8 step 2a, tracker v2 (reviewers' advice, 24/11): parked cars should stand still.

Per track, two hypotheses in the WORLD frame (Waymo poses for ego motion, as in steps 1b / 2a):
  moving      constant-velocity Kalman filter [x, y, vx, vy] (always running)
  stationary  zero-velocity filter [x, y] with tiny process noise = a covariance-weighted running mean of the detections
A forgetting log-likelihood ratio (stationary vs moving, from each hypothesis's pre-update innovation) plus the velocity head decides the
displayed mode: LOCK after --lock-n consecutive updates favouring stationary; RELEASE after 2 updates favouring motion (or the velocity head
> --unlock-v twice); on release the displayed velocity comes from the moving filter.
Measurement noise is ANISOTROPIC: radial (along the camera ray) sp0 + spr * r, lateral sl0 + slr * r.
Association: Hungarian with Mahalanobis gating, two stages (>= --birth, then confirmed tracks may take low-score detections >= --low).
Static tracks coast --coast-static s, moving tracks --coast-moving s.

Metrics (reviewer-suggested targets): for truly stationary FRONT-visible ground-truth actors within 40 m:
  p95 / mean displayed world displacement over 1 s, false-motion share (>0.5 m over 2 s), mean frame-to-frame jump, position error;
  pull-away latency (stationary >= 1 s, then > 0.75 m/s sustained 0.5 s): time until the matched track is displayed as moving;
  oracle-association 3-hit coverage (detections at t-1 s, t-0.4 s, t matched to the GT id) vs tracker coverage, moving FRONT-visible actors;
  and the forecasting FDE table of steps 1 / 1b (constant velocity from the DISPLAYED state; a locked track forecasts zero motion).

  python wm_track2.py --dets DIR --val DIR --out DIR --part all|dev|test [--tag NAME] [--raw-compare]
"""
import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np

import wm_baselines as B

CLSN = {0: "vehicle", 1: "pedestrian", 2: "cyclist"}
WT2C = {1: 0, 2: 1, 4: 2}
ACC = {0: 3.0, 1: 1.5, 2: 2.5}
GATE = {"vehicle": 2.5, "pedestrian": 1.2, "cyclist": 1.5}


def gt_gate(c, rng):
    return GATE[c] * max(1.0, rng / 25.0)


def pos_cov(pw, cam_w, a):
    """anisotropic 2x2 world covariance: radial along the camera ray (cam_w -> pw), lateral across it"""
    d = pw - cam_w
    r = float(np.linalg.norm(d)) + 1e-6
    u = d / r
    n = np.array([-u[1], u[0]])
    sr, sl = a.sp0 + a.spr * r, a.sl0 + a.slr * r
    return np.outer(u, u) * sr ** 2 + np.outer(n, n) * sl ** 2, r


class Track:
    _n = 0

    def __init__(self, c, z, Rp, vz, Rv, f):
        Track._n += 1
        self.id, self.c, self.hits, self.last, self.born = Track._n, c, 1, f, f
        self.x = np.r_[z, vz if vz is not None else np.zeros(2)]
        self.P = np.zeros((4, 4)); self.P[:2, :2] = Rp; self.P[2:, 2:] = Rv if vz is not None else np.eye(2) * 25.0
        self.xs, self.Ps = z.copy(), Rp.copy()               # stationary hypothesis
        self.llr, self.static, self.mov_n, self.fast_n, self.stat_n = 0.0, False, 0, 0, 0
        self.disp = z.copy()

    def predict(self, dt):
        Fm = np.eye(4); Fm[0, 2] = Fm[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = Fm @ self.x
        self.P = Fm @ self.P @ Fm.T + G @ G.T * ACC[self.c] ** 2
        self.Ps = self.Ps + np.eye(2) * (0.02 * dt) ** 2       # parked cars do not move: almost no process noise

    def update(self, z, Rp, vz, Rv, a):
        # pre-update innovations of both hypotheses (position only; the velocity head is used as separate evidence)
        S_m = self.P[:2, :2] + Rp
        S_s = self.Ps + Rp
        r_m, r_s = z - self.x[:2], z - self.xs
        ll_m = -0.5 * (r_m @ np.linalg.solve(S_m, r_m) + np.log(np.linalg.det(S_m)))
        ll_s = -0.5 * (r_s @ np.linalg.solve(S_s, r_s) + np.log(np.linalg.det(S_s)))
        self.llr = a.forget * self.llr + (ll_s - ll_m)
        # moving filter: position (+ velocity head)
        if vz is not None and not a.no_velhead:
            H = np.eye(4); zz = np.r_[z, vz]; R = np.zeros((4, 4)); R[:2, :2] = Rp; R[2:, 2:] = Rv
        else:
            H = np.eye(4)[:2]; zz = z; R = Rp
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (zz - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        # stationary filter: covariance-weighted running mean
        Ks = self.Ps @ np.linalg.inv(self.Ps + Rp)
        self.xs = self.xs + Ks @ (z - self.xs)
        self.Ps = (np.eye(2) - Ks) @ self.Ps
        # mode switching with hysteresis
        vh = float(np.linalg.norm(vz)) if vz is not None else 0.0
        vm = float(np.linalg.norm(self.x[2:]))
        if a.lock_mode == "speed":                                     # lock on the moving filter's own speed estimate (velocity head only as a veto)
            favours_static = vm < a.lock_vm and vh < a.lock_vh
        else:
            favours_static = self.llr > a.llr_lock and vh < a.lock_vh and vm < a.lock_vm
        favours_motion = self.llr < a.llr_unlock or vh > a.unlock_v
        if self.static:
            self.mov_n = self.mov_n + 1 if favours_motion else 0
            if self.mov_n >= 2:
                self.static, self.mov_n, self.stat_n = False, 0, 0
        else:
            self.stat_n = self.stat_n + 1 if favours_static else 0
            if self.stat_n >= a.lock_n:
                self.static, self.stat_n = True, 0
                self.xs, self.Ps = self.x[:2].copy(), self.P[:2, :2].copy()   # lock at the moving filter's smoothed position
        self.disp = self.xs.copy() if self.static else self.x[:2].copy()

    def disp_v(self):
        return np.zeros(2) if self.static else self.x[2:].copy()


def associate(tracks, ti, D, di, a, cam_w):
    C = np.full((len(ti), len(di)), 1e6)
    for x, i in enumerate(ti):
        t = tracks[i]
        for y, j in enumerate(di):
            d = D[j]
            Sp = (t.Ps if t.static else t.P[:2, :2]) + d["Rp"]
            r = d["z"] - (t.xs if t.static else t.x[:2])
            md = float(r @ np.linalg.solve(Sp, r))
            if md < a.gate_chi2:
                C[x, y] = md
    try:
        from scipy.optimize import linear_sum_assignment
        rr, cc = linear_sum_assignment(C)
        return [(ti[rr[k]], di[cc[k]]) for k in range(len(rr)) if C[rr[k], cc[k]] < 1e6]
    except Exception:  # noqa: BLE001
        out, ur, uc = [], set(), set()
        for x, y in sorted(np.ndindex(C.shape), key=lambda ij: C[ij]):
            if C[x, y] < 1e6 and x not in ur and y not in uc:
                out.append((ti[x], di[y])); ur.add(x); uc.add(y)
        return out


def run_drive(dets, objx, off, pose, cols, ext, a, ACC_):
    pose = np.linalg.inv(pose[0]) @ pose                          # drive-local world frame (planar tracking drops z; Waymo world z is far from 0)
    f_all = dets["f"]
    ends = [int(e) for e in dets["ends"]]
    n = len(off) - 1
    tracks, prev_f = [], None
    cam_v = ext[:3, 3]
    rec_disp = {}     # gt tid -> list of (f, track id, displayed pos, static flag, gt speed, range, gt world pos)
    rec_raw = {}      # gt tid -> list of (f, raw world pos, range)
    det_hits = {}     # gt tid -> set of frames with a matched raw detection (oracle association)
    for f in ends:
        if f < 2:
            continue
        dt = 0.1 * (f - prev_f) if prev_f is not None else 0.2
        prev_f = f
        for tr in tracks:
            tr.predict(dt)
        Rf, tf = pose[f][:3, :3], pose[f][:3, 3]
        cam_w = (Rf @ cam_v + tf)[:2]
        v_ego_w = (pose[f][:3, 3] - pose[f - 2][:3, 3]) / 0.2
        D = []
        for j in np.where(f_all == f)[0]:
            pw = (Rf @ np.array([dets["p"][j][0], dets["p"][j][1], 0.0]) + tf)[:2]
            vw = (Rf @ np.array([dets["vrel"][j][0], dets["vrel"][j][1], 0.0]))[:2] + v_ego_w[:2]
            Rp, rng = pos_cov(pw, cam_w, a)
            sv = a.sv0 + a.svr * rng
            D.append(dict(c=int(dets["cls"][j]), s=float(dets["score"][j]), z=pw, Rp=Rp, vz=vw, Rv=np.eye(2) * sv ** 2, rng=rng))
        md = set()
        for c in CLSN:
            hi = [j for j, d in enumerate(D) if d["c"] == c and d["s"] >= a.birth]
            lo = [j for j, d in enumerate(D) if d["c"] == c and a.low <= d["s"] < a.birth]
            ti = [i for i, t in enumerate(tracks) if t.c == c]
            used_t = set()
            for i, j in associate(tracks, ti, D, hi, a, cam_w):
                d = D[j]; tracks[i].update(d["z"], d["Rp"], d["vz"], d["Rv"], a); tracks[i].hits += 1; tracks[i].last = f
                used_t.add(i); md.add(j)
            ti2 = [i for i in ti if i not in used_t and tracks[i].hits >= 2]
            for i, j in associate(tracks, ti2, D, lo, a, cam_w):           # stage 2: confirmed tracks take low-score detections
                d = D[j]; tracks[i].update(d["z"], d["Rp"], d["vz"], d["Rv"], a); tracks[i].hits += 1; tracks[i].last = f
                md.add(j)
        for j, d in enumerate(D):
            if j not in md and d["s"] >= a.birth:
                if a.birth_nms:                                            # no duplicate track inside the gate of an existing one (any score)
                    near = False
                    for t in tracks:
                        if t.c != d["c"]:
                            continue
                        Sp = (t.Ps if t.static else t.P[:2, :2]) + d["Rp"]
                        r = d["z"] - (t.xs if t.static else t.x[:2])
                        if float(r @ np.linalg.solve(Sp, r)) < a.gate_chi2 * a.nms_scale:
                            near = True
                            break
                    if near:
                        continue
                tracks.append(Track(d["c"], d["z"], d["Rp"], None if a.no_velhead else d["vz"], d["Rv"], f))
        tracks = [t for t in tracks if (f - t.last) * 0.1 <= (a.coast_static if t.static else a.coast_moving)]
        # ground truth at f: record displayed / raw positions of FRONT-visible actors within 60 m
        for r in B.rows(objx, off, f).values():
            wt = int(r[cols["wtype"]])
            if wt not in WT2C or not np.isfinite(r[[cols["x_v"], cols["y_v"], cols["vx_w"], cols["vy_w"]]]).all():
                continue
            rng = float(np.hypot(r[cols["x_v"]], r[cols["y_v"]]))
            if rng > 60 or r[cols["vis_front"]] < 0.3:
                continue
            c = WT2C[wt]
            tid = int(r[cols["tid"]])
            gw = (pose[f] @ np.array([r[cols["x_v"]], r[cols["y_v"]], 0.0, 1.0]))[:2]
            sp = float(np.hypot(r[cols["vx_w"]], r[cols["vy_w"]]))
            gg = gt_gate(CLSN[c], rng)
            raw = [(float(np.linalg.norm(d["z"] - gw)), d["z"]) for d in D if d["c"] == c]
            if raw:
                dd, q = min(raw, key=lambda x: x[0])
                if dd < gg:
                    rec_raw.setdefault(tid, []).append((f, q.copy(), rng))
                    det_hits.setdefault(tid, set()).add(f)
            cand = [(float(np.linalg.norm(t.disp - gw)), t) for t in tracks if t.c == c and t.hits >= a.confirm and (f - t.last) <= 4]
            if cand:
                dd, t = min(cand, key=lambda x: x[0])
                if dd < gg:
                    rec_disp.setdefault(tid, []).append((f, t.id, t.disp.copy(), t.static, sp, rng, gw.copy(), CLSN[c], t.disp_v()))
        # decision-time forecasting (every 1 s), same scoring as steps 1 / 1b
        if (f - 15) % 10 == 0 and f >= 25 and f + B.STEP * B.NSTEP < n:
            Ti = np.linalg.inv(pose[f])
            gt = B.run_time(objx, off, pose, cols, f)
            gpos = {tid: g["pred"]["stationary"][0] for tid, g in gt.items()}
            used = set()
            for t in tracks:
                if t.hits < a.confirm or (f - t.last) > 4:
                    continue
                c = CLSN[t.c]
                p0 = (Ti @ np.array([t.disp[0], t.disp[1], 0.0, 1.0]))[:2]
                v0 = (Ti[:3, :3] @ np.array([*t.disp_v(), 0.0]))[:2]
                rng = float(np.linalg.norm(p0))
                best, bd = None, gt_gate(c, rng)
                for tid, g in gt.items():
                    if g["cls"] != c or tid in used:
                        continue
                    dd = float(np.linalg.norm(gpos[tid] - p0))
                    if dd < bd:
                        best, bd = tid, dd
                if best is None:
                    continue
                used.add(best)
                g = gt[best]
                tr = g["true"]
                ok = np.isfinite(tr).all(-1)
                if not ok.any():
                    continue
                last = np.where(ok)[0][-1]
                moving = np.linalg.norm(tr[last] - gpos[best]) > (B.MOVING_M if last == B.NSTEP - 1 else 0.5)
                grp = [c, c + ("_moving" if moving else "_static"), "all"]
                for gname in grp:
                    ACC_["E"].setdefault(("now_pos_err", gname), [[] for _ in range(B.NSTEP)])[0].append(float(np.linalg.norm(p0 - gpos[best])))
                pred = dict(track_disp=np.stack([p0 + v0 * 0.5 * k for k in range(1, B.NSTEP + 1)]), gt_cv=g["pred"]["cv"])
                for mth, pr in pred.items():
                    err = np.linalg.norm(pr - tr, axis=-1)
                    for k in range(B.NSTEP):
                        if ok[k]:
                            for gname in grp:
                                ACC_["E"].setdefault((mth, gname), [[] for _ in range(B.NSTEP)])[k].append(float(err[k]))
            # coverage of moving FRONT-visible actors: tracker vs oracle association (raw detections at t, t-0.4 s, t-1 s)
            for tid, g in gt.items():
                tr = g["true"]
                ok = np.isfinite(tr).all(-1)
                if not ok.any() or not (np.isfinite(g["vis"]) and g["vis"] > 0.3):
                    continue
                last = np.where(ok)[0][-1]
                if np.linalg.norm(tr[last] - gpos[tid]) <= (B.MOVING_M if last == B.NSTEP - 1 else 0.5):
                    continue
                k = g["cls"]
                cv = ACC_["cov"].setdefault(k, [0, 0, 0])
                cv[0] += 1
                cv[1] += int(tid in used)
                h = det_hits.get(tid, set())
                cv[2] += int(f in h and (f - 4) in h and (f - 10) in h)
    # ---- stillness, false motion, pull-away (per ground-truth actor)
    for tid, seq in rec_disp.items():
        fr = {s[0]: s for s in seq}
        for f, s in fr.items():
            _, kid, p, st, sp, rng, gw, cname, _ = s
            if sp > 0.2 or rng > 40:
                continue
            ACC_["err"].setdefault(cname, []).append(float(np.linalg.norm(p - gw)))
            ACC_["locked"].setdefault(cname, []).append(bool(st))
            s1 = fr.get(f + 10)
            if s1 is not None and s1[4] <= 0.2:
                ACC_["d1"].setdefault(cname, []).append(float(np.linalg.norm(s1[2] - p)) if s1[1] == kid else np.nan)
            s2 = fr.get(f + 20)
            if s2 is not None and s2[4] <= 0.2 and s2[1] == kid:
                ACC_["fm"].setdefault(cname, []).append(float(np.linalg.norm(s2[2] - p)) > 0.5)
            s0 = fr.get(f + 2)
            if s0 is not None and s0[4] <= 0.2 and s0[1] == kid:
                ACC_["jump"].setdefault(cname, []).append(float(np.linalg.norm(s0[2] - p)))
        # pull-away: stationary >= 1 s, then > 0.75 m/s sustained 0.5 s
        frames = sorted(fr)
        spd = {f: fr[f][4] for f in frames}
        for f0 in frames:
            prev = [spd.get(f0 - k) for k in range(2, 12, 2)]
            nxt = [spd.get(f0 + k) for k in range(0, 6, 2)]
            if None in prev or None in nxt or max(prev) > 0.2 or min(nxt) < 0.75:
                continue
            kid = fr[f0][1]
            was_locked = any(fr.get(f0 - k) is not None and fr[f0 - k][3] for k in (2, 4))
            if not was_locked:
                ACC_["pull_unlocked"] += 1
                break
            lat = None
            for k in range(0, 32, 2):
                s = fr.get(f0 + k)
                if s is not None and s[1] == kid and not s[3]:
                    lat = k * 0.1
                    break
            ACC_["pull"].append(lat)
            break
    for tid, seq in rec_raw.items():                              # the same stillness numbers for raw detections (no tracking)
        fr = {s[0]: s for s in seq}
        spd = {s[0]: s[4] for s in rec_disp.get(tid, [])}
        for f, (_, p, rng) in fr.items():
            if spd.get(f, 9) > 0.2 or rng > 40:
                continue
            s1 = fr.get(f + 10)
            if s1 is not None and spd.get(f + 10, 9) <= 0.2:
                ACC_["raw_d1"].append(float(np.linalg.norm(s1[1] - p)))
            s0 = fr.get(f + 2)
            if s0 is not None and spd.get(f + 2, 9) <= 0.2:
                ACC_["raw_jump"].append(float(np.linalg.norm(s0[1] - p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="all", choices=("dev", "test", "all"))
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--no-velhead", action="store_true")
    ap.add_argument("--birth", type=float, default=0.35)
    ap.add_argument("--low", type=float, default=0.2)
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--coast-moving", type=float, default=1.0)
    ap.add_argument("--coast-static", type=float, default=3.0)
    ap.add_argument("--gate-chi2", type=float, default=11.8)       # 99.7% for 2 dof (position-only gate)
    ap.add_argument("--sp0", type=float, default=0.3)
    ap.add_argument("--spr", type=float, default=0.04)
    ap.add_argument("--sl0", type=float, default=0.15)
    ap.add_argument("--slr", type=float, default=0.008)
    ap.add_argument("--sv0", type=float, default=1.5)
    ap.add_argument("--svr", type=float, default=0.04)
    ap.add_argument("--birth-nms", action="store_true")
    ap.add_argument("--nms-scale", type=float, default=1.0)
    ap.add_argument("--lock-mode", default="llr", choices=("llr", "speed"))
    ap.add_argument("--forget", type=float, default=0.8)
    ap.add_argument("--llr-lock", type=float, default=1.0)
    ap.add_argument("--llr-unlock", type=float, default=-3.0)
    ap.add_argument("--lock-n", type=int, default=4)               # 4 updates at 5 Hz = 0.8 s
    ap.add_argument("--lock-vh", type=float, default=1.5)
    ap.add_argument("--lock-vm", type=float, default=1.5)
    ap.add_argument("--unlock-v", type=float, default=2.5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.dets, "*.dets.npz")))
    if a.part != "all":
        want = 0 if a.part == "dev" else 1
        files = [p for p in files if int(hashlib.sha1(os.path.basename(p)[:-9].encode()).hexdigest(), 16) % 2 == want]
    ACC_ = dict(E={}, cov={}, err={}, d1={}, fm={}, jump={}, pull=[], pull_unlocked=0, raw_d1=[], raw_jump=[], locked={})
    t0 = time.time()
    for i, p in enumerate(files):
        name = os.path.basename(p)[:-9]
        ann = os.path.join(a.val, name + ".ann.npz")
        if not os.path.exists(ann):
            continue
        dets = dict(np.load(p))
        objx, off, pose, cols = B.load(ann)
        z = np.load(ann, allow_pickle=False)
        ext = np.asarray(z["cam_ext"][0] if "cam_ext" in z.files else z["ext"], np.float64)
        run_drive(dets, objx, off, pose, cols, ext, a, ACC_)
        if i % 20 == 0:
            print(f"{time.strftime('%H:%M:%S')} {i + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    q = lambda v, p_: round(float(np.nanpercentile(v, p_)), 3) if len(v) else None  # noqa: E731
    still = {}
    for c in CLSN.values():
        d1 = np.array(ACC_["d1"].get(c, []), float)
        still[c] = dict(n_pairs_1s=int(np.isfinite(d1).sum()), p95_disp_1s_m=q(d1[np.isfinite(d1)], 95), mean_disp_1s_m=round(float(np.nanmean(d1)), 3) if np.isfinite(d1).any() else None,
                        id_change_share_1s=round(float(np.isnan(d1).mean()), 3) if len(d1) else None,
                        false_motion_share_2s=round(float(np.mean(ACC_["fm"].get(c, [np.nan]))), 3), mean_jump_0p2s_m=round(float(np.mean(ACC_["jump"].get(c, [np.nan]))), 3),
                        median_pos_err_m=q(ACC_["err"].get(c, []), 50), p90_pos_err_m=q(ACC_["err"].get(c, []), 90),
                        locked_share=round(float(np.mean(ACC_["locked"].get(c, [np.nan]))), 3))
    pull = ACC_["pull"]
    pl = [x for x in pull if x is not None]
    pull_res = dict(locked_starts=len(pull), released=len(pl), never_released=len(pull) - len(pl), median_s=q(pl, 50), p90_s=q(pl, 90), starts_never_locked=ACC_["pull_unlocked"])
    raw = dict(p95_disp_1s_m=q(ACC_["raw_d1"], 95), mean_disp_1s_m=round(float(np.mean(ACC_["raw_d1"])), 3) if ACC_["raw_d1"] else None,
               mean_jump_0p2s_m=round(float(np.mean(ACC_["raw_jump"])), 3) if ACC_["raw_jump"] else None)
    cov = {k: dict(actors=v[0], tracker=round(v[1] / max(v[0], 1), 3), oracle_assoc_3hit=round(v[2] / max(v[0], 1), 3)) for k, v in ACC_["cov"].items()}
    hz = {k: f"{(k + 1) * 0.5:g}s" for k in range(B.NSTEP)}
    table = {}
    for (m, gname), lists in ACC_["E"].items():
        table.setdefault(gname, {})[m] = {hz[k]: dict(fde=round(float(np.mean(lists[k])), 3) if lists[k] else None, n=len(lists[k])) for k in range(B.NSTEP)}
    res = dict(part=a.part, drives=len(files), tag=a.tag, args=vars(a), stillness_within_40m=still, raw_detections_within_40m=raw, pull_away=pull_res, coverage_moving_front=cov, fde_m=table)
    with open(os.path.join(a.out, f"wm_track2_{a.tag}_{a.part}.json"), "w") as f:
        json.dump(res, f, indent=1)
    L = [f"# Tracker v2 '{a.tag}' ({a.part}: {len(files)} drives)", "",
         "Truly stationary FRONT-visible actors within 40 m (world frame). Targets: p95 1-s displacement <= 0.35 m, false motion < 5%, pull-away median <= 0.5 s / p90 <= 1.0 s.", "",
         "| class | 1-s pairs | p95 / mean displacement over 1 s | track changed within 1 s | false motion (>0.5 m over 2 s) | mean jump per 0.2 s | median / p90 position error | shown locked |",
         "|---|---|---|---|---|---|---|---|"]
    for c, v in still.items():
        if v["n_pairs_1s"]:
            L.append(f"| {c} | {v['n_pairs_1s']} | {v['p95_disp_1s_m']} / {v['mean_disp_1s_m']} m | {v['id_change_share_1s']} | {v['false_motion_share_2s']} | {v['mean_jump_0p2s_m']} m | {v['median_pos_err_m']} / {v['p90_pos_err_m']} m | {v['locked_share']} |")
    L += ["", f"Raw detections, same actors (all classes): p95 / mean displacement over 1 s {raw['p95_disp_1s_m']} / {raw['mean_disp_1s_m']} m, mean jump per 0.2 s {raw['mean_jump_0p2s_m']} m", "",
          f"Pull-away (stationary >= 1 s, then > 0.75 m/s for 0.5 s): {pull_res}", "",
          "Coverage of moving FRONT-visible actors at decision times: " + ", ".join(f"{k}: tracker {v['tracker']:.2f}, oracle-association 3-hit {v['oracle_assoc_3hit']:.2f} (n={v['actors']})" for k, v in sorted(cov.items())), "",
          "| group | n@2s | position error now | displayed-state CV 1s / 2s / 3s | LiDAR CV 1s / 2s / 3s |", "|---|---|---|---|---|"]
    for gname in sorted(table):
        tb = table[gname]
        npe = tb.get("now_pos_err", {}).get("0.5s", {}).get("fde")
        row = [gname, str(tb.get("track_disp", {}).get("2s", {}).get("n", 0)), f"{npe:.2f}" if npe is not None else "-"]
        for m in ("track_disp", "gt_cv"):
            t_ = tb.get(m)
            row.append(" / ".join((f"{t_[h]['fde']:.2f}" if t_ and t_[h]["fde"] is not None else "-") for h in ("1s", "2s", "3s")))
        L.append("| " + " | ".join(row) + " |")
    open(os.path.join(a.out, f"wm_track2_{a.tag}_{a.part}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("TRACK2 DONE")


if __name__ == "__main__":
    main()
