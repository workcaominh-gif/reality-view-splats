"""Frame-by-frame scene tracker for the reality view (tracker v2, variant B of wm_track2.py, 24/11/2026).

The renderer gives it, every frame, the detections in the vehicle frame (`Reality.world_objects` dicts) and the vehicle -> world pose.
It returns the objects to DRAW, in the current vehicle frame: confirmed tracks only, parked cars locked to one world pose, smoothed size
and heading, zero velocity while locked, plus a 2x2 position covariance for a soft ground footprint and a fade alpha.
"""
from types import SimpleNamespace

import numpy as np

import wm_track2 as T2

CFG = SimpleNamespace(no_velhead=False, birth=0.35, low=0.2, confirm=3, coast_moving=0.5, coast_static=2.0, gate_chi2=11.8, sp0=0.3, spr=0.04, sl0=0.15, slr=0.008,
                      sv0=1.5, svr=0.04, forget=0.8, llr_lock=1.0, llr_unlock=-3.0, lock_n=8, lock_vh=3.0, lock_vm=1.0, unlock_v=2.5, lock_mode="speed",
                      birth_nms=True, nms_scale=1.0)                    # lock_n 8 at 10 Hz = 0.8 s, as at 5 Hz in the tests


class SceneTracker:
    def __init__(self, cam_xyz, cfg=CFG):
        self.cfg, self.cam_v, self.tracks, self.prev = cfg, np.asarray(cam_xyz, np.float64), [], None
        self.extra = {}            # track id -> dict(dims, yaw_cs, cls, z, score)

    def step(self, f, objs, pose):
        """f frame index (10 Hz), objs = Reality.world_objects(r) (vehicle frame), pose 4x4 vehicle -> world. -> list of drawable dicts (vehicle frame)"""
        a = self.cfg
        dt = 0.1 * (f - self.prev) if self.prev is not None else 0.1
        self.prev = f
        for t in self.tracks:
            t.predict(dt)
        R, tw = pose[:3, :3], pose[:3, 3]
        cam_w = (R @ self.cam_v + tw)[:2]
        D = []
        for o in objs:
            pw = (R @ np.array([o["c"][0], o["c"][1], 0.0]) + tw)[:2]
            vw = (R @ np.array([o["vabs"][0], o["vabs"][1], 0.0]))[:2]
            Rp, rng = T2.pos_cov(pw, cam_w, a)
            sv = a.sv0 + a.svr * rng
            yaw_w = float(o["yaw"]) + float(np.arctan2(R[1, 0], R[0, 0]))
            D.append(dict(c=int(o["cls"]), s=float(o["score"]), z=pw, Rp=Rp, vz=vw, Rv=np.eye(2) * sv ** 2, rng=rng, o=o, yaw_w=yaw_w))
        matched = set()
        for c in sorted({d["c"] for d in D} | {t.c for t in self.tracks}):
            hi = [j for j, d in enumerate(D) if d["c"] == c and d["s"] >= a.birth]
            lo = [j for j, d in enumerate(D) if d["c"] == c and a.low <= d["s"] < a.birth]
            ti = [i for i, t in enumerate(self.tracks) if t.c == c]
            used = set()
            for stage, dets in ((1, hi), (2, lo)):
                cand = [i for i in ti if i not in used and (stage == 1 or self.tracks[i].hits >= 2)]
                for i, j in T2.associate(self.tracks, cand, D, dets, a, cam_w):
                    t, d = self.tracks[i], D[j]
                    t.update(d["z"], d["Rp"], d["vz"], d["Rv"], a)
                    t.hits += 1
                    t.last = f
                    used.add(i); matched.add(j)
                    self._smooth(t, d)
        for j, d in enumerate(D):
            if j in matched or d["s"] < a.birth:
                continue
            near = any(t.c == d["c"] and float((d["z"] - (t.xs if t.static else t.x[:2])) @ np.linalg.solve((t.Ps if t.static else t.P[:2, :2]) + d["Rp"], d["z"] - (t.xs if t.static else t.x[:2]))) < a.gate_chi2
                       for t in self.tracks)
            if near:
                continue
            t = T2.Track(d["c"], d["z"], d["Rp"], d["vz"], d["Rv"], f)
            self.tracks.append(t)
            self._smooth(t, d, new=True)
        self.tracks = [t for t in self.tracks if (f - t.last) * 0.1 <= (a.coast_static if t.static else a.coast_moving)]
        # drawable objects in the current vehicle frame
        Ti = np.linalg.inv(pose)
        yaw_ego = float(np.arctan2(R[1, 0], R[0, 0]))
        out = []
        for t in self.tracks:
            if t.hits < a.confirm:
                continue
            e = self.extra[t.id]
            p = (Ti @ np.array([t.disp[0], t.disp[1], 0.0, 1.0]))[:2]
            v = (Ti[:3, :3] @ np.array([*t.disp_v(), 0.0]))[:2]
            cov_w = t.Ps if t.static else t.P[:2, :2]
            cov = Ti[:2, :2] @ cov_w @ Ti[:2, :2].T
            age_miss = (f - t.last) * 0.1
            hold = a.coast_static if t.static else a.coast_moving
            alpha = float(np.clip(min((t.hits - a.confirm + 1) / 3.0, 1.0) * (1.0 - max(age_miss - 0.2, 0.0) / max(hold, 1e-3)), 0.15, 1.0))
            yaw = float(np.arctan2(e["yaw_cs"][1], e["yaw_cs"][0])) - yaw_ego
            L, W_, H = [float(x) for x in e["dims"]]
            c3 = np.array([p[0], p[1], e["z"]])
            dist = float(np.linalg.norm(p))
            out.append(dict(cls=t.c, c=c3, dims=(L, W_, H), yaw=yaw, vabs=v, fut1=np.array([p[0] + v[0], p[1] + v[1], e["z"] - H / 2 + 0.05]),
                            dist=dist, score=e["score"], static=t.static, cov=cov, alpha=alpha, tid=t.id, coasting=age_miss > 0.15))
        return sorted(out, key=lambda o: -o["dist"])

    def _smooth(self, t, d, new=False):
        o = d["o"]
        cs = np.array([np.cos(d["yaw_w"]), np.sin(d["yaw_w"])])
        if new or t.id not in self.extra:
            self.extra[t.id] = dict(dims=np.array(o["dims"], float), yaw_cs=cs, z=float(o["c"][2]), score=float(o["score"]), n=1)
            return
        e = self.extra[t.id]
        e["n"] += 1
        if e["n"] <= 6:                                                  # size: running mean for the first 6 hits, then frozen
            e["dims"] = e["dims"] + (np.array(o["dims"], float) - e["dims"]) / e["n"]
        if float(cs @ e["yaw_cs"]) < -0.5:                              # reject 180-degree heading flips
            cs = -cs
        k = 0.05 if t.static else 0.3                                    # circular EMA of heading (slower when parked)
        e["yaw_cs"] = e["yaw_cs"] * (1 - k) + cs * k
        e["yaw_cs"] /= max(float(np.linalg.norm(e["yaw_cs"])), 1e-6)
        e["z"] = e["z"] * 0.8 + float(o["c"][2]) * 0.2
        e["score"] = max(e["score"] * 0.9, float(o["score"]))
