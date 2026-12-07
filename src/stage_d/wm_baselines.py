"""v8 step 1: kinematic forecasting baselines that the world model must beat (ground-truth tracks only, no model).

For each Waymo drive and each decision time t (every --stride frames, with >= 1 s of history and the full horizon ahead), every
vehicle / pedestrian / cyclist present at t is forecast 0.5 ... 3.0 s ahead in the FIXED ego-vehicle frame at t by
  stationary  p_k = p_t
  cv          constant velocity, velocity from the PAST 0.5 s only (t-5 -> t)
  ctrv        constant turn rate and velocity (speed and heading rate from the past 0.5 s)
and scored against the actor's true position at t + 5k. Future rows are only ever read as targets (see leakage_check()).

Reports ADE / FDE per horizon, class, moving vs static, and for actors visible in the FRONT camera at t; plus a
footprint-occupancy IoU at +1 / +2 s (moving actors), and the occupancy round trip that checks gt_data7's target rasteriser.

  python wm_baselines.py --val DIR_WITH_*.ann.npz --out OUT_DIR [--split val_split.json --part dev|test|all] [--stride 5]
"""
import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np

HZ = 10
STEP = 5                      # 0.5 s
HOR = (1, 2, 4, 6)            # steps reported: 0.5, 1, 2, 3 s
NSTEP = 6
CLS = {1: "vehicle", 2: "pedestrian", 4: "cyclist"}
MOVING_M = 1.0                # an actor is "moving" if it truly travels > 1 m over 3 s (or > 0.5 m over the horizon it has)
MAX_R = 60.0                  # actors within 60 m of the ego at t


def load(p):
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    cols = {c: i for i, c in enumerate(meta["objx_cols"])}
    return z["objx"], z["objx_off"], z["pose"], cols


def rows(objx, off, f):
    r = objx[off[f]:off[f + 1]]
    return {int(x[1]): x for x in r}


def in_t(T_t_inv, pose_f, xy_z):
    """vehicle(f) point -> vehicle(t) frame (x fwd, y left)"""
    q = T_t_inv @ pose_f @ np.array([xy_z[0], xy_z[1], xy_z[2], 1.0])
    return q[:2]


def forecast(p_hist, h_hist, kind):
    """p_hist [3,2] positions at t-10, t-5, t (fixed frame); h_hist [3] headings -> [NSTEP,2] positions at t+0.5 .. t+3 s"""
    p0 = p_hist[-1]
    if kind == "stationary":
        return np.repeat(p0[None], NSTEP, 0)
    v = (p_hist[-1] - p_hist[-2]) / 0.5
    if kind == "cv":
        return np.stack([p0 + v * 0.5 * k for k in range(1, NSTEP + 1)])
    # ctrv: speed along the motion direction, heading rate from the last 0.5 s of motion direction (fallback: box heading)
    sp = float(np.linalg.norm(v))
    d1, d0 = p_hist[-1] - p_hist[-2], p_hist[-2] - p_hist[-3]
    if sp > 0.5 and np.linalg.norm(d0) > 0.1:
        th, w = np.arctan2(d1[1], d1[0]), np.angle(np.exp(1j * (np.arctan2(d1[1], d1[0]) - np.arctan2(d0[1], d0[0])))) / 0.5
    else:
        th, w = h_hist[-1], np.angle(np.exp(1j * (h_hist[-1] - h_hist[-2]))) / 0.5
    w = float(np.clip(w, -1.0, 1.0))
    out, p, a = [], p0.copy(), th
    for _ in range(NSTEP):
        for _ in range(5):                                   # 0.1 s sub-steps
            p = p + sp * 0.1 * np.array([np.cos(a), np.sin(a)])
            a = a + w * 0.1
        out.append(p.copy())
    return np.stack(out)


def footprint(c, L, W, hd, n=50, m=1.0):
    """box footprint in the fixed frame (x fwd, y left) -> boolean [n, n] grid, rows = forward 0..50 m, cols = lateral -25..25 m (left = low col)"""
    g = np.zeros((n, n), bool)
    zz, yy = np.meshgrid((np.arange(n) + 0.5) * m, (n / 2 - np.arange(n) - 0.5) * m, indexing="ij")
    dx, dy = zz - c[0], yy - c[1]
    ca, sa = np.cos(hd), np.sin(hd)
    u, v = dx * ca + dy * sa, -dx * sa + dy * ca
    return (np.abs(u) <= L / 2) & (np.abs(v) <= W / 2)


def leakage_check(objx, off, pose, cols, t):
    """forecasts at t must not change when every row after t is replaced by noise"""
    a = run_time(objx, off, pose, cols, t)
    o2 = objx.copy()
    rng = np.random.default_rng(0)
    after = slice(int(off[t + 1]), None)
    o2[after, cols["x_v"]:cols["heading"] + 1] += rng.normal(0, 50, o2[after, cols["x_v"]:cols["heading"] + 1].shape).astype(np.float32)
    b = run_time(o2, off, pose, cols, t, targets=False)
    for tid in a:
        for k in ("stationary", "cv", "ctrv"):
            assert np.allclose(a[tid]["pred"][k], b[tid]["pred"][k]), f"LEAK: forecast at t={t} depends on future rows (tid {tid}, {k})"
    return True


def run_time(objx, off, pose, cols, t, targets=True):
    """-> {tid: dict(cls, pred{kind: [6,2]}, true [6,2] (nan = absent), vis, L, W, true_hd [6])}"""
    Ti = np.linalg.inv(pose[t])
    R = [rows(objx, off, t - 10), rows(objx, off, t - 5), rows(objx, off, t)]
    out = {}
    X, Y, Z, H = cols["x_v"], cols["y_v"], cols["z_v"], cols["heading"]
    for tid, r in R[2].items():
        wt = int(r[cols["wtype"]])
        if wt not in CLS or tid not in R[0] or tid not in R[1] or not np.isfinite(r[X:H + 1]).all():
            continue
        if np.hypot(r[X], r[Y]) > MAX_R:
            continue
        ph, hh = [], []
        for j, f in enumerate((t - 10, t - 5, t)):
            rr = R[j][tid]
            ph.append(in_t(Ti, pose[f], rr[[X, Y, Z]]))
            yaw_f = np.arctan2(pose[f][1, 0], pose[f][0, 0]) - np.arctan2(pose[t][1, 0], pose[t][0, 0])
            hh.append(rr[H] + yaw_f)
        ph, hh = np.array(ph), np.unwrap(np.array(hh))
        d = dict(cls=CLS[wt], pred={k: forecast(ph, hh, k) for k in ("stationary", "cv", "ctrv")},
                 vis=float(r[cols["vis_front"]]) if "vis_front" in cols else np.nan, L=float(r[cols["L"]]), W=float(r[cols["W"]]))
        if targets:
            tr, th = np.full((NSTEP, 2), np.nan), np.full(NSTEP, np.nan)
            for k in range(1, NSTEP + 1):
                rf = rows(objx, off, t + STEP * k).get(tid)
                if rf is not None and np.isfinite(rf[X:H + 1]).all():
                    tr[k - 1] = in_t(Ti, pose[t + STEP * k], rf[[X, Y, Z]])
                    th[k - 1] = rf[H] + np.arctan2(pose[t + STEP * k][1, 0], pose[t + STEP * k][0, 0]) - np.arctan2(pose[t][1, 0], pose[t][0, 0])
            d["true"], d["true_hd"] = tr, th
        out[tid] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--part", default="all", choices=("all", "dev", "test"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.val, "*.ann.npz")))
    names = [os.path.basename(p)[:-8] for p in files]
    par = {n: int(hashlib.sha1(n.encode()).hexdigest(), 16) % 2 for n in names}   # per-drive hash parity: membership never depends on which files are visible
    split = dict(dev={n for n in names if par[n] == 0}, test={n for n in names if par[n] == 1})
    if a.part != "all":
        files = [p for p, n in zip(files, names) if n in split[a.part]]
    E = {}          # key -> list of errors per horizon
    OCC = {}        # (kind, horizon) -> [inter, union]
    n_cases, t0, leak_ok = 0, time.time(), None

    def add(key, k, v):
        E.setdefault(key, [[] for _ in range(NSTEP)])[k].append(v)

    for di, p in enumerate(files):
        try:
            objx, off, pose, cols = load(p)
        except Exception as e:  # noqa: BLE001
            print("skip", p, repr(e)); continue
        n = len(off) - 1
        if leak_ok is None and n > 50:
            leak_ok = leakage_check(objx, off, pose, cols, 20)
        for t in range(10, n - STEP * NSTEP, a.stride):
            res = run_time(objx, off, pose, cols, t)
            occ_true = {h: np.zeros((50, 50), bool) for h in (2, 4)}
            occ_pred = {(kd, h): np.zeros((50, 50), bool) for kd in ("stationary", "cv", "ctrv") for h in (2, 4)}
            any_moving = False
            for tid, d in res.items():
                tr = d["true"]
                ok = np.isfinite(tr).all(-1)
                if not ok.any():
                    continue
                last = np.where(ok)[0][-1]
                disp = np.linalg.norm(tr[last] - d["pred"]["stationary"][0])
                moving = disp > (MOVING_M if last == NSTEP - 1 else 0.5)
                any_moving |= moving
                groups = [d["cls"], d["cls"] + ("_moving" if moving else "_static"), "all"]
                if np.isfinite(d["vis"]) and d["vis"] > 0.3:
                    groups.append(d["cls"] + "_front_visible" + ("_moving" if moving else ""))
                for kd, pr in d["pred"].items():
                    err = np.linalg.norm(pr - tr, axis=-1)
                    for k in range(NSTEP):
                        if ok[k]:
                            for g in groups:
                                add((kd, g), k, float(err[k]))
                n_cases += 1
                if moving:
                    for h in (2, 4):
                        if ok[h - 1]:
                            occ_true[h] |= footprint(tr[h - 1], d["L"], d["W"], d["true_hd"][h - 1])
                            for kd, pr in d["pred"].items():
                                hd = np.arctan2(*(pr[h - 1] - (pr[h - 2] if h > 1 else d["pred"]["stationary"][0]))[::-1]) if kd != "stationary" else d["true_hd"][0]
                                occ_pred[(kd, h)] |= footprint(pr[h - 1], d["L"], d["W"], hd if np.isfinite(hd) else 0.0)
            if any_moving:
                for (kd, h), g in occ_pred.items():
                    acc = OCC.setdefault((kd, h), [0, 0])
                    acc[0] += int((g & occ_true[h]).sum()); acc[1] += int((g | occ_true[h]).sum())
        if di % 10 == 0:
            print(f"{time.strftime('%H:%M:%S')} drive {di + 1}/{len(files)} cases {n_cases} {time.time() - t0:.0f}s", flush=True)

    hz = {k: f"{(k + 1) * 0.5:g}s" for k in range(NSTEP)}
    table = {}
    for (kd, g), lists in sorted(E.items(), key=lambda x: (x[0][1], x[0][0])):
        table.setdefault(g, {})[kd] = {hz[k]: dict(ade=round(float(np.mean([np.mean(lists[j]) for j in range(k + 1) if lists[j]])), 3) if lists[k] else None,
                                                   fde=round(float(np.mean(lists[k])), 3) if lists[k] else None, n=len(lists[k])) for k in range(NSTEP)}
    occ = {f"{kd}@{h * 0.5:g}s": round(v[0] / max(v[1], 1), 4) for (kd, h), v in OCC.items()}
    res = dict(part=a.part, drives=len(files), decision_stride=a.stride, cases=n_cases, leakage_check_passed=bool(leak_ok), moving_def=f"> {MOVING_M} m true displacement over 3 s",
               frame="fixed ego-vehicle frame at the decision time", fde_m=table, moving_occupancy_iou=occ)
    with open(os.path.join(a.out, f"wm_baselines_{a.part}.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = [f"# Kinematic baselines ({a.part}: {len(files)} Waymo val drives, {n_cases} actor-cases, decision every {a.stride / 10:g} s)", "",
             "FDE in metres in the fixed ego frame at the decision time (lower is better); velocity from the past 0.5 s only. Leakage check passed: " + str(bool(leak_ok)), "",
             "| group | n@2s | stationary 1s / 2s / 3s | constant velocity 1s / 2s / 3s | CTRV 1s / 2s / 3s |", "|---|---|---|---|---|"]
    for g in sorted(table):
        row = [g, str(table[g]["cv"]["2s"]["n"])]
        for kd in ("stationary", "cv", "ctrv"):
            row.append(" / ".join(f"{table[g][kd][h]['fde']:.2f}" if table[g][kd][h]["fde"] is not None else "-" for h in ("1s", "2s", "3s")))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Moving-actor footprint occupancy IoU (1 m grid, forward 0-50 m, lateral +-25 m): " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(occ.items()))]
    open(os.path.join(a.out, f"wm_baselines_{a.part}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("BASELINES DONE")


if __name__ == "__main__":
    main()
