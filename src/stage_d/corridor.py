"""Hindsight ego-corridor entry labels, shared by pseudo_label.py (teacher boxes + teacher path) and bdd_dataset.py
(HUMAN tracks + teacher path). Pure numpy/cv2; docs/corridor_entry_prior_art.md describes the idea.

Definition. At window end t the label asks: does any tracked road user that is OUTSIDE the ego corridor at t have its foot
point INSIDE the corridor, for `debounce` consecutive frames, at some frame t+k, k <= 3 s? The corridor is the image-space
polygon of the ego path AT THAT FRAME (not frozen at t): "is it in my path when it gets there", so ego motion needs no
compensation. Classes: 0 none, 1 first entry in (0,1] s, 2 (1,2], 3 (2,3]; -1 = no usable path. `already_inside` objects
at t are excluded (they are the existing lead-vehicle problem the risk head already handles).
"""
import cv2
import numpy as np

BINS_S = (1.0, 2.0, 3.0)


def inside(poly, pt):
    """poly: N x 2 in 0..1 (any scale consistent with pt), pt: (x, y)."""
    if poly is None or len(poly) < 3:
        return None
    return cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), False) >= 0


def foot(box):
    return ((box[0] + box[2]) / 2.0, box[3])


def entry_label(frames, corridors, fps=8, min_h=0.04, debounce=2, max_missing=0.3, horizon_s=3.0):
    """frames[k]: {track_id: [x1,y1,x2,y2] normalised} for k = 0..K (k = 0 is the window end); corridors[k]: N x 2 polygon or
    None. Returns dict(cls, t, track, already_inside, path_ok)."""
    K = min(len(frames) - 1, int(round(horizon_s * fps)))
    if K < fps or corridors[0] is None:
        return dict(cls=-1, t=None, track=None, already_inside=False, path_ok=False)
    missing = sum(corridors[k] is None for k in range(K + 1)) / (K + 1)
    if missing > max_missing:
        return dict(cls=-1, t=None, track=None, already_inside=False, path_ok=False)
    start_in = {tid for tid, b in frames[0].items() if (b[3] - b[1]) >= min_h and inside(corridors[0], foot(b))}
    best, best_id, run = None, None, {}
    for k in range(1, K + 1):
        poly = corridors[k]
        if poly is None:
            continue
        for tid, b in frames[k].items():
            if tid in start_in or tid not in frames[0] or (b[3] - b[1]) < min_h:
                continue
            if inside(poly, foot(b)):
                run[tid] = run.get(tid, 0) + 1
                if run[tid] >= debounce:
                    t_entry = (k - debounce + 1) / fps
                    if best is None or t_entry < best:
                        best, best_id = t_entry, tid
            else:
                run[tid] = 0
    if best is None:
        return dict(cls=0, t=None, track=None, already_inside=bool(start_in), path_ok=True)
    cls = 1 + sum(best > edge for edge in BINS_S[:-1])
    return dict(cls=cls, t=best, track=best_id, already_inside=bool(start_in), path_ok=True)


def rasterise(poly, res=64):
    m = np.zeros((res, res), np.uint8)
    if poly is not None and len(poly) >= 3:
        pts = (np.clip(np.asarray(poly, np.float32), 0, 1) * (res - 1)).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    return m


def loom(heights, times, min_samples=3):
    """Looming d ln(h)/dt (1/s) from a track's recent box heights (least squares); nan when too short."""
    h = np.asarray(heights, float)
    t = np.asarray(times, float)
    if len(h) < min_samples or (h <= 0).any() or t[-1] - t[0] < 0.3:
        return float("nan")
    return float(np.polyfit(t, np.log(h), 1)[0])
