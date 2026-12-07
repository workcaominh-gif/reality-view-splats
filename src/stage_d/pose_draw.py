"""Pedestrian skeleton drawing for the v7 keypoint head (canonical 15-slot layout, see gt_pack_full_waymo.WAYMO_KP).

Slots: 0 nose | 1-6 left shoulder, elbow, wrist, hip, knee, ankle | 7-12 right (same order) | 13 forehead | 14 head centre.
Keypoints are (u, v) relative to the person's box (0..1 inside it).
"""
import cv2
import numpy as np

EDGES = ((1, 2), (2, 3), (7, 8), (8, 9),            # arms
         (1, 7), (4, 10), (1, 4), (7, 10),          # torso
         (4, 5), (5, 6), (10, 11), (11, 12),        # legs
         (0, 1), (0, 7), (0, 13), (13, 14))         # head
LEFT, RIGHT = (255, 200, 40), (40, 200, 255)        # RGB: left side warm, right side cool


def draw_skeleton(img, box, kp, W=None, H=None, th=2, r=3):
    """img RGB uint8 (drawn in place); box (x1, y1, x2, y2) normalised 0..1 of img; kp [15, 2] box-relative (nan = skip)."""
    H = H or img.shape[0]
    W = W or img.shape[1]
    kp = np.asarray(kp, np.float32).reshape(-1, 2)
    x1, y1, x2, y2 = box
    px = np.stack([(x1 + kp[:, 0] * (x2 - x1)) * W, (y1 + kp[:, 1] * (y2 - y1)) * H], -1)
    ok = np.isfinite(px).all(-1) & (kp[:, 0] > -0.3) & (kp[:, 0] < 1.3) & (kp[:, 1] > -0.3) & (kp[:, 1] < 1.3)
    for a, b in EDGES:
        if a < len(px) and b < len(px) and ok[a] and ok[b]:
            col = RIGHT if (7 <= a <= 12 or 7 <= b <= 12) and not (a == 1 or b == 1 or a == 4 or b == 4) else LEFT
            cv2.line(img, tuple(int(v) for v in px[a]), tuple(int(v) for v in px[b]), col, th, cv2.LINE_AA)
    for j in np.where(ok)[0]:
        cv2.circle(img, tuple(int(v) for v in px[j]), r, (255, 255, 255), -1, cv2.LINE_AA)
    return img
