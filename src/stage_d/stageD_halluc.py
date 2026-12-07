"""How often does the redraw invent vehicles? A COCO detector (torchvision Faster R-CNN v2) runs on chase-view frames; every Waymo ground-truth
vehicle box at that drive frame (moving AND parked, all labelled objects of class vehicle) is projected into the same chase camera. A detection
is 'supported' when its centre lies in a projected GT box grown by 30 % + 16 px, or IoU > 0.1; else 'invented'. Only detections at least 28 px
tall at 720p (roughly within 40 m, where Waymo labels are complete) count.

  python stageD_halluc.py --stem STEM --src VIDEO_OR_DIR --start DRIVE_FRAME_OF_FRAME_0 --cam stageD|bank --name NAME --out JSON [--every 5]
cam stageD = smoothed yaw-only chase pose (stageD_gen.py), bank = the camera rides with the raw ego pose (v8_scene.chase_cams).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stageD_fit as S  # noqa: E402
from stageD_render import look_at, smooth  # noqa: E402
from stageD_report import read_frames  # noqa: E402

VEH = {3, 4, 6, 8}                                     # COCO car, motorcycle, bus, truck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True); ap.add_argument("--src", required=True); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--cam", default="stageD", choices=["stageD", "bank"]); ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--every", type=int, default=5); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--score", type=float, default=0.6); ap.add_argument("--min_h", type=float, default=28)
    a = ap.parse_args()
    import torchvision
    det = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT").cuda().eval()
    D = S.Drive(a.stem, "cuda", use_hr=False)
    frames = read_frames(a.src, n=a.n)
    p = np.deg2rad(22.0)
    pos_l = np.array([-12.0, 0.0, 6.5])
    V_l = look_at(pos_l, pos_l + 30 * np.array([np.cos(p), 0.0, -np.sin(p)]))
    yaw_s = smooth(np.unwrap(np.arctan2(D.Pw[:, 1, 0], D.Pw[:, 0, 0])), 2.0)
    pos_s = smooth(D.Pw[:, :3, 3], 1.0)
    n_det = n_inv = n_fr = 0
    per = []
    ex = None
    for i in range(0, len(frames), a.every):
        fr = a.start + i
        if fr >= D.N:
            break
        img = frames[i]
        h, w = img.shape[:2]
        s720 = 720.0 / h
        f = 0.5 * w
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        if a.cam == "stageD":
            Ty = np.eye(4)
            Ty[:3, :3], Ty[:3, 3] = S.rz(yaw_s[fr]), pos_s[fr]
            V = V_l @ np.linalg.inv(Ty)
        else:
            V = V_l @ np.linalg.inv(D.Pw[fr])
        gts = []
        for r in D.rows(fr):
            if int(r[2]) != 1:
                continue
            cor = S.box_corners_v(r[4], r[5], r[6], r[7], r[8], r[9], r[10])
            Pw = cor @ D.Pw[fr][:3, :3].T + D.Pw[fr][:3, 3]
            Pc = Pw @ V[:3, :3].T + V[:3, 3]
            Pc = Pc[Pc[:, 2] > 0.5]
            if len(Pc) < 2:
                continue
            uv = np.stack([K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2], K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2]], -1)
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            if x1 < 0 or y1 < 0 or x0 > w or y0 > h:
                continue
            gw, gh = x1 - x0, y1 - y0
            gts.append((x0 - 0.15 * gw - 16, y0 - 0.15 * gh - 16, x1 + 0.15 * gw + 16, y1 + 0.15 * gh + 16, x0, y0, x1, y1))
        with torch.no_grad():
            t = torch.as_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), device="cuda").permute(2, 0, 1).float() / 255
            o = det([t])[0]
        inv_boxes = []
        for b, l, sc in zip(o["boxes"].cpu().numpy(), o["labels"].cpu().numpy(), o["scores"].cpu().numpy()):
            if sc < a.score or int(l) not in VEH or (b[3] - b[1]) * s720 < a.min_h:
                continue
            n_det += 1
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            ok = False
            for g in gts:
                if g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                    ok = True
                    break
                ix = max(0, min(b[2], g[6]) - max(b[0], g[4])) * max(0, min(b[3], g[7]) - max(b[1], g[5]))
                un = (b[2] - b[0]) * (b[3] - b[1]) + (g[6] - g[4]) * (g[7] - g[5]) - ix
                if un > 0 and ix / un > 0.1:
                    ok = True
                    break
            if not ok:
                n_inv += 1
                inv_boxes.append(b)
        n_fr += 1
        per.append(dict(frame=fr, gt=len(gts), invented=len(inv_boxes)))
        if inv_boxes and (ex is None or len(inv_boxes) > ex[0]):
            vis = img.copy()
            for g in gts:
                cv2.rectangle(vis, (int(g[4]), int(g[5])), (int(g[6]), int(g[7])), (0, 255, 0), 2)
            for b in inv_boxes:
                cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
            ex = (len(inv_boxes), vis)
    res = dict(name=a.name, frames_checked=n_fr, detections=n_det, invented=n_inv,
               invented_per_frame=round(n_inv / max(n_fr, 1), 3), invented_frac=round(n_inv / max(n_det, 1), 3), per_frame=per)
    js = json.load(open(a.out)) if os.path.exists(a.out) else {}
    js[a.name] = res
    json.dump(js, open(a.out, "w"), indent=1)
    if ex is not None:
        cv2.imwrite(a.out.replace(".json", f"_{a.name}_example.jpg"), ex[1])
    print(json.dumps({k: v for k, v in res.items() if k != "per_frame"}), flush=True)


if __name__ == "__main__":
    main()
