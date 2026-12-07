"""N-way side-by-side of frame streams with per-stream flicker (raw: mean abs difference of consecutive frames; comp: motion-compensated, see stageD_report.flicker_comp; RGB levels at 640x360).

  python stageD_compare.py --out X.mp4 --stream "label|SRC|START" --stream ... [--n 183]
SRC is a frame folder (rgb_*.png / *.png) or a video; START is the first frame used from it (aligns different drive-frame offsets).
Writes X.mp4, X_mid.png and X_metrics.json.
"""
import argparse
import json

import cv2
import numpy as np

from stageD_report import encode, fit16x9, flicker, flicker_comp, label, read_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--stream", action="append", required=True); ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    S = []
    for s in a.stream:
        lab, src, st = s.split("|")
        fr = [fit16x9(f, 640, 360) for f in read_frames(src, start=int(st), n=a.n or None)]
        S.append((lab, fr))
    n = min(len(f) for _, f in S)
    m = {lab: dict(raw=round(flicker(fr[:n]), 3), comp=round(flicker_comp(fr[:n]), 3)) for lab, fr in S}
    m["frames"] = n
    rows = [np.concatenate([label(fr[i], f"{lab}  (flicker comp {m[lab]['comp']:.2f})") for lab, fr in S], 1) for i in range(n)]
    encode(rows, a.out, crf=22)
    cv2.imwrite(a.out.replace(".mp4", "_mid.png"), rows[n // 2])
    json.dump(m, open(a.out.replace(".mp4", "_metrics.json"), "w"), indent=1)
    print(json.dumps(m))


if __name__ == "__main__":
    main()
