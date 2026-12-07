#!/usr/bin/env python
"""Compose the demo: for each clip, 3 panels side by side (real camera | splat-only | photoreal), 288x512 each, titles on top, an English caption strip below.
Clips are concatenated. Usage: python make_video.py --clip q1:out/q1 --clip highway:out/highway --metrics out/q1/q1_metrics.json --out demo.mp4 [--realism out/realism.json]"""
import argparse
import json
import subprocess
import sys

import cv2
import numpy as np


def read(path):
    cap = cv2.VideoCapture(str(path))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return fr


def bar(w, h, text, size=0.5, color=(235, 235, 235), bg=(18, 18, 22), lines=None):
    img = np.full((h, w, 3), bg, np.uint8)
    for k, t in enumerate(lines or [text]):
        cv2.putText(img, t, (8, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="append", required=True, help="label:dir  (dir holds <tag>_real/splat/photo.mp4, tag = label)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--caption", nargs="+", required=True, help="caption lines drawn under the video")
    ap.add_argument("--labels", nargs=3, default=["real camera", "splat only (back-projected colours)", "photoreal (SD-Turbo 1-step + depth ControlNet)"])
    a = ap.parse_args()
    out_frames = []
    for spec in a.clip:
        lab, d = spec.split(":")
        P = [read(f"{d}/{lab}_{k}.mp4") for k in ("real", "splat", "photo")]
        n = min(len(p) for p in P)
        for i in range(n):
            top = np.concatenate([bar(512, 24, t, 0.45) for t in a.labels], 1)
            row = np.concatenate([cv2.resize(p[i], (512, 288)) for p in P], 1)
            row[:, 511:513] = 255
            row[:, 1023:1025] = 255
            cap = bar(1536, 18 * len(a.caption) + 10, "", 0.5, lines=a.caption)
            out_frames.append(np.concatenate([top, row, cap], 0))
    h, w = out_frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "18",
                          "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    for f in out_frames:
        p.stdin.write(np.ascontiguousarray(f[: h - h % 2, : w - w % 2]).tobytes())
    p.stdin.close()
    p.wait()
    print("wrote", a.out, len(out_frames) / 10, "s")


if __name__ == "__main__":
    main()
