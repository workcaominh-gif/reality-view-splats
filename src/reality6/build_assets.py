#!/usr/bin/env python
"""Merge run metrics + realism eval into webui/media/reality6/summary.json (video name, caption, HTML tables) for webui/reality3d.html.
Usage: python build_assets.py --run out_dir --out webui/media/reality6 --video name.mp4 --gpu-price 0.414"""
import argparse
import json
from pathlib import Path


def tbl(head, rows):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table class="res"><tr>{h}</tr>{b}</table></div>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--video-w", type=int, default=1536)
    ap.add_argument("--video-h", type=int, default=340)
    ap.add_argument("--verdict", default="")
    ap.add_argument("--caption-extra", default="")
    a = ap.parse_args()
    run = Path(a.run)
    M = {t: json.loads((run / f"{t}_metrics.json").read_text()) for t in ("q1", "road") if (run / f"{t}_metrics.json").exists()}
    R = json.loads((run / "realism.json").read_text()) if (run / "realism.json").exists() else None
    q = M["q1"]
    pf = q["per_frame_ms"]
    stage_rows = []
    names = [("v75_heads", "v7.5 heads (depth, speed, path), per keyframe"), ("dav2", "Depth Anything V2 Small, per keyframe"), ("depth_align", "scale alignment, per keyframe"),
             ("odometry", "visual odometry"), ("memory_update", "memory update, per keyframe"), ("render_raw", "render, raw colours"), ("render_fix", "render, fixed colours"),
             ("warp_prev", "warp previous output"), ("fixer", "photoreal fixer, per call"), ("write_back", "write back into the memory"), ("post", "ribbon overlay and copy to CPU")]
    for k, lab in names:
        s = q["stage_ms"].get(k)
        if s:
            stage_rows.append([lab, f"{s['mean']:.1f}", f"{s['p50']:.1f}", s["n"]])
    html = "<h3>Speed on one RTX 4090 (288&times;512 output, fixer working at %dx)</h3>" % q.get("up", 2)
    html += tbl(["Stage", "mean ms", "median ms", "calls"], stage_rows)
    html += f"<p class='cap'>Whole pipeline per 10 fps frame: <b>{q['pipeline_ms_per_frame']:.0f} ms = {q['fps_without_depth']:.1f} fps</b> without the depth models, <b>{q['fps_with_depth']:.1f} fps</b> with them (depth runs only on every 2nd frame). The fixer ran on {q['fixer_calls']} frames and was skipped on {q['fixer_skipped']}.</p>"
    fl = [[t, *[f"{M[t]['flicker'][p]['static_chase']:.4f}" if 'static_chase' in M[t]['flicker'][p] else "-" for p in ("real", "splat", "photo")]] for t in M]
    html += "<h3>Temporal flicker</h3>" + tbl(["Clip", "real camera", "splat only", "photoreal"], fl)
    html += "<p class='cap'>Mean absolute difference between consecutive frames (0 to 1) while the chase camera is not orbiting. The real camera's own value is what genuine motion costs; lower than that for the generated panels means smoother, not necessarily better.</p>"
    if R:
        rr = []
        for k, v in R["configs"].items():
            rr.append([k, f"{v['lpips_mean']:.3f}", f"{v['kid_clip']:.4f}", "-" if v.get("orbit_kid_clip") is None else f"{v['orbit_kid_clip']:.4f}", "-" if not v["fixer_fps"] else f"{v['fixer_fps']:.0f}"])
        html += f"<h3>Realism per fixer setting ({R['n_views']} held-out views at the original viewpoint, {R.get('n_orbit_views', 0)} orbit views)</h3>"
        html += tbl(["Setting (up = working scale, s = strength)", "LPIPS vs real (lower = closer)", "KID, original view", "KID, orbit views vs real frames", "fixer fps"], rr)
        html += "<p class='cap'>Held-out = frames that were not put into the memory (odd frames and every 5th keyframe); the memory is rendered at their real camera pose. LPIPS compares with the real frame. KID uses CLIP ViT-B/32 features between the set of renders and the set of real frames (a small-sample stand-in for FID). At the original viewpoint the splat render is the real camera re-projected, so it is a hard baseline; orbit views have no real frame, so only the set-level KID applies.</p>"
    S = dict(video=a.video, video_w=a.video_w, video_h=a.video_h, tables_html=html, verdict_html=a.verdict,
             caption_html=f"<h3>Real camera | splat only | photoreal, 288&times;512</h3><p>Left: the drive. Middle: the Gaussian scene memory seen by a chase camera, colours back-projected from the camera, with the predicted path as the blue ribbon. Right: the same render turned photoreal by a one-step SD-Turbo fixer with a depth ControlNet. Partway through, the chase camera orbits to show the scene is 3-D. Measured on one RTX 4090: {q['fps_without_depth']:.0f} fps for the pipeline, {q['fps_with_depth']:.0f} fps including the depth models. {a.caption_extra}</p>",
             metrics=M, realism=R)
    (Path(a.out) / "summary.json").write_text(json.dumps(S, indent=1))
    print("wrote summary.json")


if __name__ == "__main__":
    main()
