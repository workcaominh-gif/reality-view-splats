"""Diagnostic: lift ONE keyframe into the memory and render it (a) at the same camera pose, (b) 0.1 s / 0.2 s later with straight-line motion at the v7.5 speed.
LPIPS vs the real frames separates 'depth / splat quality' (a) from 'pose / scale error' (b)."""
import sys
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_src as DS  # noqa: E402
import geom as G  # noqa: E402
from render import render_gs  # noqa: E402
from run_proto import read_frames  # noqa: E402
from scene_memory import GaussianMemory  # noqa: E402

video, i = sys.argv[1], int(sys.argv[2])
dev = "cuda"
raw = read_frames(video, 0, 6)
work = [cv2.resize(f, (G.W, G.H), interpolation=cv2.INTER_AREA) for f in raw]
mfr = np.stack([DS.model_frame(f) for f in raw])
model, W = DS.load_v75("work/r6/ckpt/v7_5.pt", "work/r6/hydra", dev)
da = DS.DepthAnything(dev)
o = DS.run_v75(model, W, mfr[i - 15:i + 1], dev)
f_model = o["focal"] * 384.0
Kw = G.model_to_work_K(f_model)
pitch = G.pitch_from_horizon(o["horizon"], f_model)
d75 = DS.v75_depth_on_work(o["depth"])
z, info = DS.align(da(work[i]), d75)
print("align", info, "speed", o["speed"], "f", Kw[0, 0], "pitch", np.degrees(pitch))
lp = lpips.LPIPS(net="alex").to(dev)
t = lambda x: torch.from_numpy(x).to(dev).permute(2, 0, 1)[None].float() / 127.5 - 1
for name, depth in (("dav2+v75scale", z), ("v75_only", d75)):
    zz = depth.copy()
    zz[int(0.9 * G.H):] = np.nan
    T0 = G.dashcam_T_world_cam((0, 0, 0), pitch)
    P, col, foot, _ = G.unproject(zz, Kw, T0, work[i], stride=1, foot_mul=0.5)
    mem = GaussianMemory(dev, voxel=0.05)
    mem.update(P, col, foot, 0, (0, 0), cam=None)
    for k in (0, 1, 2):
        T = G.dashcam_T_world_cam((o["speed"] * 0.1 * k, 0, 0), pitch)
        rgb, _, _ = render_gs(mem, "raw", Kw, T, G.H, G.W)
        im = (rgb.clamp(0, 1) * 255).byte().cpu().numpy()
        cv2.imwrite(f"work/r6/out/diag_{name}_{k}.png", cv2.cvtColor(np.hstack([work[i + k], im]), cv2.COLOR_RGB2BGR))
        print(name, "shift", k, "frames: LPIPS vs real", float(lp(t(im), t(work[i + k]))), flush=True)
