"""Geometry sources for the scene memory.

  V75   : the v7.5 bundle (VideoMAEv2 ViT-S trunk + private depth / speed / path3 / horizon / focal heads), run on 16-frame windows (10 fps) like
          eval/fcw/hydra/reality_view.py. Its depth head is METRIC (log metres) but only 28x48 (stride 8 of the 224x384 model frame, centre 3:2 crop).
  DAV2  : Depth Anything V2 Small (depth-anything/Depth-Anything-V2-Small-hf): sharp full-frame RELATIVE inverse depth, no metric scale.
  align : per keyframe, DAV2's inverse depth is fitted to V75's metric inverse depth over the crop region (robust least squares, a*d+b), so the memory
          gets DAV2's edges with V75's metric scale. If the fit is bad (a<=0 or low correlation) V75's own depth is used instead (upsampled), and the
          fallback is recorded.
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import geom as G


def load_v75(ckpt, hydra_dir, dev):
    """same as gt_eval.load_ema for a v7.5 bundle, without gt_eval's data dependencies"""
    os.environ.update(WORLD_V7="1", INPUT_SCALE="2", S4="1", FOCAL_HEAD="1")
    sys.path.insert(0, hydra_dir)
    import v75_heads
    import world as W
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    st = ck.get("ema") or ck["model"]
    model = W.World(W.build_encoder(None, hydra_dir))
    own = model.state_dict()
    st = {k: (v.float() if v.dtype.is_floating_point else v) for k, v in st.items() if k in own and v.shape == own[k].shape}
    miss = [k for k in own if k not in st]
    model.load_state_dict(st, strict=False)
    assert "v75" in ck, "not a v7.5 bundle"
    model = v75_heads.attach(model.to(dev), ck["v75"], dev)
    print(f"[v75] loaded, {len(miss)} params not in checkpoint (new heads at init)", flush=True)
    return model.to(dev).eval(), W


def model_frame(frame720):
    """1280x720 RGB uint8 -> 224x384 model frame (centre 3:2 crop, 384x256 area-resize, rows 16..240) as video_frames(fit='crop') does."""
    h, w = frame720.shape[:2]
    cw = min(w, int(h * 1.5))
    x0 = (w - cw) // 2
    c = frame720[:, x0:x0 + cw]
    return cv2.resize(c, (384, 256), interpolation=cv2.INTER_AREA)[16:240]


@torch.no_grad()
def run_v75(model, W, window, dev):
    """window: uint8 [16,224,384,3] -> dict(depth [28,48] metres, focal (fu/W of the model frame), horizon, speed, path3 [5,2] (fwd, right))"""
    x = W.prep_video(torch.from_numpy(window[None]).to(dev), train=False)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        o = model(x)
    return dict(depth=o["depth"][0].float().exp().cpu().numpy(), focal=float(o["focal"][0].float()), horizon=float(o["horizon"][0].float()),
                speed=float(o["speed"][0].float()), path3=o["path3"][0].float().cpu().numpy())


class DepthAnything:
    def __init__(self, dev, repo="depth-anything/Depth-Anything-V2-Small-hf"):
        from transformers import AutoModelForDepthEstimation
        self.m = AutoModelForDepthEstimation.from_pretrained(repo, torch_dtype=torch.float16).to(dev).eval()
        self.dev = dev
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb_work):
        """rgb uint8 [288,512,3] -> relative inverse depth [288,512] (bigger = nearer), float32 on cpu numpy"""
        x = torch.from_numpy(rgb_work).to(self.dev).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, size=(294, 518), mode="bilinear", align_corners=False)
        d = self.m(pixel_values=((x - self.mean) / self.std).half()).predicted_depth[None].float()
        d = F.interpolate(d, size=(G.H, G.W), mode="bilinear", align_corners=False)[0, 0]
        return d.cpu().numpy()


def v75_depth_on_work(depth28x48):
    """28x48 metric depth of the model frame -> [288,512] map in the working frame (NaN outside the 3:2 crop), bilinear in log depth."""
    ld = torch.from_numpy(np.log(depth28x48))[None, None]
    up = F.interpolate(ld, size=(224, 384), mode="bilinear", align_corners=False)[0, 0]                  # model-frame pixels
    s = G.CROP_S
    x0, y0 = int(round(G.CROP_X0)), int(round(16 * s))
    wh, ww = int(round(224 * s)), int(round(384 * s))                                                    # 252 x 432
    big = F.interpolate(up[None, None], size=(wh, ww), mode="bilinear", align_corners=False)[0, 0].exp().numpy()
    out = np.full((G.H, G.W), np.nan, np.float32)
    out[y0:y0 + wh, x0:x0 + ww] = big
    return out


def align(rel_inv, d75_work, zmax=80.0):
    """fit 1/z = a*rel_inv + b to V75's metric inverse depth over the crop. Returns metric depth [H,W] (inf-ish for sky) and diagnostics."""
    m = np.isfinite(d75_work)
    x, y = rel_inv[m], 1.0 / d75_work[m]
    sel = np.arange(0, len(x), 7)
    xs, ys = x[sel], y[sel]
    A = np.stack([xs, np.ones_like(xs)], 1)
    coef = np.linalg.lstsq(A, ys, rcond=None)[0]
    for _ in range(2):                                                                                    # one robust re-fit without the outliers
        r = A @ coef - ys
        k = np.abs(r) < 2.0 * (np.std(r) + 1e-9)
        coef = np.linalg.lstsq(A[k], ys[k], rcond=None)[0]
    pred = A @ coef
    corr = float(np.corrcoef(pred, ys)[0, 1]) if len(xs) > 10 else 0.0
    rel = float(np.mean(np.abs(1 / np.maximum(pred, 1e-3) - 1 / ys) / (1 / ys)))
    ok = coef[0] > 0 and corr > 0.6
    info = dict(a=float(coef[0]), b=float(coef[1]), corr_inv=corr, absrel_vs_v75=rel, used="dav2+v75scale" if ok else "v75_only")
    if not ok:
        fill = d75_work.copy()
        return np.where(np.isfinite(fill), fill, np.nan), info
    inv = coef[0] * rel_inv + coef[1]
    z = 1.0 / np.maximum(inv, 1.0 / zmax)
    z[inv < 1.0 / zmax] = np.nan                                                                         # sky / beyond range -> no Gaussians
    return z.astype(np.float32), info
