"""G2 depth head (eval/fcw/e2e) as a frozen depth predictor for the painter's depth canvas. Used by precompute.py --only depth.

The painter feeds the trunk the same 16-frame clip (8 fps, nearest keyframe) it already uses for the token cache (data.trunk_indices / data.trunk_frame), and the G2 stem the last frame at the 224 x 384 hr frame
(data.g2_frame), K = geom.g2_K4(native front K): exactly eval/fcw/e2e/data.py NuscDS.__getitem__. Output: forward depth z in metres [B,gh,gw] on the G2 grid (geometry convention: geom.py, section "depth")."""
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def load_g2(g2_ckpt, r3h, device):
    """build E2E exactly like eval/fcw/e2e/evaluate.py main() (stage / grid / n_top from the checkpoint, EMA weights preferred) -> model (eval, no grad), meta dict"""
    from eval.fcw.e2e import model as EM
    from eval.fcw.e2e import runtime as ERT
    if not Path(g2_ckpt).exists():
        raise SystemExit(f"FATAL: --g2-ckpt {g2_ckpt} does not exist")
    ck = ERT.load_ckpt(g2_ckpt)
    cd = ck["cfg"]
    stage, grid = int(cd["stage"]), cd["grid"]
    n_top = cd.get("n_top", 0) or (2 if stage == 2 else 0)
    model = EM.E2E(r3h, n_top=n_top, grid=grid).to(device)
    sd = ck["ema"] or ck["model"]
    ERT.load_trainable(model, {"new": sd["new"], **({"top": sd["top"]} if "top" in sd else {})})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dict(g2_ckpt=str(g2_ckpt), g2_ckpt_sha1=file_sha1(g2_ckpt), step=int(ck["step"]), stage=stage, grid=grid, n_top=n_top, weights="ema" if ck["ema"] else "raw")


@torch.no_grad()
def predict_depth(model, video, src, K4):
    """video float 0..255 [B,16,224,224,3], src float 0..1 [B,3,224,384], K4 [B,4] -> forward depth [B,gh,gw] (m)"""
    return model(video, src, K4, with_gs=True)["gs"]["depth"].float()
