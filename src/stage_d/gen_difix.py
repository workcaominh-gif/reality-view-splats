"""Stage D part 2: NVIDIA Difix-ref (SD-Turbo, one step) repairs splat chase frames, guided by the real FRONT camera frame as reference.
Colab. Needs work/difix/pipeline_difix.py (github.com/nv-tlabs/Difix3D src/) and HF nvidia/difix_ref.
Per frame: input = splat chase render (rgb_%04d.png), ref = real front frame (frame 15+i of the drive's waymo_val shard), ribbon composited after.
"""
import argparse, glob, json, os, sys, time
import cv2, numpy as np, torch
from PIL import Image
sys.path.insert(0, "work/difix")
import peft.import_utils as _PI; _PI.is_torchao_available = lambda: False; import peft.tuners.lora.torchao as _PT; _PT.is_torchao_available = lambda: False  # an old torchao (gt7) makes peft refuse to import
import diffusers.loaders as _L  # compat shims: Difix remote code targets an older diffusers
from diffusers.loaders import PeftAdapterMixin
class _VAEShim(_L.FromOriginalModelMixin, PeftAdapterMixin): pass  # old remote VAE code expects add_adapter on the VAE
if not hasattr(_L, "FromOriginalVAEMixin"): _L.FromOriginalVAEMixin = _VAEShim
if not hasattr(_L, "FromOriginalControlnetMixin"): _L.FromOriginalControlnetMixin = _L.FromOriginalModelMixin
if not hasattr(_L, "LoraLoaderMixin"): setattr(_L, "LoraLoaderMixin", _L.StableDiffusionLoraLoaderMixin)
import diffusers.models.embeddings as _E, importlib
if not hasattr(_E, "PositionNet"): _E.PositionNet = _E.GLIGENTextBoundingboxProjection
sys.modules["diffusers.models.unet_2d_blocks"] = importlib.import_module("diffusers.models.unets.unet_2d_blocks")
from pipeline_difix import DifixPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--frames", default="data/world_gt/v8/raw_frames/dense_city")
ap.add_argument("--mask_dir", default="data/world_gt/v8/raw_frames/dense_city", help="dir with path_%04d.png ribbon masks")
ap.add_argument("--stem", default="9243656068381062947_1297_428_1317_428"); ap.add_argument("--split", default="waymo_val")
ap.add_argument("--first", type=int, default=15); ap.add_argument("--out", required=True); ap.add_argument("--name", default="difix")
ap.add_argument("--stageA", default="", help="Stage A mp4 (optional panel)"); ap.add_argument("--no_ref", type=int, default=0)
ap.add_argument("--fp32", type=int, default=0); ap.add_argument("--max_frames", type=int, default=0); ap.add_argument("--fps", type=int, default=10)
ap.add_argument("--prompt", default="remove degradation")
ap.add_argument("--t", type=int, default=199, help="Difix timestep (Stage D uses 149)")
ap.add_argument("--temporal", type=int, default=0, help="1: optical-flow warp of the previous output (flow between consecutive INPUT frames, fb-checked) blended in")
ap.add_argument("--w_in", type=float, default=0.6); ap.add_argument("--w_out", type=float, default=0.7)
a = ap.parse_args()
W, H = 1024, 576  # Difix native size

def ribbon(img, m):
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    al = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 2.5)[..., None] * 0.45
    return (img.astype(np.float32) * (1 - al) + np.array([0x3D, 0x8B, 0xFF], np.float32) * al).clip(0, 255).astype(np.uint8)

fs = sorted(glob.glob(os.path.join(a.frames, "rgb_*.png")))
if a.max_frames: fs = fs[:a.max_frames]
d = f"data/world_gt/full/{a.split}/{a.stem}"
off = np.load(d + ".ann.npz", allow_pickle=True)["jpg_off"]; J = open(d + ".jpg", "rb").read()
if os.path.exists(d + ".hr.npz") and os.path.exists(d + ".hr.jpg"):  # HR front sidecar (448x768) gives a sharper reference
    _h = np.load(d + ".hr.npz", allow_pickle=True)
    if "jpg_off_hr" in _h.files:
        off = _h["jpg_off_hr"]; J = open(d + ".hr.jpg", "rb").read(); print("reference: HR front", flush=True)
def real_front(i):
    k = a.first + i
    im = cv2.cvtColor(cv2.imdecode(np.frombuffer(J[off[k]:off[k + 1]], np.uint8), 1), cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)  # 224x384 stored frame -> reference size

pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True)
pipe.to("cuda") if a.fp32 else pipe.to("cuda", torch.float16)
pipe.set_progress_bar_config(disable=True)
ins, refs, outs, masks, t0 = [], [], [], [], time.time()
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
def warp_prev(x, xp, op):
    """previous output warped onto the current frame using DIS flow between the (stable) input frames; validity from a fb check + input agreement"""
    a_, b_ = cv2.cvtColor(xp, cv2.COLOR_RGB2GRAY), cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    fb = dis.calc(b_, a_, None); fa = dis.calc(a_, b_, None)
    mx, my = gx + fb[..., 0], gy + fb[..., 1]
    back = cv2.remap(fa, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e3)
    ok = (np.hypot(fb[..., 0] + back[..., 0], fb[..., 1] + back[..., 1]) < 1.0) & (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
    wi = cv2.remap(xp, mx, my, cv2.INTER_LINEAR)
    ok &= cv2.GaussianBlur(np.abs(wi.astype(np.float32) - x.astype(np.float32)).mean(-1), (0, 0), 3) < 18
    return cv2.remap(op, mx, my, cv2.INTER_LINEAR).astype(np.float32), ok.astype(np.float32)[..., None]
for i, p in enumerate(fs):
    x = cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
    r = real_front(i)
    mp = os.path.join(a.mask_dir, os.path.basename(p).replace("rgb_", "path_"))
    masks.append(cv2.resize(cv2.imread(mp, 0), (W, H)) if os.path.exists(mp) else np.zeros((H, W), np.uint8))
    kw = {} if a.no_ref else {"ref_image": Image.fromarray(r)}
    xin, wo = x, None
    if a.temporal and outs:
        wo, ok = warp_prev(x, ins[-1], outs[-1])
        xin = (x.astype(np.float32) * (1 - a.w_in * ok) + wo * a.w_in * ok).clip(0, 255).astype(np.uint8)
    o = pipe(a.prompt, image=Image.fromarray(xin), num_inference_steps=1, timesteps=[a.t], guidance_scale=0.0, **kw).images[0]
    o = np.array(o.resize((W, H)))
    if wo is not None:
        o = (o.astype(np.float32) * (1 - a.w_out * ok) + wo * a.w_out * ok).clip(0, 255).astype(np.uint8)
    ins.append(x); refs.append(r); outs.append(o)
    if i % 10 == 0: print(i, f"{time.time()-t0:.1f}s mean={o.mean():.1f}", flush=True)

def flick(fr): return float(np.mean([np.abs(fr[k].astype(np.float32) - fr[k - 1].astype(np.float32)).mean() for k in range(1, len(fr))]))
fin = [ribbon(o, m) for o, m in zip(outs, masks)]
res = dict(t=a.t, temporal=a.temporal, frames=len(fs), flicker_splat=flick(ins), flicker_difix=flick(outs), flicker_real_front=flick(refs), sec=time.time() - t0, no_ref=a.no_ref)
print(res)
os.makedirs(a.out, exist_ok=True)
def write(path, frames):
    w = cv2.VideoWriter("/tmp/_d.mp4", cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (frames[0].shape[1], frames[0].shape[0]))
    for fr in frames: w.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    w.release()
    os.system(f"ffmpeg -y -loglevel error -i /tmp/_d.mp4 -c:v libx264 -pix_fmt yuv420p -crf 20 {path}")
sm = lambda f: cv2.resize(f, (768, 432), interpolation=cv2.INTER_AREA)
write(f"{a.out}/{a.name}.mp4", fin)
spl = [sm(ribbon(x, m)) for x, m in zip(ins, masks)]
if a.stageA and os.path.exists(a.stageA):  # 3-way: splat | Stage A | Difix
    c = cv2.VideoCapture(a.stageA); A = []
    while True:
        ok, f = c.read()
        if not ok: break
        A.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (768, 432)))
    write(f"{a.out}/{a.name}_3way.mp4", [np.concatenate([s, A[min(k, len(A) - 1)], sm(o)], 1) for k, (s, o) in enumerate(zip(spl, fin))])
else:  # 3-way: splat | Difix | real front camera
    write(f"{a.out}/{a.name}_3way.mp4", [np.concatenate([s, sm(o), sm(r)], 1) for s, o, r in zip(spl, fin, refs)])
Image.fromarray(np.concatenate([spl[len(fs) // 2], sm(fin[len(fs) // 2]), sm(refs[len(fs) // 2])], 1)).save(f"{a.out}/{a.name}_mid.png")
json.dump(res, open(f"{a.out}/{a.name}_metrics.json", "w"))
