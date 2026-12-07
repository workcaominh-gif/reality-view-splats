"""v7.5 private readout heads (design C: camera-conditioned) on the FROZEN v7 ep18 trunk, and the loader that attaches them to a World model.

 pooled heads (speed, path3, horizon, roll, decel, motion): MLP on [z (896) normalised, K features normalised]; K = fx/W fy/H cx/W cy/H skew skew
 path (optional conv variant): conv on the 14x24 fusion map f + per-cell rays + K features
 dense heads: depth = private copy of up / tower / depth (v7.3); objects (vel, dims, fut3d) = per-cell MLP on the stride-4 detection map dd + per-location rays + K features
 K at inference = the v7.2 focal head's own estimate (square pixels, centred principal point); at training the exact K' of the augmented view, with log-normal noise.
 attach(model, bundle["v75"]) swaps model.forward for one that runs the trunk and then overwrites the outputs of the private heads (no other module is touched).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as Fn

import world as W

SC_MOTION = torch.tensor([10, 3, 1, 0.1, 0.1, 0.3])
GH, GW = 56, 96                                    # stride-4 detection grid of the 224x384 frame


def kvec(K):
    K = K.view(-1, 3, 3)
    return torch.stack([K[:, 0, 0] / W.W_IN, K[:, 1, 1] / W.H_IN, K[:, 0, 2] / W.W_IN, K[:, 1, 2] / W.H_IN, K[:, 0, 1] / W.W_IN, K[:, 1, 0] / W.H_IN], 1)


def est_K(f):
    """f [B] = fu / W of the input frame (the focal head) -> K [B,3,3] in the 224x384 frame (edge convention, square pixels, centred)."""
    B = f.shape[0]
    K = torch.zeros(B, 3, 3, device=f.device, dtype=torch.float32)
    fx = f.float() * W.W_IN
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = fx, fx, W.W_IN / 2, W.H_IN / 2, 1.0
    return K


def rays_grid(K, gh, gw, stride):
    K = K.float().view(-1, 3, 3)
    jj, ii = torch.meshgrid(torch.arange(gh, device=K.device), torch.arange(gw, device=K.device), indexing="ij")
    pts = torch.stack([(ii.float() + 0.5) * stride, (jj.float() + 0.5) * stride, torch.ones(gh, gw, device=K.device)], 0).reshape(3, -1)
    r = torch.linalg.inv(K) @ pts
    return (r[:, :2] / r[:, 2:3]).reshape(-1, 2, gh, gw)


def cell_rays(K, x, y, stride=4):
    """rays of arbitrary cells: K [N,3,3], x / y [N] cell indices -> [N,2]"""
    pts = torch.stack([(x.float() + 0.5) * stride, (y.float() + 0.5) * stride, torch.ones_like(x, dtype=torch.float32)], -1)
    r = (torch.linalg.inv(K.float()) @ pts[..., None])[..., 0]
    return r[:, :2] / r[:, 2:3]


class Pooled(nn.Module):
    def __init__(self, kind, din=896, hidden=256, deep=False):
        super().__init__()
        self.kind = kind
        dout = {"speed": 1, "path3": 10, "horizon": 1, "roll": 1, "decel": 1, "motion": 6}[kind]
        h = hidden * (2 if kind == "motion" else 1)
        layers = [nn.Linear(din + 6, h), nn.GELU()] + ([nn.Linear(h, h), nn.GELU()] if deep or kind == "motion" else []) + [nn.Linear(h, dout)]
        self.net = nn.Sequential(*layers)
        for n in ("zm", "zs", "km", "ks"):
            self.register_buffer(n, torch.zeros(din if n[0] == "z" else 6) + (1 if n[1] == "s" else 0))

    def forward(self, z, K, raw=False):
        x = torch.cat([(z.float() - self.zm) / self.zs, (kvec(K.float()) - self.km) / self.ks], 1)
        o = self.net(x)
        if raw:
            return o
        k = self.kind
        if k == "speed":
            return Fn.softplus(o[:, 0]) * 10.0
        if k == "decel":
            return Fn.softplus(o[:, 0]) * 2.0
        if k == "path3":
            return o.reshape(-1, 5, 2) * 10.0
        if k == "horizon":
            return 0.5 + 0.25 * o[:, 0]
        if k == "roll":
            return 0.1 * o[:, 0]
        return o * SC_MOTION.to(o.device)


class PathConv(nn.Module):
    """path3 from the 28x48 fusion map (stride 8; 14x24 for INPUT_SCALE=1) + rays + K features; two stride-2 convs -> 7x12"""
    def __init__(self, cin=384, width=128):
        super().__init__()
        self.kind = "path3"
        self.c1 = nn.Sequential(nn.Conv2d(cin + 2, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.c2 = nn.Sequential(nn.Conv2d(width, width, 3, stride=2, padding=1), nn.GroupNorm(8, width), nn.GELU(), nn.Conv2d(width, width, 3, stride=2, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(width * 7 * 12 + 6, 256), nn.GELU(), nn.Linear(256, 10))
        for n in ("km", "ks"):
            self.register_buffer(n, torch.zeros(6) + (1 if n == "ks" else 0))

    def forward(self, f, K):
        r = rays_grid(K, f.shape[-2], f.shape[-1], W.W_IN / f.shape[-1]).to(f.dtype)
        h = self.c2(self.c1(torch.cat([f, r], 1)))
        return self.mlp(torch.cat([h.flatten(1), (kvec(K.float()) - self.km) / self.ks], 1).float()).reshape(-1, 5, 2) * 10.0


class ObjHead(nn.Module):
    """per-cell readout of vel (3), log dims (3), fut3d (6) from dd [C] + rays (2) + K features (6)"""
    def __init__(self, cin=128, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cin + 8, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 12))
        self.register_buffer("dm", torch.zeros(cin)); self.register_buffer("ds", torch.ones(cin))
        self.register_buffer("km", torch.zeros(6)); self.register_buffer("ks", torch.ones(6))

    def prep(self, feat, rays, kv):
        return torch.cat([(feat.float() - self.dm) / self.ds, rays.float(), (kv - self.km) / self.ks], -1)

    def cells(self, feat, rays, kv):
        return self.net(self.prep(feat, rays, kv))

    def forward(self, dd, K):
        B, C, h, w = dd.shape
        r = rays_grid(K, h, w, 4).permute(0, 2, 3, 1)
        kv = ((kvec(K.float()) - self.km) / self.ks)[:, None, None, :].expand(B, h, w, 6)
        x = torch.cat([(dd.float().permute(0, 2, 3, 1) - self.dm) / self.ds, r, kv], -1)
        o = self.net(x).permute(0, 3, 1, 2)
        return dict(vel=o[:, 0:3], dims=o[:, 3:6], fut3d=o[:, 6:12])


class PDepth(nn.Module):
    """same code as v73_depth_head.PDepth"""
    def __init__(self, model):
        super().__init__()
        self.up, self.tower, self.depth = copy.deepcopy(model.up).float(), copy.deepcopy(model.tower).float(), copy.deepcopy(model.depth).float()

    def forward(self, f):
        dep = self.depth(self.tower(self.up(f)))[:, 0]
        if W.RES != 1.0:
            dep = Fn.interpolate(dep[:, None], size=(28, 48), mode="bilinear", align_corners=False)[:, 0]
        return dep


class Bundle(nn.Module):
    """cfg = dict(pooled={name: dict(kind, conv, deep)}, obj=dict(cin, use=[vel, dims, fut3d]) | None, brake_cal=[[a, b] x3] | None)"""
    def __init__(self, model, cfg):
        super().__init__()
        self.cfg = cfg
        self.depth = PDepth(model)
        self.focal = copy.deepcopy(model.focal).float()
        self.pooled = nn.ModuleDict()
        for n, c in cfg["pooled"].items():
            self.pooled[n] = PathConv() if c.get("conv") else Pooled(c["kind"], deep=c.get("deep", False))
        self.obj = ObjHead(cfg["obj"]["cin"]) if cfg.get("obj") else None
        bc = cfg.get("brake_cal")
        self.register_buffer("bcal", torch.tensor(bc if bc else [[1.0, 0.0]] * 3, dtype=torch.float32))

    @torch.no_grad()
    def override(self, model, out, f, dd):
        sp = model.spat(f).float()                          # inside the caller's autocast, exactly as the trunk computes lat_z
        with torch.autocast(device_type=f.device.type, enabled=False):
            f32 = f.float()
            z = torch.cat([sp, f32.mean((2, 3))], -1)
            foc = self.focal(z)[:, 0].float().clamp(-1.5, 1.5).exp()
            K = est_K(foc)
            out = dict(out)
            out["focal"] = foc
            out["depth"] = self.depth(f32)
            if "motion" in self.pooled:
                out["motion_trunk"] = out["motion"]                       # the trunk's own ep18 motion head stays available (phone-video fallback)
            for n, h in self.pooled.items():
                out[n] = h(f32, K) if self.cfg["pooled"][n].get("conv") else h(z, K)
            if "path3" in self.pooled:
                out["path3"] = out["path3"]
            if self.obj is not None:
                o = self.obj(dd.float(), K)
                for k in self.cfg["obj"]["use"]:
                    out[k] = o[k]
            if self.cfg.get("brake_cal") is not None:
                out["brake"] = self.bcal[:, 0] * out["brake"].float() + self.bcal[:, 1]
        return out


def attach(model, v75, dev):
    """model = World with trunk weights loaded; v75 = bundle['v75'] = dict(cfg, state, manifest)."""
    b = Bundle(model, v75["cfg"])
    b.load_state_dict(v75["state"])
    b.to(dev).eval().requires_grad_(False)
    cap = {}
    model.t_fuse.register_forward_hook(lambda m, i, o: cap.__setitem__("f", o))
    model.obj.register_forward_pre_hook(lambda m, a: cap.__setitem__("dd", a[0]))
    trunk_forward = model.forward
    model.v75 = b
    model.v75_manifest = v75.get("manifest")

    def forward(x, *a, **k):
        out = trunk_forward(x, *a, **k)
        return b.override(model, out, cap["f"], cap["dd"])
    model.forward = forward
    return model
