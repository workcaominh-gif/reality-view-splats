"""Painter v0 network: a small conditional UNet in TAESD latent space (36 x 64 at 288 x 512), average-velocity output u(z, r, t | conditions).

Inputs of the UNet: z_t (4 ch) concatenated with the Plucker ray map of the requested camera (6 ch) at latent resolution and, with cfg.canvas, the reprojection canvas (6 ch).
Cross-attention context (one token set, learned type + position embeddings, key mask for invalid memory):
  (1) trunk tokens   frozen R3h features of the front clip ending at t (cached, pooled over time groups), Linear -> ctx_dim
  (2) current tokens a small trainable conv encoder on [current front latent, its Plucker rays]
  (3) memory tokens  K retrieved past front frames (+ oracle frame): patchified [latent, Plucker rays in the CURRENT ego frame] + age embedding
Timesteps: sinusoidal embeddings of t and (t - r), summed (as in the MeanFlow reference).
The R3h trunk (`FrozenTrunk`) and TAESD (`Vae`) are frozen and are NOT part of the trainable parameter count; PainterNet.trainable_count() is what is printed."""
import contextlib
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import geom as G

_MATH = [False]


@contextlib.contextmanager
def math_attention():
    """explicit softmax attention (forward-mode AD / torch.func.jvp is not implemented for the fused SDPA kernels of torch 2.x)"""
    _MATH[0] = True
    try:
        yield
    finally:
        _MATH[0] = False


def attention(q, k, v, heads, mask=None):
    B, Nq, C = q.shape
    hd = C // heads
    q, k, v = [x.reshape(x.shape[0], x.shape[1], heads, hd).transpose(1, 2) for x in (q, k, v)]
    if _MATH[0]:
        s = (q @ k.transpose(-1, -2)) * hd ** -0.5
        if mask is not None:
            s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
        o = s.softmax(-1) @ v
    else:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else mask[:, None, None, :])
    return o.transpose(1, 2).reshape(B, Nq, C)


def sincos(x, dim=128):
    half = dim // 2
    dt = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=dt) / half)
    a = x.to(dt)[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


def gn(c):
    return nn.GroupNorm(8, c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, edim):
        super().__init__()
        self.n1, self.c1 = gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(edim, 2 * cout)
        self.n2, self.c2 = gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        sc, sh = self.e(F.silu(e)).chunk(2, 1)
        h = self.n2(h) * (1 + sc[:, :, None, None]) + sh[:, :, None, None]
        return self.skip(x) + self.c2(F.silu(h))


class AttnBlock(nn.Module):
    """[self-attention] + cross-attention to the context + small MLP, on a [B,C,H,W] map"""

    def __init__(self, c, ctx_dim, heads, self_attn):
        super().__init__()
        self.heads, self.self_attn = heads, self_attn
        if self_attn:
            self.ns, self.qkv, self.po = gn(c), nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.nc, self.q, self.kv, self.co = gn(c), nn.Linear(c, c), nn.Linear(ctx_dim, 2 * c), nn.Linear(c, c)
        self.nf, self.f1, self.f2 = nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.Linear(2 * c, c)
        nn.init.zeros_(self.co.weight); nn.init.zeros_(self.co.bias); nn.init.zeros_(self.f2.weight); nn.init.zeros_(self.f2.bias)

    def forward(self, x, ctx, mask):
        B, C, H, W = x.shape
        t = lambda y: y.flatten(2).transpose(1, 2)  # noqa: E731
        if self.self_attn:
            q, k, v = self.qkv(t(self.ns(x))).chunk(3, -1)
            x = x + self.po(attention(q, k, v, self.heads)).transpose(1, 2).reshape(B, C, H, W)
        k, v = self.kv(ctx).chunk(2, -1)
        x = x + self.co(attention(self.q(t(self.nc(x))), k, v, self.heads, mask)).transpose(1, 2).reshape(B, C, H, W)
        y = t(x)
        y = y + self.f2(F.gelu(self.f1(self.nf(y))))
        return y.transpose(1, 2).reshape(B, C, H, W)


class ContextBuilder(nn.Module):
    def __init__(self, cfg, tok_groups):
        super().__init__()
        D, (h, w) = cfg.ctx_dim, cfg.lat_hw
        self.D, self.gh, self.gw, self.g = D, h // 4, w // 4, tok_groups
        self.tn, self.tp = nn.LayerNorm(384), nn.Linear(384, D)
        self.tpos = nn.Parameter(torch.randn(tok_groups * 196, D) * 0.02)
        self.cur = nn.Sequential(nn.Conv2d(10, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 128, 3, 2, 1), nn.SiLU(), nn.Conv2d(128, 128, 3, 2, 1), nn.SiLU(), nn.Conv2d(128, D, 1))
        self.mem = nn.Conv2d(10, D, 4, 4)                                       # patchify (4 x 4 latent cells) of [latent, rays]
        self.gpos = nn.Parameter(torch.randn(self.gh * self.gw, D) * 0.02)       # grid position, shared by cur / memory / oracle frames
        self.age = nn.Sequential(nn.Linear(1, D), nn.SiLU(), nn.Linear(D, D))
        self.ttype = nn.Parameter(torch.randn(4, D) * 0.02)                       # trunk, cur, mem, oracle
        self.out = nn.LayerNorm(D)

    def frames(self, enc, lat, T, K, age):
        """lat [B,N,4,h,w], T [B,N,4,4], K [B,3,3] image K, age [B,N] or None -> tokens [B,N*gh*gw,D]"""
        B, N = lat.shape[:2]
        h, w = lat.shape[-2:]
        Kl = G.latent_K(K)[:, None].expand(-1, N, -1, -1).reshape(B * N, 3, 3)
        ray = G.plucker_map(Kl, T.reshape(B * N, 4, 4), h, w).to(lat.dtype)
        x = enc(torch.cat([lat.reshape(B * N, 4, h, w), ray], 1))               # [B*N,D,gh,gw]
        x = x.flatten(2).transpose(1, 2) + self.gpos
        if age is not None:
            x = x + self.age(age.reshape(B * N, 1).to(x.dtype))[:, None]
        return x.reshape(B, N * self.gh * self.gw, self.D)

    def forward(self, b, mem_idx=None, mem_ok=None, use_oracle=False):
        """b: batch dict on the device. mem_idx [B,K] indices into the bank, mem_ok [B,K]. -> ctx [B,N,D], mask [B,N] (True = may be attended)"""
        B = b["cur"].shape[0]
        dev = b["cur"].device
        ty = self.ttype
        toks, masks = [], []
        t = b["tok"].reshape(B, -1, 384)
        t = self.tp(self.tn(t)) + self.tpos[None, :t.shape[1]] + ty[0]
        toks.append(t); masks.append(torch.ones(B, t.shape[1], dtype=torch.bool, device=dev))
        c = self.frames(self.cur, b["cur"][:, None], b["Tcur"][:, None], b["Kf"], None) + ty[1]
        toks.append(c); masks.append(torch.ones(B, c.shape[1], dtype=torch.bool, device=dev))
        n = self.gh * self.gw
        if mem_idx is not None and mem_idx.shape[1] > 0:
            ix = mem_idx
            lat = torch.gather(b["bank"], 1, ix[:, :, None, None, None].expand(-1, -1, *b["bank"].shape[2:]))
            T = torch.gather(b["bank_T"], 1, ix[:, :, None, None].expand(-1, -1, 4, 4))
            age = torch.gather(b["bank_age"], 1, ix)
            m = self.frames(self.mem, lat, T, b["Kf"], age) + ty[2]
            toks.append(m); masks.append(mem_ok[:, :, None].expand(-1, -1, n).reshape(B, -1))
        if use_oracle:
            o = self.frames(self.mem, b["orc"][:, None], b["orc_T"][:, None], b["Ktgt"], torch.full((B, 1), 0.5, device=dev)) + ty[3]
            toks.append(o); masks.append(b["orc_valid"][:, None].expand(-1, n))
        return self.out(torch.cat(toks, 1)), torch.cat(masks, 1)


class UNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c0, c1, c2 = [int(x) for x in cfg.width.split(",")]
        E, D, H = 256, cfg.ctx_dim, cfg.heads
        self.temb = nn.ModuleList([nn.Sequential(nn.Linear(128, E), nn.SiLU(), nn.Linear(E, E)) for _ in range(2)])
        self.inp = nn.Conv2d(10 + cfg.canvas_ch, c0, 3, padding=1)   # z 4 + rays 6 [+ canvas 4 + valid 1 + age 1 (flat) [+ canvas depth / 80 (depth)]]
        self.e0 = ResBlock(c0, c0, E)
        self.d1 = nn.Conv2d(c0, c1, 3, 2, 1)
        self.e1a, self.a1, self.e1b = ResBlock(c1, c1, E), AttnBlock(c1, D, H, False), ResBlock(c1, c1, E)
        self.d2 = nn.Conv2d(c1, c2, 3, 2, 1)
        self.e2a, self.a2, self.e2b = ResBlock(c2, c2, E), AttnBlock(c2, D, H, True), ResBlock(c2, c2, E)
        self.m1, self.ma, self.m2 = ResBlock(c2, c2, E), AttnBlock(c2, D, H, True), ResBlock(c2, c2, E)
        self.r2a, self.ra2, self.r2b = ResBlock(2 * c2, c2, E), AttnBlock(c2, D, H, True), ResBlock(c2, c2, E)
        self.u1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.r1a, self.ra1, self.r1b = ResBlock(2 * c1, c1, E), AttnBlock(c1, D, H, False), ResBlock(c1, c1, E)
        self.u0 = nn.Conv2d(c1, c0, 3, padding=1)
        self.r0a, self.r0b = ResBlock(2 * c0, c0, E), ResBlock(c0, c0, E)
        self.no, self.out = gn(c0), nn.Conv2d(c0, 4, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode="nearest")

    def forward(self, z, ray, r, t, ctx, mask, canvas=None):
        e = self.temb[0](sincos(t)) + self.temb[1](sincos(t - r))
        h = self.inp(torch.cat([z, ray] if canvas is None else [z, ray, canvas], 1))
        s0 = self.e0(h, e)
        h = self.d1(s0)
        h = self.e1b(self.a1(self.e1a(h, e), ctx, mask), e); s1 = h
        h = self.d2(h)
        h = self.e2b(self.a2(self.e2a(h, e), ctx, mask), e); s2 = h
        h = self.m2(self.ma(self.m1(h, e), ctx, mask), e)
        h = self.r2b(self.ra2(self.r2a(torch.cat([h, s2], 1), e), ctx, mask), e)
        h = self.u1(self.up(h))
        h = self.r1b(self.ra1(self.r1a(torch.cat([h, s1], 1), e), ctx, mask), e)
        h = self.u0(self.up(h))
        h = self.r0b(self.r0a(torch.cat([h, s0], 1), e), e)
        return self.out(F.silu(self.no(h)))


class PainterNet(nn.Module):
    """trainable part of the painter: context builder + UNet. u(z, r, t, cond) with cond from `prepare`"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.ctx = ContextBuilder(cfg, max(8 // cfg.trunk_tpool, 1))
        self.unet = UNet(cfg)

    def trainable_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def prepare(self, b, mem_mode=None, gen=None, cv_drop=False):
        """Retrieval (by --mem) + context tokens + the target's Plucker map. Returns cond dict and the retrieved indices (None for --mem none)."""
        cfg = self.cfg
        mode = mem_mode or cfg.mem
        H, W = cfg.hw
        h, w = cfg.lat_hw
        idx = ok = None
        if mode in ("fov", "oracle", "random") and cfg.k_mem > 0:
            with torch.no_grad():
                sc = G.fov_overlap(b["Ktgt"], b["Ttgt"], b["bank_T"], b["Kf"], H, W)
                idx, ok = G.retrieve(sc, b["bank_valid"], cfg.k_mem, "random" if mode == "random" else "fov", gen)
        ctx, mask = self.ctx(b, idx, ok, use_oracle=mode == "oracle")
        ray = G.plucker_map(G.latent_K(b["Ktgt"]), b["Ttgt"], h, w)
        cond = dict(ctx=ctx, mask=mask, ray=ray)
        if cfg.canvas != "none":
            cond["canvas"] = self.canvas(b, idx, ok, mode == "oracle")
            if cv_drop and cfg.cv_conf and cfg.cv_drop_p > 0:                       # v3: training-time canvas dropout (gan.canvas_dropout)
                from . import gan as GAN
                cond["canvas"] = GAN.canvas_dropout(cond["canvas"], self.cfg, gen)
        return cond, idx

    @torch.no_grad()
    def canvas(self, b, idx, ok, use_oracle):
        """[B,6,h,w] (flat) or [B,7,h,w] (depth: + canvas depth / 80) = reprojected latent (4), valid (1), source age / 8 (1)[, depth][, source type / 2 when cfg.type_ch: 0 none, .5 observed, 1 neighbour]. Constant w.r.t. z, r, t (and the JVP), like the ray map.
        Priority: oracle frame, current front frame, retrieved memory frames newest -> oldest. Invalid memory slots (ok False) contribute nothing."""
        h, w = self.cfg.lat_hw
        B = b["cur"].shape[0]
        dev = b["cur"].device
        Kf, Kt = G.latent_K(b["Kf"].float()), G.latent_K(b["Ktgt"].float())
        depth_mode = self.cfg.canvas == "depth"
        if depth_mode and ("dcur" not in b or "bank_depth" not in b):
            raise RuntimeError("--canvas depth: the batch has no depth (dcur / bank_depth): build the cache with `precompute --only depth --g2-ckpt ...`")
        lats, Ts, Ks, ages, oks, deps, dks, fars = [], [], [], [], [], [], [], []
        if use_oracle:
            lats.append(b["orc"][:, None]); Ts.append(b["orc_T"][:, None]); Ks.append(Kt[:, None]); ages.append(torch.full((B, 1), 0.5, device=dev)); oks.append(b["orc_valid"][:, None].bool())
            deps.append(torch.zeros(B, 1, h, w, device=dev)); dks.append(torch.zeros(B, 1, dtype=torch.bool, device=dev)); fars.append(torch.zeros(B, 1, dtype=torch.bool, device=dev))   # no depth for the oracle frame: ground fallback only
        lats.append(b["cur"][:, None]); Ts.append(b["Tcur"][:, None]); Ks.append(Kf[:, None]); ages.append(torch.zeros(B, 1, device=dev)); oks.append(torch.ones(B, 1, dtype=torch.bool, device=dev))
        if depth_mode:
            deps.append(b["dcur"][:, None].float()); dks.append(torch.ones(B, 1, dtype=torch.bool, device=dev)); fars.append(torch.ones(B, 1, dtype=torch.bool, device=dev))
        if idx is not None and idx.shape[1] > 0:
            order = idx.argsort(1)
            ix = torch.gather(idx, 1, order)                                          # index 0 = newest -> ascending index = newest first
            okk = torch.gather(ok, 1, order)
            lats.append(torch.gather(b["bank"], 1, ix[:, :, None, None, None].expand(-1, -1, *b["bank"].shape[2:])))
            Ts.append(torch.gather(b["bank_T"], 1, ix[:, :, None, None].expand(-1, -1, 4, 4)))
            Ks.append(Kf[:, None].expand(-1, ix.shape[1], -1, -1))
            ages.append(torch.gather(b["bank_age"], 1, ix)); oks.append(okk)
            if depth_mode:
                deps.append(torch.gather(b["bank_depth"], 1, ix[:, :, None, None].expand(-1, -1, h, w)).float()); dks.append(torch.ones_like(okk)); fars.append(torch.zeros_like(okk))
        cf = None
        if depth_mode:
            prefer = torch.zeros(torch.cat(oks, 1).shape[1], dtype=torch.bool, device=dev)
            prefer[1 if use_oracle else 0] = True                                       # the current front frame
            cv = G.depth_canvas(Kt, b["Ttgt"], torch.cat(lats, 1), torch.cat(deps, 1), torch.cat(dks, 1), torch.cat(Ts, 1), torch.cat(Ks, 1), torch.cat(ages, 1), torch.cat(oks, 1), prefer, torch.cat(fars, 1), h, w, self.cfg.ground_z, conf=self.cfg.cv_conf)
            if self.cfg.cv_conf:
                cv, cf = cv
        else:
            r = G.reproject_canvas(Kt, b["Ttgt"], torch.cat(lats, 1), torch.cat(Ts, 1), torch.cat(Ks, 1), torch.cat(ages, 1), torch.cat(oks, 1), h, w, self.cfg.ground_z, conf=self.cfg.cv_conf)
            cv = torch.cat(list(r[:3]), 1)
            if self.cfg.cv_conf:
                cf = r[3] * G.conf_age(r[2] * 8.0) * r[1]                          # geometric x age, 0 where invalid
        if self.cfg.type_ch:
            cv = self.add_neighbours(cv, b, Kt, cf)
        elif cf is not None:
            cv = torch.cat([cv, cf], 1)
        return cv

    def add_neighbours(self, cv, b, Kt, cf=None):
        """canvas [B,6|7,h,w] -> [B,7|8,h,w]: cells with no observed source (valid 0) are filled from the neighbour views b['nbr'] [B,N,4,h,w] (real adjacent camera at t in training, already generated anchors at inference) with the
        rotation-only hypothesis (geom.rot_canvas, the neighbour's own K / pose b['nbr_K'] [B,N,3,3] image K, b['nbr_T'] [B,N,4,4], b['nbr_ok'] [B,N]); neighbours are in priority order (first valid wins).
        Observed sources always win. Appended channel = source type / 2 (0 none, 0.5 observed current / memory, 1.0 neighbour / generated). Neighbour cells: age 0, canvas depth = far (1.0)."""
        h, w = self.cfg.lat_hw
        typ = (cv[:, 4:5] > 0).float()
        nb = b.get("nbr")
        if nb is not None and nb.shape[1] > 0 and "nbr_ok" in b:
            sm, vm = G.rot_canvas(Kt, b["Ttgt"], nb.float(), b["nbr_T"].float(), G.latent_K(b["nbr_K"].float()), b["nbr_ok"].bool(), h, w)
            use = torch.zeros_like(typ)
            fill = torch.zeros_like(cv[:, :4])
            for n in range(nb.shape[1]):
                take = (vm[:, n] > 0) & (typ == 0) & (use == 0)
                fill = torch.where(take, sm[:, n], fill)
                use = torch.maximum(use, take.float())
            cv = torch.cat([torch.where(use > 0, fill, cv[:, :4]), torch.maximum(cv[:, 4:5], use), cv[:, 5:6]] + ([torch.where(use > 0, torch.ones_like(cv[:, 6:7]), cv[:, 6:7])] if cv.shape[1] > 6 else []), 1)
            typ = typ + 2 * use
            if cf is not None:
                cf = torch.where(use > 0, torch.full_like(cf, G.NBR_CONF), cf)         # neighbour / generated source: low confidence
        return torch.cat([cv] + ([cf] if cf is not None else []) + [typ / 2.0], 1)       # channel order: ..., confidence (cfg.cv_conf), source type (LAST, pano.py reads [:, -1])

    def u(self, z, r, t, cond):
        cv = cond.get("canvas")
        return self.unet(z, cond["ray"].to(z.dtype), r, t, cond["ctx"], cond["mask"], None if cv is None else cv.to(z.dtype))


def build_net(cfg, device=None):
    """--arch small: PainterNet; --arch sdturbo: sdturbo.SDTurboNet (stats.json handled here). Same interface (prepare / u / trainable_count)."""
    if getattr(cfg, "arch", "small") == "sdturbo":
        from . import runtime as RT
        if getattr(cfg, "pano_gen", False):
            from .panogen import SDTurboPano
            return SDTurboPano(cfg, RT.load_stats(cfg), device)
        from .sdturbo import SDTurboNet
        return SDTurboNet(cfg, RT.load_stats(cfg), device)
    return PainterNet(cfg)


def count_report(net, vae=None, trunk=None):
    n = lambda ps: sum(p.numel() for p in ps)  # noqa: E731
    if hasattr(net, "count_report"):
        d = net.count_report()
        if vae is not None:
            d["taesd_frozen"] = n(vae.parameters())
        return d
    d = dict(trainable_total=net.trainable_count(), ctx_builder=n(net.ctx.parameters()), unet=n(net.unet.parameters()))
    if vae is not None:
        d["taesd_frozen"] = n(vae.parameters())
    if trunk is not None:
        d["r3h_trunk_frozen"] = n(trunk.parameters())
    return d


# ----------------------------------------------------------------------------- frozen parts

class Vae(nn.Module):
    """TAESD (madebyollin/taesd, diffusers AutoencoderTiny), frozen, fp32. encode: [B,3,H,W] 0..1 -> normalised latent; decode: normalised latent -> [B,3,H,W] ~0..1 (NOT clamped,
    differentiable w.r.t. the latent). stub=True (smoke, no diffusers): an 8x conv stand-in with the same shapes."""

    def __init__(self, taesd_id, stats=None, stub=False):
        super().__init__()
        self.stub = stub
        if stub:
            self.enc = nn.Conv2d(3, 4, 8, 8)
            self.dec = nn.ConvTranspose2d(4, 3, 8, 8)
        else:
            from diffusers import AutoencoderTiny
            self.m = AutoencoderTiny.from_pretrained(taesd_id, torch_dtype=torch.float32)
            sf = float(getattr(self.m.config, "scaling_factor", 1.0))
            if sf != 1.0:
                raise RuntimeError(f"TAESD scaling_factor is {sf}, this code assumes 1.0 (same assumption as eval/fcw/p2)")
        mean, std = (stats["mean"], stats["std"]) if stats else ([0.0] * 4, [1.0] * 4)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 4, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 4, 1, 1), persistent=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def encode(self, img01):
        x = img01.float() * 2 - 1
        z = self.enc(x) if self.stub else self.m.encode(x).latents
        return (z - self.mean) / self.std

    def decode(self, z):
        z = z.float() * self.std + self.mean
        y = self.dec(z) if self.stub else self.m.decode(z).sample
        return (y.float() + 1) / 2


class FrozenTrunk(nn.Module):
    """the R3h trunk of eval/fcw/e2e (Trunk with n_top = 0: everything frozen). Returns tokens pooled over time: [B, 8/tpool, 196, 384]."""

    def __init__(self, ckpt, tpool):
        super().__init__()
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from eval.fcw.e2e.model import Trunk
        self.trunk = Trunk(ckpt, n_top=0)
        self.tpool = tpool
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, video):
        """video [B,16,224,224,3] float 0..255"""
        with torch.no_grad():
            tok, _ = self.trunk(video)
        B = tok.shape[0]
        tok = tok.reshape(B, 8, 196, 384)
        return tok.reshape(B, 8 // self.tpool, self.tpool, 196, 384).mean(2)

    def hash(self):
        from eval.fcw.e2e import runtime as RT
        return RT.fcw_hash(self.trunk.r3)

    def assert_hash(self, expect):
        got = self.hash()
        if got != expect:
            raise SystemExit(f"FATAL: R3h trunk hash {got} != expected {expect} (wrong --r3h file, or the trunk changed)")
        return got
