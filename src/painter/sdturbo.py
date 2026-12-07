"""--arch sdturbo: the painter's generator is the PRETRAINED one-step SD-Turbo UNet (frozen) + LoRA, conditioned on the painter's canvas. (v1, CPU-smoke only, nothing trained.)

Why: the from-scratch small UNet smears; renderings through a pretrained diffusion model did not smear (their weakness was unfaithfulness). LoRA + a faithful, canvas-conditioned input keeps the scene.
Reused from eval/fcw/p2/models.py UNCHANGED: `stub_parts` (smoke), `load_sd_parts` (real SD-Turbo UNet + scheduler constants + cached fixed prompt embedding + gradient checkpointing), `inject_lora` (own LoRA,
no peft; the same LORA_PATTERNS), `pad_to`/`crop`, `amp_dtype_for`. Model ids / rank / t_step / prompt come from p2's Cfg defaults (see config.py), not retyped.

Latent convention (state of the facts, as p2 does it): SD-Turbo's native latent is the SD VAE latent (diffusers scaling_factor 0.18215 already applied inside the pipeline). TAESD (`madebyollin/taesd`, diffusers AutoencoderTiny,
scaling_factor 1.0) approximates THE SAME (scaled) latent space, and p2 runs the SD-Turbo UNet directly on TAESD latents with scaling factor 1.0 (p2/models.py `SDRenderer`; checked at load). We do exactly that:
UNet latent space == RAW TAESD latent. The painter normalises latents per channel with stats.json (z_norm = (z_raw - mean) / std, runtime.build_vae / model.Vae). At the boundary of this module:
    canvas latent  : normalised -> raw  (z_raw = z_norm * std + mean)  -> UNet input
    UNet output x0 : raw -> normalised  (z_norm = (z_raw - mean) / std) -> returned as  u = z1 - x0_norm   (so sample_one_step = z1 - u = x0_norm)
Without stats.json (smoke) mean 0 / std 1 (identity).
The UNet is run ONCE at timestep `t_step` (999); the canvas latent is presented as if it were the noisy latent at t_step (p2 default noise_strength 0, pix2pix-turbo style); x0 is recovered from the eps / v prediction with the
scheduler's alpha_cumprod exactly as p2 does (fp32).
Conditioning: input = [canvas latent (4 ch; invalid cells replaced by noise)] + extra channels through the SAME mechanism as p2 `--cond concat` (extra zero-initialised conv_in input channels, so training starts from the
unmodified SD-Turbo behaviour): [valid, age, (depth), (confidence), (source type) = the rest of the canvas] + the 6 Plucker ray channels of the target camera = cfg.canvas_ch + 2 channels, fed DIRECTLY (they are already at latent
resolution; p2's 8x-downsampling CondEnc is not needed).
Noise in unseen regions: the generator noise z (N(0,I) in normalised space, the `z1` of sample_one_step) fills the cells the canvas has no content for (valid = 0, also cells removed by canvas dropout), after conversion to raw
space. That is where the stochastic generation happens; observed cells carry the canvas.
NOT used in v1: the painter's cross-attention context (trunk tokens, current tokens, memory tokens). SD-Turbo cross-attends to a fixed prompt embedding (p2: computed once, cached in <out>/prompt_emb.pt, text encoder freed).
Memory reaches this arch ONLY through the canvas (retrieval still runs in `prepare`, to build the canvas).
Trainable: LoRA (A/B of every wrapped layer) + the whole new `conv_in` (fp32). Everything else frozen. state_dict() / load_state_dict() / EMA / checkpoints contain ONLY the trainable tensors (the 865 M frozen base is
re-created from Hugging Face at start, never copied into checkpoints or EMA)."""
from types import SimpleNamespace

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model as M


class _NullCtx(nn.Module):
    """stand-in for ContextBuilder: this arch does not use the cross-attention context"""

    def forward(self, b, mem_idx=None, mem_ok=None, use_oracle=False):
        return None, None


def p2_cfg(cfg, out_dir=None):
    """the attributes eval/fcw/p2/models.py reads, taken from the painter cfg"""
    return SimpleNamespace(sd_id=cfg.sd_id, taesd_id=cfg.taesd_id, cond="concat", cn_id="", grad_ckpt=cfg.grad_ckpt, prompt=cfg.prompt, prompt_emb=cfg.prompt_emb,
                           lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha, t_step=cfg.sd_t_step, amp=cfg.amp, base_dtype=cfg.base_dtype, smoke=cfg.smoke, out=out_dir or cfg.out)


class SDTurboNet(M.PainterNet):
    """drop-in for PainterNet: prepare() (retrieval + canvas + rays) is inherited, u(z, r, t, cond) = z - x0 with x0 the one-step SD-Turbo(+LoRA) output in the painter's normalised latent space. r, t are ignored."""

    ray_ch = 6                                                              # conditioning channels after the canvas (Plucker rays); the panorama subclass uses 5
    wrap_pad = 0                                                            # horizontal circular padding (cells per side) of the UNet input; the panorama subclass sets it

    def __init__(self, cfg, stats=None, device=None):
        nn.Module.__init__(self)
        from eval.fcw.p2 import models as P2
        self.P2 = P2
        self.cfg = cfg
        if cfg.canvas == "none":
            raise SystemExit("FATAL: --arch sdturbo needs --canvas flat|depth (the canvas is its image input)")
        self.ctx = _NullCtx()
        dev = device or ("cuda" if torch.cuda.is_available() and not cfg.smoke else "cpu")
        pc = p2_cfg(cfg)
        self.amp_dtype, self.amp_name = P2.amp_dtype_for(pc, dev)
        if cfg.smoke:
            parts, base_dt = P2.stub_parts(pc), torch.float32
        else:
            base_dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[cfg.base_dtype] if cfg.base_dtype != "auto" else (self.amp_dtype or torch.float32)
            parts = P2.load_sd_parts(pc, cfg.out, dev, base_dt)
        self.unet = parts["unet"]
        self.register_buffer("emb", parts["emb"], persistent=False)
        self.ab, self.pred_type, self.t_step = float(parts["ab"]), parts["pred_type"], cfg.sd_t_step
        for p in self.unet.parameters():
            p.requires_grad_(False)
        self.n_extra = cfg.canvas_ch - 4 + self.ray_ch + cfg.occ_ch + cfg.prev_ch                                     # canvas channels without the latent (4) + 6 ray channels
        old = self.unet.conv_in
        new = nn.Conv2d(old.in_channels + self.n_extra, old.out_channels, old.kernel_size, old.stride, old.padding)
        with torch.no_grad():
            new.weight.zero_(); new.weight[:, :old.in_channels] = old.weight.float(); new.bias.copy_(old.bias.float())
        self.unet.conv_in = new                                              # fp32, trainable, zero-init on the extra channels (p2 --cond concat)
        self.lora_layers = P2.inject_lora(self.unet, cfg.lora_rank, cfg.lora_alpha)
        if self.lora_layers == 0:
            raise RuntimeError("LoRA wrapped 0 layers: the module-name patterns do not match this UNet (p2.models.LORA_PATTERNS)")
        mean, std = (stats["mean"], stats["std"]) if stats else ([0.0] * 4, [1.0] * 4)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 4, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 4, 1, 1), persistent=False)

    # ---- latent convention at the boundary
    def to_raw(self, z_norm):
        return z_norm.float() * self.std + self.mean

    def to_norm(self, z_raw):
        return (z_raw.float() - self.mean) / self.std

    # ---- trainable-only state (checkpoint / EMA / resume)
    def trainable_names(self):
        return [n for n, p in self.named_parameters() if p.requires_grad]

    def state_dict(self, *a, **kw):
        own = dict(self.named_parameters())
        return {n: own[n].detach() for n in self.trainable_names()}

    def load_state_dict(self, sd, strict=True, **kw):
        own = dict(self.named_parameters())
        want = set(self.trainable_names())
        if set(sd) != want:
            raise RuntimeError(f"checkpoint keys differ from the model's trainable keys (--arch sdturbo; LoRA rank / canvas flags must match): missing {sorted(want - set(sd))[:4]} unexpected {sorted(set(sd) - want)[:4]}")
        with torch.no_grad():
            for n, v in sd.items():
                if own[n].shape != v.shape:
                    raise RuntimeError(f"shape mismatch for {n}: {tuple(v.shape)} in the checkpoint, {tuple(own[n].shape)} in the model (canvas flags --canvas / --nbr-p / --cv-conf differ?)")
                own[n].copy_(v.to(own[n].device, own[n].dtype))
        return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def prepare(self, b, mem_mode=None, gen=None, cv_drop=False):
        cond, idx = super().prepare(b, mem_mode, gen, cv_drop)
        if self.cfg.occ_ch:
            from . import occ_cond as OC
            cond["occ"] = OC.cond_from_batch(self.cfg, b, "pinhole")
        return cond, idx

    # ---- generator
    def u(self, z, r, t, cond):
        cv, ray = cond["canvas"], cond["ray"]
        B = z.shape[0]
        valid = cv[:, 4:5] > 0
        zc = torch.where(valid, self.to_raw(cv[:, :4]), self.to_raw(z))      # canvas latent where observed, the generator noise (in raw space) elsewhere
        extra = torch.cat([cv[:, 4:], ray] + ([cond["occ"]] if self.cfg.occ_ch else []) + ([cond["prev"]] if self.cfg.prev_ch else []), 1).float()
        x = torch.cat([zc, extra], 1)
        if self.wrap_pad:
            x = F.pad(x, (self.wrap_pad, self.wrap_pad, 0, 0), mode="circular")      # wrap-around: the left and right edges of a 360 deg pano are neighbours
        x, pads = self.P2.pad_to(x, 8)                                       # latent rows 36 -> 40 (every UNet level an integer size; p2: 288 -> 320 px)
        on = self.amp_dtype is not None and x.device.type == "cuda"
        udt = next(self.unet.parameters()).dtype
        tt = torch.full((B,), self.t_step, device=x.device, dtype=torch.long)
        with torch.autocast(device_type="cuda", dtype=self.amp_dtype or torch.float16, enabled=on):
            eps = self.unet(x, tt, encoder_hidden_states=self.emb.expand(B, -1, -1).to(udt)).sample
        zin = x[:, :4].float()
        eps = eps.float()
        ab = self.ab
        if self.pred_type == "v_prediction":
            x0 = math.sqrt(ab) * zin - math.sqrt(1 - ab) * eps
        else:
            x0 = (zin - math.sqrt(1 - ab) * eps) / math.sqrt(ab)
        x0 = self.P2.crop(x0, pads)
        if self.wrap_pad:
            x0 = x0[..., self.wrap_pad:x0.shape[-1] - self.wrap_pad]
        return z - self.to_norm(x0)

    def count_report(self):
        n = lambda ps: sum(p.numel() for p in ps)  # noqa: E731
        lora = n(p for k, p in self.unet.named_parameters() if (".A." in k or ".B." in k) and p.requires_grad)
        return dict(arch="sdturbo", trainable_total=self.trainable_count(), lora=lora, conv_in=n(self.unet.conv_in.parameters()), conv_in_in_channels=self.unet.conv_in.in_channels,
                    extra_input_channels=self.n_extra, lora_layers_wrapped=self.lora_layers, unet_frozen=n(p for p in self.unet.parameters() if not p.requires_grad),
                    amp=self.amp_name, pred_type=self.pred_type, t_step=self.t_step, ctx_unused=True)
