"""Photoreal generative re-render ("fixer") for the Phase 6 prototype: ONE (optionally two) denoising step(s) of SD-Turbo, image-to-image. Delivered size 288x512; internal working size up x that (default 2 = 576x1024) because
SD-Turbo at 288x512 gave blurry painterly output (fixer_probe.py: plain 288x512 vs 2x).

  render (splat view, RGB) --TAESD encoder--> latent --add noise at t = strength*999 (fixed noise tensor = temporal stability)--> SD-Turbo UNet
       + ControlNet(depth, thibaud/controlnet-sd21-depth-diffusers) fed with the splat render's own depth (geometry stays put)
       --x0 prediction--> TAESD decoder --> photoreal frame.
  Temporal conditioning: where the previous OUTPUT, warped into the new view with the render's depth, is valid, it is blended into the img2img input
  (`prev_mix`), so appearance (road texture, paint colour) carries over from frame to frame; holes / newly seen regions come only from the render + prompt.
Models: stabilityai/sd-turbo (UNet, text encoder), madebyollin/taesd (tiny VAE), thibaud/controlnet-sd21-depth-diffusers (ControlNet). All ungated.
The 288-row image is reflect-padded to 320 rows so every UNet level has an integer size; the padding is cropped after decoding.
"""
import torch
import torch.nn.functional as F

PROMPT = "real dashcam photo, Ho Chi Minh City street, motorbikes, cars, overcast daylight"
NEG = "illustration, cartoon, render, clean, empty, painting, flat colours"
PAD = 16


class Fixer:
    def __init__(self, dev="cuda", strength=0.2, steps=1, control=True, control_scale=0.9, prev_mix=0.5, seed=0, dtype=torch.float16, prompt=PROMPT, neg_prompt=NEG, cfg=1.0, up=2,
                 sd="stabilityai/sd-turbo", cn_id="thibaud/controlnet-sd21-depth-diffusers", vae_id="madebyollin/taesd"):
        from diffusers import AutoencoderTiny, ControlNetModel, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
        self.dev, self.dtype = dev, dtype
        self.strength, self.steps, self.control, self.control_scale, self.prev_mix, self.cfg, self.up = strength, steps, control, control_scale, prev_mix, cfg, up

        def load(cls, repo, **kw):
            try:
                return cls.from_pretrained(repo, torch_dtype=dtype, variant="fp16", **kw)
            except Exception:
                return cls.from_pretrained(repo, torch_dtype=dtype, **kw)
        self.unet = load(UNet2DConditionModel, sd, subfolder="unet").to(dev).eval()
        te = load(CLIPTextModel, sd, subfolder="text_encoder").to(dev).eval()
        tok = CLIPTokenizer.from_pretrained(sd, subfolder="tokenizer")
        self.vae = AutoencoderTiny.from_pretrained(vae_id, torch_dtype=dtype).to(dev).eval()
        self.cn = self._load_cn(ControlNetModel, cn_id, dtype).to(dev).eval() if control else None
        sch = DDPMScheduler.from_pretrained(sd, subfolder="scheduler")
        self.pred_type = sch.config.prediction_type
        self.ab = sch.alphas_cumprod.to(dev, torch.float32)
        with torch.no_grad():
            ids = tok(prompt, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev)
            self.emb = te(ids)[0].to(dtype)
            nids = tok(neg_prompt, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev)
            self.emb_neg = te(nids)[0].to(dtype)
        del te
        self.seed, self._eps = seed, {}

    def noise(self, k, lh, lw):
        """fixed noise tensor for step k at latent size (lh, lw): the same noise every frame = temporal stability"""
        if (k, lh, lw) not in self._eps:
            g = torch.Generator(device="cpu").manual_seed(self.seed + 1000 * k)
            self._eps[(k, lh, lw)] = torch.randn(1, 4, lh, lw, generator=g).to(self.dev, self.dtype)
        return self._eps[(k, lh, lw)]

    @staticmethod
    def _load_cn(cls, cn_id, dtype, cache="work/r6/cn_safetensors"):
        """The depth ControlNet repo only ships a pickled .bin. diffusers reads it with torch.load(weights_only=True) (tensors only, no code execution); we convert
        it ONCE to safetensors on the box and every later run loads the safetensors copy."""
        import os
        if os.path.isdir(cache):
            return cls.from_pretrained(cache, torch_dtype=dtype, use_safetensors=True)
        m = cls.from_pretrained(cn_id, torch_dtype=dtype)
        m.save_pretrained(cache, safe_serialization=True)
        return m

    @staticmethod
    def depth_to_control(depth, alpha):
        """splat render depth [h,w] (m) -> 3-channel MiDaS-style relative inverse depth in 0..1 (near = white), holes = far (black)."""
        inv = torch.where(alpha > 0.3, 1.0 / depth.clamp(min=0.5), torch.zeros_like(depth))
        v = inv[alpha > 0.3]
        if v.numel() < 50:
            return torch.zeros(1, 3, *depth.shape, device=depth.device)
        lo, hi = torch.quantile(v, 0.02), torch.quantile(v, 0.98)
        d = ((inv - lo) / (hi - lo + 1e-6)).clamp(0, 1) * (alpha > 0.3)
        return d[None, None].repeat(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, render, depth, alpha, prev_warp=None, prev_valid=None, strength=None, steps=None, prev_mix=None, cfg=None, up=None):
        """render [h,w,3] float 0..1 (cuda); depth, alpha [h,w]; prev_warp/prev_valid from render.warp_prev. -> photoreal [h,w,3] float 0..1"""
        strength = self.strength if strength is None else strength
        steps = self.steps if steps is None else steps
        pm = self.prev_mix if prev_mix is None else prev_mix
        cfg = self.cfg if cfg is None else cfg
        up = self.up if up is None else up
        h0, w0 = render.shape[:2]
        x = render
        if prev_warp is not None and pm > 0:
            m = prev_valid[..., None].float() * pm
            x = x * (1 - m) + prev_warp * m
        x = x.permute(2, 0, 1)[None]
        cond = self.depth_to_control(depth, alpha) if self.control else None
        if up != 1:                                                # internal working resolution up x larger (SD-Turbo is much better at ~512-1024 px than at 288x512)
            x = F.interpolate(x, scale_factor=up, mode="bicubic", align_corners=False).clamp(0, 1)
            if cond is not None:
                cond = F.interpolate(cond, scale_factor=up, mode="bilinear", align_corners=False)
        x = F.pad(x, (0, 0, PAD, PAD), mode="reflect") * 2 - 1
        if cond is not None:
            cond = F.pad(cond, (0, 0, PAD, PAD), mode="reflect")
        z0 = self.vae.encode(x.to(self.dtype)).latents
        t = int(round(strength * 999))
        z0_hat = None
        for k in range(steps):
            ab = self.ab[t]
            zt = (ab.sqrt() * (z0 if k == 0 else z0_hat) + (1 - ab).sqrt() * self.noise(k, z0.shape[-2], z0.shape[-1])).to(self.dtype)
            tt = torch.tensor([t], device=self.dev)
            use_cfg = cfg > 1.0
            emb = torch.cat([self.emb_neg, self.emb]) if use_cfg else self.emb
            zin, tin = (torch.cat([zt, zt]), torch.cat([tt, tt])) if use_cfg else (zt, tt)
            if self.cn is not None:
                cc = cond.to(self.dtype)
                down, mid = self.cn(zin, tin, encoder_hidden_states=emb, controlnet_cond=torch.cat([cc, cc]) if use_cfg else cc, conditioning_scale=self.control_scale, return_dict=False)
                o = self.unet(zin, tin, encoder_hidden_states=emb, down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
            else:
                o = self.unet(zin, tin, encoder_hidden_states=emb).sample
            if use_cfg:                                            # negative prompt via classifier-free guidance (doubles the UNet cost)
                on, oc = o.chunk(2)
                o = on + cfg * (oc - on)
            zf, of = zt.float(), o.float()
            if self.pred_type == "v_prediction":
                z0_hat = ab.sqrt() * zf - (1 - ab).sqrt() * of
            else:
                z0_hat = (zf - (1 - ab).sqrt() * of) / ab.sqrt()
            t = max(int(t * 0.5), 1)
        img = self.vae.decode(z0_hat.to(self.dtype)).sample.float()
        img = ((img.clamp(-1, 1) + 1) / 2)[0].permute(1, 2, 0)
        img = img[PAD:-PAD].permute(2, 0, 1)[None]
        if up != 1:                                                # delivered at the original 288x512: area average of the generated detail
            img = F.interpolate(img, size=(h0, w0), mode="area")
        return img[0].permute(1, 2, 0)
