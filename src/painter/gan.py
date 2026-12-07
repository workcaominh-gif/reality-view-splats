"""Painter v3 (`--obj gan1`): ONE-STEP generator trained with L1 + LPIPS + adversarial loss (pix2pix-turbo-style recipe at small scale) + canvas dropout. All new code lives here;
train.py / meanflow.py / runtime.py / model.py only call into it (see README "v3").

Generator: the existing UNet at the FIXED time inputs (r, t) = (0, 1): G(z1, cond) = z1 - u(z1, 0, 1) with z1 ~ N(0, I) (identical to meanflow.sample_one_step, so every sampler / evaluate / pano / yaw_video path works unchanged).
Losses on every step (fp32):
  (i)   L1 in the normalised latent space (weight --w-lat-l1), masked by b["emask"] when present
  (ii)  L1 (--w-l1) + LPIPS (--w-lpips, net vgg) on the TAESD-decoded image vs the target RGB
  (iii) after --gan-start: hinge adversarial loss (--gan-weight) from a discriminator on the DECODED image
Validity mask (optional b["emask"], latent resolution [B,1,h,w] or [B,h,w], 1 = valid): the latent L1 is a masked mean; for the image losses and D the invalid pixels of BOTH the generated and the target image are replaced by the
generator's own output detached (`composite`), so they carry no gradient and no loss. A batch without emask = everything valid.
Discriminator (Projected-GAN / vision-aided style): frozen pretrained feature pyramid + small trainable heads (conv3x3 (spectral norm) -> LeakyReLU -> conv1x1 (spectral norm)) giving patch logits per feature level.
  lpips_vgg    : the VGG16 pyramid (relu1_2 .. relu5_3, 64/128/256/512/512 ch) of the LPIPS(net='vgg') object already built for the perceptual loss (no new download). Reads `lp.scaling_layer` and `lp.net` (lpips package attributes,
                 written from memory of the package source: UNVERIFIED on this Mac where lpips is not installed; fails loudly with a message if they are missing).
  dinov2_vits14: timm `vit_small_patch14_dinov2.lvd142m` features of blocks 3/6/9/11 via forward_intermediates (UNVERIFIED API / weight name, needs a download on first use; fails loudly).
Conditional discrimination: NOT used (v1). No R1 / augmentation. Hinge: D = mean(relu(1 - D(real))) + mean(relu(1 + D(fake))), G = -mean(D(fake)), each averaged over the patch logits of a level and then over levels."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import meanflow as MF


# ----------------------------------------------------------------------------- sampling (the one-step path used by meanflow.sample for gan1)
def sample(net, cond, shape, device, gen=None):
    return MF.sample_one_step(net, cond, shape, device, gen)


# ----------------------------------------------------------------------------- masks
def lat_mask(b, like):
    """b['emask'] (the one validity-mask name, shared with the elevated pseudo-target code in data.py / meanflow.py / evaluate.py; 1 = valid latent cell) -> float [B,1,h,w] matching `like`, or None when absent"""
    m = b.get("emask") if isinstance(b, dict) else None
    if m is None:
        return None
    m = m.float()
    if m.ndim == 3:
        m = m[:, None]
    return m.to(like.device)


def masked_l1(a, b, m=None):
    """mean |a - b| over valid positions (m [B,1,h,w] broadcast over channels); plain mean when m is None. Zero gradient outside the mask."""
    if m is None:
        return (a - b).abs().mean()
    num = ((a - b).abs() * m).sum()
    den = m.sum() * a.shape[1] if a.ndim == 4 else m.sum()
    return num / den.clamp(min=1.0)


def img_mask(m, hw):
    return None if m is None else F.interpolate(m, size=hw, mode="nearest")


def composite(x, own, mi):
    """x with its invalid pixels (mi == 0) replaced by `own` (the generator's own output, detached)"""
    return x if mi is None else torch.where(mi > 0.5, x, own.detach())


# ----------------------------------------------------------------------------- discriminator
class LpipsVGGFeatures:
    """frozen VGG16 pyramid of an lpips.LPIPS(net='vgg') object. Not an nn.Module on purpose: its weights are not part of D's state_dict (they are the frozen LPIPS weights)."""
    chans = (64, 128, 256, 512, 512)

    def __init__(self, lp):
        if not (hasattr(lp, "net") and hasattr(lp, "scaling_layer")):
            raise RuntimeError("--disc-backbone lpips_vgg needs a real lpips.LPIPS(net='vgg') object (attributes .net and .scaling_layer): the LPIPS package is missing or has a different layout")
        self.lp = lp

    def __call__(self, x01):
        x = self.lp.scaling_layer(x01 * 2 - 1)
        return list(self.lp.net(x))


class DinoFeatures:
    """timm DINOv2 ViT-S/14 intermediate features (frozen). UNVERIFIED API; fails loudly."""
    chans = (384, 384, 384, 384)

    def __init__(self, device):
        try:
            import timm
            self.m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).to(device).eval().requires_grad_(False)
            self.fi = self.m.forward_intermediates
        except Exception as e:                                           # noqa: BLE001
            raise SystemExit(f"FATAL: --disc-backbone dinov2_vits14 could not be loaded ({type(e).__name__}: {e}); use --disc-backbone lpips_vgg") from e
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, x01):
        H, W = x01.shape[-2:]
        x = F.interpolate(x01, size=(max(14, H // 14 * 14), max(14, W // 14 * 14)), mode="bilinear", align_corners=False)
        return list(self.fi((x - self.mean) / self.std, indices=[3, 6, 9, 11], output_fmt="NCHW", intermediates_only=True))


class StubFeatures(nn.Module):
    """smoke only (no pretrained weights available): fixed random conv pyramid with the same interface"""
    chans = (8, 16)

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():                                   # deterministic stand-in weights (a real backbone is pretrained, i.e. identical across runs)
            torch.manual_seed(1234)
            self.c1, self.c2 = nn.Conv2d(3, 8, 3, 2, 1), nn.Conv2d(8, 16, 3, 2, 1)
        self.requires_grad_(False)

    def __call__(self, x01):
        a = F.relu(self.c1(x01 * 2 - 1))
        return [a, F.relu(self.c2(a))]


class Discriminator(nn.Module):
    """trainable heads on a frozen feature pyramid; forward(img01 [B,3,H,W]) -> list of patch logits [B,1,h_l,w_l]"""

    def __init__(self, feats, ch=128):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.heads = nn.ModuleList([nn.Sequential(sn(nn.Conv2d(c, ch, 3, padding=1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(ch, 1, 1))) for c in feats.chans])
        self._feats = [feats]                                           # list: keeps the (frozen) backbone out of D's parameters / state_dict / device moves

    def forward(self, img):
        fs = self._feats[0](img.float())
        return [h(f.float()) for h, f in zip(self.heads, fs)]


def build_disc(cfg, lp, device):
    if cfg.disc_backbone == "lpips_vgg":
        feats = LpipsVGGFeatures(lp) if not cfg.smoke or hasattr(lp, "net") else StubFeatures().to(device)
    else:
        feats = DinoFeatures(device)
    return Discriminator(feats, cfg.d_ch).to(device).train()


def build_disc_opt(D, cfg):
    return torch.optim.Adam(D.parameters(), lr=cfg.d_lr, betas=(cfg.d_beta1, cfg.d_beta2))


def d_hinge(real, fake):
    """D loss over lists of patch logits -> (loss, mean real logit, mean fake logit)"""
    loss = sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for r, f in zip(real, fake)) / len(real)
    return loss, float(sum(r.mean() for r in real) / len(real)), float(sum(f.mean() for f in fake) / len(fake))


def g_hinge(fake):
    return -sum(f.mean() for f in fake) / len(fake)


# ----------------------------------------------------------------------------- generator losses
def image_losses(z0, b, vae, lp, cfg):
    """z0 = generated normalised latent [B,4,h,w]. -> (loss without the adversarial term, logs, img [B,3,H,W] with grad (invalid pixels detached), gt_c [B,3,H,W] (invalid pixels = img.detach()))"""
    x = b["tgt"]
    m = lat_mask(b, x)
    l_lat = masked_l1(z0, x, m)
    img = vae.decode(z0)
    gt = b["tgt_rgb"].permute(0, 3, 1, 2).float() / 255.0
    mi = img_mask(m, img.shape[-2:])
    if "elev" in b:                                                      # elevated samples: tgt_rgb is zeros (the pseudo RGB is not stored) -> NO pixel-space loss / D for them at all
        real = (b["elev"] == 0).float().view(-1, 1, 1, 1).to(img.device)
        mi = real.expand(-1, 1, *img.shape[-2:]) if mi is None else mi * real
    gt_c = composite(gt, img, mi)
    img = composite(img, img, mi)                                        # invalid pixels: detached copy of the generator's own output (no gradient from LPIPS / D there)
    l1 = masked_l1(img, gt_c, mi)
    lpv = lp(img * 2 - 1, gt_c * 2 - 1).mean()
    loss = cfg.w_lat_l1 * l_lat + cfg.w_l1 * l1 + cfg.w_lpips * lpv
    return loss, dict(g_lat_l1=float(l_lat), aux_l1=float(l1), aux_lpips=float(lpv)), img, gt_c


def gan1_g_loss(net, D, cond, b, vae, lp, cfg, device, adv_on):
    """-> (loss, logs, img_fake [B,3,H,W] (with grad), gt_c). Latent L1 + decoded L1 + LPIPS (+ adversarial hinge on the decoded image when adv_on)."""
    z0 = sample(net, cond, b["tgt"].shape, device)
    loss, logs, img, gt_c = image_losses(z0, b, vae, lp, cfg)
    if cfg.w_layout > 0 and "occ" in cond:
        from . import occ_cond as OC
        loss = loss + OC.layout_loss(z0, b["tgt"], lat_mask(b, z0), cond["occ"], cfg)
    if adv_on:
        D.requires_grad_(False)
        adv = g_hinge(D(img))
        D.requires_grad_(True)
        loss = loss + cfg.gan_weight * adv
        logs["g_adv"] = float(adv)
    return loss, logs, img, gt_c


def d_step(D, opt_d, img_fake, gt_c, clip=None):
    """one discriminator update on (real = gt_c, fake = img_fake.detach()). -> logs"""
    real_l, fake_l = D(gt_c.detach()), D(img_fake.detach())
    loss, r, f = d_hinge(real_l, fake_l)
    opt_d.zero_grad(set_to_none=True)
    loss.backward()
    if clip:
        torch.nn.utils.clip_grad_norm_(D.parameters(), clip)
    opt_d.step()
    return dict(d_loss=float(loss), d_real=r, d_fake=f)


# ----------------------------------------------------------------------------- canvas dropout
def canvas_layout(cfg):
    """channel indices of the canvas: latent 0:4, valid 4, age 5, [depth 6 (depth canvas)], conf, [type = last]"""
    base = 7 if cfg.canvas == "depth" else 6
    return dict(valid=4, age=5, conf=base, type=(base + 1 if cfg.type_ch else None))


def live_mask(cv, cfg):
    """cells filled from the LIVE front frame: valid, source age 0, and (when the type channel exists) not a neighbour cell (type 1.0). Neighbours have age 0 too, hence the type test."""
    L = canvas_layout(cfg)
    live = (cv[:, L["valid"]:L["valid"] + 1] > 0) & (cv[:, L["age"]:L["age"] + 1] < 1e-6)
    if L["type"] is not None:
        live = live & (cv[:, L["type"]:L["type"] + 1] < 0.75)
    return live


def canvas_dropout(cv, cfg, gen=None):
    """training-time canvas dropout on the final canvas [B,C,h,w] (needs --cv-conf).
    (a) per sample with probability cv_drop_p: draw thr ~ U(0, cv_keep_conf) and zero (ALL channels, so valid = 0) the valid cells whose confidence < thr;
    (b) per sample with probability cv_drop_all_p: zero every valid cell that is NOT from the live frame.
    Live-frame cells with confidence >= cv_keep_conf are never dropped (thr < cv_keep_conf for (a); live cells are exempt in (b))."""
    L = canvas_layout(cfg)
    B = cv.shape[0]
    r = torch.rand(B, 3, device=cv.device, generator=gen)
    thr = (r[:, 1] * cfg.cv_keep_conf).view(B, 1, 1, 1)
    conf = cv[:, L["conf"]:L["conf"] + 1]
    valid = cv[:, L["valid"]:L["valid"] + 1] > 0
    live = live_mask(cv, cfg)
    drop = (r[:, 0] < cfg.cv_drop_p).view(B, 1, 1, 1) & (conf < thr) & valid
    drop = drop | ((r[:, 2] < cfg.cv_drop_all_p).view(B, 1, 1, 1) & valid & ~live)
    drop = drop & ~(live & (conf >= cfg.cv_keep_conf))
    return cv * (~drop).to(cv.dtype)
