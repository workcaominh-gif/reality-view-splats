"""MeanFlow objective (Geng, Deng, Bai, Kolter, He; "Mean Flows for One-step Generative Modeling", arXiv 2505.13447; reference code github.com/Gsunshine/meanflow).
Written from the paper's equations (official repo not opened in this environment; every place where we are unsure is marked UNSURE).

Convention (paper): z_t = (1 - t) x + t eps, x data, eps ~ N(0, I), t in [0, 1], t = 1 is pure noise. Conditional velocity v = eps - x.
Average velocity:  u(z_t, r, t) = 1 / (t - r) * integral_r^t v(z_tau, tau) dtau,   0 <= r <= t <= 1.
MeanFlow identity (differentiate (t - r) u = integral in t):   u(z_t, r, t) = v(z_t, t) - (t - r) * d/dt u(z_t, r, t),
  d/dt u = (d u / d z) v + d u / d t   (total derivative along the trajectory, r fixed)  = JVP of u_theta at (z_t, r, t) along the tangent (v, 0, 1).
Training target (stop-gradient):   u_tgt = v - (t - r) * JVP_{(v, 0, 1)}[u_theta](z_t, r, t)
Loss:  E || u_theta(z_t, r, t) - sg(u_tgt) ||^2 with the adaptive weight w = 1 / (||err||^2 + c)^p  (sg), p = 0.5 (norm_p) UNSURE of the repo default (0.5 vs 1.0), c = 1e-3, err summed over pixels (per sample).
(t, r) sampling: two logit-normal draws, t = max, r = min; a fraction (1 - mf_ratio) of the samples gets r = t (then the target is exactly v: plain flow matching). UNSURE: ratio and (mu, sigma) values.
One-step sample: z_0 = z_1 - u_theta(z_1, r = 0, t = 1),  z_1 ~ N(0, I).
No classifier-free guidance (v0 has no class / text conditioning to drop).
The conditioning (context tokens, ray map) is a constant of the JVP: only (z, r, t) are differentiated.
Precision: the JVP and the loss run in fp32 (torch.func.jvp through autocast / fp16 is not trusted; attention uses the explicit-softmax path inside the JVP)."""
import torch
from torch.func import jvp

from .model import math_attention


def sample_tr(B, cfg, device, gen=None):
    ln = lambda: torch.sigmoid(cfg.mf_mu + cfg.mf_sigma * torch.randn(B, device=device, generator=gen))  # noqa: E731
    a, b = ln(), ln()
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    keep = torch.rand(B, device=device, generator=gen) < cfg.mf_ratio
    return torch.where(keep, r, t), t


def meanflow_target(u_fn, z, r, t, v):
    """u_fn(z, r, t) -> u (same shape as z), r and t [B]. Returns (u_tgt, jvp_term) with no gradient (the stop-gradient target)."""
    with torch.no_grad(), math_attention():
        _, dudt = jvp(u_fn, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
    tt = (t - r).view(-1, 1, 1, 1)
    return v - tt * dudt, dudt


def masked_sq(err, mask=None):
    """per-sample squared error summed over C,H,W. mask [B,1,h,w] (1 = counts): elements outside get no gradient; normalised by the mask sum and rescaled to the full-grid size (so an all-ones mask is exactly the unmasked sum)"""
    sq = err.pow(2)
    if mask is None:
        return sq.flatten(1).sum(1)
    m = mask.to(sq.dtype)
    cells = float(sq.shape[-2] * sq.shape[-1])
    return (sq * m).flatten(1).sum(1) * (cells / m.flatten(1).sum(1).clamp(min=1.0))


def adaptive_l2(err, p, c, mask=None):
    """per-sample squared error (summed over C,H,W; optional cell mask, see masked_sq), weighted by sg(1 / (e + c)^p); returns the mean over the batch and the unweighted mean error"""
    e = masked_sq(err, mask)
    w = (1.0 / (e.detach() + c).pow(p))
    return (w * e).mean(), e.mean().detach()


def meanflow_loss(net, cond, x, cfg, gen=None, mask=None):
    """x [B,4,h,w] normalised target latent; mask [B,1,h,w] or None = loss only on the valid cells (elevated pseudo-targets). Returns loss, logs"""
    B = x.shape[0]
    eps = torch.randn(x.shape, device=x.device, generator=gen, dtype=x.dtype)
    r, t = sample_tr(B, cfg, x.device, gen)
    tb = t.view(-1, 1, 1, 1)
    z = (1 - tb) * x + tb * eps
    v = eps - x
    cd = {k: v_.detach() if torch.is_tensor(v_) else v_ for k, v_ in cond.items()}   # constants inside the JVP pass
    u_tgt, dudt = meanflow_target(lambda z_, r_, t_: net.u(z_, r_, t_, cd), z, r, t, v)
    u = net.u(z, r, t, cond)
    loss, e = adaptive_l2(u - u_tgt, cfg.mf_p, cfg.mf_c, mask)
    return loss, dict(mf_err=float(e), mf_frac_rt=float((r == t).float().mean()), mf_dudt=float(dudt.pow(2).mean()))


def fm_loss(net, cond, x, cfg, gen=None, mask=None):
    """plain flow matching: the same network at r = t, regressing v (debugging reference, --obj fm)"""
    B = x.shape[0]
    eps = torch.randn(x.shape, device=x.device, generator=gen, dtype=x.dtype)
    t = torch.sigmoid(cfg.mf_mu + cfg.mf_sigma * torch.randn(B, device=x.device, generator=gen))
    tb = t.view(-1, 1, 1, 1)
    z = (1 - tb) * x + tb * eps
    v = eps - x
    u = net.u(z, t, t, cond)
    e = (masked_sq(u - v, mask) / float(x.shape[1] * x.shape[2] * x.shape[3])).mean()
    return e, dict(fm_err=float(e))


def sample_one_step(net, cond, shape, device, gen=None, z1=None):
    z1 = torch.randn(shape, device=device, generator=gen) if z1 is None else z1.to(device)       # z1: caller-supplied generator noise (paintcache.py)
    B = shape[0]
    one, zero = torch.ones(B, device=device), torch.zeros(B, device=device)
    return z1 - net.u(z1, zero, one, cond)


def sample_euler(net, cond, shape, device, steps, gen=None):
    """multi-step sampler for --obj fm (u at r = t is the instantaneous velocity)"""
    z = torch.randn(shape, device=device, generator=gen)
    B = shape[0]
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t = ts[i].expand(B)
        z = z + (ts[i + 1] - ts[i]) * net.u(z, t, t, cond)
    return z


def sample(net, cond, shape, device, cfg, gen=None):
    if cfg.obj in ("meanflow", "gan1"):                                  # gan1 (gan.py): the same one-step formula at (r, t) = (0, 1)
        return sample_one_step(net, cond, shape, device, gen)
    return sample_euler(net, cond, shape, device, cfg.fm_steps, gen)
