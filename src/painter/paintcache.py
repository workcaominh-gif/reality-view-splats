"""INFERENCE-TIME PAINT CACHE for the panorama painter (`--paint-cache true`, used by drive_video.py; no retraining, works with any --pano-gen checkpoint, with or without --occ-cond / --prev-cond).  Smoke: smoke_cache.py.

Problem: every keyframe of a drive was painted from scratch; nothing remembered what was already painted, so static scenery changed from moment to moment.
Fix: what was painted once stays painted.  After painting frame k the final panorama latent is stored with the pose of its panorama centre.  For frame k+1 the cache is warped into the new pose and enters the model's CANVAS input
exactly where reality has nothing, so the model only paints cells that neither the live cameras / real memory nor the cache cover (newly revealed areas, moving objects).

POSE.  `self.A, self.c` = axes / origin of the CURRENT panorama in a fixed world frame (the ego frame of the first frame of the drive), chained from the dataset's previous-keyframe pose exactly as temporal.py does
(P_prev = R_rel P_cur + t_rel, R_rel = R_p^T, t_rel = R_p^T (o_c - o_p); then A_k = A_{k-1} R_rel, c_k = A_{k-1} t_rel + c_{k-1}).  Warp of a stored panorama j into the current one: P_src = A_j^T A_k P_dst + A_j^T (c_k - c_j)
= temporal.warp_pano(src, rho, R, t) with the range hypothesis of temporal.range_hypothesis (occ layout > canvas depth > ground > far) of the CURRENT frame's LIVE canvas. Same approximations as temporal.py (range of the destination ray,
no disocclusion model; without --occ-cond nothing is known to be movable).

PRIORITY of the model's canvas input per cell (`--pc-prio real`, default): real observed canvas (live camera + real memory, untouched) > cached paint > nothing (generator noise, repainted).
`--pc-prio live`: live camera (age channel exactly 0: pano_canvas gives the current frame age 0, bank frames >= 0.5 s; valid cells only) > cached paint > old-memory canvas (re-projected earlier real frames, age > 0) > nothing: a cell seen live once and painted stays as painted instead of being repainted from a re-projected memory latent.
How a cache-filled cell is presented (canvas channels, read from geom.depth_canvas / panogen.pano_canvas; pano mode has NO source-type channel): latent = the cached latent (normalised) | valid = 1 | age / 8 = (now - time it was painted) / 8 s |
depth / 80 (--canvas depth) = the range hypothesis of the cell / 80, clipped to 1 | confidence (--cv-conf) = --pc-conf (default 0.5, UNVERIFIED; observed cells carry geometric x age confidence).  i.e. like an observed cell, but older and less confident.
EXCLUSIONS: cells whose layout class is movable (occ_cond.MOBILE, needs --occ-cond) are never read from the cache and never stored as cacheable; cells whose warp source ray is outside the pano are empty.

ONE RESAMPLING PER CELL.  Each stored entry j keeps the ORIGINAL painted panorama z_j and an OWNERSHIP mask own_j = cells that frame j itself painted (or observed) -- NOT cells it copied from the cache. A current cell is always read from the NEWEST entry that owns it, by one
bilinear warp straight from z_j with the composed pose (only cells whose 4 bilinear neighbours are all owned are taken: owned borders are repainted, one cell narrower). So blur does not accumulate with age. Entries older than --pc-frames are dropped (their cells repainted).
With --pc-keep none the model output replaces the cache copy, so every cell is owned by its latest frame and the warp is iterated (one resample per frame): use only for ablations.

KEEP (--pc-keep).  hard: in cache-filled cells the FINAL latent is the cached latent (bit-exact up to the one resampling). blend: feathered weight w (1 deep inside the cache region, falling to 0 over --pc-feather cells at its border) * cached + (1 - w) * model output; cells with w < 1 are owned.
none: model output. Real observed cells always keep the model's output.

NOISE (--pc-noise).  The generator noise of the model in cells that still need painting: warp = the previous frame's noise field warped with the same pose machinery, NEAREST sampling (unit variance is preserved, values are only copied; where the warp has no source: fresh noise);
fixed = one noise field in pano coordinates for the whole drive; fresh = new noise every frame.  (NB the plain paint_pano uses generator seed 5 for EVERY frame, i.e. the independent baseline already has identical noise in pano coordinates every frame.)
Not Go-with-the-Flow / How I Warped Your Noise: those resample so the noise is area-preserving; nearest sampling duplicates cells where the warp magnifies (near ground, forward motion) -> spatially correlated, still unit variance per cell.
Batch size 1 (a drive)."""
import math

import torch
import torch.nn.functional as F

from . import occ_cond as OC
from . import panoimg as PI
from . import temporal as TM


def fill_invalid(img, valid, k=33):
    """pixels with valid == 0 get the normalised average of the valid pixels within a k x k window (circular in the columns), 0.5 only where no valid pixel is near: an empty pixel is never encoded as a made-up colour"""
    v = valid.float()
    pad = lambda x: F.pad(F.pad(x, (k // 2, k // 2, 0, 0), mode="circular"), (0, 0, k // 2, k // 2), mode="replicate")  # noqa: E731
    num = F.avg_pool2d(pad(img * v), k, stride=1)
    den = F.avg_pool2d(pad(v), k, stride=1)
    fill = torch.where(den > 1e-3, num / den.clamp(min=1e-6), torch.full_like(img, 0.5))
    return torch.where(v > 0, img, fill)


def mean_hue(cb, cr, thr=0.02):
    """circular mean hue (radians) of the pixels whose chroma exceeds `thr`, from unit (Cb, Cr) vectors (robust to grey pixels); (angle, share of coloured pixels, resultant length 0..1)"""
    import math
    c = torch.sqrt(cb ** 2 + cr ** 2)
    m = c > thr
    if int(m.sum()) == 0:
        return 0.0, 0.0, 0.0
    ux, uy = (cb[m] / c[m]).mean(), (cr[m] / c[m]).mean()
    return math.atan2(float(uy), float(ux)), float(m.float().mean()), float(torch.sqrt(ux ** 2 + uy ** 2))


def rotate_hue(img, ang):
    """rotate the (Cb, Cr) chroma plane of img by `ang` radians (scalar), luma kept"""
    import math
    _, y, cb, cr = chroma(img)
    c, s_ = math.cos(ang), math.sin(ang)
    cb2, cr2 = c * cb - s_ * cr, s_ * cb + c * cr
    r, b = y + cr2 / 0.713, y + cb2 * 1.0 / 0.564
    gg = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.cat([r, gg, b], 1).clamp(0, 1)


def chroma(img):
    """YCbCr chroma magnitude [B,1,H,W] of an RGB image 0..1 and (Y, Cb, Cr)"""
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb, cr = (b - y) * 0.564, (r - y) * 0.713
    return torch.sqrt(cb ** 2 + cr ** 2), y, cb, cr


def scale_chroma(img, g):
    """chroma of img scaled by g (per pixel map or scalar), luma kept"""
    _, y, cb, cr = chroma(img)
    cb, cr = cb * g, cr * g
    r, b = y + cr / 0.713, y + cb / 0.564
    gg = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.cat([r, gg, b], 1).clamp(0, 1)


class PaintCache:
    def __init__(self, cfg, seed=5, codec=None):
        self.cfg = cfg
        self.codec = codec                                  # TAESD (model.Vae) for --warp-space pixel
        self.seed = seed
        self.reset()

    def reset(self):
        self.entries = []                                   # newest last: dict(z [1,4,h,w], own [1,1,h,w], A [3,3], c [3], t float)
        self.A = torch.eye(3)
        self.c = torch.zeros(3)
        self.n = 0                                          # frames seen
        self.t = 0.0                                        # time (s) of the frame being painted; the caller sets it before each frame
        self.pending = None
        self._noise = None                                  # (field [1,4,h,w], A, c) of the previous frame
        self._fixed = None
        self._gen = None
        self.stats = []

    # ------------------------------------------------------------------ pose
    def _advance(self, b):
        Rp, op, oc, okp = TM.prev_pose(b)
        if self.n == 0 or not bool(okp[0]):                 # first frame / scene cut: a fresh world, nothing carried over
            if self.n > 0:
                self.entries, self._noise = [], None
            self.A, self.c = torch.eye(3), torch.zeros(3)
        else:
            Rrel = Rp[0].T.cpu()
            trel = (Rrel @ (oc[0] - op[0]).cpu())
            self.c = self.A @ trel + self.c
            self.A = self.A @ Rrel
        self.n += 1

    def _rt(self, A_j, c_j):
        R = A_j.T @ self.A
        return R[None], (A_j.T @ (self.c - c_j))[None]

    # ------------------------------------------------------------------ canvas composition
    def compose(self, b, cv, occ, rgb=None):
        """cv [1,C,h,w] live canvas (pano_canvas) -> composed canvas (same layout). Records `pending` for noise() / finish()."""
        cfg = self.cfg
        assert cv.shape[0] == 1, "the paint cache paints one drive at a time (batch 1)"
        dev = cv.device
        self._advance(b)
        rho0, src0 = TM.range_hypothesis(cfg, b["Tcur"][:, 2, 3], cv, occ)
        h, w = cv.shape[-2:]
        mob = OC.mobile_mask(occ) if occ is not None else torch.zeros(1, 1, h, w, device=dev)
        seen = (cv[:, 4:5] > 0).float()                                                                  # any real canvas content (live camera or old real memory)
        live = seen * (cv[:, 5:6] < 1e-6).float()                                                        # live camera: pano_canvas gives the current frame age exactly 0 (bank_age >= 0.5 s), age channel = age / 8
        block = seen if cfg.pc_prio == "real" else live                                                  # cells the cache may NOT overwrite
        filled = torch.zeros_like(live)
        lat = torch.zeros(1, 4, h, w, device=dev)
        age = torch.zeros_like(live)
        if cfg.warp_space == "pixel" and self.codec is not None:
            lat, filled, age, dist = self._pixel_fill(rho0, src0, cv, mob, block, rgb, seen)
        else:
            lat, filled, age, dist = self._latent_fill(rho0, mob, block, filled, lat, age, dev)
        out = cv.clone()
        f = filled > 0
        fd = f                                                                                           # displayed cache cells
        if cfg.pc_context == "gen0":                                                                     # the model only SEES real-camera content: cached paint (generation >= 1) is hidden from its canvas
            f = f & (self._gen_map < 0.5)
        out[:, :4] = torch.where(f, lat, cv[:, :4])
        out[:, 4:5] = torch.where(f, torch.ones_like(live), cv[:, 4:5])
        out[:, 5:6] = torch.where(f, age.clamp(min=0) / 8.0, cv[:, 5:6])
        if cfg.canvas == "depth":
            out[:, 6:7] = torch.where(f, (rho0 / 80.0).clamp(max=1.0), cv[:, 6:7])
        if cfg.cv_conf:
            out[:, -1:] = torch.where(f, torch.full_like(live, cfg.pc_conf), cv[:, -1:])
        nf = float(fd.float().mean())
        nl = float(live.mean())
        no = float(((seen - live) * (1 - filled)).clamp(min=0).mean())                                    # cells still filled from old real memory after composition
        self.pending = dict(filled=filled, ctx_f=f.float(), lat=lat, mob=mob, live=live, rho0=rho0, src0=src0, A=self.A.clone(), c=self.c.clone(), seen=seen, gen=self._gen_map,
                            stats=dict(live=nl, cache=nf, old_memory=no, new=max(0.0, 1.0 - nl - nf - no), cache_age_mean=float((age * filled).sum() / filled.sum().clamp(min=1)) if nf > 0 else None, cache_dist_mean_m=float((dist * filled).sum() / filled.sum().clamp(min=1)) if nf > 0 else None))
        return out

    # ------------------------------------------------------------------ candidates / fills
    def _candidates(self):
        """[(entry, distance m, mode)] nearest in ego translation first. Entries beyond --pc-max-dist: dropped (--pc-far-mode drop) or yaw only, last."""
        cfg = self.cfg
        near, far = [], []
        for e in self.entries[-cfg.pc_frames:]:
            d = float((self.c - e["c"]).norm())
            (near if d <= cfg.pc_max_dist else far).append((e, d, "near" if d <= cfg.pc_max_dist else "yaw"))
        near.sort(key=lambda x: x[1])
        return near + (sorted(far, key=lambda x: x[1]) if cfg.pc_far_mode == "yaw" else [])

    def _assemble(self, cands, block, mob, shape, pix):
        """Each cell is read from ONE candidate (one resample): the LOWEST generation that can supply it, nearest-in-distance among equals (the freshest, most painted-through-the-model copies are used last).
        cands: dicts(ok [1,1,h,w] cell can be supplied, gen [1,1,h,w], dist, age, pay: warped RGB [1,3,H,W] (pixel mode) or latent [1,4,h,w]). -> (payload mosaic base-updated list, filled, age, dist, gen) ; payload applied by the caller"""
        dev = block.device
        filled = torch.zeros(shape, device=dev)
        age, dist, gen = torch.zeros(shape, device=dev), torch.zeros(shape, device=dev), torch.zeros(shape, device=dev)
        picks = []                                                                                       # (take mask, cand)
        top = max([int(c["gen"].max()) for c in cands] + [0])
        free = (1 - block) * (1 - mob)
        for L in range(top + 1):
            for c in cands:
                take = c["ok"] * (c["gen"].round() == L).float() * (1 - filled) * free
                if float(take.sum()) == 0:
                    continue
                picks.append((take, c))
                age = torch.where(take > 0, torch.full_like(age, c["age"]), age)
                dist = torch.where(take > 0, torch.full_like(dist, c["dist"]), dist)
                gen = torch.where(take > 0, torch.full_like(gen, float(L)), gen)
                filled = torch.maximum(filled, take)
        return picks, filled, age, dist, gen

    def _latent_fill(self, rho0, mob, block, filled, lat, age, dev):
        cands = []
        for e, d, mode in self._candidates():
            R, t = self._rt(e["A"], e["c"])
            if mode == "yaw":
                t = torch.zeros_like(t)
            wp, inside = TM.warp_pano(torch.cat([e["z"], e["own"]], 1).to(dev), rho0, R.to(dev), t.to(dev))
            gw, _ = TM.warp_pano(e["gen"].to(dev), rho0, R.to(dev), t.to(dev), mode="nearest")
            cands.append(dict(ok=inside * (wp[:, 4:5] > 0.999).float(), gen=gw, dist=d, age=self.t - e["t"], pay=wp[:, :4]))
        picks, filled, age, dist, gen = self._assemble(cands, block, mob, rho0.shape, False)
        for take, c in picks:
            lat = torch.where(take > 0, c["pay"], lat)
        self._gen_map = gen
        return lat, filled, age, dist

    def _pixel_fill(self, rho0, src0, cv, mob, block, rgb=None, seen=None):
        """--warp-space pixel: the stored ORIGINAL RGB paintings are warped at full pixel resolution (one resample per cell), composed into one mosaic, re-encoded once.
        Pixel validity = inside & source-owned (& range-consistent, --pc-occl), eroded by --pc-edge-px, reduced to a cell only if all 64 pixels are valid (conservative); disoccluded / unsourced pixels are never stretched: their cells stay empty and are painted.
        The mosaic background is the RGB canvas; pixels that are neither real nor cached are INVALID and are filled by normalised neighbour averaging before the encoder (never a grey / zero colour bleeding into valid cells)."""
        cfg, codec, dev = self.cfg, self.codec, cv.device
        up = lambda x: F.interpolate(x.float(), scale_factor=8, mode="nearest")  # noqa: E731
        rp = TM.upsample_range(rho0, src0)
        with torch.no_grad():
            mosaic = rgb.clamp(0, 1).clone() if rgb is not None else TM.decode_circ(codec, cv[:, :4]).clamp(0, 1)      # background: the true RGB canvas (--canvas-space pixel) or the decoded latent canvas
            h8, w8 = rp.shape[-2:]
            P = PI.pano_dirs(h8, w8, dev).reshape(1, 3, -1) * rp.reshape(1, 1, -1)
            k = cfg.pc_edge_px
            cands = []
            for e, d, mode in self._candidates():
                R, t = self._rt(e["A"], e["c"])
                R, t = R.to(dev), (torch.zeros_like(t) if mode == "yaw" else t).to(dev)
                w_, inside = TM.warp_pano(torch.cat([e["img"].to(dev).float(), up(e["own"].to(dev))], 1), rp, R, t)
                okpx = inside * (w_[:, 3:4] > 0.999).float()
                if cfg.pc_occl and mode == "near":
                    rs, _ = TM.warp_pano(up(e["rho"].to(dev)) if e.get("src") is None else TM.upsample_range(e["rho"].to(dev), e["src"].to(dev)), rp, R, t, mode="nearest")
                    r = (R @ P + t[:, :, None]).norm(dim=1).reshape(1, 1, h8, w8)
                    okpx = okpx * ((rs - r).abs() < 0.25 * r + 0.5).float()
                if k > 0:
                    okpx = -F.max_pool2d(-okpx, 2 * k + 1, stride=1, padding=k)
                gw, _ = TM.warp_pano(e["gen"].to(dev), rho0, R, t, mode="nearest")
                cands.append(dict(ok=-F.max_pool2d(-okpx, 8), gen=gw, dist=d, age=self.t - e["t"], pay=w_[:, :3].clamp(0, 1).half()))
            picks, filled, age, dist, gen = self._assemble(cands, block, mob, rho0.shape, True)
            validpx = up(seen) if seen is not None else torch.zeros_like(mosaic[:, :1])
            for take, c in picks:
                m = up(take) > 0
                mosaic = torch.where(m, c["pay"].float(), mosaic)
                validpx = torch.where(m, torch.ones_like(validpx), validpx)
            mosaic = fill_invalid(mosaic, validpx)
            lat = TM.encode_circ(codec, mosaic)
        self._gen_map = gen
        return lat, filled, age, dist

    # ------------------------------------------------------------------ noise
    def noise(self, shape, device):
        cfg = self.cfg
        if self._gen is None:
            self._gen = torch.Generator(device=device).manual_seed(self.seed)
        fresh = torch.randn(shape, device=device, generator=self._gen)
        if cfg.pc_noise == "fresh":
            n = fresh
        elif cfg.pc_noise == "fixed":
            if self._fixed is None:
                self._fixed = fresh
            n = self._fixed
        else:
            if self._noise is None:
                n = fresh
            else:
                f, A_p, c_p = self._noise
                R, t = self._rt(A_p, c_p)
                wp, inside = TM.warp_pano(torch.cat([f, torch.ones_like(f[:, :1])], 1), self.pending["rho0"], R.to(device), t.to(device), mode="nearest")
                n = torch.where((inside * wp[:, 4:5]) > 0.5, wp[:, :4], fresh)
        self._noise = (n, self.A.clone(), self.c.clone())
        return n

    # ------------------------------------------------------------------ keep + store
    def _feather(self, f):
        """weight 1 deep inside the cache region, falling linearly (1/(k+1) per cell) toward its border, 0 outside: the mean of k + 1 successive 3x3 erosions"""
        k = self.cfg.pc_feather
        d, acc = f, f.clone()
        for _ in range(k):
            x = F.pad(d, (1, 1, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, 1, 1), mode="replicate")
            d = -F.max_pool2d(-x, 3, stride=1)
            acc = acc + d
        return acc / (k + 1)

    def _anchor(self, z, newc, f, seen, gen):
        """COLOUR ANCHOR on the pixels of newly painted cells (cells nobody supplied): (1) CHROMA: mean / 95th-percentile YCbCr chroma may not exceed 1.1 x that of the generation-0 pixels (real camera cells + cached gen-0 cells), gain <= 1;
        (2) HUE: the direction of the mean (Cb, Cr) vector of the new paint may not be rotated more than --pc-hue-deg from the gen-0 reference direction; the excess is rotated back. Luma untouched. New cells are re-encoded from the corrected pixels (once).
        -> (z, chroma gain, hue correction in degrees)"""
        import math
        cfg, codec = self.cfg, self.codec
        up = lambda x: F.interpolate(x.float(), scale_factor=8, mode="nearest")  # noqa: E731
        with torch.no_grad():
            img = TM.decode_circ(codec, z).clamp(0, 1)
            c, _, cb, cr = chroma(img)
            refm = up(torch.clamp(seen + f * (gen < 0.5).float(), max=1)) > 0
            newm = up(newc) > 0
            if int(refm.sum()) < 64 or int(newm.sum()) < 64:
                return z, 1.0, 0.0
            q = lambda x, p: float(torch.quantile(x[::7], p)) if x.numel() > 1_000_000 else float(torch.quantile(x, p))  # noqa: E731
            cr_, cn_ = c[refm], c[newm]
            g = min(1.0, 1.1 * float(cr_.mean()) / max(float(cn_.mean()), 1e-6), 1.1 * q(cr_, 0.95) / max(q(cn_, 0.95), 1e-6))
            g = max(g, 0.4)                                                            # floor: a grey reference (night, fog) must not turn the new paint grey
            out = scale_chroma(img, g) if g < 0.999 else img
            rot = 0.0
            if cfg.pc_hue_deg > 0:
                _, _, cb2, cr2 = chroma(out)
                ar, sr, lr = mean_hue(cb[refm], cr[refm])
                an, sn, ln = mean_hue(cb2[newm], cr2[newm])
                if sr > 0.02 and sn > 0.02 and lr > 0.3 and ln > 0.3:                         # enough coloured pixels with a consistent hue on both sides
                    d = an - ar
                    d = (d + math.pi) % (2 * math.pi) - math.pi
                    lim = math.radians(cfg.pc_hue_deg)
                    excess = d - max(-lim, min(lim, d))
                    if abs(excess) > 1e-4:
                        rot = -excess
                        out = rotate_hue(out, rot)
            if g >= 0.999 and rot == 0.0:
                return z, 1.0, 0.0
            zc = TM.encode_circ(codec, out)
            return torch.where(newc > 0, zc, z), g, math.degrees(rot)

    def finish(self, z):
        """z [1,4,h,w] model output (normalised) -> final latent after the keep rule; stores the entry.
        OWNERSHIP: a cell is owned (cacheable, read by later frames) only if nobody supplied it from the cache (real camera cells and newly painted cells). Blend-zone cells (feather weight > 0) are displayed blended but NOT owned: they keep ownership of their ORIGINAL painting, so nothing is re-blended / re-encoded generation after generation.
        GENERATION: real cells 0; cache cells keep their source's; a newly painted cell = 1 + the largest generation among the context cells within --pc-gen-radius (1 when only real context / none). Cells above --pc-max-gen are shown this frame but NOT cached (they are repainted next frame, restarting from the nearer, lower-generation context)."""
        cfg, p = self.cfg, self.pending
        f = (p["filled"] > 0).float()
        seen, gen_src = p["seen"], p["gen"]
        newc = (1 - f) * (1 - seen)
        junk = torch.zeros_like(f)
        if cfg.pc_junk_gate and cfg.warp_space == "pixel" and self.codec is not None:               # judged on the MODEL OUTPUT, before the anchor can mask it
            with torch.no_grad():
                raw = TM.decode_circ(self.codec, z)
                bad = ((raw < -0.05) | (raw > 1.05)).any(1, keepdim=True).float()
                dark = (0.299 * raw[:, 0:1] + 0.587 * raw[:, 1:2] + 0.114 * raw[:, 2:3]).clamp(0, 1)
                junk = ((F.avg_pool2d(bad, 8) > 0.25) | (F.avg_pool2d(dark, 8) < 0.05)).float() * newc
        gain, hue = 1.0, 0.0
        if cfg.pc_color_anchor and cfg.warp_space == "pixel" and self.codec is not None:
            z, gain, hue = self._anchor(z, newc, f, seen, gen_src)
        if cfg.pc_keep == "hard":
            wt = f
        elif cfg.pc_keep == "blend":
            wt = self._feather(f)
        else:
            wt = torch.zeros_like(f)
        zf = wt * p["lat"] + (1 - wt) * z
        r = cfg.pc_gen_radius
        fc = p["ctx_f"]                                                                  # cells the model actually saw as cache content (--pc-context)
        live = p["live"]                                                                  # only LIVE-camera cells are generation 0: re-projected memory in the canvas is model output, not real
        ctx = torch.where(fc > 0, gen_src, torch.where(live > 0, torch.zeros_like(f), torch.full_like(f, -1.0)))
        ctxd = F.max_pool2d(F.pad(F.pad(ctx, (r, r, 0, 0), mode="circular"), (0, 0, r, r), mode="replicate"), 2 * r + 1, stride=1)
        gen_new = torch.where(ctxd < 0, torch.ones_like(ctxd), ctxd + 1)
        gen_map = torch.where(f > 0, gen_src, torch.where(live > 0, torch.zeros_like(f), gen_new))
        if cfg.pc_keep != "none":
            own = (wt <= 1e-6).float() * (1 - p["mob"])
        else:
            own = (1 - p["mob"])
        cached = (gen_map <= cfg.pc_max_gen).float()
        ro = cfg.pc_orphan_r
        if ro > 0:
            near = F.max_pool2d(F.pad(F.pad((ctx >= 0).float(), (ro, ro, 0, 0), mode="circular"), (0, 0, ro, ro), mode="replicate"), 2 * ro + 1, stride=1)
            orphan = newc * (1 - near)
        else:
            orphan = torch.zeros_like(newc)                                                       # painted with no real / gen-0 context nearby: the model invents things there (texture, animals), not cached
        own = own * cached * (1 - orphan) * (1 - junk)
        ent = dict(z=zf.detach().cpu(), own=own.detach().cpu(), gen=gen_map.detach().cpu(), A=p["A"], c=p["c"], t=self.t, rho=p["rho0"].detach().cpu(), src=p["src0"].detach().cpu())
        if cfg.warp_space == "pixel" and self.codec is not None:
            with torch.no_grad():
                ent["img"] = TM.decode_circ(self.codec, zf).clamp(0, 1).half().cpu()          # the ORIGINAL painting as RGB: later frames resample from it directly
        self.entries.append(ent)
        self.entries = self.entries[-cfg.pc_frames:]
        hist = [int(((gen_map.round() == g_) & (f + seen + newc > 0)).sum()) for g_ in range(cfg.pc_max_gen + 2)]
        p["stats"].update(gen_hist=hist, anchor_gain=gain, anchor_hue_deg=hue, uncached_share=float(((1 - cached) * (1 - f) * (1 - seen)).mean()), orphan_share=float(orphan.mean()), junk_share=float(junk.mean()))
        self.stats.append(p["stats"])
        p["final_weight"] = wt
        return zf
