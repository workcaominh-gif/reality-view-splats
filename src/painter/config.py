"""Painter v0 config: one flat dataclass, every field is a --flag (same pattern as eval/fcw/e2e/config.py)."""
import argparse
import dataclasses
from dataclasses import dataclass

from eval.fcw.p2.config import Cfg as _P2Cfg    # --arch sdturbo takes its model ids / LoRA / t_step / prompt defaults from p2 (not retyped here)
_P2 = _P2Cfg()

DRIVE = "data"
R3_HASH = "30dc19c866e9e9a783293c7a7b817103f45270e3"      # sha1 of the frozen R3h trunk + FCW heads (e2e/runtime.py fcw_hash on trunk.r3), asserted at start and end of training


@dataclass
class Cfg:
    # run
    arm: str = "fov"                    # label only; the behaviour is --mem
    out: str = "runs/painter_fov"       # LOCAL run folder
    ckpt_mirror: str = ""               # Drive folder: verified copy of every checkpoint + appended train.log + heartbeat.json
    resume: bool = True
    seed: int = 0
    smoke: bool = False                 # tiny synthetic data, stub TAESD / trunk / LPIPS when the real ones are missing: runs on a CPU
    r3h: str = "eval/fcw/ckpt_local/AplusVN_probe_r3h.pt"
    taesd_id: str = "madebyollin/taesd"
    # data
    nusc_root: str = ""                 # LOCAL copy of the 6-camera subset (nusc6_subset.py output): v1.0-trainval/*.json + samples/CAM_*/
    nusc_version: str = "v1.0-trainval"
    nusc_split: str = ""                # split.json {"train": [...], "val": [...]} written by nusc6_subset.py
    cache: str = ""                     # LOCAL folder written by precompute.py (TAESD latents of all 6 cameras + trunk tokens of the front clip)
    res: str = "288x512"                # image size; "192x320" is the small option. Latent = res / 8
    mem_frames: int = 16                # M past front keyframes in the bank (2 Hz -> 8 s)
    k_mem: int = 4                      # K retrieved frames per sample
    mem: str = "fov"                    # none | fov | random | oracle   (oracle = fov K + the target camera's own previous keyframe; NOT deployable)
    min_kf: int = 4                     # first usable keyframe of a scene (2 s of history)
    val_stride: int = 4                 # evaluation: every n-th (keyframe, camera) pair
    trunk_tpool: int = 4                # trunk tokens [8,196,384] are averaged over groups of this many time steps -> 8 / tpool groups
    # model
    canvas: str = "flat"                # none | flat | depth. flat = backward-warp reprojection canvas (geom.reproject_canvas, ground / far-point hypothesis): +6 UNet channels (latent 4, valid, age);
                                        # depth = forward splat with G2 depth + ground fallback (geom.depth_canvas): +7 channels (… + canvas depth / 80). true / false are accepted (= flat / none).
    g2_ckpt: str = ""                   # G2 stage-1 checkpoint (eval/fcw/e2e, e.g. step_20000.pt): REQUIRED by precompute --only depth and by every run with --canvas depth (provenance check against the cache)
    only: str = ""                      # precompute.py: "" = latents + tokens (+ depth when --g2-ckpt is given) | latents | depth (depth maps only; the latent / token cache must already exist) | colour (colour-matched latents lat_cm.npy; cache must exist) | elev (elevated pseudo-targets, cache must exist)
    colour_match: bool = False          # use the colour-matched side / back targets (cache `precompute --only colour`; eval.colour). Front camera = reference, never changed. evaluate reports both vs corrected and vs original RGB
    nbr_p: float = 0.5                  # train: probability that the canvas also gets the REAL latent of an adjacent camera at t (rotation-only, below observed sources). > 0 (and canvas != none) adds the 'source type' canvas channel (+1 UNet input channel):
                                        # checkpoints trained with nbr_p 0 / canvas none do NOT load with nbr_p > 0 (fails loudly): evaluate them with --nbr-p 0
    elev_p: float = 0.5                 # train: probability that the target is an ELEVATED pseudo-target (elev.py, cache from `precompute --only elev`) instead of a real camera; loss masked to its valid latent cells; no neighbour canvas for it
    elev_poses: int = 4                 # precompute --only elev: elevated chase poses per keyframe (+ always one level pose = a real camera, sanity PSNR only, never trained on)
    elev_depth_model: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"   # UNVERIFIED id; "stub:ground" = flat-road stub depth (tests only)
    elev_win: float = 1.5               # s: keyframes within +- this of t contribute points (future included: target only)
    elev_res: str = "180x320"           # resolution of the images unprojected to points
    elev_mask_bottom: str = "0,0,0,0,0,0.10"   # fraction of bottom rows dropped per camera (geom.CAMS order); CAM_BACK shows the car's rear edge
    elev_ground_scale: bool = True      # per-image depth rescale so road points land on the ground plane (elev.py)
    elev_seed: int = 0                  # pose sampling seed
    elev_eval: bool = True              # evaluate.py: elevated pseudo-target metrics + sheets when the elev cache exists for the val scenes
    eval_nbr: bool = False              # evaluate.py: also give the val canvas a real neighbour (default off: val = front history only, comparable with older runs)
    pano: bool = False                  # yaw_video.py: build the 8-anchor ring once per sample and render the sweep from it (needs a model trained with --nbr-p > 0); false = old per-yaw generation
    pano_fade_deg: float = 15.0         # ring renderer: anchors whose axis is more than this much farther from the requested axis than the nearest anchor get zero weight (short cross-fade width)
    pano_feather: int = 3               # ring renderer: seam feather in latent cells (at the border of an anchor's valid area)
    # single-panorama mode (panoimg.py / panogen.py): ONE cylindrical 360 deg panorama painted in one forward pass; any view is a re-projection of it
    pano_gen: bool = False              # true: generator paints the whole surround as one panorama (forces nbr_p = 0, elev_p = 0: nothing to continue from); needs --arch sdturbo; precompute --only pano first
    pg_hw: str = "32x256"               # panorama size in LATENT cells (image = 8x); 24x192 = the smaller option
    pg_pad: int = 16                    # horizontal circular (wrap-around) padding of the UNet input, cells per side (multiple of 8 keeps every UNet level an integer size)
    pg_roll: bool = True                # training: random horizontal roll of the whole pano + canvas + rays (the seam is never special)
    pg_crop: int = 64                   # training: width in latent cells of the decoded windows used for the decoded L1 / LPIPS / GAN (64 cells = 90 deg = 256 x 512 px)
    pg_margin: int = 4                  # cells decoded on each side of the window and cropped off before the losses (TAESD border effects)
    pg_ncrops: int = 2                  # windows per sample per step
    pg_feather_deg: float = 4.0         # target stitching: blend width between neighbouring cameras (degrees)
    pg_gain_lo: float = 0.7             # exposure gain clamp
    pg_gain_hi: float = 1.4
    pg_join: str = "mask"               # target stitching at the camera joins: mask (hard single-camera pixels + whole overlap zone and margin INVALID) | hard (single camera, no feather) | blend (old cross-fade, ghosts)
    pg_join_margin_deg: float = 0.5     # --pg-join mask: extra invalid margin each side of the overlap zone (degrees)
    pg_min_px: int = 400                # exposure: minimum shared pixels of a camera pair
    # 3-D semantic occupancy as a LAYOUT condition (occ_cond.py; docs/painter_occ_condition_2026-12-02.md). Default off: old checkpoints / flags unchanged
    occ_cond: str = "none"              # none | gt (SurroundOcc ground truth, training on nuScenes) | pred (the world model's own predicted occupancy, accumulated over time; cache from `precompute --only occ --occ-cond pred`). Adds 6 zero-initialised UNet input channels (--arch sdturbo only)
    occ_vis: str = "front-accum"        # gt only: full = GT of the whole 360 deg grid | front-accum = GT restricted to what a front camera wedge saw during the last occ_hist_s seconds (what `pred` can provide)
    occ_range: float = 60.0             # ray marching: max range (m) of the first-hit search
    occ_step: float = 0.1               # ray marching step (m)
    occ_hist_s: float = 12.0            # accumulation window (s): observations older than this are forgotten
    occ_max_dist: float = 50.0          # accumulation: keep voxels within this many metres (xy) of the car
    occ_labels: str = ""                # precompute --only occ: dir of extracted SurroundOcc <lidar_basename>.npy files
    occ_shards: str = ""                # precompute --only occ: dir of the *.tar.zst label shards (needs `zstandard`); extracted to <cache>/_occ_labels
    occ_pred_dir: str = ""              # precompute --only occ --occ-cond pred: dir of <scene>.npy per-frame predicted grids [n,200,200,16] u8 (255 outside the model's wedge)
    occ_pred_ckpt: str = ""             # world-model checkpoint that made occ_pred_dir (REQUIRED on the box that runs the inference; only recorded here, nothing in this repo runs it)
    occ_min_cov: float = 0.99           # precompute --only occ fails when the fraction of keyframes with a label file is below this (per split)
    w_layout: float = 0.0               # extra latent L1 weight in the cells where the layout is known (occ valid = 1); 0 = off (needs --occ-cond)
    # temporal / self-correcting training of the panorama generator (temporal.py, panogen.pano_seq_step, reader.py, drive_video.py; README section "Temporal training")
    prev_cond: bool = False             # pano-gen: the PREVIOUS painted panorama latent, warped into the current frame (+ validity + has-prev flag, noise added) as 6 extra zero-initialised conv_in channels
    prev_noise: float = 0.3             # sigma (normalised latent units) of the noise added to the warped previous latent; < 0 = the model's own level at t_step: sqrt(ab) x + sqrt(1 - ab) eps. UNVERIFIED default
    prev_noise_infer: float = 0.0       # sigma at inference / evaluation / drive video (training draws sigma ~ U[0, 2 * prev_noise], GameNGen-style noise augmentation, UNVERIFIED as a choice here)
    paint_cache: bool = False           # INFERENCE ONLY (paintcache.py, drive_video): cache the painted panoramas and feed what was already painted back as canvas content, so static parts are not repainted
    pc_conf: float = 0.5                # confidence channel value of cache-filled canvas cells (UNVERIFIED default; observed cells carry their geometric x age confidence)
    pc_keep: str = "hard"               # hard | blend | none: final latent of cache-filled cells = the cached latent (hard) / feathered blend at the border with newly painted cells / the model output
    pc_feather: int = 2                 # blend feather width (latent cells)
    pc_frames: int = 12                 # number of past painted panoramas kept (a cached cell older than this is dropped and repainted)
    pc_noise: str = "fixed"             # fixed | warp | fresh: generator noise of cells that still need painting (box: warp -> correlated / biased noise -> saturated magenta blobs; fixed removed them)
    pc_prio: str = "real"               # real | live: canvas cells observed by ANY real frame beat the cache (real, today) | only cells seen by the CURRENT live camera beat it; cells re-projected from old real memory rank below the cache
    pc_max_dist: float = 8.0            # metres of ego translation between a stored panorama's centre and now beyond which it is not used with a translation warp (a one-hop warp over ~20 m is worse than yaw only; UNVERIFIED default)
    pc_far_mode: str = "drop"           # drop | yaw: what happens to an entry farther than --pc-max-dist: not used at all (cells repainted) | used with its yaw only (no translation)
    pc_occl: bool = True                # pixel mode: a destination pixel is valid only if the source's own range at the warped location agrees with the warped distance (cheap forward-consistency / occlusion check, tolerance 25 % + 0.5 m, UNVERIFIED)
    pc_edge_px: int = 2                 # pixel mode: validity is eroded by this many pixels before it is reduced to latent cells
    canvas_space: str = "pixel"         # pano-gen: latent | pixel. pixel = the canvas is composed in RGB at pano pixel resolution (inverse sampling of the source frames), then TAESD-encoded; latent = splat of source LATENTS (blurs). Stored in the checkpoint cfg; checkpoints trained without it load as latent
    keep_live: str = "blend"            # inference, pixel canvas: hard | blend | none. FINAL image in live-camera cells = the canvas RGB (the real camera pixels re-projected), feathered into the painted surround
    keep_live_feather: int = 12         # pixels of the blend feather (inside the live region border)
    keep_live_age: float = -1.0         # seconds: also keep memory cells whose age <= this (-1 = off: only the live camera, age 0)
    w_live: float = 2.0                 # training: EXTRA weight of the masked latent L1 over live-camera canvas cells (UNVERIFIED default)
    mem_check: bool = True              # pixel canvas: memory (bank) pixels are accepted per pixel only if the frame's own depth agrees with the hypothesised range, the view is not too coarse / far, >= --mem-min-views frames agree, and the source map is smoothed; others stay EMPTY
    mem_tol_rel: float = 0.15           # depth-consistency tolerance: relative (UNVERIFIED)
    mem_tol_abs: float = 0.3            # + metres (UNVERIFIED)
    mem_max_dist: float = 40.0          # metres: memory pixels farther from the pano centre than this are not used
    mem_max_footprint: float = 2.0      # source pixel footprint / pano pixel footprint at the point: memory sources coarser than this are rejected (UNVERIFIED)
    mem_min_views: int = 2              # a memory pixel needs this many frames (live frame included) that agree on the surface (1 = single view allowed)
    mem_margin: int = 4                 # pixels: the projection must be this far inside the source image
    mem_smooth: int = 17                # pixels: majority filter window of the per-pixel source map (odd; 1 = off)
    mem_cell_frac: float = 0.9          # a latent cell is valid when at least this share of its pixels is
    mem_max_age: float = 8.0            # seconds: bank frames older than this are not used
    pc_max_gen: int = 3                 # paint cache: cells painted with generation > this (painted next to cache cells of generation >= this) are NOT cached (repainted next frame): stops generational feedback (UNVERIFIED default)
    pc_color_anchor: bool = True        # paint cache (pixel mode): the chroma of newly painted pixels may not exceed 1.1 x that of the gen-0 (real camera) pixels; never amplifies
    pc_gen_radius: int = 2              # cells: neighbourhood within which the generation of the context is taken
    pc_context: str = "gen0"            # paint cache: gen0 = cached cells of generation >= 1 are DISPLAYED but hidden from the model's canvas (new paint is conditioned on real-camera content only: live + checked memory + cached gen-0 pixels); all = the old behaviour
    pc_hue_deg: float = 10.0            # colour anchor: the mean chroma direction of new paint may not rotate more than this many degrees away from the gen-0 reference (0 = off)
    pc_orphan_r: int = 3                # cells: newly painted cells farther than this from any context cell (real / gen-0 cached) are not cached (SD-Turbo hallucinates texture / objects without context)
    pc_junk_gate: bool = True           # newly painted cells that decode to out-of-range / black pixels are not cached
    warp_space: str = "pixel"           # latent | pixel: where temporal.py / paintcache.py resample a painted panorama. pixel = decode (TAESD), warp the RGB at full pixel resolution, re-encode; latent = bilinear on the 32x256 latent grid (blurs / blocks)
    pc_compare: bool = False            # drive_video: also paint the same scene without the cache and report both (+ side-by-side videos)
    prev_drop_p: float = 0.1            # training: per sample and frame, probability of zeroing the previous-output channels + flag (a lost previous frame / scene cut)
    seq_len: int = 1                    # training: L consecutive keyframes (0.5 s apart in nuScenes) of one scene per sample; > 1 turns on the rollout (needs --pano-gen true)
    prev_real_p: float = 0.3            # rollout: per sample and frame k >= 2, probability of feeding the REAL previous target instead of the model's own output (teacher forcing). UNVERIFIED default
    prev_real_p_end: float = -1.0       # >= 0: linear schedule of prev_real_p from its value at step 0 to this value at --steps (e.g. 0.3 -> 0.0); < 0 = constant
    prev_grad: bool = False             # rollout: let gradients flow ONE step back into the previous frame's output (false = detached, per-frame backward, memory of one frame)
    w_temporal: float = 0.0             # latent L1 between the previous output and the current output warped back to the previous pose (static valid cells); 0 = off
    w_critic: float = 0.0               # weight of the frozen layout-reader critic on the decoded windows (needs --reader-ckpt, --occ-cond gt|pred, --pano-gen true)
    reader_ckpt: str = ""               # layout reader checkpoint (reader.py): input of --w-critic, output of --train-reader
    train_reader: bool = False          # train.py: train the layout reader on REAL target panoramas (needs --pano-gen true --occ-cond gt|pred) instead of the painter
    reader_steps: int = 2000
    reader_lr: float = 1e-3
    reader_ch: int = 128
    reader_blocks: int = 6
    reader_rt_p: float = 0.5            # reader training: probability of reading the TAESD round trip of the real latent instead of the stitched RGB (domain of painted images)
    drive: bool = False                 # drive_video.py: paint every keyframe of a val scene in order (autoregressive when --prev-cond true)
    drive_scene: int = -1               # drive_video.py: scene index (-1 = the middle val scene)
    drive_interp_fps: int = 12          # drive_video.py: ffmpeg minterpolate fps of the extra video labelled "interpolated" (0 = none)
    compass: bool = False               # yaw_video.py: draw a top-down mini compass
    # chase camera (chase.py, yaw_video.py --chase true): inference only, the model was trained with car-height cameras
    chase: bool = False                 # yaw_video.py: virtual camera behind / above the car orbiting it (+ driving clip) instead of the in-place yaw sweep; needs --pano false
    chase_dist: float = 7.0             # m behind the rear axle (ego origin) at orbit yaw 0
    chase_height: float = 3.2           # m above the ground
    chase_look: float = 12.0            # look-at point: this many m ahead of the car (rear axle) on the ground at orbit yaw 0
    chase_car: bool = False             # draw the placeholder ego-car box (author asked for it to be removed, 2026-12-02)
    chase_fov: float = 1.0              # >1 = wider field of view than the front camera (focal length / chase_fov)
    chase_horizon: float = 4.0          # s of future ego poses for the path ribbon
    chase_drive_n: int = 12             # consecutive keyframes of the driving clip
    chase_drive_fps: float = 3.0        # playback fps of the driving clip (keyframes are 2 Hz: this is a slideshow, not interpolated)
    ribbon_width: float = 2.2           # m
    ribbon_alpha: float = 0.45
    car_len: float = 4.08               # UNVERIFIED (Renault Zoe, from memory): ego box length / width / height (m)
    car_wid: float = 1.73               # UNVERIFIED
    car_hgt: float = 1.56               # UNVERIFIED
    car_rear: float = 0.9               # UNVERIFIED: rear bumper is this far behind the ego origin (rear axle)
    ground_z: float = 0.0               # ego-frame height of the road plane (nuScenes ego origin is on the ground, z up)
    arch: str = "small"                 # small = the from-scratch conditional UNet (model.py) | sdturbo = pretrained one-step SD-Turbo + LoRA on the canvas (sdturbo.py; needs --obj gan1 and --canvas flat|depth)
    width: str = "96,192,384"
    sd_id: str = _P2.sd_id              # sdturbo: Hugging Face id of SD-Turbo (UNet + scheduler + text encoder), the p2 default
    lora_rank: int = _P2.lora_rank      # sdturbo: p2 defaults
    lora_alpha: float = _P2.lora_alpha
    sd_t_step: int = _P2.t_step         # sdturbo: the one timestep the UNet runs at
    grad_ckpt: bool = _P2.grad_ckpt     # sdturbo: UNet gradient checkpointing (as p2)
    base_dtype: str = _P2.base_dtype    # sdturbo: dtype of the frozen UNet: auto (= amp dtype on cuda, fp32 on cpu) | fp16 | bf16 | fp32
    prompt: str = _P2.prompt            # sdturbo: the fixed prompt, embedded ONCE (text encoder freed afterwards)
    prompt_emb: str = ""                # sdturbo: cached prompt embedding .pt; default <out>/prompt_emb.pt. For evaluate / yaw_video with another --out pass the training run's file
    ctx_dim: int = 256
    heads: int = 8
    # objective
    obj: str = "meanflow"               # meanflow | fm (plain flow matching, multi-step sampling, debugging reference)
    mf_mu: float = -0.4                 # logit-normal mean / std of the (t, r) sampler (ImageNet-256 setting of the paper; CIFAR used -2.0 / 2.0)
    mf_sigma: float = 1.0
    mf_ratio: float = 0.5               # fraction of samples with r != t (rest r = t, i.e. plain flow matching). Paper: 0.25 ImageNet / 0.75 CIFAR (from memory, flagged)
    mf_p: float = 0.5                   # adaptive-weight exponent: w = 1 / (||err||^2 + c)^p   (paper: p = 0.5)
    mf_c: float = 1e-3
    fm_steps: int = 8                   # Euler steps of the fm sampler at evaluation
    aux_every: int = 4                  # auxiliary LPIPS + L1 on the decoded one-step sample every N steps (0 = never)
    w_lpips: float = 0.5
    w_l1: float = 0.5
    gan_weight: float = 0.5             # --obj gan1: weight of the generator's adversarial term (UNVERIFIED default). Other objectives: must be 0 (train.py refuses otherwise)
    lpips_net: str = "vgg"              # training net; evaluation uses alex
    # v3 (--obj gan1, gan.py): one-step generator with L1 + LPIPS + adversarial loss, canvas confidence channel. ALL defaults UNVERIFIED unless stated
    w_lat_l1: float = 1.0               # gan1: weight of the L1 in normalised latent space (masked by emask when present)
    gan_start: int = 1000               # gan1: steps with L1 + LPIPS only before the adversarial terms (D and G) switch on
    disc_backbone: str = "lpips_vgg"    # lpips_vgg (reuses the LPIPS VGG16 feature pyramid, no download) | dinov2_vits14 (timm, fails loudly if it cannot load)
    d_lr: float = 2e-4                  # discriminator Adam lr (common GAN default, not from a source for this task)
    d_beta1: float = 0.0                # discriminator Adam betas (0.0, 0.99): Projected-GAN-style choice from memory
    d_beta2: float = 0.99
    d_ch: int = 128                     # width of the discriminator conv heads
    cv_conf: bool = False               # canvas confidence channel (needs --canvas flat|depth), see geom.py v3 block; checkpoints trained without do NOT load with it (fails loudly)
    cv_drop_p: float = 0.3              # training: probability (per sample) of zeroing the canvas cells whose confidence is below a random threshold (needs --cv-conf)
    cv_drop_all_p: float = 0.1          # training: probability (per sample) of zeroing the whole non-live-frame part of the canvas (needs --cv-conf)
    cv_keep_conf: float = 0.9           # the random drop threshold is drawn from U(0, cv_keep_conf): cells with confidence >= this are never dropped by the threshold rule
    # optimisation
    batch: int = 48
    steps: int = 20000
    lr: float = 4e-4
    wd: float = 0.01
    warmup: int = 500
    clip: float = 1.0
    ema: float = 0.999
    amp: str = "none"                   # none | bf16 | fp16. MeanFlow always runs fp32 (forward-mode AD); amp applies to fm only. See README.
    workers: int = 12
    # bookkeeping
    log_every: int = 50
    ckpt_minutes: float = 5.0
    max_minutes: float = 50.0           # CUMULATIVE training time over all resumes of this arm (hard stop with a checkpoint)
    eval_n: int = 0                     # evaluate.py: 0 = every val_stride-th pair; else at most this many pairs
    sheets: int = 12
    dino: bool = False                  # evaluate.py: DINOv2-small feature distance (downloads weights from torch hub)
    heartbeat_sec: float = 60.0

    def __post_init__(self):
        c = self.canvas
        if isinstance(c, bool) or str(c).lower() in ("true", "false", "1", "0", "yes", "no"):
            c = "flat" if (c is True or str(c).lower() in ("true", "1", "yes")) else "none"
        self.canvas = str(c).lower()
        if self.pano_gen:
            self.nbr_p, self.elev_p = 0.0, 0.0
        if self.canvas not in ("none", "flat", "depth"):
            raise SystemExit(f"FATAL: --canvas must be none | flat | depth (or true / false), got {c!r}")

    @property
    def canvas_ch(self):
        """extra UNet input channels of the canvas"""
        return {"none": 0, "flat": 6, "depth": 7}[self.canvas] + int(self.type_ch) + int(self.canvas != "none" and self.cv_conf)

    @property
    def occ_ch(self):
        """extra UNet input channels of the occupancy layout condition"""
        return 0 if self.occ_cond == "none" else 6

    @property
    def prev_ch(self):
        """extra UNet input channels of the previous-output condition: warped noisy latent (4) + validity (1) + has-previous flag (1)"""
        return 6 if self.prev_cond else 0

    @property
    def type_ch(self):
        """canvas carries a 'source type' channel (0 none, 1 observed current / memory, 2 neighbour / generated), stored as type / 2, always the LAST canvas channel"""
        return self.canvas != "none" and self.nbr_p > 0

    @property
    def hw(self):
        h, w = self.res.split("x")
        return int(h), int(w)

    @property
    def pano_lat_hw(self):
        h, w = self.pg_hw.split("x")
        return int(h), int(w)

    @property
    def lat_hw(self):
        h, w = self.hw
        return h // 8, w // 8


def parse(argv=None, base=None):
    p = argparse.ArgumentParser(description="painter v0")
    base = base or Cfg()
    for f in dataclasses.fields(Cfg):
        v = getattr(base, f.name)
        if isinstance(v, bool):
            p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, default=v, type=lambda s: s.lower() in ("1", "true", "yes"), help=f"bool, default {v}")
        else:
            p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, default=v, type=type(v))
    p.add_argument("--ckpt", default="")
    pre, _ = p.parse_known_args(argv)
    if pre.arch == "sdturbo":                                        # arch-specific defaults (an explicit flag still wins). batch 4 = p2's A profile; lr 1e-4 UNVERIFIED for this task (p2's lr); amp auto = bf16 on Ampere+
        p.set_defaults(batch=4, lr=1e-4, amp="auto", warmup=300)
    a = p.parse_args(argv)
    d = vars(a)
    extra = {"ckpt": d.pop("ckpt")}
    cfg = Cfg(**d)
    assert cfg.mem in ("none", "fov", "random", "oracle"), cfg.mem
    assert cfg.obj in ("meanflow", "fm", "gan1"), cfg.obj
    assert cfg.disc_backbone in ("lpips_vgg", "dinov2_vits14"), cfg.disc_backbone
    if cfg.cv_conf and cfg.canvas == "none":
        raise SystemExit("FATAL: --cv-conf needs --canvas flat|depth")
    if cfg.obj == "gan1" and cfg.lpips_net != "vgg" and cfg.disc_backbone == "lpips_vgg":
        raise SystemExit("FATAL: --disc-backbone lpips_vgg needs --lpips-net vgg")
    assert cfg.only in ("", "latents", "depth", "colour", "elev", "pano", "occ"), cfg.only
    if cfg.occ_cond not in ("none", "gt", "pred") or cfg.occ_vis not in ("full", "front-accum"):
        raise SystemExit(f"FATAL: --occ-cond none|gt|pred and --occ-vis full|front-accum, got {cfg.occ_cond!r} / {cfg.occ_vis!r}")
    if cfg.occ_cond != "none" and cfg.arch != "sdturbo":
        raise SystemExit("FATAL: --occ-cond needs --arch sdturbo")
    if cfg.w_layout > 0 and cfg.occ_cond == "none":
        raise SystemExit("FATAL: --w-layout > 0 needs --occ-cond gt|pred")
    assert cfg.arch in ("small", "sdturbo"), cfg.arch
    if cfg.arch == "sdturbo":
        if cfg.obj != "gan1":
            raise SystemExit("FATAL: --arch sdturbo is trained with the one-step objective: --obj gan1")
        if cfg.canvas == "none":
            raise SystemExit("FATAL: --arch sdturbo needs --canvas flat|depth (the canvas is its image input)")
    if cfg.pano_gen and cfg.arch != "sdturbo":
        raise SystemExit("FATAL: --pano-gen true needs --arch sdturbo")
    if cfg.pano_gen and (cfg.chase or cfg.pano):
        raise SystemExit("FATAL: --pano-gen true is not combined with --chase / --pano (the 8-anchor ring)")
    if (cfg.prev_cond or cfg.seq_len > 1 or cfg.w_temporal > 0 or cfg.w_critic > 0) and not cfg.pano_gen:
        raise SystemExit("FATAL: --prev-cond / --seq-len > 1 / --w-temporal / --w-critic are implemented for --pano-gen true only")
    if cfg.paint_cache and (not cfg.pano_gen or cfg.canvas == "none"):
        raise SystemExit("FATAL: --paint-cache true needs --pano-gen true and --canvas flat|depth")
    if cfg.pc_keep not in ("hard", "blend", "none") or cfg.pc_prio not in ("real", "live") or cfg.pc_noise not in ("warp", "fixed", "fresh") or cfg.pc_frames < 1 or cfg.pc_feather < 0:
        raise SystemExit("FATAL: --pc-keep hard|blend|none, --pc-noise warp|fixed|fresh, --pc-frames >= 1, --pc-feather >= 0")
    if cfg.pc_context not in ("gen0", "all"):
        raise SystemExit("FATAL: --pc-context gen0|all")
    if cfg.pc_far_mode not in ("drop", "yaw"):
        raise SystemExit("FATAL: --pc-far-mode drop|yaw")
    if cfg.canvas_space not in ("latent", "pixel") or cfg.keep_live not in ("hard", "blend", "none") or cfg.keep_live_feather < 0:
        raise SystemExit("FATAL: --canvas-space latent|pixel, --keep-live hard|blend|none, --keep-live-feather >= 0")
    if cfg.mem_smooth % 2 == 0 or cfg.mem_min_views < 1:
        raise SystemExit("FATAL: --mem-smooth must be odd, --mem-min-views >= 1")
    if cfg.warp_space not in ("latent", "pixel"):
        raise SystemExit("FATAL: --warp-space latent|pixel")
    if cfg.pc_compare and not cfg.paint_cache:
        raise SystemExit("FATAL: --pc-compare true needs --paint-cache true")
    if cfg.seq_len < 1 or not 0.0 <= cfg.prev_real_p <= 1.0:
        raise SystemExit("FATAL: --seq-len >= 1 and 0 <= --prev-real-p <= 1")
    if cfg.w_critic > 0 and (cfg.occ_cond == "none" or not cfg.reader_ckpt):
        raise SystemExit("FATAL: --w-critic > 0 needs --occ-cond gt|pred (the layout the critic compares with) and --reader-ckpt PATH (train it with --train-reader true)")
    if cfg.train_reader and (not cfg.pano_gen or cfg.occ_cond == "none" or not cfg.reader_ckpt):
        raise SystemExit("FATAL: --train-reader true needs --pano-gen true --occ-cond gt|pred and --reader-ckpt OUT.pt")
    assert 0.0 <= cfg.nbr_p <= 1.0, cfg.nbr_p
    if cfg.canvas == "depth" and not cfg.smoke and not cfg.g2_ckpt:
        raise SystemExit("FATAL: --canvas depth needs --g2-ckpt PATH (the G2 stage-1 checkpoint the depth cache was built from); build the cache with `precompute --only depth --g2-ckpt PATH`")
    if cfg.only == "depth" and not cfg.g2_ckpt:
        raise SystemExit("FATAL: precompute --only depth needs --g2-ckpt PATH")
    assert 0.0 <= cfg.elev_p <= 1.0, cfg.elev_p
    return cfg, extra
