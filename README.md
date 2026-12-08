# reality-view-splats

An attempt to build a Tesla-style "Reality View" from a single dashcam: a third-person chase view of the own car in a reconstructed 3-D street, rotatable, photoreal, and fast. The approach was a Gaussian-splat scene built from the video (per drive in Stage D, as a live memory in Reality6), a one-step diffusion "fixer" to make renders look photographic, a 2-D blue path ribbon, object memory, and later a trained one-step "painter". **It never reached the target look.** Stage D produced decent chase videos on five Waymo drives, but only with ground-truth poses, tracks and future path, and a fit that saw future frames. The single-camera version that does not cheat (Reality6) is an untrained baseline whose photoreal output scores worse than its plain splat render and looks smeared when the view turns. The learned renderer was parked, and the painter has code and smoke tests only.

> Datasets: Waymo Open (non-commercial) and nuScenes (CC BY-NC-SA 4.0) are used; weights trained on them are gated, see [Checkpoints](#checkpoints). Research only; not for operating a vehicle.

## Demo

<!-- inline-videos -->
These play right here on GitHub (smaller copies; the full-quality files are in `media/`).

**Stage D on five Waymo drives: per-drive splat fit / photoreal chase view / real camera. Upper bound, not a single-camera model: it uses Waymo's five cameras, ground-truth poses, tracks and future path, and the fit saw future frames** ([full-quality file](media/stageD_all_drives_3way.mp4))

https://github.com/user-attachments/assets/70e0255e-5ac3-4a21-a4fb-05add280880c

**Stage D, dense city: splats / Stage D / real camera (flicker 1.95 against 2.55 for the real camera, passes)** ([full-quality file](media/stageD_dense_city_3way.mp4))

https://github.com/user-attachments/assets/954d2c39-e908-4fd5-bdca-c13771bb34e4

**Stage D, highway, the drive that fails the flicker check (1.32 against 1.20 for the real camera)** ([full-quality file](media/stageD_highway_3way.mp4))

https://github.com/user-attachments/assets/18f06a9e-867f-4c7a-ae97-8aa263f8db87

**learned v8 splat bank in place of the per-drive fit, dense city; this variant is where Difix draws invented cars (failure 6 below)** ([full-quality file](media/bank_final_3way.mp4))

https://github.com/user-attachments/assets/64953cba-2b66-4b10-af20-e1b8eed9d949

**learned persistent splat bank on the author's own 5-minute drive in Ho Chi Minh City (first 90 s); shows the coverage collapse described below** ([full-quality file](media/v8_bank_q1_5min.mp4))

https://github.com/user-attachments/assets/6a176b40-f3af-455f-8898-2b40279ad0e9

**Reality6, the honest single-camera version (untrained baseline) on the author's own drive: real camera / splat render / diffusion fixer. The fixer output smears; it scores worse than the plain splat render** ([full-quality file](media/reality6_p1_q1_baseline.mp4))

https://github.com/user-attachments/assets/3f7981cc-1f50-4602-a072-c65b55e330f3

**Earlier feed-forward splat head from the multi-head model (V5), Waymo validation drive: blurry, no photographic texture** ([full-quality file](media/reality_v5_city.mp4))

https://github.com/user-attachments/assets/9076ad33-cef9-4052-96ee-c20b05214274

**Same feed-forward splat head at V7, with a sky fix, Waymo validation drive** ([full-quality file](media/reality_v7_dense_city_sky_fix.mp4))

https://github.com/user-attachments/assets/a94b1e9c-d82c-4fb0-983c-ec3024207f25


Hero video: [media/stageD_all_drives_3way.mp4](media/stageD_all_drives_3way.mp4) (99 s). Five 20 s Waymo validation drives (dense city, highway, hard brake, cut-in, night). Left to right: the per-drive Gaussian-splat fit, the Stage D photoreal chase view, the real front camera. Stage D uses Waymo's five cameras, ground-truth poses and tracks and a ground-truth future path for the ribbon, so it is an upper bound, not a single-camera result (see "What worked and what failed"). Footage: Waymo Open Dataset (non-commercial, credit Waymo).

### More demos

| Video | What it shows | Footage |
|---|---|---|
| [stageD_dense_city_3way.mp4](media/stageD_dense_city_3way.mp4) | Stage D, dense city: splats / Stage D / real camera (flicker 1.95 against 2.55 for the real camera, passes) | Waymo val |
| [stageD_highway_3way.mp4](media/stageD_highway_3way.mp4) | Stage D, highway, the drive that fails the flicker check (1.32 against 1.20 for the real camera) | Waymo val |
| [bank_final_3way.mp4](media/bank_final_3way.mp4) | learned v8 splat bank in place of the per-drive fit, dense city; this variant is where Difix draws invented cars (failure 6 below) | Waymo val |
| [v8_bank_q1_5min.mp4](media/v8_bank_q1_5min.mp4) | learned persistent splat bank on the author's own 5-minute drive in Ho Chi Minh City (first 90 s); shows the coverage collapse described below | the author's own recording |

These five files are on the owner's cloud drive and are copied into `media/` by the release script (`media/DRIVE_MEDIA_WANTED.txt`). The file for the bank (`bank_final_3way`) is the "bank final" variant from the cloud index; its exact settings are not documented per file (unverified).

Also in `media/`:


- [reality6_p1_q1_baseline.mp4](media/reality6_p1_q1_baseline.mp4): real camera, splat-only render, and fixer output, own drive in Ho Chi Minh City (District 1 to Tan Binh). The right panel shows the failure: colour smearing and washed-out detail.
- [reality_v5_city.mp4](media/reality_v5_city.mp4) and [reality_v7_dense_city_sky_fix.mp4](media/reality_v7_dense_city_sky_fix.mp4): the earlier direct feed-forward splat head from the multi-head model on a Waymo validation drive (credit Waymo, non-commercial). Boxes, top-down view and camera inset are overlaid. Blurry, no photographic texture.
- Offline 3-D viewer (open `site/index.html` through any static server, or GitHub Pages): two keyframes of the own-drive Gaussian map that you can orbit. `sh scripts/serve_viewer.sh`, then http://localhost:8765/. Loaded and served without errors on 7 December 2026 (index, `viewer.js`, poses and the splat files all returned 200); rendering needs a browser with WebGL2.

## Results

### Reality6: untrained baseline, 288x512, one RTX 4090

Realism of the fixer settings against the plain splat render, on held-out views (frames not put into the memory, rendered at their real camera pose; 120 views, 22 orbit views).[^1] **LPIPS is a distance to the real frame: lower is closer.** KID uses CLIP ViT-B/32 features; for orbit views there is no real frame, so only the set-level KID against real frames applies.

| setting | LPIPS vs real (lower = closer) | KID, original view | KID, orbit views | fixer fps |
|---|---|---|---|---|
| splat only (no diffusion) | **0.343** | **0.0006** | 0.0039 | not applicable |
| fixer, 1x working scale, strength 0.3 | 0.421 | 0.0018 | 0.0034 | 47 |
| fixer, 1x, strength 0.45 | 0.431 | 0.0019 | 0.0032 | 46 |
| fixer, 2x, strength 0.2 | 0.396 | 0.0011 | 0.0036 | 20 |
| fixer, 2x, strength 0.3 | 0.407 | 0.0011 | 0.0035 | 20 |
| fixer, 2x, strength 0.45 | 0.412 | 0.0011 | 0.0034 | 20 |
| fixer, 2x, strength 0.6 | 0.417 | 0.0014 | 0.0035 | 20 |
| fixer, 2x, 0.45, two steps | 0.427 | 0.0012 | 0.0036 | 12 |
| fixer, 2x, 0.3, guidance 1.5 | 0.408 | 0.0010 | 0.0032 | 13 |
| fixer, 2x, 0.3, no depth control | 0.424 | 0.0011 | 0.0029 | 25 |

How to read it: at the original viewpoint the splat render is the real camera re-projected, so it is a hard baseline, and every fixer setting is farther from the real frame than the splat render (LPIPS 0.40-0.43 against 0.343). The fixer is 47 fps only at the cheapest working size (1x, painterly); at 2x it is 20 fps. At orbit views the fixer's KID is slightly lower (0.0029-0.0036 against 0.0039) on only 22 views, which is not strong evidence. The fixer therefore did not make the output closer to real photographs by these measures; its value was only that the frames look less like splat dots.[^1]

Pipeline speed and flicker (own drive clip, strength 0.2, 2x):[^2]

| measure | value |
|---|---|
| whole pipeline, per 10 fps frame | 59 ms = 17.0 fps without the depth models; 12.7 fps with them (depth runs on every 2nd frame) |
| fixer per call | 51.3 ms mean |
| temporal flicker (mean abs difference of consecutive frames, camera not orbiting): real camera / splat only / fixer output | 0.0864 / 0.1657 / 0.1060 |

### Stage D: per-drive splat fit + Difix, five Waymo drives (oracle poses, tracks and path)

Flicker is the motion-compensated mean difference of consecutive frames; pass means the Stage D video is no less stable than the real front camera.[^3]

| drive | flicker, Stage D | flicker, splats only | flicker, real front camera | pass | held-out PSNR of the splat fit (dB) |
|---|---|---|---|---|---|
| dense_city | 1.95 | 2.43 | 2.55 | yes | 22.66 |
| highway | 1.32 | 1.92 | 1.20 | **no** | 28.14 |
| hard_brake | 1.81 | 2.24 | 3.21 | yes | 22.99 |
| cut_in | 2.01 | 2.52 | 2.55 | yes | 24.87 |
| night | 0.65 | 0.88 | 3.35 | yes | 29.27 |

Invented vehicles (a detector finds a car in the output where no projected ground-truth box exists): 1-4% of detections for Stage D (3 of 156 on dense_city, 6 of 159 on hard_brake). For the learned splat bank plus Difix the count was 36-39%, but the boxes did not line up with those frames, so that number is unverified.[^3]

No headline realism metric exists for Stage D, and none was ever agreed: the author considered the version-to-version metrics unreliable.

## What worked and what failed

Worked:
- A per-drive Gaussian fit on five Waymo cameras gives a chase view that is rotatable and has few holes (held-out PSNR 22-29 dB), and a one-step Difix pass with a real-photo reference gives a photographic look on four of five drives with lower temporal flicker than the real camera.[^3]
- Reality6 runs from a plain video at about 13-17 fps on a 4090 with no per-scene optimisation: visual odometry for yaw, a speed head for distance, depth from Depth Anything V2 Small scale-aligned to a metric depth head, a persistent Gaussian memory, and a path ribbon on the ground.[^2]

Failed, exactly:
1. **The target look was not reached.** Rotated views of the Reality6 output show stretched building facades, smeared foliage, washed-out detail and drift to saturated colours (the right panel of the demo video). The splat colours are camera back-projections, not learned, and the diffusion model was only prompted, never trained for this task.[^1][^4]
2. **The fixer made held-out views worse by LPIPS** (0.40-0.43 against 0.343 for the plain render).
3. **Stage D is not a single-camera result.** It uses Waymo's five cameras, LiDAR-seeded splats, ground-truth tracks for movers, a ground-truth future path for the ribbon, and fit and reference photos from future frames. Hand-made stopgaps carry much of the look: temporal blend, road paste-back, sky panorama, car proxies. The highway drive still fails the flicker check (1.32 against 1.20).[^3]
4. **Previous output as the fixer reference drifts**: within about 5 s the frames drift back to the look of the splats, so it was rejected.[^3]
5. **Learned scene bank: coverage collapse on the own drive.** A 100k-Gaussian cap evicted near-road rows after a standstill, so the chase view lost the road. The learned conditioned renderer built on this bank was parked at that point.[^5]
6. **Learned bank plus Difix invents cars**: Difix draws the bank's dark blobs as vehicles.[^3]
7. **Painter GAN / SD-Turbo / MeanFlow variants (1-2 December)**: code and CPU smoke tests only; no trained checkpoint and no metric. See `docs/painter_status.md`.
8. **The road-first restart** (`docs/restart_plan.md`) never got past a labelled baseline.
9. Colours in all variants come from re-projected pixels, so parked cars seen from one side and pedestrian crowds stay blobby or leave patches.

## How it works

```mermaid
flowchart LR
  V[dashcam video, 10 fps] --> H[depth, speed, path heads]
  V --> O[visual odometry: yaw]
  H --> L[lift to Gaussians]
  O --> L
  L --> M[(world-frame Gaussian memory)]
  M --> R[gsplat chase render]
  R --> F[one-step fixer: SD-Turbo + depth ControlNet]
  F -->|write back colours| M
  F --> P[output frame + blue path ribbon]
```

Details are in `docs/design.md` (design, variants, rules), `docs/stage_d_results.md` (Stage D method and limits), `docs/restart_plan.md`, `docs/painter_status.md`, `docs/painter_occ_condition.md`. Code:

- `src/reality6/`: the Reality6 prototype (`run_proto.py` driver, `scene_memory.py`, `fixer.py`, `render.py`, `eval_realism.py`, `make_video.py`).
- `src/stage_d/`: Stage D (`stageD_fit.py`, `stageD_gen.py`, `stageD_ground.py`, `gen_difix.py`, `reality_view.py`) and the Waymo data and head code it imports. This is the same code as the multi-head repo.
- `src/painter/`: the painter (not runnable standalone).
- `site/`: dependency-free WebGL2 splat viewer and two keyframes.

## How to run

Checked on 7 December 2026: the viewer (`sh scripts/serve_viewer.sh`, needs only Python 3) and byte-compilation of every file in `src/` (torch 2.15.0, Mac). Everything else below needs a CUDA GPU and the gated weights and was not re-run after extraction (unverified).

Look at the existing result first, no GPU: `sh scripts/serve_viewer.sh` and open http://localhost:8765/.

To make your own:

```bash
pip install -r requirements.txt
cd src/reality6
sh setup_box.sh                      # downloads the ungated models listed in NOTICE.md
python run_proto.py --video my_drive.mp4 --tag q1 --out out --seconds 16 --show-from 3 --n-export 8
python eval_realism.py --heldout out/heldout --out out/realism.json --orbit out/orbit
python make_video.py --clip q1:out/q1 --metrics out/q1/q1_metrics.json --out demo.mp4
```

`run_proto.py` needs the multi-head checkpoint (gated, see below) for depth, speed and path. View the result: `sh scripts/serve_viewer.sh`.

## Checkpoints

All weights are gated or on request because they derive from Waymo Open data; none are in this repo and none go to the public GitHub Release [v1.0](https://github.com/workcaominh-gif/reality-view-splats/releases/tag/v1.0), which carries only the checksums and a pointer to the gated Hugging Face repository (access after confirming Waymo Open Dataset registration). Table with sizes and notes: [CHECKPOINTS.md](CHECKPOINTS.md); the cloud-drive paths are in `release/DRIVE_CHECKPOINTS_WANTED.txt`. Third-party models are downloaded by id.

## Data and licences

- Waymo Open Dataset (non-commercial): Stage D drives, multi-head training. Credit Waymo.
- nuScenes (CC BY-NC-SA 4.0): painter code only.
- Own recording: the Ho Chi Minh City drive in the demo and the `.splat` files.
- Third-party code and models (Difix, SD-Turbo, ControlNet, Depth Anything V2, TAESD, gsplat) are linked, not vendored; see [NOTICE.md](NOTICE.md). Our code is MIT.

## Limitations

- One own-drive clip with no ground truth; every number in the Reality6 table comes from that run's held-out frames.
- LPIPS and KID are weak proxies for "looks like a real photo"; no user study was done.
- The Stage D numbers come from five drives and use ground-truth inputs.
- No phone timing; speeds are for one RTX 4090.
- Which clip the 120 held-out views were taken from is not recorded in the result file (the run directory suggests the own drive; unverified).

## Citation

- Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering", SIGGRAPH 2023; gsplat (Ye et al.).
- Wu et al., "Difix3D+: Improving 3D Reconstructions with Single-Step Diffusion Models", CVPR 2025.
- Sauer et al., "Adversarial Diffusion Distillation" (SD-Turbo), 2023.
- Zhang et al., "Adding Conditional Control to Text-to-Image Diffusion Models" (ControlNet), ICCV 2023.
- Yang et al., "Depth Anything V2", NeurIPS 2024.
- Sun et al., "Scalability in Perception for Autonomous Driving: Waymo Open Dataset", CVPR 2020.
- Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.
- Dashsplat (https://github.com/R44VC0RP/dashsplat) for the photographic road-layer idea.

[^1]: Private research repo `webui/media/reality6/realism.json` (copy: `media/realism.json`) and `summary.json` (verdict text: plain render 0.34 vs photoreal 0.40, "lower is closer to the real frame").
[^2]: `webui/media/reality6/summary.json` (speed and flicker tables) and `q1_metrics.json`, `road_metrics.json`.
[^3]: Stage D README and notes, git `661313a`, `eval/results/fcw/world_gt/videos/12_v8/stageD/README.md` (copy of the relevant parts: `docs/stage_d_results.md`).
[^4]: `webui/media/reality6/summary.json` (`verdict_html`) and the demo video.
[^5]: git commit `e2fd8c9` ("Q1 chase-view coverage collapse = 100k bank cap evicting near-road rows after a standstill; learned renderer parked"), `eval/fcw/hydra/v8_collapse_diag.py`.
