# Stage D reality view: results and limits (Waymo drives) (per-drive splat fit + Difix-ref + path ribbon)

Chase camera 12 m behind, 6.5 m up, 22 deg down; 20 s at 10 fps; 1280x720 (`*_stageD.mp4`), 640x360 (`*_small.mp4`),
3-way side by side: fitted splats | Stage D photoreal | real front camera (`*_3way.mp4`).
Flicker raw = mean abs difference of consecutive frames (RGB levels, 640x360); it is dominated by camera motion, which differs
between the chase view (looking down at the road) and the forward front camera. Flicker comp = the same after warping the previous
frame onto the current one with DIS optical flow (forward-backward consistent pixels): temporal instability. Pass = comp Stage D <= comp real.
PSNR = splat fit on held-out FRONT frames (every 10th), non-sky, with movers.

| drive | segment | frames | flicker comp Stage D | comp splats | comp real front | pass | flicker raw Stage D | raw splats | raw real front | held-out PSNR (dB) |
|---|---|---:|---:|---:|---:|:-:|---:|---:|---:|---:|
| dense_city | 9243656068381062947 | 198 | 1.95 | 2.43 | 2.55 | yes | 9.41 | 10.96 | 7.77 | 22.66 |
| highway | 2506799708748258165 | 199 | 1.32 | 1.92 | 1.20 | no | 4.90 | 7.15 | 2.37 | 28.14 |
| hard_brake | 902001779062034993 | 198 | 1.81 | 2.24 | 3.21 | yes | 11.33 | 12.85 | 15.49 | 22.99 |
| cut_in | 7799643635310185714 | 198 | 2.01 | 2.52 | 2.55 | yes | 9.71 | 11.33 | 9.36 | 24.87 |
| night | 11901761444769610243 | 196 | 0.65 | 0.88 | 3.35 | yes | 4.30 | 4.22 | 5.02 | 29.27 |

## How the published videos are made (Stage D v4; night v3, which is the same because it has no movers; highway v5)

1. **Per-drive splat fit** (`stageD_fit.py`):
   - gsplat fitted to all 5 cameras over the whole 20 s, starting from LiDAR cells;
   - every 10th FRONT frame held out;
   - movers are rigid splat sets on the ground-truth tracks, refitted with 14k steps.
2. **Chase render** (`stageD_gen.py`): 12 m behind, 6.5 m up, 22 deg down, f = 0.5 W.
   - Static splats are removed in the swept volumes of moving tracks (ghost trails) and in the ego volume.
   - Near movers that the cameras barely saw (the car behind the ego; Waymo has no rear camera) are drawn as clean car or person proxies (`stageD_proxy.py`).
3. **Road layer** (`stageD_ground.py`): every road pixel is taken from the real HR photo (FRONT, FRONT_LEFT, FRONT_RIGHT) that saw it from closest.
   - LiDAR occlusion check.
   - Moving-car footprints and their shadows are rejected.
   - Full resolution with a feathered edge.
   - Road never seen is continued along the heading and labelled predicted.
4. **Sky** (`stageD_sky.py`): one panorama per drive from textureless no-LiDAR pixels of the real photos, pasted back after Difix.
5. **Difix-ref** (nvidia/difix_ref, one step, t=149):
   - reference = the best real photo of any camera (dashsplat score and hold rule);
   - the previous output, warped by the render depth, is blended in (0.6 into the input, 0.7 into the output) where it is consistent;
   - observed road pasted back exactly up to 25 m.
6. **Ribbon:** blue path ribbon (#3D8BFF, 45 %) from the ego's next 3 s of poses (ground truth, i.e. an oracle path).

**Stopgaps, not the product.** The temporal blend (step 5), the road paste-back, the sky paste and the car proxies are hand-made. They are baselines until the learned replacements in the (unpublished) project plan (temporal Difix fine-tune or distillation, memory-slot movers) take over.

## Flicker A/B on dense_city frames 60-119

Motion-compensated flicker; the real front camera is 2.38.

| setting | Stage D | splat input |
|---|---:|---:|
| t199 | 2.89 | 2.65 |
| t149 | 2.33 | 2.65 |
| road-layer fixed frame grid | 2.78 | 2.35 |
| previous output as Difix reference | 2.15 | 2.35 |
| final settings | **1.94** | 2.35 |

Using the previous output as the reference was rejected: within about 5 s the frames drift back to the look of the splats.

**Highway, frames 60-119** (real camera 1.08):
- t149: 1.39
- t99: 1.47
- blend 0.7/0.85: 1.27
- full-resolution road layer: 1.35
- full-resolution road layer + blend 0.7/0.85: 1.16
- full-resolution road layer + blend 0.8/0.9: **1.07**

**highway v5** = full-resolution road layer + blend 0.8/0.9 over the whole 20 s: 1.32 against 1.20 for the real camera. Still 0.12 short. More hand blending is not the fix; the learned temporal Difix in the (unpublished) project plan is.

## Known limits

- **Highway:** fails the flicker check, 1.32 against 1.20 for the real camera.
  - The real camera is unusually steady there.
  - The rest comes from thin lane lines and the median edge shimmering.
- **Night:** the wet road's street-light reflections depend on viewpoint; the road layer copies them from the real camera's view.
- **Parked cars:** blobby wherever the cameras saw them from one side only.
- **Pedestrian crowds:** they leave sidewalk patches where the LiDAR check rejected photo pixels.
- **Ground truth everywhere:** poses, tracks and the future path are ground truth, and the fit and reference photos use future frames. the (unpublished) project plan has the plan to replace each with the learned model.

## Learned world model + Difix (dense_city)

- **`bank_ep1_3way.mp4`:** v8 run 2 learned splat bank (epoch 1) / bank + Difix-ref / Stage D per-drive fit.
- **`bank_final_3way.mp4`:** the same with the final bank checkpoint (epoch 7).
- **Flicker:** each panel shows its motion-compensated flicker; raw numbers are in the `_metrics.json` files.
- **`bank_final_t_3way.mp4`:** final bank + Difix-ref at t149 with a flow-warped temporal blend (stopgap). Flicker 1.60, against 0.68 for the bank alone, 6.54 for plain per-frame Difix, and 2.17 for the Stage D fit.

## How often the redraw invents vehicles (`stageD_halluc.py`, `halluc/`)

- **Method:** a COCO Faster R-CNN v2 detector (vehicles, score >= 0.6, >= 28 px tall at 720p) on every 5th frame. Each detection is checked against all Waymo vehicle boxes (moving and parked) projected into the same chase camera.
- **Invented** = no projected box nearby (box grown by 30 % + 16 px, or IoU > 0.1).

| video | detections | invented | per frame | share |
|---|---:|---:|---:|---:|
| Stage D dense_city | 156 | 3 | 0.08 | 1.9 % |
| Stage D highway | 52 | 1 | 0.03 | 1.9 % |
| Stage D hard_brake | 159 | 6 | 0.15 | 3.8 % |
| Stage D cut_in | 348 | 3 | 0.08 | 0.9 % |
| Stage D night | 3 | 3 | 0.08 | (3 detections, all reflections) |
| learned bank + Difix, plain | 231 | 83 | 2.24 | 36 % (unverified) |
| learned bank + Difix, temporal | 258 | 101 | 2.73 | 39 % (unverified) |

The bank rows are not reliable yet. The projected boxes do not line up with the bank frames (wrong scale; see `halluc/halluc_bank_final_difix_temporal_example.jpg`). The v8_scene demo should dump its per-frame view matrix before this number is trusted. The example does show that Difix draws the bank's dark blobs as cars.

## All drives in one video

`all_drives_stageD_3way.mp4` (99 s) plays the 5 published 3-ways in order: dense_city, highway, hard_brake, cut_in, night.

## Earlier versions

Earlier versions are not included.
- **v2:** t199, no sky, no cleanup.
- **v3:** t149 plus blend, before the proxies and the full-resolution road layer.
- **v4 highway:** half-resolution road layer, blend 0.6/0.7.
