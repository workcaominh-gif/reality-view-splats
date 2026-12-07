# Painter (1-2 December 2026): status

The "painter" is a small one-step generator meant to output a complete, photoreal view of the scene from any requested camera pose, from the front camera's history plus memory. It was developed on nuScenes (six cameras) in `src/painter/`.

## What exists

- Latent UNet painter with Plucker-ray pose control and retrieved memory frames, trained with MeanFlow (one step, no teacher) or flat flow matching.
- Reprojection and depth canvases (forward z-buffer splat across frames), colour matching, neighbour canvas, panorama ring and a single cylindrical-panorama generator.
- A one-step GAN generator (L1 + LPIPS + hinge GAN, canvas-confidence channel, canvas dropout) and a pretrained SD-Turbo + LoRA generator conditioned on the canvas.
- 3-D semantic occupancy as a layout condition (`painter_occ_condition.md`), temporal training with previous-output conditioning, an inference-time paint cache, memory consistency checks.
- Elevated chase-camera pseudo-targets from six-camera metric depth.

## What was measured

Nothing on real data. The development notes mark every part as "code only" or "code + CPU smoke only": the checks run were `smoke*.py` on synthetic inputs and real TAESD / LPIPS weights, on CPU. No trained checkpoint, no LPIPS or PSNR number, and no rendered drive from the painter exists in the files that were extracted. The gates proposed for it (for example: memory closes at least 50% of the LPIPS gap to an oracle on side and back cameras; at least 30 fps on a 4090) were never evaluated. Whether a GPU run happened that left no result file is unknown (unverified).

## Why it is in this repo

It records the direction the work took after the Reality6 baseline: from a depth-lifted splat memory plus an off-the-shelf fixer to a trained generator. It does not show that this direction works.

## Dependencies not included

`painter/config.py`, `model.py` and `runtime.py` import `eval.fcw.e2e` (the nuScenes world model with a frozen collision-warning trunk) and `eval.fcw.p2` (SD-Turbo LoRA machinery). Those modules belong to other projects and are not in this repo, so the painter does not run standalone.
