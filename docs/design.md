# Technical design (as planned, with what was built)

The target: a Tesla-style "Reality View", a third-person chase view of the own car in a reconstructed street, generated in real time from one forward dashcam. This file keeps the technical design from the planning notes. Planning, budgets and task splits are left out.

## Pipeline as designed

1. **Encoder.** One video ViT-S trunk (16 frames) with perception heads (depth, ego motion, path). The multi-head model in the sibling repo `multihead-driving-vit` provides these for the baseline.
2. **Lift to 3-D.** Per-pixel depth becomes Gaussians (position, size, colour) in a persistent world-frame memory kept with the ego pose. New observations refresh what the camera sees now; the rest (beside and behind the car) comes from memory. The memory is the world state.
3. **Render.** gsplat renders the memory from a virtual chase camera (12 m behind, 6.5 m up, 22 deg down in Stage D; the 288x512 Reality6 prototype orbits around the car).
4. **Fixer.** A one-step diffusion model turns each render into a photographic-looking frame: it removes splat artefacts and fills holes, conditioned on the render's depth so the geometry stays fixed. The previous output, warped to the new pose, is given as extra input so frames do not flicker, and fixed pixels are written back into the Gaussian colours so a region is cleaned once.
5. **HUD.** A blue path ribbon from the path head, drawn on the ground plane.

Design rules from the plan:
- Photorealism and speed may not be traded away; resolution and model size may. Every renderer experiment reports frame rate and a realism measure together.
- No black holes: the output must always be a complete picture; unseen regions come from memory first, then from what the generator learned.
- Full 360 degrees: the painter should output a complete scene at any yaw, checked by rotating away and back.
- Fixed geometry (projection, transforms, rasterisation) is allowed in the pipeline. Any hand rule that chooses or blends photos is a labelled baseline only; the product should be learned.

## Variants that were built

| name | what | state |
|---|---|---|
| Stage D | per-drive Gaussian-splat fit on all five Waymo cameras, ground-truth movers, Difix one-step fixer with a real-photo reference, road layer, sky panorama, ribbon | worked on 5 Waymo drives with oracle poses, tracks and path (see `stage_d_results.md`) |
| Learned scene bank (v8) | feed-forward splat bank with gated voxel fusion, learned keep score and ownership | coverage collapse on the own drive: the 100k-Gaussian cap evicted near-road rows after a standstill |
| Learned conditioned renderer | widened conv_in on a one-step generator, conditioned on bank classes, instance boxes and gated history reprojected with ego and actor motion | parked |
| Road-first restart | world-fixed road height field with a learned curb and completion (`restart_plan.md`) | plan and a labelled baseline only |
| Reality6 | dashcam video to Gaussian memory to chase render to SD-Turbo + depth-ControlNet fixer, 288x512 | untrained baseline, measured (README) |
| Painter | one-step latent painter, pose-conditioned, with memory, GAN and SD-Turbo variants, panorama and occupancy conditions | code and CPU smoke tests only (`painter_status.md`) |
