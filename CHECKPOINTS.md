# Checkpoints

No weights are stored in git, and nothing is in `release/`. None of the files below is on the machine this repo was extracted on, so no size or sha256 could be recorded for them.

| file | what it is | size (from notes) | local sha256 | publishable |
|---|---|---|---|---|
| `stageD/static.pt` | Stage D static-scene Gaussian fit of one Waymo drive | about 85 MB | not available (cloud storage only) | **No, gated / on request.** Derived from Waymo Open Dataset data (non-commercial licence). |
| `reality_view/ckpt/actors_v2_best.pt` | learned actor (moving object) model of the Reality View | about 47 MB | not available (cloud storage only) | **No, gated / on request.** Trained on Waymo and the author's own drives. |
| `v7_5.pt` (from the sibling repo `multihead-driving-vit`) | multi-head ViT-S used by Reality6 for depth, speed and path | 86.6 MB, sha256 `68392507682b7828e7620b7efd4bc868bcdff6932c3a55d97a1a070762235fe5` | yes | **Gated:** Hugging Face after confirming Waymo Open Dataset registration. Not for operating a vehicle. |

Models that are downloaded by id at run time and are not ours: `stabilityai/sd-turbo`, `madebyollin/taesd`, `thibaud/controlnet-sd21-depth-diffusers`, `depth-anything/Depth-Anything-V2-Small-hf`, `openai/clip-vit-base-patch32`, and `nvidia/difix_ref` for Stage D. Check each model card for its licence before use.
