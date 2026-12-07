# Third-party material

Our own code is MIT (see LICENSE). Everything below has its own terms. Licence statements marked "unverified" were not checked against the source on the machine used for this extraction; read the linked pages before reuse.

## Datasets (not redistributed)

- **Waymo Open Dataset** (Sun et al., CVPR 2020): the Stage D drives and the multi-head model's training data. Non-commercial terms, https://waymo.com/open/terms. Frames in `media/reality_v5_city.mp4` and `media/reality_v7_dense_city_sky_fix.mp4` are renders of validation drives shown for non-commercial research, credit Waymo.
- **nuScenes** (Caesar et al.): used by the unfinished painter code. CC BY-NC-SA 4.0 (unverified here).
- **Own drive:** `media/reality6_p1_q1_baseline.mp4` and the `.splat` files in `site/data/` come from a drive recorded by the repo author in Ho Chi Minh City (District 1 to Tan Binh). The original prototype video also showed a second, third-party dashcam clip; that part is not included.

## Third-party code and models (linked, not vendored)

- **Difix3D+ / `nvidia/difix_ref`** (NVIDIA): the one-step fixer in Stage D, https://github.com/nv-tlabs/Difix3D. Licence unverified; not vendored. `src/stage_d/gen_difix.py` expects its `pipeline_difix.py` under `work/difix/`.
- **SD-Turbo** (Stability AI, `stabilityai/sd-turbo`): the one-step diffusion model of Reality6 and the painter. Its licence has non-commercial research terms in at least one release (unverified here); check the model card.
- **ControlNet SD 2.1 depth** (`thibaud/controlnet-sd21-depth-diffusers`), **TAESD** (`madebyollin/taesd`), **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf`), **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, used for KID): all pulled by id at run time. Licences unverified.
- **gsplat** (https://github.com/nerfstudio-project/gsplat): Gaussian rasteriser. Apache-2.0 per its repository (unverified here).
- **Dashsplat** (https://github.com/R44VC0RP/dashsplat): the idea of a photographic road layer and an observed-versus-filled ground was taken from it; no code copied.
- **antimatter15 splat format**: the `.splat` files and the viewer's parser follow https://github.com/antimatter15/splat (MIT per its repository, unverified); the viewer is our own dependency-free WebGL2 code.
- **VideoMAE V2** trunk code is used by the multi-head model that supplies depth and path heads: see `multihead-driving-vit/NOTICE.md`.
