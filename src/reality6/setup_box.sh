#!/bin/bash
# Phase 6 prototype: environment on a Vast.ai PyTorch box (template "PyTorch (Vast)", torch at /venv/main). Models download from Hugging Face on first use
# (stabilityai/sd-turbo, madebyollin/taesd, thibaud/controlnet-sd21-depth-diffusers, depth-anything/Depth-Anything-V2-Small-hf, openai/clip-vit-base-patch32): all ungated.
# Layout expected by run_proto.py: work/r6/{ckpt/v7_5.pt, hydra/{world.py,v75_heads.py,splat.py,modeling_finetune.py}, code/*.py (this folder)}
/venv/main/bin/pip install -q diffusers transformers accelerate lpips scipy opencv-python-headless safetensors timm einops gsplat
