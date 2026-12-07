#!/bin/bash
# Painter v0 on a Colab GPU session (T4 / L4 / A100 / 4090 box). Everything resumable from Drive. Style of eval/fcw/e2e/colab_g2.sh. Launch detached like the other jobs:
#   JOB_NAME=painter JOB_CMD="bash work/painter_code/painter/colab_painter.sh all" python work/launch.py
#   modes:  setup | nusc-pack | prep | smoke | bench | train ARM | eval ARM | all | compare | status        ARM = none | fov | random | oracle
# RUN `smoke` FIRST on the VM (real TAESD + LPIPS + trunk, tiny synthetic data), then `bench`, then `all`.
# Code: upload the repo subset to work/painter_code with `colab upload` (same layout as the repo): painter, eval/fcw/e2e (imported: Trunk, runtime), tools/data_engine/{r3_torch.py,vendor/},
#       eval/fcw/ckpt_local/AplusVN_probe_r3h.pt.   Do NOT run any other arm / job on the same GPU.
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
set -o pipefail
D=data
CODE=work/painter_code
OUT=$D/painter/v0                 # Drive: <arm>/ holds latest.pt, step_N.pt, train.log (APPENDED), heartbeat.json, eval output
LOC=work/painter_runs         # local run folders; every checkpoint is copied to $OUT/<arm> and the size verified
NUSC=work/nusc6               # LOCAL copy of the 6-camera subset (never read from Drive during training)
CACHE=work/painter_cache      # LOCAL: TAESD latents + trunk tokens
STEPS=${STEPS:-6000}              # identical for every arm; each arm also stops at the CUMULATIVE cap MAX_MIN (default 50). Check `bench` s/it so that STEPS fits in MAX_MIN.
MAX_MIN=${MAX_MIN:-50}
SEED=${SEED:-0}
export PYTHONPATH=$CODE
cd $CODE
mkdir -p work/jobs
if [ "$1" != setup ] && [ "$1" != smoke ]; then
  [ -d data ] || { echo "Drive is not mounted at work/drive: mount it first (colab drivemount)"; exit 1; }
  mkdir -p $OUT
fi
R3H=$CODE/eval/fcw/ckpt_local/AplusVN_probe_r3h.pt
COMMON="--r3h $R3H --nusc-root $NUSC --nusc-split $NUSC/split.json --cache $CACHE --seed $SEED --elev-p ${ELEV_P:-0}"   # old modes: no elevated targets unless ELEV_P is set
arm_flags() {   # identical everywhere except the memory mode
  case "$1" in
    none)   echo "--arm none --mem none --k-mem 0";;
    fov)    echo "--arm fov --mem fov --k-mem 4";;
    random) echo "--arm random --mem random --k-mem 4";;
    oracle) echo "--arm oracle --mem oracle --k-mem 4";;
    *) echo "unknown arm $1" >&2; exit 1;;
  esac
}
train_arm() { python -m painter.train $COMMON $(arm_flags $1) --out $LOC/$1 --ckpt-mirror $OUT/$1 --steps $STEPS --max-minutes $MAX_MIN; }
eval_arm()  { python -m painter.evaluate $COMMON $(arm_flags $1) --out $OUT/eval --ckpt $OUT/$1/latest.pt --dino ${DINO:-false}; }

case "$1" in
setup)
  pip install -q diffusers transformers accelerate lpips timm nuscenes-devkit opencv-python-headless
  nvidia-smi --query-gpu=name,memory.total --format=csv
  python -c "import torch,diffusers,lpips;print('torch',torch.__version__,'diffusers',diffusers.__version__)"
  ;;
smoke)       # tiny synthetic data, REAL TAESD / LPIPS / trunk if installed: unit checks, 4-step train, resume, evaluate. Must pass before anything else.
  python -m painter.smoke
  ;;
nusc-pack)   # CPU, once: Drive keyframe tarballs -> 6-camera subset (100 train + 30 val scenes, ~6 GB) -> one tar on Drive
  if [ -f $D/painter/nusc6.tar ]; then echo "have $D/painter/nusc6.tar"; tar xf $D/painter/nusc6.tar -C work; exit 0; fi
  python -m painter.nusc6_subset --meta $D/nuscenes/meta/v1.0-trainval --blobs $D/nuscenes/raw --out $NUSC --train-scenes ${TRAIN_SCENES:-100} --val-scenes ${VAL_SCENES:-30} \
    && tar cf $D/painter/nusc6.tar -C work nusc6
  ;;
prep)        # local-disk copy of the subset + cache of TAESD latents and trunk tokens (resumable per scene); the cache is also tarred to Drive once
  [ -d $NUSC ] || { [ -f $D/painter/nusc6.tar ] && tar xf $D/painter/nusc6.tar -C work || { echo "run nusc-pack first"; exit 1; }; }
  [ -f $CACHE/stats.json ] || { [ -f $D/painter/cache.tar ] && tar xf $D/painter/cache.tar -C work; }
  python -m painter.precompute $COMMON && { [ -f $D/painter/cache.tar ] || tar cf $D/painter/cache.tar -C work painter_cache; }
  ;;
prep-depth)  # (i) add G2 depth maps to an EXISTING cache (latents / tokens untouched, resumable per scene). G2CKPT = the e2e stage-1 checkpoint (step_20000.pt)
  [ -n "$G2CKPT" ] && [ -f "$G2CKPT" ] || { echo "set G2CKPT=/path/to/step_20000.pt"; exit 1; }
  python -m painter.precompute $COMMON --only depth --g2-ckpt $G2CKPT
  ;;
train-depth) # (ii) train / eval an arm with the depth canvas: CANVAS=depth G2CKPT=... bash colab_painter.sh train-depth fov   (extra flags are appended to every train / eval command via XFLAGS)
  [ -n "$G2CKPT" ] && [ -f "$G2CKPT" ] || { echo "set G2CKPT=/path/to/step_20000.pt"; exit 1; }
  XFLAGS="--canvas depth --g2-ckpt $G2CKPT"
  python -m painter.train $COMMON $(arm_flags $2) $XFLAGS --out $LOC/${2}_depth --arm ${2}_depth --ckpt-mirror $OUT/${2}_depth --steps $STEPS --max-minutes $MAX_MIN
  ;;
prep-elev)   # (iii) elevated pseudo-targets (elev.py) added to an EXISTING cache; resumable per scene. pip install transformers first. ELEV_MODEL = Hugging Face depth model id (UNVERIFIED default)
  python -m painter.precompute $COMMON --only elev --elev-poses ${ELEV_POSES:-4} --elev-depth-model ${ELEV_MODEL:-depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf}
  ;;
train-elev)  # (iv) depth canvas + neighbour canvas + elevated targets: G2CKPT=... bash colab_painter.sh train-elev fov
  [ -n "$G2CKPT" ] && [ -f "$G2CKPT" ] || { echo "set G2CKPT=/path/to/step_20000.pt"; exit 1; }
  python -m painter.train $COMMON $(arm_flags $2) --canvas depth --g2-ckpt $G2CKPT --nbr-p 0.5 --elev-p ${ELEV_P_TRAIN:-0.5} --out $LOC/${2}_elev --arm ${2}_elev --ckpt-mirror $OUT/${2}_elev --steps $STEPS --max-minutes $MAX_MIN
  ;;
bench)       # 40 steps of the fov arm, prints s/it
  python -m painter.train $COMMON $(arm_flags fov) --out work/painter_bench --resume false --steps 40 --log-every 10 --max-minutes 10
  ;;
train)  train_arm $2 ;;
eval)   eval_arm $2 ;;
all)         # none -> fov -> random -> oracle, one after another, identical seed and STEPS; evaluation right after each arm; then the gate table
  for a in none fov random oracle; do
    echo "=== arm $a $(date)"; train_arm $a || { echo "arm $a failed"; exit 1; }
    eval_arm $a
  done
  python -m painter.compare $OUT/eval | tee -a $OUT/eval/compare.txt
  ;;
compare) python -m painter.compare $OUT/eval ;;
status)
  for a in none fov random oracle; do tail -n 2 $OUT/$a/train.log 2>/dev/null; cat $OUT/$a/heartbeat.json 2>/dev/null; echo; done; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
  ;;
*) echo "usage: $0 setup|smoke|nusc-pack|prep|prep-depth|prep-elev|train-elev ARM|train-depth ARM|bench|train ARM|eval ARM|all|compare|status"; exit 1;;
esac
