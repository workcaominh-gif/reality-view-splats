#!/bin/bash
# Difix-ref on the learned v8 splat-bank frames (gt7), then 3-way compare. CKPT tag in $1 (e.g. ep1), bank frame dir in $2.
TAG=${1:-ep1}; BANK=${2:-data/world_gt/v8/raw_frames/dense_city_bank}
R=data/world_gt/v8/raw_frames; O=work/stageD/bank; DRV=data/world_gt/v8/stageD
mkdir -p work/difix $O && cp -n data/tmp_difix/*.py work/difix/
# optional gate: wait for a marker line in a log ($3 = log, $4 = text), e.g. the v4 renders and the bank demo dump
if [ -n "$3" ]; then for i in $(seq 1 120); do grep -q "$4" $3 2>/dev/null && break; sleep 30; done; fi
if [ -n "$5" ]; then for i in $(seq 1 120); do grep -q "DEMO_COPIED" $5 2>/dev/null && break; sleep 30; done; fi
cd work/hydra7c && export PYTHONPATH=work/hydra7c:work PYTHONWARNINGS=ignore
for i in $(seq 1 30); do F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$F" -ge 12000 ] && break; echo "wait gpu $F"; sleep 60; done
timeout 2400 python -u gen_difix.py --frames $BANK --mask_dir $R/dense_city --out $O --name bank_${TAG}_difix || exit 1
V2=data/world_gt/v8/stageD/dense_city_stageD.mp4   # latest Stage D (drive frame 0..), else real front
if [ -f "$V2" ]; then S3="Stage D per-drive fit (latest)|$V2|15"; else S3="real front camera|$O/bank_${TAG}_difix_3way.mp4|0"; fi
timeout 900 python -u stageD_compare.py --out $O/bank_${TAG}_3way.mp4 --n 183 \
  --stream "learned bank splats|$BANK|0" --stream "learned bank + Difix-ref|$O/bank_${TAG}_difix.mp4|0" --stream "$S3"
cp $O/bank_${TAG}_* $DRV/ && echo "BANK DONE $TAG"
