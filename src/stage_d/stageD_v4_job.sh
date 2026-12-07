#!/bin/bash
# Stage D v4 = v3 + proxies for barely-seen near movers + road layer over near-flat surfaces. $1 = final_a|final_b log to wait for, rest = tags.
LOG=$1; shift
for i in $(seq 1 120); do grep -q "all done" work/jobs/stageD_$LOG.log 2>/dev/null && break; sleep 30; done
DRV=data/world_gt/v8/stageD; mkdir -p $DRV/v3
for t in "$@"; do for s in .mp4 _small.mp4 _3way.mp4 _mid.png _metrics.json; do [ -f $DRV/${t}_stageD$s ] && cp $DRV/${t}_stageD$s $DRV/v3/; done; done
cd work/hydra7c && export PYTHONPATH=work/hydra7c:work PYTHONWARNINGS=ignore
timeout 7200 python -u stageD_drive.py gen "$@" --wait 600 --need_mb 11000 --name v4 --main 1 --gen_args "--t 149 --w_in 0.6 --w_out 0.7"
echo "V4 DONE"
