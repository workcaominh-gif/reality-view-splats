#!/bin/bash
# movers-only refit (4x the steps) for the 5 drives (gt7), after the fit queue; Drive work_<tag>/movers.pt replaced (old kept as movers_v1.pt)
for i in $(seq 1 120); do grep -q "all done" work/jobs/stageD_fit_all2.log 2>/dev/null && break; sleep 30; done
cd work/hydra7c && export PYTHONPATH=work/hydra7c:work PYTHONWARNINGS=ignore
DRV=data/world_gt/v8/stageD
for t in dense_city highway hard_brake cut_in night; do
  W=work/stageD/mv_$t; mkdir -p $W; cp $DRV/work_$t/static.pt $DRV/work_$t/movers.pt $W/ 2>/dev/null || { echo "$t no work"; continue; }
  STEM=$(python -c "import stageD_drive as d; print(d.prep('$t'))" | tail -1)
  timeout 1800 python -u stageD_fit.py --stem $STEM --out $W --movers-only --mover-iters 14000 --mover-secs 1200 > work/stageD/mv_$t.log 2>&1 || { echo "$t FAILED"; continue; }
  cp -n $DRV/work_$t/movers.pt $DRV/work_$t/movers_v1.pt; cp $DRV/work_$t/fit_report.json $DRV/work_$t/fit_report_v1.json 2>/dev/null
  cp $W/movers.pt $W/fit_report.json $DRV/work_$t/ && echo "$t movers v2: $(tail -1 work/stageD/mv_$t.log)"
done
echo "MOVERS DONE"
