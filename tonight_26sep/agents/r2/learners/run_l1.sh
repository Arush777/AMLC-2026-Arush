#!/usr/bin/env bash
# Level-1 learner variants on the India rehearsal (noise-strip A features). One at a time, 16 threads.
cd /home/arush/amlc_ws/agents/r2/learners
export POLARS_MAX_THREADS=16 OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/arush/amlc_cpu/bin/python
for V in "repro" "ic --ic llm" "mono --mono" "ff05 --ff 0.5"; do
  N=${V%% *}; ARGS=${V#"$N"}
  $PY l1_variants.py --name $N $ARGS --save-oof > logs/l1_$N.log 2>&1
  echo "l1_$N rc=$? $(date +%H:%M)" >> logs/runlog.txt
done
