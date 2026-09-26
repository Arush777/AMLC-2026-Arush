#!/usr/bin/env bash
# France route: level-2 trained on the France-route US/IN 5-fold OOF (fv2 v2, CV 0.98913), applied to France test pair probs.
cd /home/arush/amlc_ws/agents/r2/learners
export POLARS_MAX_THREADS=16 OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/arush/amlc_cpu/bin/python
until grep -q "l1_ff05" logs/runlog.txt 2>/dev/null; do sleep 20; done
V=/home/arush/amlc_ws/fv2/runs
for C in s1 s1v; do
  $PY l2_stack.py --oof $V/v2/oof.parquet --name F_$C --ctx $C --hedge $V/v2_nollm/oof.parquet \
     --apply $V/v2/fr_pred/pair_probs.parquet --apply-hedge $V/v2_nollm/fr_pred/pair_probs.parquet > logs/F_$C.log 2>&1
  echo "F_$C rc=$? $(date +%H:%M)" >> logs/runlog.txt
  $PY l2_stack.py --oof $V/v2/oof.parquet --name Fstrip_$C --ctx $C --hedge $V/v2_nollm/oof.parquet \
     --apply $V/v2/fr_pred_strip/pair_probs.parquet --apply-hedge $V/v2_nollm/fr_pred/pair_probs.parquet > logs/Fstrip_$C.log 2>&1
  echo "Fstrip_$C rc=$? $(date +%H:%M)" >> logs/runlog.txt
done
