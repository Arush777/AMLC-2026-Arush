#!/usr/bin/env bash
# India rehearsal (train US -> score India), level-1 = noise-strip A LOCO run (0.97117). Level-2 variants.
cd /home/arush/amlc_ws/agents/r2/learners
export POLARS_MAX_THREADS=16 OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/arush/amlc_cpu/bin/python
A=/home/arush/amlc_ws/gates/noise/R/exp26/noise/out_A/oof.parquet
H=/home/arush/amlc_ws/box/exp26/q35/loco_dense_India_oof.parquet
$PY l2_stack.py --oof $A --name A_s1 --ctx s1 --hedge $H > logs/A_s1.log 2>&1
echo "A_s1 rc=$?" >> logs/runlog.txt
$PY l2_stack.py --oof $A --name A_s1v --ctx s1v --hedge $H > logs/A_s1v.log 2>&1
echo "A_s1v rc=$?" >> logs/runlog.txt
