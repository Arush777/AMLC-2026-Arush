#!/usr/bin/env bash
# France-route level-2 (HF-lane feature groups a,d,c,e + in-universe vendor diag bu), v2 OOF -> France test.
cd /home/arush/amlc_ws/agents/r2/learners
export POLARS_MAX_THREADS=12 OMP_NUM_THREADS=12 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/arush/amlc_cpu/bin/python
O=runs/frstack
$PY fr_stack.py feats --out $O --workers 12 > logs/frstack_feats.log 2>&1
echo "frstack_feats rc=$? $(date +%H:%M)" >> logs/runlog.txt
$PY fr_stack.py train --out $O --workers 12 --variants "L0=base;LA=base,a;LADE=base,a,d,e;LADEC=base,a,d,e,c;LADEBU=base,a,d,e,bu;LADECBU=base,a,d,e,c,bu" > logs/frstack_train.log 2>&1
echo "frstack_train rc=$? $(date +%H:%M)" >> logs/runlog.txt
