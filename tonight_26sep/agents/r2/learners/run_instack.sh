#!/usr/bin/env bash
# India rehearsal of the level-2 stack (groups a,d,e,c,bu now; vendor-over-all b/bm/n after the box job).
cd /home/arush/amlc_ws/agents/r2/learners
export POLARS_MAX_THREADS=12 OMP_NUM_THREADS=12 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/arush/amlc_cpu/bin/python
O=runs/instack
$PY in_stack.py feats --out $O --workers 12 > logs/instack_feats.log 2>&1
echo "instack_feats rc=$? $(date +%H:%M)" >> logs/runlog.txt
$PY in_stack.py train --out $O --workers 12 --variants "LA=base,a;LADE=base,a,d,e;LADEC=base,a,d,e,c;LADEBU=base,a,d,e,bu;LADECBU=base,a,d,e,c,bu" > logs/instack_train.log 2>&1
echo "instack_train rc=$? $(date +%H:%M)" >> logs/runlog.txt
