#!/usr/bin/env bash
# after a LOCO arm finishes: hedge blend (0.8 arm + 0.2 no-LLM fusion, as the 0.97210 A+hedge number) and op breakdown.
V=$1; F=$HOME/amlc_ws/agents/r2/finetune
. $HOME/amlc_cpu/bin/activate; export POLARS_MAX_THREADS=8
python $HOME/amlc_ws/agents/ideas/ensemble_integration_scratch/blend_members.py /home/arush/amlc_ws/f2/data/gt.parquet \
  $F/loco/out_$V/oof.parquet /home/arush/amlc_ws/box/exp26/q35/loco_dense_India_oof.parquet --weights "1,0;0.8,0.2" --n-jobs 8 > $F/loco/hedge_$V.log 2>&1
python $F/op_breakdown.py $V=$F/loco/out_$V/oof.parquet > $F/loco/ops_$V.log 2>&1
echo POST_DONE >> $F/loco/hedge_$V.log
