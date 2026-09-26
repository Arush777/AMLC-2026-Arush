#!/usr/bin/env bash
# GPU0 queue: after EXP-C scoring ends, score the canonical view with the RAW judge xw-q35-us (EXP-C' control), then run
# its two LOCO arms after the C1/C2 LOCOs have finished (one LOCO at a time: ~43 GB RSS peak).
F=$HOME/amlc_ws/agents/r2/finetune
until grep -q "JOB_EXIT" $F/canon.log 2>/dev/null; do sleep 20; done
echo "finetune: EXP-C' control scoring (xw-q35-us on canonical view, 1.35M pairs), started $(TZ=Asia/Kolkata date +%H:%M) ETA +45 min; tmux ft_ctl" > $HOME/amlc_ws/gpu_locks/gpu0.lock
$F/run_gpu.sh canonraw ADAPTER=/home/arush/amlc_ws/hf/hub/models--Arushhh--xw-q35-us/snapshots/c69e8cdb4af490b16ed81addf0a9f4586281c75c NO_MASK=1 \
  INPUTS=$F/data/canon_score.parquet OUT_DIR=$F/scores_canonraw PART=400000
rm -f $HOME/amlc_ws/gpu_locks/gpu0.lock
. $HOME/amlc_cpu/bin/activate
python $F/make_scores.py $F/scores_canonraw/canon_score Cp > $F/loco/make_Cp.log 2>&1
until grep -q "AFTER_CANON_DONE" $F/loco/C2.log 2>/dev/null; do sleep 20; done
$F/loco.sh Cp2 $F/loco/scores_Cp2.parquet > $F/loco/Cp2.log 2>&1
$F/loco.sh Cp1 $F/loco/scores_Cp1.parquet > $F/loco/Cp1.log 2>&1
echo QUEUE_CONTROL_DONE >> $F/loco/Cp1.log
