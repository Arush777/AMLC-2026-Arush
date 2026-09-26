#!/usr/bin/env bash
# waits for EXP-C scoring to end (releases gpu0.lock), assembles score files, runs LOCO arms C2 -> C3 -> C1 sequentially.
F=$HOME/amlc_ws/agents/r2/finetune
until grep -q "JOB_EXIT" $F/canon.log 2>/dev/null; do sleep 10; done
rm -f $HOME/amlc_ws/gpu_locks/gpu0.lock; echo "[$(TZ=Asia/Kolkata date +%H:%M:%S)] gpu0.lock released" > $F/loco/unlock.log
. $HOME/amlc_cpu/bin/activate
python $F/make_scores.py $F/scores_canon/canon_score C > $F/loco/make_C.log 2>&1
$F/loco.sh C2 $F/loco/scores_C2.parquet > $F/loco/C2.log 2>&1
$F/post_loco.sh C2
$F/loco2.sh C3 /home/arush/amlc_ws/gates/noise/R/exp26/noise/scores_A.parquet $F/loco/scores_C1.parquet > $F/loco/C3.log 2>&1
$F/post_loco.sh C3
$F/loco.sh C1 $F/loco/scores_C1.parquet > $F/loco/C1.log 2>&1
$F/post_loco.sh C1
wait
echo AFTER_CANON_DONE >> $F/loco/C1.log
