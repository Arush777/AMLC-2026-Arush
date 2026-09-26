#!/usr/bin/env bash
# fr_features India rehearsal, batch 2 (same recipe as box_india.sh). First waits for a running PID (the in_all run of batch 1)
# and finalises it, then runs the listed variants sequentially.
set -u
B=/data/amlc/exp26/gpuw/r2_frfeat; cd $B/code/repo
export POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=/data/venv/bin/python
T=/data/amlc/exp26/q35/cands_q35_US2India.parquet
SIDE=$B/side/side_qindia.parquet
FS=mx_fs_dno,mx_fs_first_pos,mx_fs_first_neg,mx_fs_any_pos,mx_fs_any_neg,mx_fs_all_eq,mx_fs_n_miss
RW=mx_rw_add_max,mx_rw_add_min,mx_rw_drop_max
NOLLM=sim_ce,sim_ce_rank,sim_ce_gap
WAITPID=$1; shift
while kill -0 $WAITPID 2>/dev/null; do sleep 15; done
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S)] in_all finished: $(grep '^HEADLINE' $B/runs/in_all/run.log)"; rm -f $B/runs/in_all/model_fold*.txt
run(){ NAME=$1; FR=$2; SD=$3; DROP=$4
  mkdir -p $B/runs/$NAME
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S)] start $NAME freq_rate=$FR side=$SD drop=$DROP"
  AMLC_FREQ_RATE=$FR FRF_SIDE=$SD $PY scripts/mech_run.py train --cands $T --norm-dir /data/amlc/norm --pairs /data/amlc/parquet/pairs.parquet \
    --gt /data/amlc/parquet/gt.parquet --folds-file /data/amlc/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 \
    --eval-universe cands --workers 4 --holdout-country India --drop-features "$DROP" --out-dir $B/runs/$NAME > $B/runs/$NAME/run.log 2>&1
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S)] $NAME rc=$? $(grep '^HEADLINE' $B/runs/$NAME/run.log)"
  rm -f $B/runs/$NAME/model_fold*.txt
}
for spec in "$@"; do
  case $spec in
    in_all_nollm) run in_all_nollm 0 $SIDE $NOLLM ;;
    in_base_nollm) run in_base_nollm 1 "" $NOLLM ;;
    in_side)  run in_side 1 $SIDE "" ;;
    in_fs)    run in_fs 1 $SIDE $RW ;;
    in_rw)    run in_rw 1 $SIDE $FS ;;
    in_freq)  run in_freq 0 "" "" ;;
  esac
done
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S)] INDIA_BATCH2_DONE $*"
