#!/bin/bash
# exp26/mech pipeline (F1): mx features -> France-route CV -> France predict -> LOCO both ways -> evaluation.
# usage: mech_pipeline.sh STAGE [STAGE ...]   stages: feat_a feat_c feat_files feat_b train_fr predict_fr report_fr loco_India loco_US loco_eval
set -uo pipefail
R=/data/amlc; M=$R/exp26/mech; PY=/data/venv/bin/python; cd $R/code
export AMLC_FREQ_RATE=1 POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6
log(){ echo "[$(TZ=Asia/Kolkata date '+%d %H:%M') IST] $*"; }
memavail(){ awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
diskfree(){ df -BG --output=avail / | tail -1 | tr -dc 0-9; }
load1(){ awk '{print int($1)}' /proc/loadavg; }
guard(){ local mem=$1 disk=$2 n=0
  until [ $(load1) -le 24 ] && [ $(memavail) -ge $mem ] && [ $(diskfree) -ge $disk ]; do
    [ $((n % 10)) -eq 0 ] && log "   waiting: load $(load1) memavail $(memavail)G disk $(diskfree)G (need load<=24 mem>=${mem}G disk>=${disk}G)"
    n=$((n+1)); sleep 60; done; }
DROP="country,a_district3,x_s1name_paddr,x_pname_s1addr,p_translit_unknown"
COMMON="--pairs $R/parquet/pairs.parquet --gt $R/parquet/gt.parquet --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands"
train(){ # name, then train_matcher args; holds the shared loco_ablate launch lock during the memory-heavy feature phase
  local name=$1; shift; mkdir -p $M/$name
  if grep -q "^HEADLINE" $M/$name/run.log 2>/dev/null; then log "skip $name (done)"; return 0; fi
  exec 9>$R/exp26/loco_ablate/launch.lock; flock 9
  guard 45 10
  log "start $name"
  nice -n 10 $PY scripts/mech_run.py train "$@" --out-dir $M/$name > $M/$name/run.log 2>&1 &
  local pid=$!
  sleep 540; flock -u 9; exec 9>&-
  wait $pid; local rc=$?
  log "end $name rc=$rc $(grep ^HEADLINE $M/$name/run.log)"; return $rc; }
for st in "$@"; do case $st in
  feat_a) guard 30 15; log "start feat_a"
    nice -n 10 $PY scripts/mech_features.py --cands $R/dense_w50/train_cands_scored.parquet --universe $R/models/lgb_dense_w50/oof.parquet \
      --norm-dir $R/norm_v2 --split train --out $M/cands_w50_train_mx.parquet --workers 6 > $M/feat_a.log 2>&1; log "end feat_a rc=$?";;
  feat_c) guard 30 10; log "start feat_c"
    nice -n 10 $PY scripts/mech_features.py --cands $R/dense_w50/test_cands_scored.parquet --countries france --only-universe-rows \
      --norm-dir $R/norm_v2 --s1-table t1 --pool-tables t2,t3 --split test --out $M/cands_fr_test_mx.parquet --workers 6 > $M/feat_c.log 2>&1; log "end feat_c rc=$?";;
  feat_files) guard 30 5; log "start feat_files"
    $PY $M/mech_france.py prep > $M/prep.log 2>&1 && \
    nice -n 10 $PY scripts/mech_features.py --cands $M/filepairs_cands.parquet --countries france --only-universe-rows \
      --norm-dir $R/norm_v2 --s1-table t1 --pool-tables t2,t3 --split test --out $M/filepairs_mx.parquet --workers 6 > $M/feat_files.log 2>&1; log "end feat_files rc=$?";;
  feat_b) guard 30 15; log "start feat_b"
    nice -n 10 $PY scripts/mech_features.py --cands $R/dense/train_cands_scored.parquet --universe $R/exp26/loco_ablate/V1_India/oof.parquet \
      --norm-dir $R/norm --split train --out $M/cands_dense_train_mx.parquet --workers 6 > $M/feat_b.log 2>&1; log "end feat_b rc=$?";;
  train_fr) train fr_mx --cands $M/cands_w50_train_mx.parquet --norm-dir $R/norm_v2 $COMMON --exclude-s1 $R/ft/out/train_s1_ids.parquet \
      --workers 6 --drop-features $DROP;;
  predict_fr) guard 30 5; log "start predict_fr"; mkdir -p $M/fr_pred
    nice -n 10 $PY scripts/mech_run.py predict --cands $M/cands_fr_test_mx.parquet --norm-dir $R/norm_v2 --model-dir $M/fr_mx \
      --s1 $M/t1_france.parquet --out-dir $M/fr_pred --workers 6 --save-probs > $M/fr_pred/run.log 2>&1; log "end predict_fr rc=$?";;
  report_fr) log "start report_fr"; $PY $M/mech_france.py report --probs $M/fr_pred/pair_probs.parquet --run-dir $M/fr_mx --tag mx \
      > $M/report_fr.log 2>&1; log "end report_fr rc=$?";;
  loco_India|loco_US) C=${st#loco_}; train loco_mx_$C --cands $M/cands_dense_train_mx.parquet --norm-dir $R/norm $COMMON --workers 5 \
      --holdout-country $C;;
  loco_eval) log "start loco_eval"; $PY $M/mech_loco_eval.py --mx-table $M/cands_dense_train_mx.parquet --out-dir $M/loco_eval --n-jobs 6 \
      $R/exp26/loco_ablate/V0_India $R/exp26/loco_ablate/V0_US $M/loco_mx_India $M/loco_mx_US > $M/loco_eval.log 2>&1; log "end loco_eval rc=$?";;
  *) log "unknown stage $st"; exit 2;;
esac; done
log PIPELINE_DONE "$@"
