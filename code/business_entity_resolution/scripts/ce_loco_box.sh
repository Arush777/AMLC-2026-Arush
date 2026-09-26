#!/usr/bin/env bash
# exp26/ce_loco box driver. For each cross-encoder TAG (trained on one country only): wait for its 8 score shards on the
# hub (exp26/ce_loco/scores/TAG/), download, merge into a copy of the STOCK candidates (scripts/ce_merge.py -> sim_ce,
# sim_ce_rank, sim_ce_gap), CE-alone metrics, then the LOCO train_matcher run holding out the OTHER country (same flags
# as exp26/loco_ablate + AMLC_FREQ_RATE=1). Runs start only when the box has room (1-min load < 10, MemAvailable > 50 GB,
# at most 2 of these runs at once, and holding the loco_ablate launch lock for the first 9 min = feature phase); an
# OOM-killed run (rc 137) is retried up to twice.
# Usage: ce_loco_box.sh "TAG HOLDOUT NAME DROP" ...   (DROP = comma list or '-'; TAG stock = the stock cands, no CE)
set -uo pipefail
R=/data/amlc; O=$R/exp26/ce_loco; PY=/data/venv/bin/python; cd $R/code
LOCK=$R/exp26/loco_ablate/launch.lock; [ -e $LOCK ] || LOCK=$O/launch.lock; touch $O/launch.lock
log(){ echo "[$(date -u +%H:%M:%S) UTC / $(TZ=Asia/Kolkata date +%H:%M) IST] $*"; }
hubwait(){ local tag=$1; for i in $(seq 1 300); do $PY -c "
import sys; from huggingface_hub import HfApi
fs=set(HfApi().list_repo_files('Arushhh/amlc-work', repo_type='dataset'))
sys.exit(0 if all(f'exp26/ce_loco/scores/$tag/score_part{k}.parquet' in fs for k in range(8)) else 1)" 2>/dev/null && return 0; sleep 60; done; return 1; }
prepare(){ local tag=$1 trc=${1#*-}
  [ "$tag" = stock ] && return 0; [ -f $O/cands_$tag.done ] && return 0
  log "waiting for scores $tag"; hubwait $tag || { log "TIMEOUT waiting for $tag"; return 1; }
  $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$O/dl', allow_patterns=['exp26/ce_loco/scores/$tag/*'])" > /dev/null 2>&1
  log "merge $tag"; nice -n 10 $PY scripts/ce_merge.py $R/dense/train_cands_scored.parquet $O/cands_$tag.parquet $O/dl/exp26/ce_loco/scores/$tag/score_part*.parquet || return 1
  touch $O/cands_$tag.done
  log "CE-alone metrics $tag"; nice -n 10 $PY $O/code/ce_loco_alone.py $tag $trc $O/alone_$tag.json $O/dl/exp26/ce_loco/scores/$tag/score_part*.parquet > $O/alone_$tag.log 2>&1 || log "alone metrics failed $tag"
}
roomy(){ local l m n
  l=$(awk '{print int($1)}' /proc/loadavg); m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  n=$(ls $O/*/RUNNING 2>/dev/null | wc -l)
  [ "$l" -lt 10 ] && [ "$m" -gt 50 ] && [ "$n" -lt 2 ]; }
runone(){ local tag=$1 hold=$2 name=$3 drop=$4 D=$O/$3 a C=$O/cands_$1.parquet
  mkdir -p $D; [ "$drop" = "-" ] && drop=""; [ "$tag" = stock ] && C=$R/dense/train_cands_scored.parquet
  for a in 1 2 3; do
    until roomy; do sleep 60; done
    # share the loco_ablate launch lock (opened read-only): only one LOCO run in its memory-heavy feature phase at a time
    exec 9<$LOCK; flock 9; until roomy; do sleep 60; done
    touch $D/RUNNING; log "start $name (cands $tag, holdout $hold, drop [$drop], attempt $a)"
    AMLC_FREQ_RATE=1 POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 nice -n 10 $PY -m src.train_matcher --cands $C \
      --norm-dir $R/norm --pairs $R/parquet/pairs.parquet --gt $R/parquet/gt.parquet \
      --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands \
      --workers 6 --holdout-country $hold --drop-features "$drop" --out-dir $D > $D/run.log 2>&1 &
    pid=$!; sleep 540; flock -u 9; exec 9<&-; wait $pid; rc=$?
    rm -f $D/RUNNING; log "end $name rc=$rc $(grep HEADLINE $D/run.log)"
    [ $rc -eq 0 ] && return 0; [ $rc -ne 137 ] && return $rc; sleep 120
  done; }
for item in "$@"; do
  set -- $item; tag=$1; hold=$2; name=$3; drop=$4
  [ -f $O/$name/metrics.json ] && { log "skip $name (done)"; continue; }
  prepare $tag || continue
  until roomy; do sleep 60; done
  runone $tag $hold $name $drop &
  sleep 300
done
wait; log "CE_LOCO_BOX_DONE"
