#!/bin/bash
# exp26/llm_ce LOCO fusion runs inside the HF CPU lane (hf_jobs/lab_job.sh: $R mirrors /data/amlc, cwd $R/code).
# All runs of one call start together (staggered 30 s), each exactly with the exp26/loco_ablate V0 flags + AMLC_FREQ_RATE=1,
# --workers 6.   Usage: llm_loco_lane.sh HOLDOUT NAME:CANDS_REL:DROP [...]   (DROP = comma list or '-')
set -u
HO=$1; shift
O=$R/exp26/llm_ce/out; mkdir -p $O
export AMLC_FREQ_RATE=1 POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6
for spec in "$@"; do
  IFS=: read NAME CANDS DROP <<< "$spec"; [ "$DROP" = "-" ] && DROP=""
  mkdir -p $O/$NAME
  ( python -m src.train_matcher --cands $R/$CANDS --norm-dir $R/norm --pairs $R/parquet/pairs.parquet --gt $R/parquet/gt.parquet \
      --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --workers 6 \
      --holdout-country $HO --drop-features "$DROP" --out-dir $O/$NAME > $O/$NAME/run.log 2>&1
    echo "[$(date -u +%H:%M:%S)Z] $NAME rc=$? $(grep '^HEADLINE' $O/$NAME/run.log)"; rm -f $O/$NAME/model_fold*.txt ) &
  sleep 30
done
while [ -n "$(jobs -r)" ]; do sleep 120; echo "[$(date -u +%H:%M:%S)Z] running: $(jobs -r | wc -l); mem avail $(awk '/MemAvailable/{printf "%.0f GB", $2/1048576}' /proc/meminfo); load $(cut -d' ' -f1 /proc/loadavg)"; done
wait
for spec in "$@"; do NAME=${spec%%:*}; echo "== $NAME"; grep -E "^HEADLINE|\[loco:" $O/$NAME/run.log | head -6; done
