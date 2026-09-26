#!/bin/bash
# fr_recall step 5: encoder-free LOCO (V1 flags of exp26/loco_ablate: --drop-features sim_e5_full,sim_e5_name) on
# STOCK dense candidates U address-key block, with the block flag f_addr_key as an extra feature.
# usage: fr_recall_loco.sh <workers> <Country> [<Country> ...]   (sequential; memory guard 45 GB)
W=$1; shift
OUT=/data/amlc/exp26/fr_recall
CANDS=${CANDS:-$OUT/train_cands_stock_addr.parquet}
VAR=${VAR:-V1addr}
export AMLC_FREQ_RATE=1 POLARS_MAX_THREADS=3 OMP_NUM_THREADS=$W AMLC_EXTRA_FLAGS=${AMLC_EXTRA_FLAGS-f_addr_key}
cd /data/amlc/code
memavail() { awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo; }
for C in "$@"; do
  D=$OUT/loco_${VAR}_${C}
  if grep -q "^HEADLINE" $D/run.log 2>/dev/null; then echo "skip $D"; continue; fi
  mkdir -p $D
  until [ $(memavail) -ge 45 ]; do sleep 60; done
  echo "$(date -u +%FT%TZ) start $VAR $C workers=$W memavail=$(memavail)G cands=$CANDS flags=[$AMLC_EXTRA_FLAGS]"
  nice -n 10 /data/venv/bin/python -m src.train_matcher_flags --cands $CANDS \
    --norm-dir /data/amlc/norm --pairs /data/amlc/parquet/pairs.parquet --gt /data/amlc/parquet/gt.parquet \
    --folds-file /data/amlc/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands \
    --workers $W --holdout-country $C --drop-features "sim_e5_full,sim_e5_name" --out-dir $D > $D/run.log 2>&1
  echo "$(date -u +%FT%TZ) end $VAR $C rc=$? $(grep ^HEADLINE $D/run.log)"
done
