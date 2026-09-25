#!/usr/bin/env bash
# Forward-only (no reverse pass), per-country, S3-resumable train study. 100k S1 per country (seed 13) = ~200k total.
# Restart-safe: a country whose metrics JSON is already in S3 is downloaded and skipped.
set -uo pipefail
ROOT=/data/amlc; S3=s3://amlc-2026-478982785786; PY=/data/venv/bin/python; W=${WORKERS:-32}; N=${PER_COUNTRY:-100000}
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
sudo mkdir -p /data && sudo chown ubuntu:ubuntu /data; mkdir -p $ROOT/norm $ROOT/raw $ROOT/blocking $ROOT/code $ROOT/parquet
if [ ! -x /data/venv/bin/python ]; then
  log "venv"; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-pip python3-venv >/dev/null 2>&1 || true
  python3 -m venv /data/venv && /data/venv/bin/python -m pip install -q --upgrade pip && /data/venv/bin/python -m pip install -q numpy pandas polars pyarrow duckdb scikit-learn scipy rapidfuzz lightgbm sparse-dot-topn huggingface_hub tqdm
fi
$PY -c "import sparse_dot_topn, polars, sklearn, lightgbm; print('deps ok')" || { log "FATAL deps"; exit 1; }
log "inputs from S3"; aws s3 sync $S3/norm $ROOT/norm --only-show-errors --exclude "*" --include "s1.parquet" --include "s2.parquet" --include "s3.parquet"
aws s3 cp $S3/raw/dataset/train/train_ground_truth.tsv $ROOT/raw/train_ground_truth.tsv --only-show-errors; aws s3 sync $S3/parquet $ROOT/parquet --only-show-errors --exclude "*" --include "pairs.parquet" --include "gt.parquet"
[ -s $ROOT/code/src/blocking.py ] || { log "FATAL: code missing"; exit 1; }
cd $ROOT/code; nproc
for C in india us; do
  if aws s3 ls $S3/blocking_study/train_200k_${C}.parquet.metrics.json >/dev/null 2>&1; then
    log "$C already done in S3, downloading"; aws s3 cp $S3/blocking_study/train_200k_${C}.parquet $ROOT/blocking/ --only-show-errors; aws s3 cp $S3/blocking_study/train_200k_${C}.parquet.metrics.json $ROOT/blocking/ --only-show-errors; continue
  fi
  log "STUDY $C start ($N S1, forward-only)"
  $PY -m src.blocking --norm-dir $ROOT/norm --split train --gt $ROOT/raw/train_ground_truth.tsv --out $ROOT/blocking/train_200k_${C}.parquet --max-s1 $N --seed 13 --backend sdt --workers $W --reverse-k 0 --country-filter $C > $ROOT/blocking/train_200k_${C}.log 2>&1 || { log "STUDY $C FAILED"; tail -20 $ROOT/blocking/train_200k_${C}.log; exit 1; }
  grep -E "recall|candidate pairs|candidates per S1|pairs per strategy" $ROOT/blocking/train_200k_${C}.log | tail -12
  aws s3 cp $ROOT/blocking/train_200k_${C}.parquet $S3/blocking_study/ --only-show-errors; aws s3 cp $ROOT/blocking/train_200k_${C}.parquet.metrics.json $S3/blocking_study/ --only-show-errors; aws s3 cp $ROOT/blocking/train_200k_${C}.log $S3/blocking_study/ --only-show-errors
  log "STUDY $C done and in S3"
done
log "concatenating countries"
$PY -c "
import polars as pl
dfs=[pl.read_parquet(f'$ROOT/blocking/train_200k_{c}.parquet') for c in ['india','us']]
out=pl.concat(dfs, how='vertical_relaxed'); out.write_parquet('$ROOT/blocking/train_200k.parquet'); print('rows', out.height, 'cols', out.columns)"
aws s3 cp $ROOT/blocking/train_200k.parquet $S3/blocking_study/ --only-show-errors
log "STUDY ALL DONE"
