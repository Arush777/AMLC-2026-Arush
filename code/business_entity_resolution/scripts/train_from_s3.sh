#!/usr/bin/env bash
# Train the fusion model from an already-scored candidate file in S3 (no blocking, no scoring). Uploads model to S3.
#   CANDS_S3=s3://.../blocking_study/train_200k_scored.parquet TAG=lgb_v2 DROP=... bash train_from_s3.sh
set -uo pipefail
ROOT=/data/amlc; S3=s3://amlc-2026-478982785786; PY=/data/venv/bin/python; W=${WORKERS:-32}
CANDS_S3=${CANDS_S3:-$S3/blocking_study/train_200k_scored.parquet}; TAG=${TAG:-lgb_v2}
DROP=${DROP:-c_p_n,c_p_rank,c_p_gap,c_p_margin,c_p_n_rel}
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
sudo mkdir -p /data && sudo chown ubuntu:ubuntu /data; mkdir -p $ROOT/norm $ROOT/parquet $ROOT/blocking $ROOT/models
if [ ! -x /data/venv/bin/python ]; then
  log venv; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-pip python3-venv >/dev/null 2>&1 || true
  python3 -m venv /data/venv && /data/venv/bin/python -m pip install -q --upgrade pip && /data/venv/bin/python -m pip install -q numpy pandas polars pyarrow duckdb scikit-learn scipy rapidfuzz lightgbm huggingface_hub tqdm
fi
log "inputs"; aws s3 sync $S3/norm $ROOT/norm --only-show-errors --exclude "*" --include "s1.parquet" --include "s2.parquet" --include "s3.parquet"
aws s3 sync $S3/parquet $ROOT/parquet --only-show-errors --exclude "*" --include "pairs.parquet" --include "gt.parquet"
aws s3 cp "$CANDS_S3" $ROOT/blocking/ --only-show-errors; C=$ROOT/blocking/$(basename "$CANDS_S3"); ls -la $C
aws s3 cp $S3/models/folds.parquet $ROOT/models/folds.parquet --only-show-errors 2>/dev/null || true
cd $ROOT/code; nproc
log "TRAIN $TAG start (5 folds, drop=$DROP)"
$PY -m src.train_matcher --cands $C --norm-dir $ROOT/norm --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds-file $ROOT/models/folds.parquet --folds 5 --workers $W --drop-features $DROP --out-dir $ROOT/models/$TAG > $ROOT/train_$TAG.log 2>&1 || { log "TRAIN FAILED"; tail -40 $ROOT/train_$TAG.log; aws s3 cp $ROOT/train_$TAG.log $S3/models/ --only-show-errors; exit 1; }
grep -iE "macro|headline|expected|auc" $ROOT/train_$TAG.log | head -30
aws s3 sync $ROOT/models/$TAG $S3/models/$TAG --only-show-errors; aws s3 cp $ROOT/train_$TAG.log $S3/models/ --only-show-errors; aws s3 cp $ROOT/models/folds.parquet $S3/models/ --only-show-errors
log "MODEL_${TAG}_READY"
