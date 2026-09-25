#!/usr/bin/env bash
# Hedge run of the 200k train blocking study on a fresh AWS box (pulls inputs from S3, identical flags to the test run).
#   bash run_study_on_box.sh            (run on the box, as ubuntu, under tmux)
set -uo pipefail
ROOT=/data/amlc; S3=s3://amlc-2026-478982785786; W=${WORKERS:-32}
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
sudo mkdir -p /data && sudo chown ubuntu:ubuntu /data; mkdir -p $ROOT/norm $ROOT/raw $ROOT/blocking $ROOT/code
if [ ! -x /data/venv/bin/python ]; then
  log "venv"; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-pip python3-venv >/dev/null 2>&1 || true
  python3 -m venv /data/venv && /data/venv/bin/python -m pip install -q --upgrade pip && /data/venv/bin/python -m pip install -q numpy pandas polars pyarrow duckdb scikit-learn scipy rapidfuzz lightgbm sparse-dot-topn huggingface_hub tqdm
fi
/data/venv/bin/python -c "import sparse_dot_topn, polars, sklearn; print('deps ok', sparse_dot_topn.__version__)"
log "pull inputs from S3"; aws s3 sync $S3/norm $ROOT/norm --only-show-errors --exclude "*" --include "s1.parquet" --include "s2.parquet" --include "s3.parquet"; aws s3 cp $S3/raw/dataset/train/train_ground_truth.tsv $ROOT/raw/train_ground_truth.tsv --only-show-errors; ls -la $ROOT/norm
[ -s $ROOT/code/src/blocking.py ] || { log "FATAL: code not synced to $ROOT/code"; exit 1; }
cd $ROOT/code; nproc; free -g | head -2
log "STUDY start (200k S1, full pool, reverse-scope full, reverse-cap 20)"
/data/venv/bin/python -m src.blocking --norm-dir $ROOT/norm --split train --gt $ROOT/raw/train_ground_truth.tsv --out $ROOT/blocking/train_200k.parquet --max-s1 200000 --seed 13 --backend sdt --workers $W --reverse-scope full --reverse-cap 20 > $ROOT/blocking/train_200k.log 2>&1
log "STUDY done"; tail -50 $ROOT/blocking/train_200k.log; ls -la $ROOT/blocking
aws s3 sync $ROOT/blocking $S3/blocking_study --only-show-errors; log "synced to S3; ALL DONE"
