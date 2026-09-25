#!/usr/bin/env bash
# Step 1 driver on the on-demand box (run under tmux): S3 eval artifacts -> singleton list -> triplet prep.
set -uo pipefail
PY=/data/venv/bin/python; F=/data/amlc/ft; S3=s3://amlc-2026-478982785786/ckpt/embed_eval
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
mkdir -p $F/eval $F/out
log "S3 eval artifacts"
aws s3 cp $S3/embed_eval_set.parquet $F/eval/ --only-show-errors && aws s3 cp $S3/cache/e5-large__full.npy $F/eval/ --only-show-errors || { log "S3 FAILED"; exit 1; }
ls -la $F/eval
log "singletons"; nice -n 5 $PY $F/ft_eval_artifacts.py || { log "SINGLETONS FAILED"; exit 1; }
log "triplet prep"; THREADS=${THREADS:-4} MEM=${MEM:-28GB} nice -n 5 $PY $F/ft_prep_triplets.py || { log "PREP FAILED"; exit 1; }
ls -la $F/out; log "STEP1_BOX_DONE"
