#!/usr/bin/env bash
# Runs on the ON-DEMAND box under tmux. Waits for test blocking + 12 e5 arrays, scores test pairs, waits for model v2 in S3,
# predicts, decodes, writes output/, runs the official validator, uploads everything to S3.
set -uo pipefail
ROOT=/data/amlc; S3=s3://amlc-2026-478982785786; PY=/data/venv/bin/python; W=${WORKERS:-16}
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
cd $ROOT/code
log "waiting for test blocking to finish"
until [ -s $ROOT/blocking/test_cands.parquet ] && ! tmux has-session -t testblock 2>/dev/null; do sleep 120; done
grep -qE "Traceback" $ROOT/blocking/test.log && { log "TEST BLOCKING LOG HAS A TRACEBACK"; tail -20 $ROOT/blocking/test.log; exit 1; }
ls -la $ROOT/blocking; aws s3 sync $ROOT/blocking $S3/blocking --only-show-errors &
log "waiting for 12 e5 arrays"
until [ "$(ls $ROOT/hub/emb/e5_full/*.npy $ROOT/hub/emb/e5_name/*.npy 2>/dev/null | wc -l)" -ge 12 ]; do sleep 60; done
log "filtering test candidates to forward-only strategies (matches the forward-only train study)"
$PY -c "
import polars as pl
lf=pl.scan_parquet('$ROOT/blocking/test_cands.parquet'); keep=pl.any_horizontal([pl.col(f'f_{s}') for s in ['name','nameaddr','addr','word']])
lf.filter(keep).sink_parquet('$ROOT/blocking/test_cands_fwd.parquet'); import pyarrow.parquet as pq; print('fwd rows', pq.read_metadata('$ROOT/blocking/test_cands_fwd.parquet').num_rows, 'of', pq.read_metadata('$ROOT/blocking/test_cands.parquet').num_rows)"
aws s3 cp $ROOT/blocking/test_cands_fwd.parquet $S3/blocking/ --only-show-errors &
log "scoring test pairs (e5 cosines + BM25)"
$PY -m src.add_pair_scores --cands $ROOT/blocking/test_cands_fwd.parquet --out $ROOT/blocking/test_cands_scored.parquet --norm-dir $ROOT/norm --split test --emb-dir $ROOT/hub/emb --bm25 --workers $W > $ROOT/score_test.log 2>&1 || { log "SCORER FAILED"; tail -30 $ROOT/score_test.log; exit 1; }
tail -5 $ROOT/score_test.log
log "waiting for model v2 in S3"
until aws s3 ls $S3/models/lgb_v2/ 2>/dev/null | grep -qE "model|features"; do sleep 60; done
mkdir -p $ROOT/models/lgb_v2; aws s3 sync $S3/models/lgb_v2 $ROOT/models/lgb_v2 --only-show-errors; ls -la $ROOT/models/lgb_v2
log "predicting"
mkdir -p $ROOT/output
$PY -m src.predict --cands $ROOT/blocking/test_cands_scored.parquet --norm-dir $ROOT/norm --model-dir $ROOT/models/lgb_v2 --s1 $ROOT/parquet/t1.parquet --out-dir $ROOT/output --workers $W \
  --validator $ROOT/raw/utils/validate_submission.py --test-dir $ROOT/raw/dataset/test > $ROOT/predict_v2.log 2>&1 || { log "PREDICT FAILED"; tail -40 $ROOT/predict_v2.log; exit 1; }
tail -25 $ROOT/predict_v2.log
cd $ROOT/raw && python3 utils/validate_submission.py --matching $ROOT/output/matching_results.tsv --candidate $ROOT/output/candidate_pairs.tsv --test-dir $ROOT/raw/dataset/test > $ROOT/validate_v2.log 2>&1; tail -8 $ROOT/validate_v2.log
aws s3 sync $ROOT/output $S3/output_v2 --only-show-errors; aws s3 cp $ROOT/predict_v2.log $S3/output_v2/ --only-show-errors; aws s3 cp $ROOT/validate_v2.log $S3/output_v2/ --only-show-errors
wc -l $ROOT/output/*.tsv; log "SUBMISSION_V2_READY"
