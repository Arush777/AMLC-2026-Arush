#!/usr/bin/env bash
# Dense-route pipeline: BM25-score the dense candidates (e5 sims already present), train the fusion model on a 300k-S1
# subsample (all competition features valid since dense covers all S1), then score+predict the test dense candidates,
# validate, upload. Env: ROOT, NORM, PY, W, TAG, S3, VALIDATOR, TESTDIR, DO_TRAIN(1), DO_PREDICT(1), TRAIN_N(300000)
set -uo pipefail
ROOT=${ROOT:-/data/amlc}; NORM=${NORM:-$ROOT/norm}; PY=${PY:-/data/venv/bin/python}; W=${W:-16}; TAG=${TAG:-lgb_dense}
S3=${S3:-s3://amlc-2026-478982785786}; TRAIN_N=${TRAIN_N:-300000}; DO_TRAIN=${DO_TRAIN:-1}; DO_PREDICT=${DO_PREDICT:-1}
VALIDATOR=${VALIDATOR:-$ROOT/raw/utils/validate_submission.py}; TESTDIR=${TESTDIR:-$ROOT/raw/dataset/test}
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
mkdir -p $ROOT/dense $ROOT/models $ROOT/parquet $ROOT/output_$TAG; cd $ROOT/code
if [ "$DO_TRAIN" = "1" ]; then
  [ -s $ROOT/dense/train_cands.parquet ] || aws s3 cp $S3/dense/train_cands.parquet $ROOT/dense/ --only-show-errors
  ls $ROOT/parquet/pairs.parquet $ROOT/parquet/gt.parquet >/dev/null 2>&1 || aws s3 sync $S3/parquet $ROOT/parquet --only-show-errors --exclude "*" --include "pairs.parquet" --include "gt.parquet"
  aws s3 cp $S3/models/folds.parquet $ROOT/models/folds.parquet --only-show-errors 2>/dev/null || true
  log "BM25-scoring train dense candidates"
  $PY -m src.add_pair_scores --cands $ROOT/dense/train_cands.parquet --out $ROOT/dense/train_cands_scored.parquet --norm-dir $NORM --split train --bm25 --workers $W > $ROOT/score_dense_train.log 2>&1 || { log "SCORE TRAIN FAILED"; tail -30 $ROOT/score_dense_train.log; exit 1; }
  tail -3 $ROOT/score_dense_train.log
  log "TRAIN $TAG (5 folds, $TRAIN_N S1 subsample, all features)"
  $PY -m src.train_matcher --cands $ROOT/dense/train_cands_scored.parquet --norm-dir $NORM --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds-file $ROOT/models/folds.parquet --folds 5 --max-s1 $TRAIN_N --workers $W --out-dir $ROOT/models/$TAG > $ROOT/train_$TAG.log 2>&1 || { log "TRAIN FAILED"; tail -40 $ROOT/train_$TAG.log; aws s3 cp $ROOT/train_$TAG.log $S3/models/ --only-show-errors; exit 1; }
  grep -iE "macro|headline|expected|auc" $ROOT/train_$TAG.log | head -30
  aws s3 sync $ROOT/models/$TAG $S3/models/$TAG --only-show-errors; aws s3 cp $ROOT/train_$TAG.log $S3/models/ --only-show-errors; aws s3 cp $ROOT/models/folds.parquet $S3/models/ --only-show-errors
  log "MODEL_${TAG}_READY"
fi
if [ "$DO_PREDICT" = "1" ]; then
  [ -s $ROOT/dense/test_cands.parquet ] || aws s3 cp $S3/dense/test_cands.parquet $ROOT/dense/ --only-show-errors
  [ -s $ROOT/models/$TAG/features.json ] || aws s3 sync $S3/models/$TAG $ROOT/models/$TAG --only-show-errors
  log "BM25-scoring test dense candidates"
  $PY -m src.add_pair_scores --cands $ROOT/dense/test_cands.parquet --out $ROOT/dense/test_cands_scored.parquet --norm-dir $NORM --split test --bm25 --workers $W > $ROOT/score_dense_test.log 2>&1 || { log "SCORE TEST FAILED"; tail -30 $ROOT/score_dense_test.log; exit 1; }
  tail -3 $ROOT/score_dense_test.log
  log "PREDICT with $TAG"
  $PY -m src.predict --cands $ROOT/dense/test_cands_scored.parquet --norm-dir $NORM --model-dir $ROOT/models/$TAG --s1 $ROOT/parquet/t1.parquet --out-dir $ROOT/output_$TAG --workers $W --validator $VALIDATOR --test-dir $TESTDIR > $ROOT/predict_$TAG.log 2>&1 || { log "PREDICT FAILED"; tail -40 $ROOT/predict_$TAG.log; exit 1; }
  tail -20 $ROOT/predict_$TAG.log; wc -l $ROOT/output_$TAG/*.tsv
  aws s3 sync $ROOT/output_$TAG $S3/output_$TAG --only-show-errors; aws s3 cp $ROOT/predict_$TAG.log $S3/output_$TAG/ --only-show-errors
  log "SUBMISSION_${TAG}_READY"
fi
log "ALL DONE"
