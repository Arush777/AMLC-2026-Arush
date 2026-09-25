#!/usr/bin/env bash
# On the on-demand box (v2, 25 Sep 13:00 IST). Fine-tuned-e5 candidates -> fusion model -> test submission.
# Differences from pipeline_ft_compare.sh: candidates keep ALL train S1 (competition features see every competing
# S1, as at test time) and the fine-tune S1 are dropped only from the trained/evaluated universe (--exclude-s1);
# the zero-shot baseline (models/lgb_dense_zs_clean) is trained separately on the same universe/folds/seed, so the
# 300k evaluated S1 are identical; train starts as soon as $P/train_cands.parquet exists, test afterwards.
set -uo pipefail
ROOT=${ROOT:-/data/amlc}; PY=${PY:-/data/venv/bin/python}; W=${W:-16}; P=${P:-dense_ft}; MN=${MN:-lgb_dense_ft}; S3=s3://amlc-2026-478982785786; cd $ROOT/code
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
wait_hub(){ for i in $(seq 1 240); do $PY -c "
from huggingface_hub import HfApi; import sys
sys.exit(0 if '$1' in HfApi().list_repo_files('Arushhh/amlc-work', repo_type='dataset') else 1)" && return 0; sleep 60; done; return 1; }
get_hub(){ $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$ROOT/hub_ft', allow_patterns=['$1'], max_workers=8)"; }
EXCL=$ROOT/ft/out/train_s1_ids.parquet; mkdir -p $ROOT/$P
log "waiting for $P/train_cands.parquet"; wait_hub $P/train_cands.parquet || { log "TIMEOUT train"; exit 1; }
sleep 30; get_hub "$P/train_cands*"; ls -la $ROOT/hub_ft/$P/; cat $ROOT/hub_ft/$P/train_cands_metrics.json 2>/dev/null | head -c 3000; echo
log "BM25-score fine-tuned TRAIN candidates"
$PY -m src.add_pair_scores --cands $ROOT/hub_ft/$P/train_cands.parquet --out $ROOT/$P/train_cands_scored.parquet --norm-dir $ROOT/norm --split train --bm25 --workers $W > $ROOT/score_${MN}_train.log 2>&1 || { log "SCORE FAILED"; tail -20 $ROOT/score_${MN}_train.log; exit 1; }
log "TRAIN fine-tuned-cosine model (same folds/seed/universe as models/lgb_dense_zs_clean)"
$PY -m src.train_matcher --cands $ROOT/$P/train_cands_scored.parquet --norm-dir $ROOT/norm --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds-file $ROOT/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 $EXCL --workers $W --out-dir $ROOT/models/$MN > $ROOT/train_$MN.log 2>&1 || { log "TRAIN ft FAILED"; tail -30 $ROOT/train_$MN.log; exit 1; }
echo "=== COMPARISON (identical 300k S1, folds, seed) ==="; grep -h HEADLINE $ROOT/train_lgb_dense_zs_clean.log $ROOT/train_$MN.log
aws s3 sync $ROOT/models/$MN $S3/models/$MN --only-show-errors; aws s3 cp $ROOT/train_$MN.log $S3/models/ --only-show-errors
log "waiting for $P/test_cands.parquet"; wait_hub $P/test_cands.parquet || { log "TIMEOUT test"; exit 1; }
sleep 30; get_hub "$P/test_cands*"
log "BM25-score fine-tuned TEST candidates"
$PY -m src.add_pair_scores --cands $ROOT/hub_ft/$P/test_cands.parquet --out $ROOT/$P/test_cands_scored.parquet --norm-dir $ROOT/norm --split test --bm25 --workers $W > $ROOT/score_${MN}_test.log 2>&1 || { log "SCORE TEST FAILED"; tail -20 $ROOT/score_${MN}_test.log; exit 1; }
M=$ROOT/models/${MN}_1fold; mkdir -p $M; cp $ROOT/models/$MN/{calibrator.pkl,model_fold0.txt} $M/
$PY -c "import json; m=json.load(open('$ROOT/models/$MN/features.json')); m['models']=['model_fold0.txt']; json.dump(m, open('$M/features.json','w'))"
log "PREDICT test (1 fold model) + validator"
$PY -m src.predict --cands $ROOT/$P/test_cands_scored.parquet --norm-dir $ROOT/norm --model-dir $M --s1 $ROOT/parquet/t1.parquet --out-dir $ROOT/output_$MN --workers $W --save-probs --validator $ROOT/raw/utils/validate_submission.py --test-dir $ROOT/raw/dataset/test > $ROOT/predict_$MN.log 2>&1 || { log "PREDICT FAILED"; tail -30 $ROOT/predict_$MN.log; exit 1; }
tail -12 $ROOT/predict_$MN.log; md5sum $ROOT/output_$MN/matching_results.tsv
aws s3 sync $ROOT/output_$MN $S3/output_$MN --only-show-errors
log "SUBMISSION_${MN}_READY"
