#!/usr/bin/env bash
# On the on-demand box. Waits for dense_ft candidates on the Hub, then: filter to S1 ids NOT used in e5 fine-tuning,
# BM25-score, train fine-tuned-cosine model and zero-shot baseline on IDENTICAL entities and folds, compare,
# predict the test set with the fine-tuned model (1 fold), validate, upload. Env: ROOT, PY, W.
set -uo pipefail
ROOT=${ROOT:-/data/amlc}; PY=${PY:-/data/venv/bin/python}; W=${W:-16}; S3=s3://amlc-2026-478982785786; cd $ROOT/code
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
mkdir -p $ROOT/dense_ft $ROOT/models
log "waiting for dense_ft/test_cands.parquet on the Hub"
for i in $(seq 1 360); do
  $PY -c "
from huggingface_hub import HfApi
fs=HfApi().list_repo_files('Arushhh/amlc-work', repo_type='dataset'); import sys
sys.exit(0 if 'dense_ft/test_cands.parquet' in fs and 'dense_ft/train_cands.parquet' in fs else 1)" && break; sleep 120
done
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$ROOT/hub_ft', allow_patterns=['dense_ft/*','ft/train_s1_ids.parquet'], max_workers=8)"
ls -la $ROOT/hub_ft/dense_ft/; cat $ROOT/hub_ft/dense_ft/train_cands_metrics.json 2>/dev/null | head -c 1500; echo
log "restrict train candidates (ft and zero-shot) to S1 ids not used in fine-tuning"
$PY - <<PY
import polars as pl
ft=set(pl.read_parquet('$ROOT/hub_ft/ft/train_s1_ids.parquet').to_series().to_list()); print('ft-trained S1 ids', len(ft))
for src,dst in [('$ROOT/hub_ft/dense_ft/train_cands.parquet','$ROOT/dense_ft/train_cands_clean.parquet'),('$ROOT/dense/train_cands_scored.parquet','$ROOT/dense_ft/train_cands_zs_clean.parquet')]:
    lf=pl.scan_parquet(src); out=lf.filter(~pl.col('s1_id').is_in(list(ft))); out.sink_parquet(dst)
    print(dst, pl.scan_parquet(dst).select(pl.len()).collect().item(), 'rows;', pl.scan_parquet(dst).select(pl.col('s1_id').n_unique()).collect().item(), 'S1')
PY
log "BM25-score the fine-tuned candidates"
$PY -m src.add_pair_scores --cands $ROOT/dense_ft/train_cands_clean.parquet --out $ROOT/dense_ft/train_cands_clean_scored.parquet --norm-dir $ROOT/norm --split train --bm25 --workers $W > $ROOT/score_ft_train.log 2>&1 || { log "SCORE FAILED"; tail -20 $ROOT/score_ft_train.log; exit 1; }
COMMON="--norm-dir $ROOT/norm --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds-file $ROOT/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --workers $W"
log "TRAIN fine-tuned-cosine model"
$PY -m src.train_matcher --cands $ROOT/dense_ft/train_cands_clean_scored.parquet $COMMON --out-dir $ROOT/models/lgb_dense_ft > $ROOT/train_lgb_dense_ft.log 2>&1 || { log "TRAIN ft FAILED"; tail -30 $ROOT/train_lgb_dense_ft.log; exit 1; }
grep -E "HEADLINE|decoder expected|pair-level" $ROOT/train_lgb_dense_ft.log
log "TRAIN zero-shot baseline on the SAME clean entities"
$PY -m src.train_matcher --cands $ROOT/dense_ft/train_cands_zs_clean.parquet $COMMON --out-dir $ROOT/models/lgb_dense_zs_clean > $ROOT/train_lgb_dense_zs_clean.log 2>&1 || { log "TRAIN zs FAILED"; tail -30 $ROOT/train_lgb_dense_zs_clean.log; }
grep -E "HEADLINE|decoder expected|pair-level" $ROOT/train_lgb_dense_zs_clean.log
echo "=== COMPARISON (same entities, same folds) ==="; grep -h HEADLINE $ROOT/train_lgb_dense_zs_clean.log $ROOT/train_lgb_dense_ft.log
for T in lgb_dense_ft lgb_dense_zs_clean; do aws s3 sync $ROOT/models/$T $S3/models/$T --only-show-errors; aws s3 cp $ROOT/train_$T.log $S3/models/ --only-show-errors; done
log "BM25-score fine-tuned TEST candidates and predict (1 fold)"
$PY -m src.add_pair_scores --cands $ROOT/hub_ft/dense_ft/test_cands.parquet --out $ROOT/dense_ft/test_cands_scored.parquet --norm-dir $ROOT/norm --split test --bm25 --workers $W > $ROOT/score_ft_test.log 2>&1 || { log "SCORE TEST FAILED"; exit 1; }
M=$ROOT/models/lgb_dense_ft_1fold; mkdir -p $M; cp $ROOT/models/lgb_dense_ft/{calibrator.pkl,model_fold0.txt} $M/; $PY -c "import json; m=json.load(open('$ROOT/models/lgb_dense_ft/features.json')); m['models']=['model_fold0.txt']; json.dump(m, open('$M/features.json','w'))"
$PY -m src.predict --cands $ROOT/dense_ft/test_cands_scored.parquet --norm-dir $ROOT/norm --model-dir $M --s1 $ROOT/parquet/t1.parquet --out-dir $ROOT/output_dense_ft --workers $W --validator $ROOT/raw/utils/validate_submission.py --test-dir $ROOT/raw/dataset/test > $ROOT/predict_dense_ft.log 2>&1 || { log "PREDICT FAILED"; tail -30 $ROOT/predict_dense_ft.log; exit 1; }
grep -E "wrote|selected pairs|validator exit" $ROOT/predict_dense_ft.log; aws s3 sync $ROOT/output_dense_ft $S3/output_dense_ft --only-show-errors
log "SUBMISSION_dense_ft_READY"
