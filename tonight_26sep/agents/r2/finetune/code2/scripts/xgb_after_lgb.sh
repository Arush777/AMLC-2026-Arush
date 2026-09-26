#!/usr/bin/env bash
# After the LightGBM run of a variant finishes training: train the XGBoost fusion ablation on the SAME scored candidates,
# universe, folds and seed; build the test TSV with XGBoost only if its CV macro F0.5 >= LightGBM's.
set -uo pipefail
ROOT=/data/amlc; PY=/data/venv/bin/python; P=${P:-dense_w50}; MN=${MN:-lgb_dense_w50}; XN=${XN:-xgb_dense_w50}; cd $ROOT/code
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
log "waiting for $MN training"; until [ -s $ROOT/models/$MN/metrics.json ]; do sleep 30; done
log "XGBoost fusion on $P"
$PY -m src.train_matcher --learner xgb --cands $ROOT/$P/train_cands_scored.parquet --norm-dir $ROOT/norm --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds-file $ROOT/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 $ROOT/ft/out/train_s1_ids.parquet --workers 16 --out-dir $ROOT/models/$XN > $ROOT/train_$XN.log 2>&1 || { log "XGB TRAIN FAILED"; tail -20 $ROOT/train_$XN.log; exit 1; }
L=$($PY -c "import json; print(json.load(open('$ROOT/models/$MN/metrics.json'))['results']['kfold_oof']['macro_f05'])")
X=$($PY -c "import json; print(json.load(open('$ROOT/models/$XN/metrics.json'))['results']['kfold_oof']['macro_f05'])")
log "CV macro F0.5: LightGBM $L | XGBoost $X"; grep -h HEADLINE $ROOT/train_$MN.log $ROOT/train_$XN.log
if $PY -c "import sys; sys.exit(0 if $X >= $L else 1)"; then
  log "XGBoost >= LightGBM: building XGBoost test TSV"
  until [ -s $ROOT/$P/test_cands_scored.parquet ]; do sleep 30; done; sleep 60
  M=$ROOT/models/${XN}_1fold; mkdir -p $M; cp $ROOT/models/$XN/{calibrator.pkl,model_fold0.xgb.json} $M/
  $PY -c "import json; m=json.load(open('$ROOT/models/$XN/features.json')); m['models']=['model_fold0.xgb.json']; json.dump(m, open('$M/features.json','w'))"
  $PY -m src.predict --cands $ROOT/$P/test_cands_scored.parquet --norm-dir $ROOT/norm --model-dir $M --s1 $ROOT/parquet/t1.parquet --out-dir $ROOT/output_$XN --workers 16 --save-probs --validator $ROOT/raw/utils/validate_submission.py --test-dir $ROOT/raw/dataset/test > $ROOT/predict_$XN.log 2>&1 || { log "XGB PREDICT FAILED"; tail -20 $ROOT/predict_$XN.log; exit 1; }
  tail -6 $ROOT/predict_$XN.log; md5sum $ROOT/output_$XN/matching_results.tsv; log "XGB_TSV_READY"
else
  log "XGBoost below LightGBM: no XGBoost TSV"
fi
