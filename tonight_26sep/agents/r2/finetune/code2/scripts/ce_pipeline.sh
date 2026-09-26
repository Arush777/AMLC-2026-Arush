#!/usr/bin/env bash
# Box: cross-encoder route end to end (fine-tuned bi-encoder features + cross-encoder features, LightGBM).
set -uo pipefail
R=/data/amlc; PY=/data/venv/bin/python; cd $R/code; S3=s3://amlc-2026-478982785786; MN=lgb_dense_ft_ce
log(){ echo "[$(date -u +%H:%M:%S) UTC / $(TZ=Asia/Kolkata date +%H:%M) IST] $*"; }
hubwait(){ for i in $(seq 1 240); do $PY -c "
from huggingface_hub import HfApi; import sys
fs=set(HfApi().list_repo_files('Arushhh/amlc-work', repo_type='dataset')); sys.exit(0 if all(f in fs for f in sys.argv[1:]) else 1)" "$@" && return 0; sleep 30; done; return 1; }
mkdir -p $R/ce/scores $R/dense_ft_ce
log "waiting for held-out cross-encoder scores"; hubwait ce/scores/heldout.parquet || { log TIMEOUT; exit 1; }
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$R/ce/hub', allow_patterns=['ce/scores/heldout.parquet'])"
$PY scripts/ce_merge.py $R/dense_ft/train_cands_scored.parquet $R/dense_ft_ce/train_cands_scored.parquet $R/ce/hub/ce/scores/heldout.parquet
log "TRAIN LightGBM with cross-encoder features"
$PY -m src.train_matcher --cands $R/dense_ft_ce/train_cands_scored.parquet --norm-dir $R/norm --pairs $R/parquet/pairs.parquet --gt $R/parquet/gt.parquet --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 $R/ft/out/train_s1_ids.parquet --workers 16 --out-dir $R/models/$MN > $R/train_$MN.log 2>&1 || { log "TRAIN FAILED"; tail -30 $R/train_$MN.log; exit 1; }
echo "=== CV on identical 300k S1 (stock / blend / fine-tuned / fine-tuned + cross-encoder) ==="; grep -h HEADLINE $R/train_lgb_dense_zs_clean.log $R/train_lgb_dense_w50.log $R/train_lgb_dense_ft.log $R/train_$MN.log
grep -E "pair-level|source S[23]:" $R/train_$MN.log; grep -A3 "^dimension" $R/train_$MN.log | tail -3; grep -A6 "^feature importance" $R/train_$MN.log
log "upweighting check"; $PY scripts/ce_blend.py eval $R/models/$MN/oof.parquet $R/ce/hub/ce/scores/heldout.parquet $R/ce/blend.json
aws s3 sync $R/models/$MN $S3/models/$MN --only-show-errors
log "waiting for test cross-encoder scores"; hubwait ce/scores/score_test_part0.parquet ce/scores/score_test_part1.parquet ce/scores/score_test_part2.parquet ce/scores/score_test_part3.parquet || { log TIMEOUT; exit 1; }
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$R/ce/hub', allow_patterns=['ce/scores/score_test_part*'])"
$PY scripts/ce_merge.py $R/dense_ft/test_cands_scored.parquet $R/dense_ft_ce/test_cands_scored.parquet $R/ce/hub/ce/scores/score_test_part*.parquet
M=$R/models/${MN}_1fold; mkdir -p $M; cp $R/models/$MN/{calibrator.pkl,model_fold0.txt} $M/
$PY -c "import json; m=json.load(open('$R/models/$MN/features.json')); m['models']=['model_fold0.txt']; json.dump(m, open('$M/features.json','w'))"
log "PREDICT test"
$PY -m src.predict --cands $R/dense_ft_ce/test_cands_scored.parquet --norm-dir $R/norm --model-dir $M --s1 $R/parquet/t1.parquet --out-dir $R/output_$MN --workers 16 --save-probs > $R/predict_$MN.log 2>&1 || { log "PREDICT FAILED"; tail -20 $R/predict_$MN.log; exit 1; }
W=$($PY -c "import json; print(json.load(open('$R/ce/blend.json'))['best_w'])"); SRC=$R/output_$MN/matching_results.tsv
if [ "$W" != "0.0" ]; then log "applying blend w=$W"; $PY scripts/ce_blend.py apply $R/models/$MN/oof.parquet $R/ce/hub/ce/scores/heldout.parquet $W $R/output_$MN/pair_probs.parquet "$R/ce/hub/ce/scores/score_test_part*.parquet" $R/output_$MN/matching_results_blend.tsv; SRC=$R/output_$MN/matching_results_blend.tsv; fi
$PY $R/cmp/combine_by_country.py $SRC $R/cmp/pf/france_refined_only.tsv $R/cmp/pf/matching_results_ce_USIN_refFR.tsv
$PY $R/raw/utils/validate_submission.py --matching $R/cmp/pf/matching_results_ce_USIN_refFR.tsv --candidate /dev/null --test-dir $R/raw/dataset/test --check-ids 2>&1 | grep -E "rows \(|PASS|FAIL"
md5sum $R/cmp/pf/matching_results_ce_USIN_refFR.tsv
$PY $R/cmp/compare_tsvs.py sub1_0965=$R/output_dense_1fold/matching_results.tsv best_before_ftUSIN_refFR=$R/cmp/pf/matching_results_ftUSIN_refFR.tsv ce_raw=$SRC ce_USIN_refFR=$R/cmp/pf/matching_results_ce_USIN_refFR.tsv 2>&1 | grep -v -E "Warn|return d"
aws s3 sync $R/output_$MN $S3/output_$MN --only-show-errors; log "CE_PIPELINE_DONE"
