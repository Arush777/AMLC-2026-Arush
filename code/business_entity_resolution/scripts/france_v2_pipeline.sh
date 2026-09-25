#!/usr/bin/env bash
# Box: France v2 = blend (WiSE-50) candidates/features + cross-encoder v2 (French-aware) features -> LightGBM, applied to
# France only; French bench (Anupam's synthetic set, mix protocol) + real-test France checks vs the refined France.
set -uo pipefail
R=/data/amlc; PY=/data/venv/bin/python; cd $R/code; MN=lgb_dense_w50_ce2; F=$R/frsyn
log(){ echo "[$(date -u +%H:%M:%S) UTC / $(TZ=Asia/Kolkata date +%H:%M) IST] $*"; }
hubwait(){ for i in $(seq 1 200); do $PY -c "
from huggingface_hub import HfApi; import sys
fs=set(HfApi().list_repo_files('Arushhh/amlc-work', repo_type='dataset')); sys.exit(0 if all(f in fs for f in sys.argv[1:]) else 1)" "$@" && return 0; sleep 30; done; return 1; }
get(){ $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$R/ce/hub', allow_patterns=['ce/scores/$1'])"; }
mkdir -p $R/dense_w50_ce2
log "waiting for held-out v2 scores"; hubwait ce/scores/score_w50_heldout__v2.parquet || exit 1; get 'score_w50_heldout__v2.parquet'
$PY scripts/ce_merge.py $R/dense_w50/train_cands_scored.parquet $R/dense_w50_ce2/train_cands_scored.parquet $R/ce/hub/ce/scores/score_w50_heldout__v2.parquet
log "TRAIN LightGBM (blend + CE v2)"
$PY -m src.train_matcher --cands $R/dense_w50_ce2/train_cands_scored.parquet --norm-dir $R/norm --pairs $R/parquet/pairs.parquet --gt $R/parquet/gt.parquet --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 $R/ft/out/train_s1_ids.parquet --workers 16 --out-dir $R/models/$MN > $R/train_$MN.log 2>&1 || { log "TRAIN FAILED"; tail -20 $R/train_$MN.log; exit 1; }
echo "=== CV (US/India, identical 300k S1): blend / fine-tuned+CE v1 / blend+CE v2 ==="; grep -h HEADLINE $R/train_lgb_dense_w50.log $R/train_lgb_dense_ft_ce.log $R/train_$MN.log
M=$R/models/${MN}_1fold; mkdir -p $M; cp $R/models/$MN/{calibrator.pkl,model_fold0.txt} $M/
$PY -c "import json; m=json.load(open('$R/models/$MN/features.json')); m['models']=['model_fold0.txt']; json.dump(m, open('$M/features.json','w'))"
log "French bench"; hubwait ce/scores/score_bench_mix__v2.parquet ce/scores/score_bench_mix__v1.parquet || exit 1; get 'score_bench_mix__v*'
$PY - <<PY
import polars as pl, numpy as np
from sklearn.metrics import roc_auc_score
mp = pl.read_parquet('$F/map.parquet').rename({'new_id': 'cand_id'}).select('cand_id', 'decoy_type', 'true_source1_entity_id', 'lookalike_of_source1_entity_id')
for tag in ('v1', 'v2'):
    s = pl.read_parquet('$R/ce/hub/ce/scores/score_bench_mix__' + tag + '.parquet').join(mp, on='cand_id')
    s = s.filter(((pl.col('decoy_type') == 'true') & (pl.col('true_source1_entity_id') == pl.col('s1_id'))) | ((pl.col('decoy_type') != 'true') & (pl.col('lookalike_of_source1_entity_id') == pl.col('s1_id'))))
    y = (s['decoy_type'] == 'true').to_numpy().astype(int)
    print(f'CE {tag} alone on French bench (true copy vs lookalike of the same S1): AUC {roc_auc_score(y, s["ce_logit"].to_numpy()):.4f} over {len(y):,} pairs', flush=True)
PY
$PY scripts/ce_merge.py $F/scored_w50_mix.parquet $F/scored_w50ce2_mix.parquet $R/ce/hub/ce/scores/score_bench_mix__v2.parquet
$PY -m src.predict --cands $F/scored_w50ce2_mix.parquet --norm-dir $F/U_mix/norm --model-dir $M --s1 $F/fr_t1.parquet --out-dir $F/pred_w50ce2_mix --workers 16 --save-probs > $F/predict_w50ce2_mix.log 2>&1 || { log "BENCH PREDICT FAILED"; tail -10 $F/predict_w50ce2_mix.log; }
echo "--- bench (Anupam metric; his 0.9578 / 0.9755; stock .9541/.9731; blend .9630/.9841, mix protocol) ---"
$PY $R/cmp/frsyn_eval2.py $F/pred_w50ce2_mix/pair_probs.parquet w50ce2_mix 2>&1 | grep -v Warn | head -1
log "France test"; hubwait ce/scores/score_w50_test_fr__v2.parquet || exit 1; get 'score_w50_test_fr__v2.parquet'
$PY - <<PY
import polars as pl
fr = pl.read_parquet('$R/norm/t1.parquet', columns=['entity_id', 'country']).filter(pl.col('country') == 'france').select(pl.col('entity_id').alias('s1_id'))
pl.scan_parquet('$R/dense_w50/test_cands_scored.parquet').join(fr.lazy(), on='s1_id', how='semi').sink_parquet('$R/dense_w50_ce2/test_fr_cands.parquet')
PY
$PY scripts/ce_merge.py $R/dense_w50_ce2/test_fr_cands.parquet $R/dense_w50_ce2/test_fr_scored.parquet $R/ce/hub/ce/scores/score_w50_test_fr__v2.parquet
$PY -m src.predict --cands $R/dense_w50_ce2/test_fr_scored.parquet --norm-dir $R/norm --model-dir $M --s1 $F/fr_t1.parquet --out-dir $R/output_${MN}_fr --workers 16 --save-probs > $R/predict_${MN}_fr.log 2>&1 || { log "PREDICT FAILED"; tail -10 $R/predict_${MN}_fr.log; exit 1; }
$PY $R/cmp/combine_by_country.py $R/cmp/pf/matching_results_ce_USIN_refFR.tsv $R/output_${MN}_fr/matching_results.tsv $R/cmp/pf/matching_results_ce_USIN_ce2FR.tsv 2>&1 | grep -v -E "Warn|return d"
$PY $R/raw/utils/validate_submission.py --matching $R/cmp/pf/matching_results_ce_USIN_ce2FR.tsv --candidate /dev/null --test-dir $R/raw/dataset/test --check-ids 2>&1 | grep -E "rows \(|PASS|FAIL"; md5sum $R/cmp/pf/matching_results_ce_USIN_ce2FR.tsv
echo "--- real-test France checks ---"
$PY scripts/fr_conflict.py refined_FR=$R/cmp/pf/matching_results_ce_USIN_refFR.tsv ce2_FR=$R/cmp/pf/matching_results_ce_USIN_ce2FR.tsv stock_FR_sub1=$R/output_dense_1fold/matching_results.tsv anupam=$R/cmp/anupam_0982.tsv 2>&1 | grep -v -E "Warn|return d"
$PY $R/cmp/compare_tsvs.py ce_USIN_refFR=$R/cmp/pf/matching_results_ce_USIN_refFR.tsv ce_USIN_ce2FR=$R/cmp/pf/matching_results_ce_USIN_ce2FR.tsv 2>&1 | grep -v -E "Warn|return d"
log "FRANCE_V2_DONE"
