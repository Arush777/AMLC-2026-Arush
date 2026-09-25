#!/usr/bin/env bash
# French synthetic bench for the 50/50-blend pipeline: waits for its bench candidates (HF) and its trained LightGBM
# (models/lgb_dense_w50), then BM25 + predict (fold-0 model) + Anupam-metric evaluation, both protocols.
set -uo pipefail
R=/data/amlc; F=$R/frsyn; PY=/data/venv/bin/python; cd $R/code
until [ -s $R/models/lgb_dense_w50/metrics.json ]; do sleep 30; done
M=$R/models/lgb_dense_w50_1fold_b; mkdir -p $M; cp $R/models/lgb_dense_w50/{calibrator.pkl,model_fold0.txt} $M/
$PY -c "import json; m=json.load(open('$R/models/lgb_dense_w50/features.json')); m['models']=['model_fold0.txt']; json.dump(m, open('$M/features.json','w'))"
for i in $(seq 1 60); do $PY -c "
from huggingface_hub import HfApi; import sys
fs=HfApi().list_repo_files('Arushhh/amlc-work', repo_type='dataset')
sys.exit(0 if all(f'frsyn/out/cands_w50_{p}.parquet' in fs for p in ('syn','mix')) else 1)" && break; sleep 30; done
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$F/hub', allow_patterns=['frsyn/out/cands_w50_*'])"
for proto in syn mix; do
  C=$F/hub/frsyn/out/cands_w50_${proto}.parquet; S=$F/scored_w50_${proto}.parquet; O=$F/pred_w50_${proto}
  $PY -m src.add_pair_scores --cands $C --out $S --norm-dir $F/U_$proto/norm --split test --bm25 --workers 8 > $F/score_w50_${proto}.log 2>&1 || { echo SCORE FAILED; continue; }
  $PY -m src.predict --cands $S --norm-dir $F/U_$proto/norm --model-dir $M --s1 $F/fr_t1.parquet --out-dir $O --workers 8 --save-probs > $F/predict_w50_${proto}.log 2>&1 || { echo PREDICT FAILED; tail -5 $F/predict_w50_${proto}.log; continue; }
  $PY $R/cmp/frsyn_eval2.py $O/pair_probs.parquet w50_${proto} 2>&1 | grep -v Warn | head -2
done
echo FRSYN_W50_DONE
