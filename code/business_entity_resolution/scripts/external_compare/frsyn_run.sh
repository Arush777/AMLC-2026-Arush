#!/usr/bin/env bash
# Box: score the French synthetic bench candidates with our matchers and evaluate. zs cands -> submission-1 model
# (lgb_dense_1fold); ft cands -> fine-tuned model (lgb_dense_ft_1fold).
set -uo pipefail
R=/data/amlc; F=$R/frsyn; PY=/data/venv/bin/python; cd $R/code
for i in $(seq 1 60); do $PY -c "
from huggingface_hub import HfApi; import sys
fs=HfApi().list_repo_files('Arushhh/amlc-work', repo_type='dataset')
sys.exit(0 if all(f'frsyn/out/cands_{e}_{p}.parquet' in fs for e in ('zs','ft') for p in ('syn','mix')) else 1)" && break; sleep 30; done
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$F/hub', allow_patterns=['frsyn/out/*'])"
for proto in syn mix; do for enc in zs ft; do
  C=$F/hub/frsyn/out/cands_${enc}_${proto}.parquet; S=$F/scored_${enc}_${proto}.parquet; O=$F/pred_${enc}_${proto}
  M=$R/models/lgb_dense_1fold; [ $enc = ft ] && M=$R/models/lgb_dense_ft_1fold
  echo "== $enc/$proto $(date -u +%T)"
  $PY -m src.add_pair_scores --cands $C --out $S --norm-dir $F/U_$proto/norm --split test --bm25 --workers 16 > $F/score_${enc}_${proto}.log 2>&1 || { echo SCORE FAILED; tail -5 $F/score_${enc}_${proto}.log; continue; }
  $PY -m src.predict --cands $S --norm-dir $F/U_$proto/norm --model-dir $M --s1 $F/fr_t1.parquet --out-dir $O --workers 16 --save-probs > $F/predict_${enc}_${proto}.log 2>&1 || { echo PREDICT FAILED; tail -8 $F/predict_${enc}_${proto}.log; continue; }
  $PY $R/cmp/frsyn_eval.py $O/pair_probs.parquet ${enc}_${proto}
done; done
echo FRSYN_RUN_DONE $(date -u +%T)
