#!/usr/bin/env bash
# End-to-end dry run on REAL data with a tiny S1 sample: tiny study -> BM25 scoring -> 2-fold training -> predict. Surfaces bugs before the big runs.
set -uo pipefail
ROOT=/data/amlc; PY=/data/venv/bin/python; D=$ROOT/dry; W=${WORKERS:-4}; mkdir -p $D; cd $ROOT/code
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
log "1/4 tiny study: 3000 India S1 vs full India pool"
$PY -m src.blocking --norm-dir $ROOT/norm --split train --gt $ROOT/raw/dataset/train/train_ground_truth.tsv --out $D/train_3k.parquet --max-s1 3000 --seed 5 --backend sdt --workers $W --reverse-scope sample --reverse-cap 20 --country-filter india > $D/study.log 2>&1 || { log "STUDY FAILED"; tail -30 $D/study.log; exit 1; }
grep -E "recall|unique|per_s1" $D/study.log | tail -8; python3 -c "import json; d=json.load(open('$D/train_3k.parquet.metrics.json')); print({k:d[k] for k in d if 'recall' in k or 'pairs' in k or 'per_s1' in k})" 2>/dev/null | cut -c1-600
log "2/4 BM25 scoring (no embeddings yet)"
$PY -m src.add_pair_scores --cands $D/train_3k.parquet --out $D/train_3k_scored.parquet --norm-dir $ROOT/norm --split train --bm25 --workers $W > $D/score.log 2>&1 || { log "SCORER FAILED"; tail -30 $D/score.log; exit 1; }
tail -4 $D/score.log
mkdir -p $ROOT/parquet; ls $ROOT/parquet/pairs.parquet $ROOT/parquet/gt.parquet >/dev/null 2>&1 || aws s3 sync s3://amlc-2026-478982785786/parquet $ROOT/parquet --only-show-errors --exclude "*" --include "pairs.parquet" --include "gt.parquet"
log "3/4 train 2 folds"
$PY -m src.train_matcher --cands $D/train_3k_scored.parquet --norm-dir $ROOT/norm --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds 2 --workers $W --drop-features c_p_n,c_p_rank,c_p_gap,c_p_margin,c_p_n_rel --out-dir $D/model > $D/train.log 2>&1 || { log "TRAIN FAILED"; tail -40 $D/train.log; exit 1; }
grep -iE "macro|headline|expected|auc|warn" $D/train.log | head -20; ls $D/model
log "4/4 predict on the same candidates (train tables)"
$PY -c "import pyarrow.parquet as pq, pyarrow as pa, pandas as pd; ids=pq.read_table('$D/train_3k.parquet', columns=['s1_id']).column('s1_id').to_pandas().drop_duplicates(); pq.write_table(pa.table({'entity_id':ids.values}), '$D/s1_ids.parquet'); print('s1 ids', len(ids))"
$PY -m src.predict --cands $D/train_3k_scored.parquet --norm-dir $ROOT/norm --model-dir $D/model --s1 $D/s1_ids.parquet --s1-table s1 --pool-tables s2,s3 --out-dir $D/out --workers $W > $D/predict.log 2>&1 || { log "PREDICT FAILED"; tail -40 $D/predict.log; exit 1; }
tail -8 $D/predict.log; wc -l $D/out/*.tsv; head -3 $D/out/matching_results.tsv
$PY -m src.metric --pred $D/out/matching_results.tsv --truth $ROOT/raw/dataset/train/train_ground_truth.tsv 2>&1 | head -12
log "DRY RUN DONE"
