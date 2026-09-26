#!/usr/bin/env bash
# Runs on the SPOT box under tmux. Waits for the 200k study + all 12 e5 arrays, scores pairs (e5 cosines + BM25),
# trains the fusion model (v2 = strings + e5 + bm25), uploads model + metrics to S3. Then trains the string-only ablation.
set -uo pipefail
ROOT=/data/amlc; S3=s3://amlc-2026-478982785786; PY=/data/venv/bin/python; W=${WORKERS:-32}
CANDS=${CANDS:-$ROOT/blocking/train_200k.parquet}; TAG=${TAG:-lgb_v2}; ABL=${ABLATION:-1}
# CANDS may be an s3:// path (e.g. the dense-retrieval candidates); it is downloaded first.
if [[ "$CANDS" == s3://* ]]; then mkdir -p $ROOT/blocking; aws s3 cp "$CANDS" $ROOT/blocking/ --only-show-errors; CANDS=$ROOT/blocking/$(basename "$CANDS"); fi
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
cd $ROOT/code
log "waiting for candidates: $CANDS"
until [ -s "$CANDS" ] && ! tmux has-session -t study 2>/dev/null; do sleep 60; done
grep -qE "Traceback|Error" $ROOT/blocking/train_200k.log && { log "STUDY LOG HAS ERRORS"; tail -20 $ROOT/blocking/train_200k.log; }
ls -la $ROOT/blocking; cat $ROOT/blocking/train_200k*.json 2>/dev/null | head -c 3000; echo
log "waiting for 12 e5 arrays on the Hub, downloading"
for i in $(seq 1 90); do
  $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$ROOT/hub', allow_patterns=['emb/*','emb/**'], max_workers=8)" >/dev/null 2>&1
  n=$(ls $ROOT/hub/emb/e5_full/*.npy $ROOT/hub/emb/e5_name/*.npy 2>/dev/null | wc -l); log "arrays on box: $n/12"
  [ "$n" -ge 12 ] && break; sleep 120
done
[ "$n" -ge 12 ] || { log "FATAL: arrays incomplete"; exit 1; }
log "scoring train pairs (e5 cosines + BM25)"
$PY -m src.add_pair_scores --cands "$CANDS" --out ${CANDS%.parquet}_scored.parquet --norm-dir $ROOT/norm --split train --emb-dir $ROOT/hub/emb --bm25 --workers $W > $ROOT/score_train.log 2>&1 || { log "SCORER FAILED"; tail -30 $ROOT/score_train.log; exit 1; }
tail -5 $ROOT/score_train.log; aws s3 cp ${CANDS%.parquet}_scored.parquet $S3/blocking_study/ --only-show-errors
mkdir -p $ROOT/parquet; aws s3 sync $S3/parquet $ROOT/parquet --only-show-errors --exclude "*" --include "pairs.parquet" --include "gt.parquet"
log "training fusion v2 (strings + e5 + bm25), 5 folds, vendor-side competition features dropped (study covers 200k of 2.2M S1)"
$PY -m src.train_matcher --cands ${CANDS%.parquet}_scored.parquet --norm-dir $ROOT/norm --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet \
  --folds-file $ROOT/models/folds.parquet --folds 5 --workers $W --drop-features c_p_n,c_p_rank,c_p_gap,c_p_margin,c_p_n_rel --out-dir $ROOT/models/$TAG > $ROOT/train_$TAG.log 2>&1 || { log "TRAIN v2 FAILED"; tail -40 $ROOT/train_$TAG.log; exit 1; }
grep -iE "macro|headline|expected|fold|auc|importance" $ROOT/train_$TAG.log | head -40
aws s3 sync $ROOT/models/$TAG $S3/models/$TAG --only-show-errors; aws s3 cp $ROOT/train_$TAG.log $S3/models/ --only-show-errors; aws s3 cp $ROOT/models/folds.parquet $S3/models/ --only-show-errors
log "MODEL_${TAG}_READY"
[ "$ABL" = "1" ] || { log "ALL DONE (no ablation)"; exit 0; }
log "training string-only ablation v1 (same folds, new sims dropped)"
$PY -m src.train_matcher --cands ${CANDS%.parquet}_scored.parquet --norm-dir $ROOT/norm --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet \
  --folds-file $ROOT/models/folds.parquet --folds 5 --workers $W --drop-features c_p_n,c_p_rank,c_p_gap,c_p_margin,c_p_n_rel,sim_e5_full,sim_e5_name,sim_bm25_word,sim_bm25_word_norm --out-dir $ROOT/models/${TAG}_ablation > $ROOT/train_${TAG}_ablation.log 2>&1
grep -iE "macro|headline|expected" $ROOT/train_${TAG}_ablation.log | head -10; aws s3 sync $ROOT/models/${TAG}_ablation $S3/models/${TAG}_ablation --only-show-errors; aws s3 cp $ROOT/train_${TAG}_ablation.log $S3/models/ --only-show-errors
log "ALL DONE"
