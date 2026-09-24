#!/usr/bin/env bash
# HF Jobs (flavor cpu-xl): 200k train blocking study -> full train blocking -> fusion model training.
# Inputs from the Hub: Arushhh/amlc-work (code/, norm/ parquet), Anupam-Rawat-IITB/data_ (raw TSVs).
# Every stage uploads its outputs to Arushhh/amlc-work/<STAGE>/ immediately (job disk is ephemeral).
set -uo pipefail
ROOT=/workspace/amlc; mkdir -p $ROOT/blocking $ROOT/models $ROOT/parquet; cd $ROOT
W=${WORKERS:-60}; STUDY_N=${STUDY_N:-200000}; TRAIN_N=${TRAIN_N:-300000}; RUN_FULL=${RUN_FULL:-1}
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
up(){ python -c "
import sys,os
from huggingface_hub import HfApi
a=HfApi(); p=sys.argv[1]; d=sys.argv[2]
if os.path.isdir(p): a.upload_folder(folder_path=p, path_in_repo=d, repo_id='Arushhh/amlc-work', repo_type='dataset', commit_message='job '+d)
else: a.upload_file(path_or_fileobj=p, path_in_repo=d+'/'+os.path.basename(p), repo_id='Arushhh/amlc-work', repo_type='dataset', commit_message='job '+d)
print('uploaded', p, '->', d)" "$1" "$2"; }
log "deps"; pip install -q duckdb polars pyarrow scikit-learn scipy rapidfuzz lightgbm sparse-dot-topn huggingface_hub 2>&1 | tail -1
nproc; free -g | head -2
log "download code + norm parquet"
python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t=time.time()
p=snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='/workspace/amlc/hub', allow_patterns=['code/*','code/**','norm/*'], token=os.environ.get('HF_TOKEN'))
print('work repo ->', p, f'{time.time()-t:.0f}s', flush=True)
p=snapshot_download('Anupam-Rawat-IITB/data_', repo_type='dataset', local_dir='/workspace/amlc/raw', allow_patterns=['dataset/train/train_ground_truth.tsv'])
print('gt ->', p, flush=True)
PY
ls $ROOT/hub/norm; ls $ROOT/hub/code/src
for f in $ROOT/hub/code/src/blocking.py $ROOT/hub/code/src/train_matcher.py $ROOT/hub/norm/s1.parquet $ROOT/hub/norm/s3.parquet $ROOT/raw/dataset/train/train_ground_truth.tsv; do
  [ -s "$f" ] || { log "FATAL: missing $f"; exit 1; }
done
du -sh $ROOT/hub/norm
python - <<'PY'
import duckdb
con=duckdb.connect(); con.execute("SET threads=32")
con.execute("CREATE TABLE gt AS SELECT source1_entity_id, coalesce(matched_entity_ids,'') matched_entity_ids FROM read_csv('/workspace/amlc/raw/dataset/train/train_ground_truth.tsv', delim='\t', header=true, quote='', escape='', all_varchar=true)")
con.execute("COPY gt TO '/workspace/amlc/parquet/gt.parquet' (FORMAT PARQUET)")
con.execute("COPY (SELECT source1_entity_id AS a, unnest(string_split(matched_entity_ids,',')) AS b FROM gt WHERE matched_entity_ids<>'') TO '/workspace/amlc/parquet/pairs.parquet' (FORMAT PARQUET)")
print("gt/pairs parquet written")
PY
cd $ROOT/hub/code
log "STAGE 1: 200k train recall study (full pool)"
python -m src.blocking --norm-dir $ROOT/hub/norm --split train --gt $ROOT/raw/dataset/train/train_ground_truth.tsv \
  --out $ROOT/blocking/train_200k.parquet --max-s1 $STUDY_N --seed 13 --backend sdt --workers $W --reverse-scope full --reverse-cap 20 > $ROOT/blocking/train_200k.log 2>&1
tail -60 $ROOT/blocking/train_200k.log; ls -la $ROOT/blocking
up $ROOT/blocking/train_200k.log blocking; for f in $ROOT/blocking/train_200k*.json; do up "$f" blocking; done
log "STAGE 2: fusion model on the 200k study candidates (first model; vendor-side competition features dropped)"
python -m src.train_matcher --cands $ROOT/blocking/train_200k.parquet --norm-dir $ROOT/hub/norm \
  --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds-file $ROOT/models/folds.parquet --folds 5 \
  --workers $W --drop-features c_p_n,c_p_rank,c_p_gap,c_p_margin,c_p_n_rel --out-dir $ROOT/models/lgb_s200k > $ROOT/models/lgb_s200k.log 2>&1
tail -80 $ROOT/models/lgb_s200k.log
up $ROOT/models/lgb_s200k models/lgb_s200k; up $ROOT/models/lgb_s200k.log models; up $ROOT/models/folds.parquet models
if [ "$RUN_FULL" = "1" ]; then
  log "STAGE 3: full train blocking (all 2.2M S1) for vendor-side competition features"
  python -m src.blocking --norm-dir $ROOT/hub/norm --split train --gt $ROOT/raw/dataset/train/train_ground_truth.tsv \
    --out $ROOT/blocking/train_full.parquet --backend sdt --workers $W --reverse-cap 20 > $ROOT/blocking/train_full.log 2>&1
  tail -60 $ROOT/blocking/train_full.log
  up $ROOT/blocking/train_full.log blocking; for f in $ROOT/blocking/train_full*.json; do up "$f" blocking; done
  log "STAGE 4: fusion model on full-train candidates (subsample $TRAIN_N S1 for features; competition features valid)"
  python -m src.train_matcher --cands $ROOT/blocking/train_full.parquet --norm-dir $ROOT/hub/norm \
    --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds-file $ROOT/models/folds.parquet --folds 5 \
    --max-s1 $TRAIN_N --workers $W --out-dir $ROOT/models/lgb_full > $ROOT/models/lgb_full.log 2>&1
  tail -80 $ROOT/models/lgb_full.log
  up $ROOT/models/lgb_full models/lgb_full; up $ROOT/models/lgb_full.log models
  log "STAGE 5: leave-one-country-out (France proxy)"
  for C in India US; do
    python -m src.train_matcher --cands $ROOT/blocking/train_full.parquet --norm-dir $ROOT/hub/norm \
      --pairs $ROOT/parquet/pairs.parquet --gt $ROOT/parquet/gt.parquet --folds-file $ROOT/models/folds.parquet --folds 5 \
      --max-s1 $TRAIN_N --workers $W --holdout-country $C --out-dir $ROOT/models/loco_$C > $ROOT/models/loco_$C.log 2>&1
    tail -40 $ROOT/models/loco_$C.log; up $ROOT/models/loco_$C models/loco_$C; up $ROOT/models/loco_$C.log models
  done
  log "upload full train candidates (large)"; up $ROOT/blocking/train_full.parquet blocking
fi
log "ALL DONE"
