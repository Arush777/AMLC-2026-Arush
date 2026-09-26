#!/usr/bin/env bash
# HF Jobs (a100-large): dense retrieval with the FINE-TUNED e5 vectors (emb_ft/) for train and test.
# Uploads dense_ft/{train,test}_cands.parquet + metrics to Arushhh/amlc-work.
set -uo pipefail
ROOT=/workspace/amlc; mkdir -p $ROOT/hub $ROOT/dense $ROOT/raw; cd $ROOT
log(){ echo "[$(date -u +%H:%M:%S) UTC] $*"; }
log deps; pip install -q pandas pyarrow polars huggingface_hub 2>&1 | tail -1; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t=time.time()
snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='/workspace/amlc/hub', allow_patterns=['emb_ft/*','emb_ft/**','norm/*','code/scripts/dense_retrieval.py'], token=os.environ.get('HF_TOKEN'))
snapshot_download('Anupam-Rawat-IITB/data_', repo_type='dataset', local_dir='/workspace/amlc/raw', allow_patterns=['dataset/train/train_ground_truth.tsv'])
print('downloaded', f'{time.time()-t:.0f}s', flush=True)
PY
ln -sfn $ROOT/hub/emb_ft $ROOT/hub/emb; ls $ROOT/hub/emb/e5_full | head -3; ls $ROOT/hub/norm
for f in $ROOT/hub/emb/e5_full/t3.npy $ROOT/hub/emb/e5_name/s3.npy $ROOT/hub/norm/t1.parquet; do [ -s "$f" ] || { log "FATAL missing $f"; exit 1; }; done
cd $ROOT/hub/code/scripts
log "RETRIEVAL train (with gt recall)"
python dense_retrieval.py --split train --hub $ROOT/hub --out-dir $ROOT/dense --gt $ROOT/raw/dataset/train/train_ground_truth.tsv --s3 "" 2>&1 | tail -40
log "RETRIEVAL test"
python dense_retrieval.py --split test --hub $ROOT/hub --out-dir $ROOT/dense --no-gt --s3 "" 2>&1 | tail -20
ls -la $ROOT/dense
python - <<'PY'
import os, glob
from huggingface_hub import HfApi
a=HfApi(token=os.environ.get('HF_TOKEN'))
for p in glob.glob('/workspace/amlc/dense/*'):
    if os.path.isfile(p):
        a.upload_file(path_or_fileobj=p, path_in_repo='dense_ft/'+os.path.basename(p), repo_id='Arushhh/amlc-work', repo_type='dataset', commit_message='dense_ft '+os.path.basename(p)); print('uploaded', p, flush=True)
PY
log "ALL DONE"
