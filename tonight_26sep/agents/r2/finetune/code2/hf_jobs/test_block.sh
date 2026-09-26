#!/usr/bin/env bash
# HF Jobs (cpu-xl): full TEST blocking with flags identical to the train study / CPU-box run. Uploads the candidate parquet + metrics.
set -uo pipefail
ROOT=/workspace/amlc; mkdir -p $ROOT/blocking; cd $ROOT; W=${WORKERS:-60}
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
up(){ python -c "
import sys,os
from huggingface_hub import HfApi
a=HfApi(); p=sys.argv[1]; d=sys.argv[2]
a.upload_file(path_or_fileobj=p, path_in_repo=d+'/'+os.path.basename(p), repo_id='Arushhh/amlc-work', repo_type='dataset', commit_message='job '+d); print('uploaded', p, '->', d, flush=True)" "$1" "$2"; }
log deps; pip install -q duckdb polars pyarrow scikit-learn scipy rapidfuzz sparse-dot-topn huggingface_hub 2>&1 | tail -1; nproc
python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t=time.time(); snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='/workspace/amlc/hub', allow_patterns=['code/*','code/**','norm/t1.parquet','norm/t2.parquet','norm/t3.parquet'], token=os.environ.get('HF_TOKEN')); print('downloaded', f'{time.time()-t:.0f}s', flush=True)
PY
for f in $ROOT/hub/code/src/blocking.py $ROOT/hub/norm/t1.parquet $ROOT/hub/norm/t3.parquet; do [ -s "$f" ] || { log "FATAL missing $f"; exit 1; }; done
cd $ROOT/hub/code
log "TEST BLOCKING start"
python -m src.blocking --norm-dir $ROOT/hub/norm --split test --out $ROOT/blocking/test_cands.parquet --backend sdt --workers $W --reverse-cap 20 2>&1 | tee $ROOT/blocking/test.log | grep --line-buffered -E "fwd:|rev:|unique|<< (france|india|us)/(union|write)|Error|Traceback"
log "TEST BLOCKING done"; ls -la $ROOT/blocking
up $ROOT/blocking/test.log blocking_test; for f in $ROOT/blocking/test_cands*.json; do [ -f "$f" ] && up "$f" blocking_test; done
up $ROOT/blocking/test_cands.parquet blocking_test
log "ALL DONE"
