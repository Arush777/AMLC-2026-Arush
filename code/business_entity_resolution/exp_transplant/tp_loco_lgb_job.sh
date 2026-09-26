#!/usr/bin/env bash
# HF Job (cpu-performance, image python:3.12), exp26/transplant gate step 2: leave-one-country-out LightGBM fusion with
# cross-encoder features, identical to exp26/ce_loco's ce_loco_lgb_job.sh (same src snapshot exp26/ce_loco/code/repo,
# stock candidates, norm tables, pairs, gt, folds, --max-s1 300000 --eval-universe cands, AMLC_FREQ_RATE=1, pinned libs),
# except that the CE universe scores come from Arushhh/xw-tp gate/scores/TAG/ and outputs go to xw-tp gate/loco/NAME/.
# Env: TAGS (space-separated), HOLD (holdout country, default India), WORKERS (default 14). One run per TAG, in parallel.
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 AMLC_FREQ_RATE=1
W=${WORKERS:-14}; HOLD=${HOLD:-India}; T0=$(date +%s); log(){ echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*"; }
pip install -q --no-cache-dir numpy==2.5.3 pandas==3.0.6 polars==1.44.2 pyarrow==25.0.1 scikit-learn==1.9.1 scipy==1.18.1 \
  rapidfuzz==3.14.6 lightgbm==4.7.0 psutil huggingface_hub==0.36.1 2>&1 | tail -2
log "pip done; nproc $(nproc); mem $(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GB"
python - <<PY
import os
from huggingface_hub import snapshot_download
pats = ['exp26/ce_loco/code/repo/*', 'exp26/ce_loco/code/repo/*/*', 'exp26/ce_loco/data/*', 'norm/s1.parquet', 'norm/s2.parquet', 'norm/s3.parquet']
snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='/w', allow_patterns=pats, token=os.environ['HF_TOKEN'], max_workers=16)
snapshot_download('Arushhh/xw-tp', repo_type='dataset', local_dir='/w/tp', allow_patterns=[f'gate/scores/{t}/score_part*' for t in '$TAGS'.split()], token=os.environ['HF_TOKEN'], max_workers=16)
PY
log "download done"
cd /w/exp26/ce_loco/code/repo; D=/w/exp26/ce_loco/data; pids=""
for t in $TAGS; do
  C=/w/cands_$t.parquet; python scripts/ce_merge.py $D/train_cands_scored.parquet $C /w/tp/gate/scores/$t/score_part*.parquet
  name=tp${t}_$HOLD; mkdir -p /w/out/$name; log "start $name (cands $t, holdout $HOLD, workers $W)"
  POLARS_MAX_THREADS=$W OMP_NUM_THREADS=$W python -m src.train_matcher --cands $C --norm-dir /w/norm --pairs $D/pairs.parquet \
    --gt $D/gt.parquet --folds-file $D/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --workers $W \
    --holdout-country $HOLD --drop-features "" --out-dir /w/out/$name > /w/out/$name/run.log 2>&1 &
  pids="$pids $!"; sleep 240
done
( while sleep 120; do for t in $TAGS; do echo "  progress tp${t}: $(tail -1 /w/out/tp${t}_$HOLD/run.log | cut -c1-160)"; done; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=$?; done; kill $mon 2>/dev/null || true
for t in $TAGS; do log "tp${t}_$HOLD: $(grep -E '^HEADLINE' /w/out/tp${t}_$HOLD/run.log)"; done
python - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
for t in '$TAGS'.split():
    n = f'tp{t}_$HOLD'
    api.upload_folder(folder_path=f'/w/out/{n}', path_in_repo=f'gate/loco/{n}', repo_id='Arushhh/xw-tp', repo_type='dataset', commit_message=f'transplant gate LOCO {n}')
    print('uploaded', n, flush=True)
PY
log "TP_LOCO_DONE rc=$rc"; exit $rc
