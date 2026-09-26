#!/usr/bin/env bash
# HF Job (cpu-performance: 32 vCPU / 256 GB; image python:3.12): leave-one-country-out LightGBM runs of exp26/ce_loco,
# identical to the box protocol (src.train_matcher, same pinned library versions as the box venv, same stock candidates,
# norm tables, pairs, gt and folds file, --max-s1 300000 --eval-universe cands --seed 0, AMLC_FREQ_RATE=1).
# TAG = cross-encoder whose universe scores (exp26/ce_loco/scores/TAG/) are merged into the stock candidates with
# scripts/ce_merge.py (sim_ce, sim_ce_rank, sim_ce_gap); TAG=stock runs on the stock candidates (no CE).
# RUNS = space-separated NAME:HOLDOUT:DROP (DROP '-' = none), run in parallel with W workers each; each out dir is
# uploaded to exp26/ce_loco/runs/NAME/. Env: TAG, RUNS, WORKERS (default 14).
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 AMLC_FREQ_RATE=1
W=${WORKERS:-14}; T0=$(date +%s); log(){ echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*"; }
pip install -q --no-cache-dir numpy==2.5.3 pandas==3.0.6 polars==1.44.2 pyarrow==25.0.1 scikit-learn==1.9.1 scipy==1.18.1 \
  rapidfuzz==3.14.6 lightgbm==4.7.0 psutil huggingface_hub==0.36.1 2>&1 | tail -2
log "pip done; nproc $(nproc); mem $(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GB"
python - <<EOF
import os
from huggingface_hub import snapshot_download
pats = ['exp26/ce_loco/code/repo/*', 'exp26/ce_loco/code/repo/*/*', 'exp26/ce_loco/data/*', 'norm/s1.parquet', 'norm/s2.parquet', 'norm/s3.parquet']
if '$TAG' != 'stock': pats.append('exp26/ce_loco/scores/$TAG/*')
snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='/w', allow_patterns=pats, token=os.environ['HF_TOKEN'], max_workers=16)
EOF
log "download done"; ls -la /w/exp26/ce_loco/data /w/norm
cd /w/exp26/ce_loco/code/repo; D=/w/exp26/ce_loco/data
if [ "$TAG" = stock ]; then C=$D/train_cands_scored.parquet; else
  C=/w/cands_$TAG.parquet; python scripts/ce_merge.py $D/train_cands_scored.parquet $C /w/exp26/ce_loco/scores/$TAG/score_part*.parquet; fi
pids=""
for r in $RUNS; do
  IFS=: read -r name hold drop <<< "$r"; [ "$drop" = "-" ] && drop=""; mkdir -p /w/out/$name
  log "start $name (cands $TAG, holdout $hold, drop [$drop], workers $W)"
  POLARS_MAX_THREADS=$W OMP_NUM_THREADS=$W python -m src.train_matcher --cands $C --norm-dir /w/norm --pairs $D/pairs.parquet \
    --gt $D/gt.parquet --folds-file $D/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --workers $W \
    --holdout-country $hold --drop-features "$drop" --out-dir /w/out/$name > /w/out/$name/run.log 2>&1 &
  pids="$pids $!"
done
( while sleep 120; do for r in $RUNS; do n=${r%%:*}; echo "  progress $n: $(tail -1 /w/out/$n/run.log | cut -c1-160)"; done; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=$?; done; kill $mon 2>/dev/null || true
for r in $RUNS; do name=${r%%:*}; log "$name: $(grep -E '^HEADLINE|evaluated S1 ids' /w/out/$name/run.log | tr '\n' ' ')"; tail -3 /w/out/$name/run.log; done
python - <<EOF
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
for r in '$RUNS'.split():
    n = r.split(':')[0]
    api.upload_folder(folder_path=f'/w/out/{n}', path_in_repo=f'exp26/ce_loco/runs/{n}', repo_id='Arushhh/amlc-work', repo_type='dataset',
                      commit_message=f'ce_loco LOCO run {n}')
    print('uploaded', n, flush=True)
EOF
log "CE_LOCO_LGB_DONE rc=$rc"; exit $rc
