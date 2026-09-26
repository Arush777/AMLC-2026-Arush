#!/usr/bin/env bash
# HF Job (cpu-performance: 32 vCPU / 256 GB; image python:3.12), exp26/f3: France-route LightGBM on PRE-MERGED candidate tables
# (f3/cands_w50_train_mx_ce_llm.parquet, f3/cands_fr_test_mx_ce_llm.parquet: mx + FR-CE v2a + LLM mx_llm*), copy of f2_lgb_job.sh.
# Env: NAME, WORKERS (16), DROP_EXTRA (comma list appended to the F1/F2 drop list, e.g. sim_ce,sim_ce_rank,sim_ce_gap).
# Identical protocol to the box F1 run (exp26/mech/fr_mx: scripts/mech_run.py train = src.train_matcher + mx_ columns) with the
# cross-encoder features merged by scripts/ce_merge.py (sim_ce, sim_ce_rank, sim_ce_gap; unscored rows null -> -1 in features.py).
# Same pinned library versions as the box venv; same box files (cands_w50_train_mx, norm_v2 s1/s2/s3, pairs, gt, folds, exclude-s1).
# Output uploaded to Arushhh/xw-f2 runs/NAME/.
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 AMLC_FREQ_RATE=1
W=${WORKERS:-16}; T0=$(date +%s); log(){ echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*"; }
pip install -q --no-cache-dir numpy==2.5.3 pandas==3.0.6 polars==1.44.2 pyarrow==25.0.1 scikit-learn==1.9.1 scipy==1.18.1 \
  rapidfuzz==3.14.6 lightgbm==4.7.0 psutil huggingface_hub==0.36.1 2>&1 | tail -2
log "pip done; nproc $(nproc); mem $(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GB"
python - <<EOF
import os
from huggingface_hub import snapshot_download
snapshot_download('Arushhh/xw-f2', repo_type='dataset', local_dir='/w', allow_patterns=['code/repo/*', 'code/repo/*/*', 'data/pairs.parquet', 'data/gt.parquet',
                  'data/folds.parquet', 'data/train_s1_ids.parquet', 'data/t1_france.parquet', 'norm_v2/*', 'f3/*'], token=os.environ['HF_TOKEN'], max_workers=16)
EOF
log "download done"; ls -la /w/data /w/norm_v2 /w/f3; (cd /w/f3 && md5sum *.parquet)
cd /w/code/repo; D=/w/data; C=/w/f3/cands_w50_train_mx_ce_llm.parquet; mkdir -p /w/out/$NAME
DROP=country,a_district3,x_s1name_paddr,x_pname_s1addr,p_translit_unknown${DROP_EXTRA:+,$DROP_EXTRA}
log "start $NAME (workers $W, drop $DROP)"
POLARS_MAX_THREADS=$W OMP_NUM_THREADS=$W python scripts/mech_run.py train --cands $C --norm-dir /w/norm_v2 --pairs $D/pairs.parquet \
  --gt $D/gt.parquet --folds-file $D/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 $D/train_s1_ids.parquet \
  --workers $W --drop-features $DROP --out-dir /w/out/$NAME \
  > /w/out/$NAME/run.log 2>&1 &
pid=$!
( while sleep 120; do echo "  progress: $(tail -1 /w/out/$NAME/run.log | cut -c1-200)"; done ) & mon=$!
rc=0; wait $pid || rc=$?; kill $mon 2>/dev/null || true
log "$NAME rc=$rc: $(grep -E '^HEADLINE' /w/out/$NAME/run.log | tr '\n' ' ')"; tail -40 /w/out/$NAME/run.log
# step E (France predict, as F1's predict_fr: scripts/mech_run.py predict on the CE-merged France cands, norm_v2, S1 = France test S1)
if [ "${PREDICT:-1}" = 1 ] && [ $rc = 0 ]; then
prc=0
  mkdir -p /w/out/$NAME/fr_pred
    [ $prc = 0 ] && { POLARS_MAX_THREADS=$W OMP_NUM_THREADS=$W python scripts/mech_run.py predict --cands /w/f3/cands_fr_test_mx_ce_llm.parquet --norm-dir /w/norm_v2 \
    --model-dir /w/out/$NAME --s1 $D/t1_france.parquet --out-dir /w/out/$NAME/fr_pred --workers $W --save-probs \
    > /w/out/$NAME/fr_pred/run.log 2>&1 || prc=$?; }
  log "France predict rc=$prc"; tail -12 /w/out/$NAME/fr_pred/run.log; [ $prc = 0 ] || rc=$prc
fi
python - <<EOF
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.upload_folder(folder_path='/w/out/$NAME', path_in_repo='runs/$NAME', repo_id='Arushhh/xw-f2', repo_type='dataset', commit_message='f3 LightGBM $NAME')
print('uploaded runs/$NAME', flush=True)
EOF
log "F3_LGB_DONE rc=$rc"; exit $rc
