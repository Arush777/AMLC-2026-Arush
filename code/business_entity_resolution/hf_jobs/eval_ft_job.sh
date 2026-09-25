#!/usr/bin/env bash
# HF Job (l4x1): step-3 evaluation of the fine-tuned e5 (Arushhh/amlc-e5-ft) vs zero-shot e5-large under the embed_eval
# protocol, after the L4 box was lost. Recreates the box layout under AMLC_BASE from Arushhh/amlc-work eval/ + code/,
# runs scripts/embed_eval.py --models e5-large,e5-ft (e5-large cached, e5-ft encoded and cached) and scripts/embed_f05.py
# (macro F0.5; singletons from eval/f05_singletons.parquet), then uploads results + the e5-ft cache to $RESULTS_DIR
# (default eval/results_ft). FT_MODEL (and the repo state at launch time) selects the fine-tuned weights.
set -euo pipefail
export PATH=/opt/conda/bin:$PATH
B=${AMLC_BASE:-/workspace/amlc}; export AMLC_BASE=$B HF_HOME=/workspace/hf; RESULTS_DIR=${RESULTS_DIR:-eval/results_ft}
nvidia-smi --query-gpu=name,memory.total --format=csv || true
pip install -q --no-cache-dir "sentence-transformers==4.1.0" "transformers==4.51.3" "huggingface_hub==0.36.1" scikit-learn duckdb "pandas<3" pyarrow 2>&1 | tail -2
pip list 2>/dev/null | grep -iE "^(torch|transformers|sentence-transformers|scikit-learn|pandas|numpy) " || true
mkdir -p $B/parquet $B/embed_eval_cache $B/code /workspace/in
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='/workspace/in', token=os.environ['HF_TOKEN'],
                  allow_patterns=['eval/embed_eval_set.parquet', 'eval/f05_singletons.parquet', 'eval/cache/e5-large__full.npy',
                                  'code/src/*', 'code/scripts/embed_eval.py', 'code/scripts/embed_f05.py'])
PY
cp /workspace/in/eval/embed_eval_set.parquet $B/parquet/
ln -sf /workspace/in/eval/cache/e5-large__full.npy $B/embed_eval_cache/e5-large__full.npy
cp -r /workspace/in/code/src $B/code/
ls -la $B $B/parquet $B/embed_eval_cache
# The model repo is private and sentence-transformers does not pick up the token on every lookup:
# download it with an explicit token and point FT_MODEL at the local copy.
python - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(os.environ.get('FT_MODEL', 'Arushhh/amlc-e5-ft'), revision=os.environ.get('FT_REVISION', 'main'),
                      local_dir='/workspace/e5ft', token=os.environ['HF_TOKEN'])
print('model downloaded to', p, sorted(os.listdir(p)), flush=True)
PY
export FT_MODEL=/workspace/e5ft
echo "== embed_eval (e5-large cached + e5-ft) $(date -u +%T)"
python -u /workspace/in/code/scripts/embed_eval.py --models e5-large,e5-ft --no-upload
echo "== embed_f05 $(date -u +%T)"
SING_PARQUET=/workspace/in/eval/f05_singletons.parquet python -u /workspace/in/code/scripts/embed_f05.py
echo "== upload to $RESULTS_DIR $(date -u +%T)"; export RESULTS_DIR
mkdir -p /workspace/up/cache
cp $B/embed_eval_results.txt $B/embed_eval_results.json $B/embed_f05_results.csv $B/embed_f05_results.json /workspace/up/
cp $B/embed_eval_cache/e5-ft__full.npy /workspace/up/cache/; cp $B/embed_f05_cache/*__sing.npy /workspace/up/cache/ 2>/dev/null || true
python - <<'PY'
import os
from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_folder(folder_path='/workspace/up', path_in_repo=os.environ['RESULTS_DIR'],
    repo_id='Arushhh/amlc-work', repo_type='dataset', commit_message='e5-ft vs e5-large evaluation results')
print('uploaded', os.environ['RESULTS_DIR'], flush=True)
PY
echo "EVAL_FT_DONE $(date -u +%T)"
