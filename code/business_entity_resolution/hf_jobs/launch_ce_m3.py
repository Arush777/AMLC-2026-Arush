"""Launch the bge-reranker-v2-m3 cross-encoder jobs (exp26/ce_m3) on a100-large, billed to the account of HF_TOKEN_2;
the job receives HF_TOKEN (account Arushhh) as its secret. Job scripts are bootstrapped from
Arushhh/amlc-work exp26/ce_m3/code/<script>. Tokens are read from the environment and never printed.
Usage: python launch_ce_m3.py train [timeout]
       python launch_ce_m3.py score <hub_path1,hub_path2,...> [timeout]
Extra env passed through if set: BASE, LR, BS, MAXLEN, EPOCHS, OUT_REPO, PRIVATE, HELDOUT_OUT, CE_REPO, OUT_DIR."""
import os, sys
from huggingface_hub import HfApi
mode = sys.argv[1]; assert mode in ('train', 'score')
script = {'train': 'ce_m3_train_job.py', 'score': 'ce_m3_score_job.py'}[mode]
env = {'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'true'}
if mode == 'score':
    env['INPUTS'] = sys.argv[2]; timeout = sys.argv[3] if len(sys.argv) > 3 else '90m'
else:
    timeout = sys.argv[2] if len(sys.argv) > 2 else '150m'
for k in ('BASE', 'LR', 'BS', 'MAXLEN', 'EPOCHS', 'OUT_REPO', 'PRIVATE', 'HELDOUT_OUT', 'CE_REPO', 'OUT_DIR'):
    if os.environ.get(k): env[k] = os.environ[k]
api = HfApi(token=os.environ['HF_TOKEN_2'])
cmd = ('set -euo pipefail; export PATH=/opt/conda/bin:$PATH; pip install -q --no-cache-dir "transformers==4.51.3" "huggingface_hub==0.36.1" '
       'polars pyarrow scikit-learn 2>&1 | tail -2; python -c "import os; from huggingface_hub import hf_hub_download; '
       f'hf_hub_download(\'Arushhh/amlc-work\', \'exp26/ce_m3/code/{script}\', repo_type=\'dataset\', local_dir=\'/workspace/boot\', '
       f'token=os.environ[\'HF_TOKEN\'])"; python -u /workspace/boot/exp26/ce_m3/code/{script}')
job = api.run_job(image='pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime', command=['bash', '-lc', cmd], env=env,
                  secrets={'HF_TOKEN': os.environ['HF_TOKEN']}, flavor='a100-large', timeout=timeout, namespace='anupamrawatIITB')
print(f'launched {mode} job {job.id} (timeout {timeout}) env {({k: v for k, v in env.items() if k not in ("HF_HUB_DISABLE_PROGRESS_BARS", "PYTHONUNBUFFERED", "TOKENIZERS_PARALLELISM")})}', flush=True)
