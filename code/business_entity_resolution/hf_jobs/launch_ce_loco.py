"""Launch exp26/ce_loco cross-encoder jobs on a100-large, billed to the account of HF_TOKEN_2; the job receives HF_TOKEN
(account Arushhh) as its secret. Job scripts are bootstrapped from Arushhh/amlc-work exp26/ce_loco/code/<script>.
Tokens are read from the environment and never printed.
Usage: python launch_ce_loco.py train|score|lgb TIMEOUT KEY=VAL [KEY=VAL ...]   (job env, e.g. TRAIN=..., CE_REPO=...)
train/score: a100-large, pytorch image; lgb: cpu-performance (32 vCPU / 256 GB), python:3.12 image (LOCO LightGBM runs)."""
import os, sys
from huggingface_hub import HfApi
mode, timeout = sys.argv[1], sys.argv[2]; assert mode in ('train', 'score', 'lgb')
script = {'train': 'ce_loco_train_job.py', 'score': 'ce_loco_score_job.py', 'lgb': 'ce_loco_lgb_job.sh'}[mode]
env = {'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'true'}
env.update(dict(kv.split('=', 1) for kv in sys.argv[3:]))
api = HfApi(token=os.environ['HF_TOKEN_2'])
cmd = ('set -euo pipefail; export PATH=/opt/conda/bin:$PATH; pip install -q --no-cache-dir "transformers==4.51.3" "huggingface_hub==0.36.1" '
       'polars pyarrow scikit-learn 2>&1 | tail -2; python -c "import os; from huggingface_hub import hf_hub_download; '
       f'hf_hub_download(\'Arushhh/amlc-work\', \'exp26/ce_loco/code/{script}\', repo_type=\'dataset\', local_dir=\'/workspace/boot\', '
       f'token=os.environ[\'HF_TOKEN\'])"; python -u /workspace/boot/exp26/ce_loco/code/{script}')
image, flavor = 'pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime', 'a100-large'
if mode == 'lgb':
    image, flavor = 'python:3.12', 'cpu-performance'
    cmd = ('set -euo pipefail; pip install -q --no-cache-dir "huggingface_hub==0.36.1" 2>&1 | tail -1; python -c "import os; from huggingface_hub import hf_hub_download; '
           f'hf_hub_download(\'Arushhh/amlc-work\', \'exp26/ce_loco/code/{script}\', repo_type=\'dataset\', local_dir=\'/workspace/boot\', '
           f'token=os.environ[\'HF_TOKEN\'])"; bash /workspace/boot/exp26/ce_loco/code/{script}')
job = api.run_job(image=image, command=['bash', '-lc', cmd], env=env,
                  secrets={'HF_TOKEN': os.environ['HF_TOKEN']}, flavor=flavor, timeout=timeout, namespace='anupamrawatIITB')
shown = {k: v for k, v in env.items() if k not in ('HF_HUB_DISABLE_PROGRESS_BARS', 'PYTHONUNBUFFERED', 'TOKENIZERS_PARALLELISM')}
print(f'JOB {job.id} {mode} {flavor} timeout {timeout} env {shown}', flush=True)
