"""Launch an exp26/f2 HF job, billed to the account of HF_TOKEN_2 (namespace anupamrawatIITB); the job receives HF_TOKEN
(account Arushhh) as its secret and bootstraps its script from the private dataset Arushhh/xw-f2 code/<script>.
Tokens are read from the environment and never printed.
Usage: python f2_launch.py train|score|lgb TIMEOUT KEY=VAL [KEY=VAL ...]
  train: code/tp_ce_job.py (exp26/transplant cross-encoder fine-tune, unchanged copy) on a100-large
  score: code/f2_score_job.py on a100-large
  lgb:   code/f2_lgb_job.sh on cpu-performance (32 vCPU / 256 GB, python:3.12)"""
import os, sys
from huggingface_hub import HfApi
mode, timeout = sys.argv[1], sys.argv[2]
script = {'train': 'tp_ce_job.py', 'score': 'f2_score_job.py', 'lgb': 'f2_lgb_job.sh', 'lgb3': 'f3_lgb_job.sh'}[mode]
env = {'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'true'}
env.update(dict(kv.split('=', 1) for kv in sys.argv[3:]))
flavor = env.pop('FLAVOR', 'cpu-performance' if mode in ('lgb', 'lgb3') else 'a100-large')
boot = (f'python -c "import os; from huggingface_hub import hf_hub_download; hf_hub_download(\'Arushhh/xw-f2\', \'code/{script}\', '
        f'repo_type=\'dataset\', local_dir=\'/workspace/boot\', token=os.environ[\'HF_TOKEN\'])"')
if mode in ('lgb', 'lgb3'):
    image = 'python:3.12'
    cmd = f'set -euo pipefail; pip install -q --no-cache-dir "huggingface_hub==0.36.1" 2>&1 | tail -1; {boot}; bash /workspace/boot/code/{script}'
else:
    image = 'pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime'
    cmd = ('set -euo pipefail; export PATH=/opt/conda/bin:$PATH; pip install -q --no-cache-dir "transformers==4.51.3" "huggingface_hub==0.36.1" '
           f'polars pyarrow scikit-learn 2>&1 | tail -2; {boot}; python -u /workspace/boot/code/{script}')
api = HfApi(token=os.environ['HF_TOKEN_2'])
job = api.run_job(image=image, command=['bash', '-lc', cmd], env=env, secrets={'HF_TOKEN': os.environ['HF_TOKEN']},
                  flavor=flavor, timeout=timeout, namespace='anupamrawatIITB')
shown = {k: v for k, v in env.items() if k not in ('HF_HUB_DISABLE_PROGRESS_BARS', 'PYTHONUNBUFFERED', 'TOKENIZERS_PARALLELISM')}
print(f'JOB {job.id} {mode} {flavor} timeout {timeout} env {shown}', flush=True)
