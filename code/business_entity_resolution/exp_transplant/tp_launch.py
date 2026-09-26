"""Launch an exp26/transplant cross-encoder job (hf tp_ce_job.py) on a100-large, billed to the account of HF_TOKEN_2;
the job receives HF_TOKEN (account Arushhh) as its secret and bootstraps its script from Arushhh/xw-tp code/tp_ce_job.py.
Tokens are read from the environment and never printed. Usage: python tp_launch.py TIMEOUT KEY=VAL [KEY=VAL ...]"""
import os, sys
from huggingface_hub import HfApi
timeout = sys.argv[1]
env = {'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'true'}
env.update(dict(kv.split('=', 1) for kv in sys.argv[2:]))
api = HfApi(token=os.environ['HF_TOKEN_2'])
cmd = ('set -euo pipefail; export PATH=/opt/conda/bin:$PATH; pip install -q --no-cache-dir "transformers==4.51.3" "huggingface_hub==0.36.1" '
       'polars pyarrow scikit-learn 2>&1 | tail -2; python -c "import os; from huggingface_hub import hf_hub_download; '
       'hf_hub_download(\'Arushhh/xw-tp\', \'code/tp_ce_job.py\', repo_type=\'dataset\', local_dir=\'/workspace/boot\', '
       'token=os.environ[\'HF_TOKEN\'])"; python -u /workspace/boot/code/tp_ce_job.py')
job = api.run_job(image='pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime', command=['bash', '-lc', cmd], env=env,
                  secrets={'HF_TOKEN': os.environ['HF_TOKEN']}, flavor='a100-large', timeout=timeout, namespace='anupamrawatIITB')
shown = {k: v for k, v in env.items() if k not in ('HF_HUB_DISABLE_PROGRESS_BARS', 'PYTHONUNBUFFERED', 'TOKENIZERS_PARALLELISM')}
print(f'JOB {job.id} a100-large timeout {timeout} env {shown}', flush=True)
