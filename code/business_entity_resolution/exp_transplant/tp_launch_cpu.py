"""Launch tp_loco_lgb_job.sh on HF cpu-performance (python:3.12), billed to HF_TOKEN_2's account; the job gets HF_TOKEN
as its secret. Tokens are read from the environment and never printed. Usage: python tp_launch_cpu.py TIMEOUT KEY=VAL ..."""
import os, sys
from huggingface_hub import HfApi
env = {'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'PYTHONUNBUFFERED': '1'}; env.update(dict(kv.split('=', 1) for kv in sys.argv[2:]))
api = HfApi(token=os.environ['HF_TOKEN_2'])
cmd = ('set -euo pipefail; pip install -q --no-cache-dir "huggingface_hub==0.36.1" 2>&1 | tail -1; python -c "import os; '
       'from huggingface_hub import hf_hub_download; hf_hub_download(\'Arushhh/xw-tp\', \'code/tp_loco_lgb_job.sh\', repo_type=\'dataset\', '
       'local_dir=\'/workspace/boot\', token=os.environ[\'HF_TOKEN\'])"; bash /workspace/boot/code/tp_loco_lgb_job.sh')
job = api.run_job(image='python:3.12', command=['bash', '-lc', cmd], env=env, secrets={'HF_TOKEN': os.environ['HF_TOKEN']},
                  flavor='cpu-performance', timeout=sys.argv[1], namespace='anupamrawatIITB')
print(f'JOB {job.id} cpu-performance timeout {sys.argv[1]} env {env}', flush=True)
