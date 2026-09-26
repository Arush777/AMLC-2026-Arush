"""Launch an exp26/llm_ce job (hf_jobs/llm_ce_job.py, Qwen3-4B + LoRA cross-encoder), billed to the account of
HF_TOKEN_2 (namespace anupamrawatIITB); the job gets HF_TOKEN (account Arushhh) as its secret for the private repos.
The job script is bootstrapped from the private IO repo (Arushhh/xw-q4d, code/llm_ce_job.py). Tokens are read from the
environment and never printed.
Usage: python launch_llm_ce.py FLAVOR TIMEOUT KEY=VAL [KEY=VAL ...]   (job env, e.g. TRAIN=..., OUT_REPO=..., INPUTS=...)"""
import os, sys
from huggingface_hub import HfApi
flavor, timeout = sys.argv[1], sys.argv[2]
env = {'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'true', 'HF_HUB_ENABLE_HF_TRANSFER': '0'}
env.update(dict(kv.split('=', 1) for kv in sys.argv[3:]))
io = env.get('IO_REPO', 'Arushhh/xw-q4d')
cmd = ('set -euo pipefail; export PATH=/opt/conda/bin:$PATH; pip install -q --no-cache-dir "transformers==4.51.3" "peft==0.15.2" '
       '"huggingface_hub==0.36.1" polars pyarrow scikit-learn 2>&1 | tail -2; python -c "import os; from huggingface_hub import hf_hub_download; '
       f'hf_hub_download(\'{io}\', \'code/llm_ce_job.py\', repo_type=\'dataset\', local_dir=\'/workspace/boot\', token=os.environ[\'HF_TOKEN\'])"; '
       'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python -u /workspace/boot/code/llm_ce_job.py')
api = HfApi(token=os.environ['HF_TOKEN_2'])
job = api.run_job(image='pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime', command=['bash', '-lc', cmd], env=env,
                  secrets={'HF_TOKEN': os.environ['HF_TOKEN']}, flavor=flavor, timeout=timeout, namespace='anupamrawatIITB')
shown = {k: v for k, v in env.items() if k not in ('HF_HUB_DISABLE_PROGRESS_BARS', 'PYTHONUNBUFFERED', 'TOKENIZERS_PARALLELISM', 'HF_HUB_ENABLE_HF_TRANSFER')}
print(f'JOB {job.id} {flavor} timeout {timeout} env {shown}', flush=True)
