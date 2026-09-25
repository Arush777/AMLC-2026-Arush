"""Launch dense_ft_retrieval.sh for one split as an HF Job billed to the account of HF_TOKEN_2 (LAUNCH_TOKEN_VAR),
while the job itself receives HF_TOKEN (account Arushhh) as its secret, so it can read/write Arushhh/amlc-work.
Tokens are read from the environment and never printed. Usage: python launch_retrieval.py train|test [timeout]
"""
import os, sys
from huggingface_hub import HfApi
split = sys.argv[1]; assert split in ('train', 'test')
timeout = sys.argv[2] if len(sys.argv) > 2 else '90m'
launch_tok = os.environ[os.environ.get('LAUNCH_TOKEN_VAR', 'HF_TOKEN_2')]
api = HfApi(token=launch_tok)
ns = api.whoami()['name']
cmd = ('pip install -q huggingface_hub 2>&1|tail -1; python -c "import os; from huggingface_hub import snapshot_download; '
       'snapshot_download(\'Arushhh/amlc-work\', repo_type=\'dataset\', local_dir=\'/workspace/boot\', '
       'allow_patterns=[\'code/hf_jobs/dense_ft_retrieval.sh\'], token=os.environ[\'HF_TOKEN\'])"; '
       'bash /workspace/boot/code/hf_jobs/dense_ft_retrieval.sh')
job = api.run_job(image='pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime', command=['bash', '-lc', cmd],
                  env={'SPLITS': split, 'PYTHONUNBUFFERED': '1', 'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'EMB_DIR': os.environ.get('EMB_DIR', 'emb_ft'), 'OUT_PREFIX': os.environ.get('OUT_PREFIX', 'dense_ft')},
                  secrets={'HF_TOKEN': os.environ['HF_TOKEN']}, flavor='a100-large', timeout=timeout, namespace=ns)
print(f'launched {split} retrieval job {job.id} in namespace {ns} (timeout {timeout}) url {job.url}', flush=True)
