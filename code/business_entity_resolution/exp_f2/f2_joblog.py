"""Print filtered log lines + status of HF jobs in namespace anupamrawatIITB (token HF_TOKEN_2 from env; never printed).
Usage: python f2_joblog.py JOB_ID [JOB_ID ...] [--all] [--tail N]"""
import os, sys, threading
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN_2']); ids = [x for i, x in enumerate(sys.argv[1:], 1) if not x.startswith('--') and sys.argv[i - 1] != '--tail']
full = '--all' in sys.argv; tail = int(sys.argv[sys.argv.index('--tail') + 1]) if '--tail' in sys.argv else 12
KEYS = ('config', 'train pairs', 'val', 'PUSHED', 'SCORED', 'DONE', 'Error', 'error', 'Traceback', 'HEADLINE', 'progress', 'download', 'start', 'rc=')
for j in ids:
    info = api.inspect_job(job_id=j, namespace='anupamrawatIITB')
    print(f'== {j} {info.flavor} {info.status.stage} created {info.created_at}', flush=True)
    lines = []
    def pull():
        try:
            for l in api.fetch_job_logs(job_id=j, namespace='anupamrawatIITB'): lines.append(l)
        except Exception as e:
            lines.append(f'logs unavailable {type(e).__name__}')
    th = threading.Thread(target=pull, daemon=True); th.start(); th.join(timeout=float(os.environ.get('LOG_WAIT', 20)))
    sel = lines if full else [l for l in lines if any(k in l for k in KEYS)]
    for l in sel[-tail:]: print('  ', l.rstrip()[:400])
