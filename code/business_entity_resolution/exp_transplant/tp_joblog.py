"""Print status + last N log lines of HF jobs (namespace of HF_TOKEN_2) without blocking on running jobs.
Usage: python tp_joblog.py N JOB_ID [JOB_ID ...]"""
import os, sys, threading, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN_2']); n = int(sys.argv[1])
for j in sys.argv[2:]:
    info = api.inspect_job(job_id=j, namespace='anupamrawatIITB')
    lines = []
    def rd():
        try:
            for l in api.fetch_job_logs(job_id=j, namespace='anupamrawatIITB'):
                lines.append(l)
        except Exception as e:
            lines.append(f'log error {e}')
    t = threading.Thread(target=rd, daemon=True); t.start(); t.join(12)
    print(f'== {j} {info.status.stage} created {info.created_at}')
    print('\n'.join(x.rstrip() for x in lines[-n:]), flush=True)
os._exit(0)
