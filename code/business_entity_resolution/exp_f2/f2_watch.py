"""exp26/f2 (laptop): emit one line whenever an f2 HF job (namespace anupamrawatIITB, bootstrapped from Arushhh/xw-f2)
changes stage; exits when none is running for 3 polls in a row after at least one was seen. Tokens from env, never printed."""
import os, sys, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN_2']); seen = {}; idle = 0
while True:
    try:
        jobs = [j for j in api.list_jobs(namespace='anupamrawatIITB') if 'xw-f2' in ' '.join(j.command or [])]
        running = 0
        for j in jobs:
            st = j.status.stage; env = getattr(j, 'environment', None) or {}
            if st in ('RUNNING', 'PENDING', 'SCHEDULING'): running += 1
            if seen.get(j.id) != st:
                seen[j.id] = st
                print(time.strftime('%H:%M:%S'), j.id, j.flavor, st, (j.status.message or '')[:120], flush=True)
        idle = idle + 1 if running == 0 else 0
        if idle >= 3 and seen: print('no f2 job running', flush=True); break
    except Exception as e:
        print('poll error', type(e).__name__, flush=True)
    time.sleep(60)
