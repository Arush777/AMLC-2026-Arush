"""exp26/f2 hub helper for the private dataset repo Arushhh/xw-f2. The token is read from STDIN (never argv / env / disk).
  f2_hub.py put LOCAL=REMOTE [LOCAL=REMOTE ...] < token      (one commit per file)
  f2_hub.py get LOCAL_DIR PATTERN [PATTERN ...] < token
  f2_hub.py ls [PREFIX] < token"""
import sys, time
from huggingface_hub import HfApi, snapshot_download
REPO = 'Arushhh/xw-f2'
tok = sys.stdin.readline().strip(); api = HfApi(token=tok); cmd = sys.argv[1]
if cmd == 'put':
    api.create_repo(REPO, repo_type='dataset', private=True, exist_ok=True)
    for kv in sys.argv[2:]:
        loc, rem = kv.split('=', 1); t = time.time()
        for attempt in range(4):
            try:
                api.upload_file(path_or_fileobj=loc, path_in_repo=rem, repo_id=REPO, repo_type='dataset'); break
            except Exception as e:
                print('retry', attempt, type(e).__name__, str(e)[:200], flush=True); time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit(f'upload failed: {loc}')
        print(f'uploaded {loc} -> {rem} ({time.time() - t:.0f}s)', flush=True)
elif cmd == 'get':
    p = snapshot_download(REPO, repo_type='dataset', local_dir=sys.argv[2], allow_patterns=sys.argv[3:], token=tok, max_workers=8)
    print('downloaded to', p, flush=True)
elif cmd == 'ls':
    pre = sys.argv[2] if len(sys.argv) > 2 else ''
    for f in sorted(api.list_repo_files(REPO, repo_type='dataset')):
        if f.startswith(pre): print(f)
