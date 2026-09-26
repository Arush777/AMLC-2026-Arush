"""Download files of the private IO repo (dataset Arushhh/xw-q4d) into a local dir, keeping repo paths.
Token (account Arushhh) read from STDIN only, never printed.   printf '%s\n' "$HF_TOKEN" | python hub_get.py DEST PATTERN [PATTERN ...]"""
import sys, time
from huggingface_hub import snapshot_download
dest, pats = sys.argv[1], sys.argv[2:]; tok = sys.stdin.readline().strip(); t = time.time()
p = snapshot_download('Arushhh/xw-q4d', repo_type='dataset', allow_patterns=pats, local_dir=dest, token=tok, max_workers=8)
print(f'downloaded {pats} -> {dest} in {time.time() - t:.0f}s', flush=True)
