"""Upload local files to the private dataset Arushhh/xw-tp. The token is read from STDIN (never argv / env / disk).
Usage: python tp_hub_put.py LOCAL=REMOTE [LOCAL=REMOTE ...] < token"""
import sys
from huggingface_hub import HfApi
tok = sys.stdin.readline().strip()
api = HfApi(token=tok)
api.create_repo('Arushhh/xw-tp', repo_type='dataset', private=True, exist_ok=True)
for kv in sys.argv[1:]:
    loc, rem = kv.split('=', 1)
    api.upload_file(path_or_fileobj=loc, path_in_repo=rem, repo_id='Arushhh/xw-tp', repo_type='dataset')
    print('uploaded', loc, '->', rem, flush=True)
