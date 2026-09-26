"""Download files of the private dataset Arushhh/xw-tp to the box. Token read from STDIN (never argv / env / disk).
Usage: python tp_hub_get.py LOCAL_DIR PATTERN [PATTERN ...] < token"""
import sys
from huggingface_hub import snapshot_download
tok = sys.stdin.readline().strip()
p = snapshot_download('Arushhh/xw-tp', repo_type='dataset', local_dir=sys.argv[1], allow_patterns=sys.argv[2:], token=tok)
print('downloaded to', p, flush=True)
