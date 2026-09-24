"""Upload a local folder to the private HF work repo. Token is read from STDIN (never from disk or argv).
Usage:  echo "$HF_TOKEN" | python scripts/hub_upload.py /data/amlc/norm norm
"""
import sys, os, time
from huggingface_hub import HfApi
local, dest = sys.argv[1], sys.argv[2]
token = sys.stdin.readline().strip()
api = HfApi(token=token); t = time.time()
api.upload_folder(folder_path=local, path_in_repo=dest, repo_id='Arushhh/amlc-work', repo_type='dataset',
                  commit_message=f'upload {dest}', allow_patterns=['*.parquet', '*.json', '*.log', '*.txt'])
print(f"uploaded {local} -> Arushhh/amlc-work/{dest} in {time.time()-t:.0f}s", flush=True)
