"""Upload a local folder (any file type) to Arushhh/amlc-work. Token read from STDIN, never argv/disk.
Usage: echo "$HF_TOKEN" | python hub_put.py <local_dir> <dest_in_repo> [glob ...]"""
import sys, time
from huggingface_hub import HfApi
local, dest = sys.argv[1], sys.argv[2]; pats = sys.argv[3:] or None
api = HfApi(token=sys.stdin.readline().strip()); t = time.time()
api.upload_folder(folder_path=local, path_in_repo=dest, repo_id='Arushhh/amlc-work', repo_type='dataset',
                  commit_message=f'upload {dest}', allow_patterns=pats)
print(f"uploaded {local} -> Arushhh/amlc-work/{dest} in {time.time() - t:.0f}s", flush=True)
