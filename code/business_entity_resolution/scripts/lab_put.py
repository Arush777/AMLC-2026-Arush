"""Upload files/dirs to the PRIVATE lab repo (dataset Arushhh/xw-lab) that feeds the HF Jobs CPU lane.
The token (account Arushhh) is read from STDIN only; it is never taken from argv/disk and never printed.

    printf '%s\n' "$HF_TOKEN" | python scripts/lab_put.py [--root /data/amlc] [--prefix P] ITEM [ITEM ...]

ITEM is either REL (a file or directory relative to --root, uploaded to <prefix>/REL, i.e. the repo mirrors the
box layout /data/amlc) or SRC::DEST (SRC absolute or relative to --root, uploaded to repo path DEST).
Directories are uploaded recursively, skipping __pycache__, *.pyc, .git, .pytest_cache, .cache, .ipynb_checkpoints.
Each ITEM is one commit (progress survives a failure; re-running re-uploads only what changed, Xet dedups chunks).
The repo is created private if it does not exist; an existing repo is never made public.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from huggingface_hub import CommitOperationAdd, HfApi

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".cache", ".ipynb_checkpoints", ".lab_dl"}


def walk(src: str):
    if os.path.isfile(src):
        yield src, ""
        return
    for dp, dns, fns in os.walk(src, followlinks=True):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
        for fn in sorted(fns):
            if fn.endswith(".pyc"):
                continue
            full = os.path.join(dp, fn)
            yield full, os.path.relpath(full, src)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+")
    ap.add_argument("--root", default="/data/amlc")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--repo", default="Arushhh/xw-lab")
    ap.add_argument("--message", default=None)
    a = ap.parse_args()
    token = sys.stdin.readline().strip()
    if not token:
        print("no token on stdin", file=sys.stderr)
        return 2
    api = HfApi(token=token)
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(a.repo, repo_type="dataset").private:
        print(f"REFUSING: {a.repo} is not private", file=sys.stderr)
        return 3
    total_b = 0
    for item in a.items:
        if "::" in item:
            src, dest = item.split("::", 1)
        else:
            src, dest = item, item
        src_abs = src if os.path.isabs(src) else os.path.join(a.root, src)
        dest = "/".join(p for p in (a.prefix.strip("/"), dest.strip("/")) if p)
        ops, nb = [], 0
        for full, rel in walk(src_abs):
            pin = dest if rel == "" else f"{dest}/{rel.replace(os.sep, '/')}"
            ops.append(CommitOperationAdd(path_in_repo=pin, path_or_fileobj=full))
            nb += os.path.getsize(full)
        if not ops:
            print(f"skip {item}: no files", flush=True)
            continue
        t = time.time()
        api.create_commit(a.repo, operations=ops, repo_type="dataset",
                          commit_message=a.message or f"lab_put {dest} ({len(ops)} files)")
        total_b += nb
        print(f"uploaded {src_abs} -> {a.repo}/{dest}: {len(ops)} files, {nb / 1e9:.3f} GB in {time.time() - t:.0f}s",
              flush=True)
    print(f"LAB_PUT_DONE total {total_b / 1e9:.3f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
