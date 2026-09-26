"""Fetch a lab run's outputs (Arushhh/xw-lab runs/<RUN_ID>/) onto the box. The token (account Arushhh) is read
from STDIN only and never printed.

    printf '%s\n' "$HF_TOKEN" | python scripts/lab_fetch.py RUN_ID [--dest DIR] [--only out/matching_results.tsv,...]

Default DIR = /data/amlc/exp26/lane/runs/<RUN_ID>. Files keep their layout below runs/<RUN_ID>/ unless --flat, which
drops the leading 'out/' so e.g. out/matching_results.tsv lands at DIR/matching_results.tsv. Existing files in DIR are
never overwritten (the run is skipped with a message) unless --overwrite. Prints status.json (rc, elapsed, nproc).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

from huggingface_hub import HfApi, hf_hub_download


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--dest", default=None)
    ap.add_argument("--repo", default="Arushhh/xw-lab")
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--only", default="", help="comma list of paths relative to runs/<RUN_ID>/")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    token = sys.stdin.readline().strip()
    if not token:
        print("no token on stdin", file=sys.stderr)
        return 2
    dest = a.dest or f"/data/amlc/exp26/lane/runs/{a.run_id}"
    os.makedirs(dest, exist_ok=True)
    api = HfApi(token=token)
    pre = f"runs/{a.run_id}/"
    files = [f for f in api.list_repo_files(a.repo, repo_type="dataset") if f.startswith(pre)]
    if a.only:
        want = {pre + p.strip() for p in a.only.split(",") if p.strip()}
        files = [f for f in files if f in want]
    if not files:
        print(f"no files under {pre} in {a.repo}", file=sys.stderr)
        return 1
    tmp = os.path.join(dest, ".lab_dl")
    t, nb = time.time(), 0
    for f in sorted(files):
        rel = f[len(pre):]
        if a.flat and rel.startswith("out/"):
            rel = rel[4:]
        target = os.path.join(dest, rel)
        if os.path.exists(target) and not a.overwrite:
            print(f"exists, kept: {target}", flush=True)
            continue
        p = hf_hub_download(a.repo, f, repo_type="dataset", local_dir=tmp, token=token)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.move(p, target)
        nb += os.path.getsize(target)
        print(f"fetched {target} ({os.path.getsize(target) / 1e6:.1f} MB)", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"LAB_FETCH_DONE {len(files)} files, {nb / 1e9:.3f} GB in {time.time() - t:.0f}s -> {dest}", flush=True)
    st = os.path.join(dest, "status.json")
    if os.path.exists(st):
        with open(st) as fh:
            print("status:", json.dumps(json.load(fh)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
