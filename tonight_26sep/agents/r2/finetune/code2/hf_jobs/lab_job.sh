#!/usr/bin/env bash
# lab_job.sh - generic HF Jobs CPU lane for fusion (LightGBM) runs: train_matcher / predict / self_train / scripts.
# Launched by hf_jobs/launch_lab.py (bootstrap: pip install huggingface_hub, download this file from the lab repo).
#
# Env (set by the launcher):
#   RUN_ID         required; outputs go to <LAB_REPO>/runs/<RUN_ID>/
#   CMD            required; shell command, run with bash in $R/code, with R=/workspace/amlc exported
#   DATA_PATTERNS  comma list of allow_patterns downloaded from the lab repo into $R (mirrors box /data/amlc)
#                  ('code/**' is always added)
#   OUT            dir to upload after CMD (absolute, '$R/...', or relative to $R); optional
#   CMD_TIMEOUT    optional 'timeout' duration for CMD (e.g. 100m) so outputs still upload before the job timeout
#   EXTRA_PIP      optional extra pip requirements (space separated), e.g. "xgboost==3.4.1"
#   LAB_REPO       default Arushhh/xw-lab (dataset); secret HF_TOKEN = token of the repo owner (never printed)
# Always uploads OUT + the log + status.json to runs/<RUN_ID>/ (also when CMD fails) and prints LAB_JOB_DONE rc=<rc>.
set -uo pipefail
set +x
: "${RUN_ID:?RUN_ID required}" "${CMD:?CMD required}"
export R=/workspace/amlc
LAB_REPO=${LAB_REPO:-Arushhh/xw-lab}
RUN_DIR=/workspace/run
LOG=$RUN_DIR/lab_${RUN_ID}.log
mkdir -p "$R" "$RUN_DIR"
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0
T0=$(date +%s)
stamp() { echo "[lab $(date -u +%H:%M:%S)Z +$(( $(date +%s) - T0 ))s] $*"; }

{
stamp "RUN_ID=$RUN_ID repo=$LAB_REPO host=$(hostname)"
stamp "nproc=$(nproc) mem_total=$(awk '/MemTotal/{printf "%.1f GB", $2/1048576}' /proc/meminfo) disk_free=$(df -h /workspace | awk 'NR==2{print $4}')"
stamp "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//') ; threads_per_core=$(lscpu 2>/dev/null | awk -F: '/Thread\(s\) per core/{gsub(/ /,"",$2);print $2}')"
stamp "python: $(python --version 2>&1)"
} 2>&1 | tee -a "$LOG"

# 1. pinned environment (versions of the AWS box venv /data/venv)
stamp "pip install" | tee -a "$LOG"
pip install -q --no-cache-dir --root-user-action=ignore \
  numpy==2.5.3 pandas==3.0.6 polars==1.44.2 pyarrow==25.0.1 duckdb==1.5.5 scikit-learn==1.9.1 scipy==1.18.1 \
  rapidfuzz==3.14.6 lightgbm==4.7.0 huggingface_hub==2.0.0 hf-xet==1.6.0 psutil==7.2.2 joblib==1.6.0 \
  threadpoolctl==3.7.0 tqdm ${EXTRA_PIP:-} 2>&1 | tail -3 | tee -a "$LOG"
python - <<'EOF' 2>&1 | tee -a "$LOG"
import numpy, pandas, polars, pyarrow, sklearn, lightgbm, rapidfuzz, huggingface_hub
print("versions:", {m.__name__: m.__version__ for m in (numpy, pandas, polars, pyarrow, sklearn, lightgbm, rapidfuzz, huggingface_hub)})
EOF

# 2. data + code from the lab repo, into $R mirroring /data/amlc
stamp "download: code/** ${DATA_PATTERNS:-}" | tee -a "$LOG"
python - <<'EOF' 2>&1 | tee -a "$LOG"
import os, time
from huggingface_hub import snapshot_download
pats = ["code/**"] + [p.strip() for p in os.environ.get("DATA_PATTERNS", "").split(",") if p.strip()]
t = time.time()
snapshot_download(os.environ.get("LAB_REPO", "Arushhh/xw-lab"), repo_type="dataset", local_dir=os.environ["R"],
                  allow_patterns=pats, token=os.environ["HF_TOKEN"], max_workers=16)
tot = n = 0
for dp, dns, fns in os.walk(os.environ["R"]):
    if "/.cache" in dp:
        continue
    for f in fns:
        n += 1; tot += os.path.getsize(os.path.join(dp, f))
print(f"downloaded {n} files, {tot / 1e9:.2f} GB in {time.time() - t:.0f}s", flush=True)
EOF
DL_RC=${PIPESTATUS[0]}

# 3. the command
RC=97
if [ "$DL_RC" -ne 0 ]; then
  stamp "download failed rc=$DL_RC; CMD not run" | tee -a "$LOG"
else
  stamp "CMD: $CMD" | tee -a "$LOG"
  cd "$R/code"
  if [ -n "${CMD_TIMEOUT:-}" ]; then
    timeout --signal=TERM --kill-after=60 "$CMD_TIMEOUT" bash -c "$CMD" 2>&1 | tee -a "$LOG"
  else
    bash -c "$CMD" 2>&1 | tee -a "$LOG"
  fi
  RC=${PIPESTATUS[0]}
  stamp "CMD exit code $RC" | tee -a "$LOG"
fi
T_END=$(( $(date +%s) - T0 ))

# 4. upload OUT + log + status (always)
if [ -n "${OUT:-}" ]; then
  OUT=${OUT//\$\{R\}/$R}; OUT=${OUT//\$R/$R}
  case "$OUT" in /*) ;; *) OUT="$R/$OUT" ;; esac
fi
export OUT RC DL_RC T_END LOG
python - <<'EOF' 2>&1 | tee -a "$LOG.upload"
import json, os, time, platform
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo, rid = os.environ.get("LAB_REPO", "Arushhh/xw-lab"), os.environ["RUN_ID"]
out = os.environ.get("OUT", "")
t = time.time()
if out and os.path.isdir(out):
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(out) for f in fs]
    nb = sum(os.path.getsize(f) for f in files)
    api.upload_folder(folder_path=out, path_in_repo=f"runs/{rid}/out", repo_id=repo, repo_type="dataset",
                      commit_message=f"lab run {rid}: out", ignore_patterns=["**/__pycache__/**", "**/.cache/**"])
    print(f"uploaded OUT {out}: {len(files)} files, {nb / 1e9:.3f} GB in {time.time() - t:.0f}s", flush=True)
elif out:
    print(f"OUT {out} does not exist; nothing to upload", flush=True)
st = {"run_id": rid, "rc": int(os.environ["RC"]), "download_rc": int(os.environ["DL_RC"]), "elapsed_s": int(os.environ["T_END"]),
      "nproc": os.cpu_count(), "mem_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
      "cmd": os.environ["CMD"], "out": out, "data_patterns": os.environ.get("DATA_PATTERNS", ""),
      "job_id": os.environ.get("JOB_ID", ""), "flavor": os.environ.get("LAB_FLAVOR", ""), "python": platform.python_version()}
with open("/workspace/run/status.json", "w") as fh:
    json.dump(st, fh, indent=1)
api.upload_file(path_or_fileobj=os.environ["LOG"], path_in_repo=f"runs/{rid}/lab_{rid}.log", repo_id=repo, repo_type="dataset",
                commit_message=f"lab run {rid}: log")
api.upload_file(path_or_fileobj="/workspace/run/status.json", path_in_repo=f"runs/{rid}/status.json", repo_id=repo,
                repo_type="dataset", commit_message=f"lab run {rid}: status rc={st['rc']}")
print("uploaded log + status.json", flush=True)
EOF
UP_RC=${PIPESTATUS[0]}
cat "$LOG.upload"
stamp "upload rc=$UP_RC"
echo "LAB_JOB_DONE rc=$RC"
exit "$RC"
