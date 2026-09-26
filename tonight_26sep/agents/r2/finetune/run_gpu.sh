#!/usr/bin/env bash
# usage (inside a tmux session ft_*): run_gpu.sh <name> KEY=VAL ...  -> q35_job_ft.py on GPU0 only; log <name>.log here.
# Offline: base model / tokenizer from the local HF cache (HF_HUB_OFFLINE=1); no token is loaded, nothing is uploaded.
name=$1; shift
G=$HOME/amlc_ws/agents/r2/finetune; cd "$G" || exit 1
. "$HOME/amlc_venv/bin/activate"
export HF_HOME="$HOME/amlc_ws/hf" HF_HUB_OFFLINE=1 HF_TOKEN=offline-no-token CUDA_VISIBLE_DEVICES=0 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 RAYON_NUM_THREADS=8 POLARS_MAX_THREADS=8 TOKENIZERS_PARALLELISM=true RUN="$name" WORK="$G/work_$name"
env "$@" python q35_job_ft.py > "$G/$name.log" 2>&1
echo "JOB_EXIT $? at $(TZ=Asia/Kolkata date '+%d %b %H:%M:%S IST')" >> "$G/$name.log"
