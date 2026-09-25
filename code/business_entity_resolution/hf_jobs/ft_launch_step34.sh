#!/bin/bash
# usage: launch_step34.sh <model_revision_sha>   -> launches eval (l4x1) + encode A (s1,s2,s3) + encode B (t1,t2,t3)
set -a && . /Users/ashoksharma/AMLC_2026/.env && set +a
REV=$1; [ -n "$REV" ] || { echo "need revision"; exit 1; }
IMG=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
hf jobs run --flavor l4x1 --timeout 90m --secrets HF_TOKEN -e PYTHONUNBUFFERED=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e TOKENIZERS_PARALLELISM=false -e FT_MODEL=Arushhh/amlc-e5-ft -e RESULTS_DIR=${RESULTS_DIR:-eval/results_ft} -d $IMG bash -lc 'set -euo pipefail; export PATH=/opt/conda/bin:$PATH; pip install -q huggingface_hub 2>&1 | tail -1; mkdir -p /workspace/job; hf download Arushhh/amlc-work code/hf_jobs/eval_ft_job.sh --repo-type dataset --local-dir /workspace/job; bash /workspace/job/code/hf_jobs/eval_ft_job.sh' 2>&1 | grep -i "job started\|error"
for spec in "A s1,s2,s3" "B t1,t2,t3"; do set -- $spec
hf jobs run --flavor a100-large --timeout 240m --secrets HF_TOKEN -e PYTHONUNBUFFERED=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e TOKENIZERS_PARALLELISM=true -e SKIP_EXISTING=1 -e JOB_TAG=$1 -e TABLES=$2 -e MODEL=Arushhh/amlc-e5-ft -e MODEL_REVISION=$REV -e EMB_DIR=emb_ft -d $IMG bash -lc 'set -euo pipefail; export PATH=/opt/conda/bin:$PATH; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true; pip install -q --no-cache-dir "sentence-transformers==4.1.0" "transformers==4.51.3" "huggingface_hub==0.36.1" pyarrow 2>&1 | tail -3; pip list 2>/dev/null | grep -iE "^(torch|transformers|sentence-transformers|huggingface-hub|huggingface_hub|hf-xet|tokenizers|numpy|pyarrow) " || true; mkdir -p /workspace/job; hf download Arushhh/amlc-work code/hf_jobs/encode_e5_ft.py --repo-type dataset --local-dir /workspace/job; python -u /workspace/job/code/hf_jobs/encode_e5_ft.py' 2>&1 | grep -i "job started\|error"
done
TZ=Asia/Kolkata date +"launched at %H:%M:%S IST"
