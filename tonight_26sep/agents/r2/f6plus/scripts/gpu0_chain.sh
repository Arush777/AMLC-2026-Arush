#!/usr/bin/env bash
# Wait for GPU0 to be free per ~/amlc_ws/gpu_locks/README.md, take the lock, run HOLD core-zone Qwen scoring, then (if present) France zone Qwen scoring part B.
L=~/amlc_ws/gpu_locks/gpu0.lock
cd /home/arush/amlc_ws/agents/r2/f6plus
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ')
  if [ ! -e "$L" ] && [ "$used" -lt 10000 ]; then break; fi
  sleep 15
done
echo "f6plus: Qwen3.5 scoring (HOLD core zone, then France zone B), tmux f6_gpu0, ETA ~20:15 IST" > "$L"
echo "GPU0_TAKEN $(date)"
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/home/arush/amlc_ws/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
~/amlc_venv/bin/python scripts/q35_score_local.py work/hold_core_llm_in.parquet work/hold_core_llm_pr pr > logs/hold_core_llm_pr.log 2>&1; echo "EXIT $?" >> logs/hold_core_llm_pr.log
# France zone part B (written later by the France step) -- wait up to 60 min for it
for i in $(seq 1 240); do [ -e work/fr_llm_in_B.parquet ] && break; sleep 15; done
if [ -e work/fr_llm_in_B.parquet ]; then
  ~/amlc_venv/bin/python scripts/q35_score_local.py work/fr_llm_in_B.parquet work/fr_llm_pr_B pr > logs/fr_llm_pr_B.log 2>&1; echo "EXIT $?" >> logs/fr_llm_pr_B.log
fi
rm -f "$L"; echo "GPU0_RELEASED $(date)"
