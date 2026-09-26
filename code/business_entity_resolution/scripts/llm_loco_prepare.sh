#!/bin/bash
# exp26/llm_ce (box): fetch the LOCO LLM-CE scores of the SOURCE-country model, keep the direction's filter rows
# (llm_loco_merge.py) and upload them to the private IO repo; the HF lane merges them into the stock candidates.
# Token (account Arushhh) on STDIN only.   usage: llm_loco_prepare.sh SRC(US|India) HOLDOUT(India|US)
set -euo pipefail
read -r TOKEN
SRC=$1; HO=$2; case $SRC in US) tag=us;; India) tag=in;; esac
O=/data/amlc/exp26/llm_ce; PY=/data/venv/bin/python
export POLARS_MAX_THREADS=2 OMP_NUM_THREADS=2
printf '%s\n' "$TOKEN" | nice -n 10 $PY $O/code/hub_get.py $O "scores/loco_${tag}/loco_score/*"
ls $O/scores/loco_${tag}/loco_score/
nice -n 10 $PY $O/code/llm_loco_merge.py $HO $O/scores/loco_${tag}/loco_score $O/cands_llm_${SRC}2${HO}_scores.parquet
printf '%s\n' "$TOKEN" | nice -n 10 $PY $O/code/lab_put.py --repo Arushhh/xw-q4d --root /data/amlc exp26/llm_ce/cands_llm_${SRC}2${HO}_scores.parquet 2>&1 | grep -v '%|'
echo PREPARE_DONE $SRC $HO
