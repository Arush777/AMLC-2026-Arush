#!/usr/bin/env bash
# Local India rehearsal (Q_India recipe, --workers 6 like gates/noise run_loco.sh; comparable to its local base 0.96769).
# Usage: run_in_local.sh NAME FREQ_RATE SIDE(0/1) [DROP]
set -uo pipefail
NAME=$1; FR=$2; USE_SIDE=$3; DROP=${4:-}
H=$HOME/amlc_ws/agents/r2/fr_features; R=$HOME/amlc_ws/gates/noise/R
. $HOME/amlc_cpu/bin/activate
export PYTHONUNBUFFERED=1 AMLC_FREQ_RATE=$FR POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6
O=$H/runs/$NAME; mkdir -p $O; cd $H/code/repo
SIDE=""; [ "$USE_SIDE" = "1" ] && SIDE=$H/work/side_qindia.parquet
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S)] start $NAME freq_rate=$FR side=$USE_SIDE drop=$DROP"
FRF_SIDE=$SIDE FRF_SIDE_BY_ROW=1 python scripts/mech_run.py train --cands $R/exp26/noise/cands_base.parquet --norm-dir $R/norm --pairs $R/parquet/pairs.parquet \
  --gt $R/parquet/gt.parquet --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --workers 6 \
  --holdout-country India --drop-features "$DROP" --out-dir $O > $O/run.log 2>&1
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S)] $NAME rc=$? $(grep '^HEADLINE' $O/run.log)"
rm -f $O/model_fold*.txt
