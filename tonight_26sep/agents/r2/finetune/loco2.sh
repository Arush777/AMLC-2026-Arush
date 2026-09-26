#!/usr/bin/env bash
# usage: loco.sh <variant> <scores.parquet (s1_id, cand_id, ce_logit)>
# India rehearsal LOCO fusion, exactly the Q_India recipe as gates/noise/run_loco.sh (read-only use of its R/ inputs and code
# snapshot): ce_merge.py -> src.train_matcher --holdout-country India, 300k universe, fixed folds, AMLC_FREQ_RATE=1, workers 6.
set -u
V=$1; SC=$2; SC2=$3
F=$HOME/amlc_ws/agents/r2/finetune; R=$HOME/amlc_ws/gates/noise/R; O=$F/loco; CODE=$F/code2
mkdir -p $O/out_$V
. $HOME/amlc_cpu/bin/activate
export AMLC_FREQ_RATE=1 POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
log(){ echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] $*"; }
cd $CODE
log "$V merge $SC"
python $F/merge2.py $R/dense/train_cands_scored.parquet $O/cands_$V.parquet $SC $SC2
log "$V train_matcher"
/usr/bin/time -v python -m src.train_matcher --cands $O/cands_$V.parquet --norm-dir $R/norm --pairs $R/parquet/pairs.parquet --gt $R/parquet/gt.parquet \
    --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --workers 6 \
    --holdout-country India --drop-features "" --out-dir $O/out_$V > $O/out_$V/run.log 2>&1
log "$V rc=$? $(grep '^HEADLINE' $O/out_$V/run.log)"
grep -E "Maximum resident|Elapsed" $O/out_$V/run.log
rm -f $O/out_$V/model_fold*.txt $O/cands_$V.parquet
grep -E "^==== \[loco|^HEADLINE|overall    all" $O/out_$V/run.log | cut -c1-230
log "$V LOCO_DONE"
