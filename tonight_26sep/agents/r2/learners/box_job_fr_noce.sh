#!/bin/bash
# learners (round 2): France-route "noce" level-1 (F3 feature set minus the French CE and the LLM columns) trained on the
# France-route universe (same 300k S1 / folds / exclude-s1 as fv2 v2), then scored over ALL 80.4M w50 train rows and all
# 9.46M France test rows -> vendor-side competition over ALL S1 for the France-route level-2 (train and France alike).
set -uo pipefail
W=/data/amlc/exp26/gpuw/r2_learners/fr; cd $W/repo
export AMLC_FREQ_RATE=1 POLARS_MAX_THREADS=${T:-8} OMP_NUM_THREADS=${T:-8} PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=/data/venv/bin/python
DROP=country,a_district3,x_s1name_paddr,x_pname_s1addr,p_translit_unknown,mx_llm,mx_llm_rank,mx_llm_gap,sim_ce,sim_ce_rank,sim_ce_gap
mkdir -p $W/noce
[ -s $W/noce/oof.parquet ] || $PY scripts/mech_run.py train --cands $W/cands_w50_train.parquet --norm-dir /data/amlc/norm_v2 \
  --pairs /data/amlc/parquet/pairs.parquet --gt /data/amlc/parquet/gt.parquet --folds-file /data/amlc/models/lgb_dense_spot/folds.parquet \
  --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 /data/amlc/ft/out/train_s1_ids.parquet --workers ${T:-8} \
  --log-period 0 --drop-features $DROP --out-dir $W/noce > $W/noce/run.log 2>&1 || { echo "TRAIN FAILED"; exit 11; }
echo "TRAIN_DONE $(grep HEADLINE $W/noce/run.log)"
until grep -q "^STACK_DONE\|FAILED" /data/amlc/exp26/gpuw/r2_learners/job_stack_india.log 2>/dev/null; do sleep 30; done
# France test rows
mkdir -p $W/pred_fr
$PY scripts/mech_run.py predict --cands $W/cands_fr_test.parquet --norm-dir /data/amlc/norm_v2 --model-dir $W/noce \
  --s1 $W/t1_france.parquet --out-dir $W/pred_fr --workers ${T:-8} --save-probs > $W/pred_fr/run.log 2>&1 || { echo "PRED FR FAILED"; exit 12; }
rm -f $W/pred_fr/candidate_pairs.tsv
echo "PRED_FR_DONE"
# all train rows (mean of the fold models; universe rows are replaced by OOF locally)
mkdir -p $W/pred_tr
$PY -c "import polars as pl; pl.read_parquet('/data/amlc/norm_v2/s1.parquet', columns=['entity_id']).write_parquet('$W/s1_all_ids.parquet')"
$PY scripts/mech_run.py predict --cands $W/cands_w50_train.parquet --norm-dir /data/amlc/norm_v2 --model-dir $W/noce \
  --s1 $W/s1_all_ids.parquet --s1-table s1 --pool-tables s2,s3 --out-dir $W/pred_tr --workers ${T:-8} --save-probs > $W/pred_tr/run.log 2>&1 || { echo "PRED TR FAILED"; exit 13; }
rm -f $W/pred_tr/candidate_pairs.tsv
echo "PRED_TR_DONE"
