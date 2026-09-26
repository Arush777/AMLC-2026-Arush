#!/usr/bin/env bash
set -euo pipefail
cd /home/arush/amlc_ws/agents/r2/fr_features
. ~/amlc_cpu/bin/activate
export POLARS_MAX_THREADS=8 PYTHONWARNINGS=ignore
W=/home/arush/amlc_ws
echo "[$(date +%T)] fr_test"
/usr/bin/time -f "RSS %M KB, %e s" python code/frfeat.py side --cands $W/fv2/tables/cands_fr_test_mx_ce_q35.parquet --norm-dir $W/f2/norm_v2 --s1-table t1 --pool-tables t2,t3 --roles-out work/roles_fr_test.parquet --out work/side_fr_test.parquet --desc-out work/desc_fr_test.parquet
echo "[$(date +%T)] w50 train (France-route universe)"
/usr/bin/time -f "RSS %M KB, %e s" python code/frfeat.py side --cands $W/fv2/tables/cands_w50_train_mx_ce_q35.parquet --norm-dir $W/f2/norm_v2 --s1-table s1 --pool-tables s2,s3 --universe $W/fv2/runs/v2/oof.parquet --roles-out work/roles_w50_train.parquet --out work/side_w50_train.parquet
echo "[$(date +%T)] India rehearsal (Q_India universe)"
/usr/bin/time -f "RSS %M KB, %e s" python code/frfeat.py side --cands $W/gates/noise/R/exp26/noise/cands_base.parquet --norm-dir $W/gates/noise/R/norm --s1-table s1 --pool-tables s2,s3 --universe $W/gates/noise/R/exp26/noise/out_base/oof.parquet --roles-out work/roles_qindia.parquet --out work/side_qindia.parquet --desc-out work/desc_qindia.parquet
echo "[$(date +%T)] SIDE_DONE"
