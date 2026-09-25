#!/usr/bin/env bash
# Domain-generalisation validation runs (box, CPU). Two runs at a time, 8 workers each.
#   A_new : US/India model (fine-tuned e5 + cross-encoder cands), per-million frequency rates, region-filled norm -> CV vs 0.98858
#   B_old : unseen-country model as before (50/50 e5 cands, old features) -> leave-one-country-out baseline
#   B_new : unseen-country model, region-filled norm + rates + country-specific features dropped -> CV and LOCO both ways
set -uo pipefail
R=/data/amlc; PY=/data/venv/bin/python; cd $R/code
COMMON="--pairs $R/parquet/pairs.parquet --gt $R/parquet/gt.parquet --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 $R/ft/out/train_s1_ids.parquet --workers 8"
DROP="--drop-features country,a_district3,x_s1name_paddr,x_pname_s1addr,p_translit_unknown"
W50=$R/dense_w50/train_cands_scored.parquet; FTCE=$R/dense_ft_ce/train_cands_scored.parquet
log(){ echo "[$(TZ=Asia/Kolkata date +%H:%M) IST] $*"; }
run(){ local name=$1; shift; log "start $name"; env "$@" > $R/train_$name.log 2>&1; log "end $name rc=$? $(grep -h HEADLINE $R/train_$name.log | tail -1)"; }
run dg_ft_ce AMLC_FREQ_RATE=1 $PY -m src.train_matcher --cands $FTCE --norm-dir $R/norm_v2 $COMMON --out-dir $R/models/dg_ft_ce &
run dg_w50_loco_India AMLC_FREQ_RATE=1 $PY -m src.train_matcher --cands $W50 --norm-dir $R/norm_v2 $COMMON $DROP --holdout-country India --out-dir $R/models/dg_w50_loco_India &
wait
run w50old_loco_India AMLC_FREQ_RATE=0 $PY -m src.train_matcher --cands $W50 --norm-dir $R/norm $COMMON --holdout-country India --out-dir $R/models/w50old_loco_India &
run dg_w50_loco_US AMLC_FREQ_RATE=1 $PY -m src.train_matcher --cands $W50 --norm-dir $R/norm_v2 $COMMON $DROP --holdout-country US --out-dir $R/models/dg_w50_loco_US &
wait
run w50old_loco_US AMLC_FREQ_RATE=0 $PY -m src.train_matcher --cands $W50 --norm-dir $R/norm $COMMON --holdout-country US --out-dir $R/models/w50old_loco_US &
run dg_w50 AMLC_FREQ_RATE=1 $PY -m src.train_matcher --cands $W50 --norm-dir $R/norm_v2 $COMMON $DROP --out-dir $R/models/dg_w50 &
wait
log DG_RUNS_DONE
