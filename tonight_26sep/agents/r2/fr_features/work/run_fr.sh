#!/usr/bin/env bash
# fr_features France-route variant = fv2 run_v2.sh steps 3+4 (F3 command, same tables/flags/pinned libs), with the
# fr_features code copy (FRF_SIDE key-join) + optional side features and frequency mode. Usage: run_fr.sh NAME FREQ_RATE SIDE(0/1) [EXTRA_DROP]
set -uo pipefail
NAME=$1; FR=$2; USE_SIDE=$3; XDROP=${4:-}
W=8; F2=$HOME/amlc_ws/f2; V=$HOME/amlc_ws/fv2; D=$F2/data; H=$HOME/amlc_ws/agents/r2/fr_features
T0=$(date +%s); log(){ echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*"; }
. $HOME/amlc_cpu/bin/activate
export PYTHONUNBUFFERED=1 AMLC_FREQ_RATE=$FR POLARS_MAX_THREADS=$W OMP_NUM_THREADS=$W FRF_SIDE_BY_ROW=1
O=$H/runs/$NAME; mkdir -p $O/fr_pred
cd $H/code/repo
DROP=country,a_district3,x_s1name_paddr,x_pname_s1addr,p_translit_unknown${XDROP:+,$XDROP}
SIDE_TR=""; SIDE_TE=""
if [ "$USE_SIDE" = "1" ]; then SIDE_TR=$H/work/side_w50_train.parquet; SIDE_TE=$H/work/side_fr_test.parquet; fi
log "train $NAME freq_rate=$FR side=$USE_SIDE drop=$DROP"
FRF_SIDE=$SIDE_TR python scripts/mech_run.py train --cands $V/tables/cands_w50_train_mx_ce_q35.parquet --norm-dir $F2/norm_v2 --pairs $D/pairs.parquet \
  --gt $D/gt.parquet --folds-file $D/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 $D/train_s1_ids.parquet \
  --workers $W --drop-features $DROP --out-dir $O > $O/run.log 2>&1
log "$NAME: rc=$? $(grep -E '^HEADLINE' $O/run.log | tr '\n' ' ')"
FRF_SIDE=$SIDE_TE python scripts/mech_run.py predict --cands $V/tables/cands_fr_test_mx_ce_q35.parquet --norm-dir $F2/norm_v2 \
  --model-dir $O --s1 $D/t1_france.parquet --out-dir $O/fr_pred --workers $W --save-probs > $O/fr_pred/run.log 2>&1
log "France predict rc=$?: $(cat $O/fr_pred/predict_summary.json | tr -d '\n ')"
rm -f $O/fr_pred/candidate_pairs.tsv
log "FR_DONE $NAME"
