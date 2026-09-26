#!/bin/bash
# exp26/f2 (box): after the HF LightGBM job of TAG finished (runs/fr_ce_TAG incl. fr_pred/ downloaded to f2/hub by f2_hub.py get):
# copy model + France prediction to f2/fr_ce_model$SFX, f2/fr_pred$SFX; CE-merged copies of both mx cands files; France diagnostics
# (mech_france report, count-matched decode, agreement, flips); two submission pairs (default decode, count-matched) through
# scripts/combine_pair_by_country.py with the official validator; forecast.py on both matching files.
# Usage: f2_post.sh TAG [SFX]     (SFX '' = the chosen pipeline -> fr_ce_model, fr_pred, pair, pair_cm)
set -uo pipefail
TAG=$1; SFX=${2:-}; F=/data/amlc/exp26/f2; R=/data/amlc; PY=/data/venv/bin/python; H=$F/hub/runs/fr_ce_$TAG
export AMLC_FREQ_RATE=1 POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6
log(){ echo "[$(TZ=Asia/Kolkata date '+%H:%M:%S') IST] $*"; }
cd $R/code
[ -f $H/fr_pred/pair_probs.parquet ] || { log "missing $H/fr_pred/pair_probs.parquet"; exit 1; }
mkdir -p $F/fr_ce_model$SFX $F/fr_pred$SFX $F/logs; [ "${NO_CM:-0}" != 1 ] && mkdir -p $F/fr_pred_cm$SFX
find $H -maxdepth 1 -type f -exec cp {} $F/fr_ce_model$SFX/ \;
cp $H/fr_pred/* $F/fr_pred$SFX/
log "HEADLINE $(grep ^HEADLINE $F/fr_ce_model$SFX/run.log)"
log "merge CE scores into copies of the mx cands (ce_merge.py)"
nice -n 10 $PY scripts/ce_merge.py $R/exp26/mech/cands_fr_test_mx.parquet $F/cands_fr_test_mx_ce$SFX.parquet $F/hub/scores/$TAG/fr_test_part*.parquet
nice -n 10 $PY scripts/ce_merge.py $R/exp26/mech/cands_w50_train_mx.parquet $F/cands_w50_train_mx_ce$SFX.parquet $F/hub/scores/$TAG/usin_train_part*.parquet
if [ "${NO_CM:-0}" != 1 ]; then log "count-matched decode"
nice -n 10 $PY $F/code/f2_decode_shift.py $F/fr_pred$SFX/pair_probs.parquet $F/fr_ce_model$SFX $F/fr_pred_cm$SFX > $F/logs/decode_shift$SFX.log 2>&1; tail -8 $F/logs/decode_shift$SFX.log
cp $F/fr_pred$SFX/candidate_pairs.tsv $F/fr_pred_cm$SFX/candidate_pairs.tsv
fi
VS="fr_pred"; PS="fr_pred:pair"; [ "${NO_CM:-0}" != 1 ] && { VS="fr_pred fr_pred_cm"; PS="fr_pred:pair fr_pred_cm:pair_cm"; }
log "France report (mech_france.py report, outputs in f2/report)"
nice -n 10 $PY $F/code/f2_france_report.py $F/fr_pred$SFX/pair_probs.parquet $F/fr_ce_model$SFX f2$SFX > $F/logs/report$SFX.log 2>&1
grep -A8 "### France files" $F/logs/report$SFX.log
REFS="ours_0.9812=$R/cmp/pf/matching_results_ce_USIN_refFR.tsv anupam_0.98186=$R/cmp/anupam_0982.tsv"
[ -f $R/exp26/mech/fr_pred/matching_results.tsv ] && REFS="$REFS F1_mx=$R/exp26/mech/fr_pred/matching_results.tsv"
for v in $VS; do
  log "agreement + flips: $v$SFX"
  nice -n 10 $PY $F/code/f2_compare.py $F/$v$SFX/matching_results.tsv $REFS 2>&1 | grep -v Warn | tee $F/logs/compare_$v$SFX.log
  nice -n 10 $PY $F/code/f2_flips.py $F/$v$SFX/matching_results.tsv $R/cmp/pf/matching_results_ce_USIN_refFR.tsv $F/logs/flips_$v$SFX.json 2>&1 | grep -v -i warn > $F/logs/flips_$v$SFX.log
  head -20 $F/logs/flips_$v$SFX.log
done
for v in $PS; do
  src=${v%%:*}; dst=${v##*:}$SFX
  log "combine -> $dst"
  $PY scripts/combine_pair_by_country.py --base-matching $R/output_lgb_dense_ft_ce/matching_results.tsv \
    --base-candidates $R/output_lgb_dense_ft_ce/candidate_pairs.tsv --override-matching $F/$src$SFX/matching_results.tsv \
    --override-candidates $F/$src$SFX/candidate_pairs.tsv --override-countries France --test-dir $R/raw/dataset/test \
    --validator $R/raw/utils/validate_submission.py --out-dir $F/$dst > $F/logs/combine_$dst.log 2>&1; echo "combine rc=$?"
  grep -E "wrote|validator rc|PASS|FAIL|WARNING|country|France|India|US" $F/logs/combine_$dst.log | head -20
  md5sum $F/$dst/matching_results.tsv $F/$dst/candidate_pairs.tsv
  log "US/IN rows vs the 0.9812 file and vs the base run"
  $PY - $F/$dst/matching_results.tsv <<'EOF'
import sys, polars as pl
def rd(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0, truncate_ragged_lines=True)
    return d.rename({d.columns[0]: 's1', d.columns[1]: 'm'}).with_columns(pl.col('s1').str.strip_chars(), pl.col('m').fill_null('').str.strip_chars())
t = pl.read_csv('/data/amlc/raw/dataset/test/test_source1.tsv', separator='\t', quote_char=None, infer_schema_length=0, columns=['entity_id', 'country']).rename({'entity_id': 's1'})
x = rd(sys.argv[1]).join(t, on='s1')
for name, p in (('base output_lgb_dense_ft_ce', '/data/amlc/output_lgb_dense_ft_ce/matching_results.tsv'), ('0.9812 file', '/data/amlc/cmp/pf/matching_results_ce_USIN_refFR.tsv')):
    y = rd(p).rename({'m': 'r'}); d = x.join(y, on='s1', how='left')
    d = d.with_columns((pl.col('m').str.split(',').list.sort() == pl.col('r').fill_null('').str.split(',').list.sort()).alias('same'))
    print(' ', name, d.group_by('country').agg(pl.len(), pl.col('same').mean().round(6).alias('identical_share')).sort('country').to_dicts())
EOF
  log "forecast $dst"; nice -n 10 $PY $R/exp26/forecast/forecast.py $F/$dst/matching_results.tsv > $F/logs/forecast_$dst.log 2>&1; tail -30 $F/logs/forecast_$dst.log
done
log F2_POST_DONE $TAG $SFX
