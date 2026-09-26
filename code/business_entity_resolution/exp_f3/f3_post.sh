#!/bin/bash
# exp26/f3 (box): after the HF LightGBM job NAME finished (runs/NAME incl. fr_pred/ downloaded to f3/hub): copy model + France
# prediction to f3/model_NAME, f3/fr_pred_NAME; France diagnostics (mech_france report -> f3/report, agreement, flips vs 0.9812
# and vs the delivered F2 France); pair via scripts/combine_pair_by_country.py (validator --check-ids) -> f3/PAIRDIR; forecast.py.
# Usage: f3_post.sh NAME PAIRDIR
set -uo pipefail
N=$1; P=$2; F=/data/amlc/exp26/f3; F2=/data/amlc/exp26/f2; R=/data/amlc; PY=/data/venv/bin/python; H=$F/hub/runs/$N
export POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6
log(){ echo "[$(TZ=Asia/Kolkata date '+%H:%M:%S') IST] $*"; }
cd $R/code
[ -f $H/fr_pred/pair_probs.parquet ] || { log "missing $H/fr_pred/pair_probs.parquet"; exit 1; }
mkdir -p $F/model_$N $F/fr_pred_$N $F/logs
find $H -maxdepth 1 -type f -exec cp {} $F/model_$N/ \;
cp $H/fr_pred/* $F/fr_pred_$N/
log "HEADLINE $(grep ^HEADLINE $F/model_$N/run.log)"
grep -E "mx_llm|sim_ce" $F/model_$N/run.log | head -8
log "France report"
nice -n 10 $PY $F/code/f3_france_report.py $F/fr_pred_$N/pair_probs.parquet $F/model_$N $N > $F/logs/report_$N.log 2>&1
grep -A8 "### France files" $F/logs/report_$N.log
log "agreement"
nice -n 10 $PY $F2/code/f2_compare.py $F/fr_pred_$N/matching_results.tsv ours_0.9812=$R/cmp/pf/matching_results_ce_USIN_refFR.tsv \
  anupam_0.98186=$R/cmp/anupam_0982.tsv F2_delivered=$F2/fr_pred/matching_results.tsv F1_mx=$R/exp26/mech/fr_pred/matching_results.tsv 2>&1 | grep -v Warn | tee $F/logs/compare_$N.log
for ref in "0.9812:$R/cmp/pf/matching_results_ce_USIN_refFR.tsv" "F2:$F2/fr_pred/matching_results.tsv"; do
  t=${ref%%:*}; rp=${ref#*:}; log "flips vs $t"
  nice -n 10 $PY $F2/code/f2_flips.py $F/fr_pred_$N/matching_results.tsv $rp $F/logs/flips_${N}_vs_$t.json 2>&1 | grep -v -i warn > $F/logs/flips_${N}_vs_$t.log
  head -20 $F/logs/flips_${N}_vs_$t.log
done
log "combine -> $P"
$PY scripts/combine_pair_by_country.py --base-matching $R/output_lgb_dense_ft_ce/matching_results.tsv \
  --base-candidates $R/output_lgb_dense_ft_ce/candidate_pairs.tsv --override-matching $F/fr_pred_$N/matching_results.tsv \
  --override-candidates $F/fr_pred_$N/candidate_pairs.tsv --override-countries France --test-dir $R/raw/dataset/test \
  --validator $R/raw/utils/validate_submission.py --out-dir $F/$P > $F/logs/combine_$P.log 2>&1; echo "combine rc=$?"
grep -E "wrote|validator rc|PASS|FAIL|WARNING|France|India|US" $F/logs/combine_$P.log | head -20
md5sum $F/$P/matching_results.tsv $F/$P/candidate_pairs.tsv
$PY - $F/$P/matching_results.tsv <<'PYX'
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
PYX
log "forecast $P"; nice -n 10 $PY $R/exp26/forecast/forecast.py $F/$P/matching_results.tsv > $F/logs/forecast_$P.log 2>&1; tail -30 $F/logs/forecast_$P.log
log F3_POST_DONE $N $P
