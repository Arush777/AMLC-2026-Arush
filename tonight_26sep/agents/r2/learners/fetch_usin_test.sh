#!/usr/bin/env bash
# Download the US/IN level-2 test probabilities from the box and verify them.
set -euo pipefail
cd /home/arush/amlc_ws/agents/r2/learners
B=/data/amlc/exp26/gpuw/r2_learners/usin_test
scp -q amlc-box:$B/usin_l2_test_p.parquet runs/usin_l2_test_p.parquet
scp -q amlc-box:$B/sanity.json runs/usin_l2_test_sanity.json
/home/arush/amlc_cpu/bin/python - <<'PY'
import polars as pl, json
d = pl.read_parquet('/home/arush/amlc_ws/agents/r2/learners/runs/usin_l2_test_p.parquet')
print(d.shape, d.columns)
print(d.select(pl.len(), pl.col('s1_id').n_unique().alias('n_s1'), (pl.col('p') >= 0.98).sum().alias('p_ge_098'),
               (pl.col('p') >= 0.95).sum().alias('p_ge_095'), pl.col('sel_l2').sum(), pl.col('sel_l1').sum()))
print(d.group_by('country').agg(pl.len(), (pl.col('p') >= 0.98).sum().alias('p98'), pl.col('sel_l2').sum(), pl.col('sel_l1').sum()))
assert d['p'].null_count() == 0 and d.select(pl.struct('s1_id', 'cand_id').is_unique().all()).item()
print(json.dumps(json.load(open('/home/arush/amlc_ws/agents/r2/learners/runs/usin_l2_test_sanity.json')), indent=0)[:1500])
PY
