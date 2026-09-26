"""Enforce the generator cap (train truth: max 5 S2 and 6 S3 vendors per S1) on a submission file: in every S1/source group
over the cap, drop pairs not present in the reference (F6) first. Usage: enforce_cap.py IN.tsv OUT.tsv [REF.tsv]"""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from load_fr import load
H='/home/arush/amlc_ws'
src, out = sys.argv[1], sys.argv[2]; ref = sys.argv[3] if len(sys.argv) > 3 else f'{H}/amlc-scored/submissions/matching_results_0.98725.tsv'
def pairs(p):
    d = load(p)
    return d, d.with_columns(pl.col('m').fill_null('').str.split(',')).explode('m').filter(pl.col('m')!='').rename({'m':'cand_id'}).select('s1_id','cand_id')
d, P = pairs(src); _, R = pairs(ref)
P = P.join(R.with_columns(pl.lit(True).alias('in_ref')), on=['s1_id','cand_id'], how='left').with_columns(pl.col('in_ref').fill_null(False), pl.col('cand_id').str.slice(0,2).alias('src'))
cap = pl.when(pl.col('src')=='S2').then(5).otherwise(6)
P = P.sort(['s1_id','src','in_ref'], descending=[False, False, True]).with_columns(pl.int_range(pl.len()).over(['s1_id','src']).alias('r'))
drop = P.filter(pl.col('r') >= cap)
keep = P.filter(pl.col('r') < cap)
print(f'{os.path.basename(src)}: pairs {P.height:,}; over-cap drops {drop.height} (of which not in ref: {(~drop["in_ref"]).sum()}) in {drop["s1_id"].n_unique()} S1')
agg = keep.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
o = d.select(pl.col('s1_id').alias('source1_entity_id')).join(agg, left_on='source1_entity_id', right_on='s1_id', how='left').with_columns(pl.col('matched_entity_ids').fill_null(''))
assert o.height == 1_732_544
o.write_csv(out, separator='\t', quote_style='never'); print('wrote', out)
