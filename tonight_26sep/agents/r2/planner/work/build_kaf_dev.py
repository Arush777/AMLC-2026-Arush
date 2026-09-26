"""France = postproc's F6_R14_KA_fill + planner DEV adds (v2-only, same address, appended 'developpement' (+filler), vendor free).
US/IN rows untouched (F6). Output: work/subs/matching_results_F6_R14_KA_fill_dev.tsv"""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, numpy as np
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from load_fr import load
from build_fill import exp_delta
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
src = f'{H}/heur/subs/matching_results_F6_R14_KA_fill.tsv'
d = load(src)
pairs = d.with_columns(pl.col('m').fill_null('').str.split(',')).explode('m').filter(pl.col('m') != '').rename({'m':'cand_id'}).select('s1_id','cand_id')
fr = pairs.join(FR, on='s1_id'); us = pairs.join(FR, on='s1_id', how='anti')
dev = pl.read_parquet(f'{W}/adds_fill_dev.parquet').filter('is_dev').select('s1_id','cand_id')
add = dev.join(fr, on=['s1_id','cand_id'], how='anti').join(fr.select('cand_id'), on='cand_id', how='anti').unique('cand_id')
new = pl.concat([fr, add]).with_columns(pl.int_range(pl.len()).over('s1_id').alias('_r')).filter(pl.col('_r') < 11).drop('_r')
allp = pl.concat([us, new])
agg = allp.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
out = d.select(pl.col('s1_id').alias('source1_entity_id')).join(agg, left_on='source1_entity_id', right_on='s1_id', how='left').with_columns(pl.col('matched_entity_ids').fill_null(''))
assert out.height == 1_732_544
o = f'{W}/subs/matching_results_F6_R14_KA_fill_dev.tsv'
out.write_csv(o, separator='\t', quote_style='never')
print(f'base France pairs {fr.height:,}; DEV adds kept {add.height:,} of {dev.height:,}; France pairs {new.height:,} ({new.height/259452:.3f}/S1); US/IN pairs {us.height:,} (unchanged)')
for p in [0.97, 0.9, 0.84, 0.7, 0.5]:
    v, sd = exp_delta(fr, add.with_columns(pl.lit(p).alias('p')), fr.head(0).with_columns(pl.lit(0.0).alias('p')))
    print(f'  DEV P(true)={p}: E[dFrance] {v/259452:+.5f} ({v:+.0f} units) -> dLB {0.1498*v/259452:+.6f}')
