"""LEGAL-POOL rule on TEST US/IN (and France): picks vs F6's decisions."""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from load_fr import load
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
KMAX = 6
s1 = pl.read_parquet(f'{H}/blocks/norm/t1.parquet', columns=['entity_id','country','name_core','name_legal']).rename({'entity_id':'s1_id'})
vs = pl.concat([pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=['entity_id','country','name_core','name_legal','raw_address']) for t in ('t2','t3')])
vs = vs.filter(pl.col('raw_address').fill_null('').str.strip_chars()=='').rename({'entity_id':'cand_id'}).drop('raw_address')
kc = s1.group_by('country','name_core').len().rename({'len':'k'})
vs = vs.join(kc, on=['country','name_core']).filter((pl.col('k')>=2) & (pl.col('k')<=KMAX) & (pl.col('name_legal').fill_null('')!=''))
c = vs.join(s1.rename({'name_legal':'s_legal'}), on=['country','name_core']).with_columns((pl.col('name_legal')==pl.col('s_legal').fill_null('')).alias('leq'))
n = c.group_by('cand_id').agg(pl.col('leq').sum().alias('n_leq'))
rule = c.join(n, on='cand_id').filter((pl.col('n_leq')==1) & pl.col('leq')).select('s1_id','cand_id','country','k')
print('TEST rule picks by country:', dict(rule.group_by('country').len().iter_rows()))
def pairs(p):
    d = load(p)
    return d.with_columns(pl.col('m').fill_null('').str.split(',')).explode('m').filter(pl.col('m')!='').rename({'m':'cand_id'}).select('s1_id','cand_id')
F6 = pairs(f'{H}/amlc-scored/submissions/matching_results_0.98725.tsv')
vend = F6.rename({'s1_id':'f6_s1'})
x = rule.join(vend, on='cand_id', how='left').with_columns(
    pl.when(pl.col('f6_s1').is_null()).then(pl.lit('F6 unassigned')).when(pl.col('f6_s1')==pl.col('s1_id')).then(pl.lit('F6 same S1')).otherwise(pl.lit('F6 other S1')).alias('f6'))
print(x.group_by('country','f6').len().pivot(on='f6', index='country', values='len').fill_null(0))
x.filter(pl.col('f6')=='F6 unassigned').select('s1_id','cand_id','country').write_parquet(f'{W}/legal_pool_test_adds.parquet')
