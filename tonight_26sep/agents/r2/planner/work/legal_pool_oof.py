"""Validate the LEGAL-POOL rule on labelled OOF decisions (v2 France-route model, US/IN, 300k-S1 universe):
add (S1, vendor) when the vendor has an empty address, its name core is shared by 2..6 S1 of its country, the vendor has a
legal form, exactly ONE of those S1 has the same legal form, the vendor is unassigned by the model, and the S1 is in the
universe. Report dF0.5 per country with true labels (incl. blocking-missed true pairs in the denominator)."""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, numpy as np
sys.path.insert(0, '/home/arush/amlc_ws/agents/ideas/candidates_scratch')
from decode_np import decode_arrays
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
def vi(c): return pl.col(c).str.slice(1, 1).cast(pl.Int64) * 10_000_000_000 + pl.col(c).str.slice(3).cast(pl.Int64)
def s1i(c): return pl.col(c).str.slice(3).cast(pl.Int64)
KMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 6
s1 = pl.read_parquet(f'{H}/blocks/norm/s1.parquet', columns=['entity_id','country','name_core','name_legal']).with_columns(s1=s1i('entity_id')).drop('entity_id')
vs = pl.concat([pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=['entity_id','country','name_core','name_legal','raw_address']) for t in ('s2','s3')])
vs = vs.filter(pl.col('raw_address').fill_null('').str.strip_chars()=='').with_columns(v=vi('entity_id')).drop('entity_id','raw_address')
kc = s1.group_by('country','name_core').len().rename({'len':'k'})
vs = vs.join(kc, on=['country','name_core']).filter((pl.col('k')>=2) & (pl.col('k')<=KMAX) & (pl.col('name_legal').fill_null('')!=''))
c = vs.join(s1.rename({'name_legal':'s_legal'}), on=['country','name_core']).with_columns((pl.col('name_legal')==pl.col('s_legal').fill_null('')).alias('leq'))
n = c.group_by('v').agg(pl.col('leq').sum().alias('n_leq'))
rule = c.join(n, on='v').filter((pl.col('n_leq')==1) & pl.col('leq')).select('s1','v','country','k')
print('rule pairs over all train S1:', rule.height)
o = pl.read_parquet(f'{H}/fv2/runs/v2/oof.parquet', columns=['s1_id','cand_id','label','cal']).with_columns(s1=s1i('s1_id'), v=vi('cand_id'))
codes, uniq = np.unique(o['s1'].to_numpy(), return_inverse=True)
r = decode_arrays(uniq, o['cal'].to_numpy().astype(np.float64), n_jobs=8)
o = o.with_columns(sel=pl.Series(r.selected))
o = o.with_columns(best=pl.col('cal').rank('ordinal', descending=True).over(pl.when(pl.col('sel')).then(pl.col('v'))))
o = o.with_columns(sel=pl.col('sel') & (pl.col('best')==1))
U = o.select('s1').unique()
cty = pl.read_parquet('/home/arush/amlc_ws/agents/ideas/candidates_scratch/s1_country_int.parquet')
GT = pl.read_parquet(f'{H}/f2/data/pairs.parquet').select(s1=s1i('a'), v=vi('b'))
gtU = GT.join(U, on='s1')
selp = o.filter('sel').select('s1','v')
taken = selp.select('v').unique()
add = rule.join(U, on='s1').join(taken, on='v', how='anti').join(selp, on=['s1','v'], how='anti').select('s1','v')
add = add.join(gtU.with_columns(pl.lit(1).alias('y')), on=['s1','v'], how='left').with_columns(pl.col('y').fill_null(0))
print(f'adds in the OOF universe (vendor unassigned by the model): {add.height:,}; precision {add["y"].mean():.3f}; in candidate set: {add.join(o.select("s1","v"), on=["s1","v"]).height:,}')
def score(sel_pairs):
    t = gtU.group_by('s1').len().rename({'len':'t'})
    nn = sel_pairs.group_by('s1').len().rename({'len':'n'})
    m = sel_pairs.join(gtU, on=['s1','v']).group_by('s1').len().rename({'len':'m'})
    d = U.join(t, on='s1', how='left').join(nn, on='s1', how='left').join(m, on='s1', how='left').fill_null(0).join(cty, on='s1')
    t_, n_, m_ = d['t'].to_numpy().astype(float), d['n'].to_numpy().astype(float), d['m'].to_numpy().astype(float)
    f = np.where(t_==0, (n_==0).astype(float), np.where(m_==0, 0.0, 1.25*m_/np.maximum(n_+0.25*t_,1e-9)))
    return d.with_columns(pl.Series('f', f)).group_by('country').agg(pl.col('f').mean(), pl.len())
b = score(selp); a2 = score(pl.concat([selp, add.select('s1','v')]))
print(b.join(a2, on='country', suffix='_rule').with_columns((pl.col('f_rule')-pl.col('f')).alias('dF')))
